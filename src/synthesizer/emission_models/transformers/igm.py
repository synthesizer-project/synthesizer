"""A module for computing Intergalactic Medium (IGM) absorption.

This module contains classes for computing IGM absorption from Inoue et al.
(2014), Madau et al. (1996), and Asada et al. (2025) models.

These are used when observer frame fluxes are computed using Sed.get_fnu(...)
and are not designed to be used directly by the user.
"""

import copy
import os
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from unyt import angstrom, unyt_array

from synthesizer import exceptions
from synthesizer.emission_models.transformers.transformer import Transformer
from synthesizer.emission_models.utils import get_params
from synthesizer.exceptions import UnimplementedFunctionality
from synthesizer.extensions.grid_interpolation import interpolate_grid_array
from synthesizer.units import accepts, get_values_in_unit
from synthesizer.utils import sigmoid
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.util_funcs import dicts_equal, obj_to_hashable

# Define the path to the data files
filepath = os.path.abspath(__file__)

__all__ = ["Inoue14", "Madau96", "Asada25"]


class _TransmissionKey:
    """A hashable key for the inputs defining an IGM transmission.

    The wavelengths and parameters are copied since callers reuse their
    buffers (e.g. Sed._obslam is overwritten by each get_fnu call). The hash
    is a cheap fingerprint, equality compares the wavelengths exactly.

    Attributes:
        redshift (float): Redshift to evaluate IGM absorption.
        lam_obs (array): Observed-frame wavelengths.
        params (dict): The resolved model parameters.
    """

    __slots__ = ("redshift", "lam_obs", "params", "_hash")

    def __init__(self, redshift, lam_obs, params):
        """Initialise the key.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths.
            params (dict): The resolved model parameters.
        """
        self.redshift = redshift
        self.lam_obs = lam_obs.copy()
        self.params = copy.deepcopy(params)
        lam = np.asarray(lam_obs)
        self._hash = hash(
            (
                obj_to_hashable(redshift),
                str(getattr(lam_obs, "units", None)),
                lam.size,
                lam.flat[0].item() if lam.size else None,
                lam.flat[-1].item() if lam.size else None,
                obj_to_hashable(params),
            )
        )

    def __hash__(self):
        """Return the precomputed hash."""
        return self._hash

    def __eq__(self, other):
        """Compare the redshift, wavelengths and parameters exactly."""
        if not isinstance(other, _TransmissionKey):
            return NotImplemented
        return (
            self.redshift == other.redshift
            and dicts_equal(self.params, other.params)
            and np.array_equal(self.lam_obs, other.lam_obs)
        )


class _IGMTables:
    """Tables of an IGM model's log(tau), one per rest-frame wavelength array.

    See IGMBase.tabulate. Each table holds log(tau) at every redshift of the
    tables for the wavelengths the model absorbs at any of them, and is
    interpolated in log(1 + z) by the grid interpolation extension. Tables
    are only read once built, so copies of the model share them.

    Attributes:
        params (dict): The model parameters the tables were built with.
        z_grid (np.ndarray): The redshifts of the tables.
        log1pz (np.ndarray): log(1 + z) at each redshift of the tables.
        tables (list): (lam_rest, absorbed, logtau) for each wavelength
            array, where absorbed masks the tabulated wavelengths and logtau
            has shape (n_z, number absorbed).
    """

    def __init__(self, igm, lams, z_min, z_max, dz, dtype):
        """Tabulate a model (see IGMBase.tabulate for the arguments).

        Args:
            igm (IGMBase): The model to tabulate.
            lams (list): The rest-frame wavelength arrays to tabulate.
            z_min (float): The lowest redshift of the tables.
            z_max (float): The highest redshift of the tables.
            dz (float): The redshift spacing of the tables.
            dtype (np.dtype): The storage type of the tables.
        """
        if z_max <= z_min or dz <= 0:
            raise exceptions.InconsistentArguments(
                "Tabulating an IGM needs z_max > z_min and dz > 0."
            )
        self.params = copy.deepcopy(igm._get_igm_params(None))
        n_z = int(np.ceil((z_max - z_min) / dz - 1e-9)) + 1
        self.z_grid = z_min + dz * np.arange(n_z)
        self.log1pz = np.log1p(self.z_grid).astype(dtype)
        self.tables = [
            self._build(
                igm, np.array(get_values_in_unit(lam, angstrom)), dtype
            )
            for lam in lams
        ]

    def __deepcopy__(self, memo):
        """Share the tables between copies (they are never modified)."""
        return self

    def _build(self, igm, lam_rest, dtype):
        """Tabulate log(tau) for one rest-frame wavelength array.

        Args:
            igm (IGMBase): The model to tabulate.
            lam_rest (np.ndarray): Rest-frame wavelengths (Angstrom).
            dtype (np.dtype): The storage type of the table.

        Returns:
            tuple: (lam_rest, absorbed, logtau), see the class docstring.
        """
        # The models overflow far blueward of the Lyman limit (e.g. below
        # ~1 A), which they handle by clipping, so don't warn for each
        # redshift of the table
        logtau = np.empty((self.z_grid.size, lam_rest.size), dtype)
        absorbed = np.zeros(lam_rest.size, dtype=bool)
        with np.errstate(over="ignore", invalid="ignore"):
            for i, z in enumerate(self.z_grid):
                transmission = np.asarray(
                    igm._tabulated_transmission(
                        z,
                        unyt_array(
                            lam_rest * (1.0 + z),
                            angstrom,
                            bypass_validation=True,
                        ),
                        self.params,
                    )
                )
                tau = -np.log(np.clip(transmission, 1e-300, 1.0))
                absorbed |= tau > 0
                logtau[i] = np.log(np.maximum(tau, 1e-30))

        # Only keep the wavelengths absorbed at some redshift (roughly those
        # blueward of Lyman-alpha), the rest are transmitted at every one
        logtau = np.ascontiguousarray(logtau[:, absorbed])
        igm._prepare_table(lam_rest[absorbed], self.z_grid, logtau)
        return lam_rest, absorbed, logtau

    def find(self, lam_rest, params):
        """Get the table for a wavelength array and the model's parameters.

        Args:
            lam_rest (np.ndarray): Rest-frame wavelengths (Angstrom), which
                match a tabulated array if within a relative 1e-8 of it, or
                a few floating point steps at their own precision
                (lam * (1 + z) / (1 + z) isn't exactly lam, especially in
                single precision).
            params (dict): The resolved model parameters.

        Returns:
            tuple: The table (see the class docstring), or None if there is
                none for these wavelengths and parameters.
        """
        if not dicts_equal(params, self.params):
            return None

        # The round off in recovering the rest frame wavelengths depends on
        # their precision
        rtol = 1e-8
        if np.issubdtype(lam_rest.dtype, np.floating):
            rtol = max(rtol, 8 * np.finfo(lam_rest.dtype).eps)

        # Compare with each table's wavelengths (one fused pass rather than
        # np.allclose, which is slower and runs on every lookup)
        for table in self.tables:
            if table[0].shape == lam_rest.shape and (
                np.max(np.abs(lam_rest - table[0]) / table[0]) <= rtol
            ):
                return table
        return None

    def inside(self, redshift):
        """Check which redshifts the tables cover.

        Args:
            redshift (float/np.ndarray): The redshift(s).

        Returns:
            bool/np.ndarray: Whether each redshift is covered.
        """
        return (redshift >= self.z_grid[0]) & (redshift <= self.z_grid[-1])

    def interpolate(self, igm, table, redshift, lam_rest, params, nthreads=1):
        """Interpolate the transmission at redshifts the tables cover.

        Args:
            igm (IGMBase): The tabulated model.
            table (tuple): The table for the wavelengths (see find).
            redshift (np.ndarray): The redshifts.
            lam_rest (np.ndarray): The rest-frame wavelengths asked for
                (Angstrom), matching the table's.
            params (dict): The resolved model parameters.
            nthreads (int): The number of threads to interpolate with.

        Returns:
            np.ndarray: The transmission, with shape (n_z, n_lam).
        """
        table_lam, absorbed, logtau = table
        out = np.ones((redshift.size, lam_rest.size))
        if logtau.shape[1] and redshift.size:
            # At fixed rest wavelength the optical depths are power laws in
            # 1 + z, so log(tau) is interpolated linearly in log(1 + z)
            logtau_z = interpolate_grid_array(
                logtau,
                (self.log1pz,),
                (np.log1p(redshift),),
                1,
                redshift.size,
                logtau.shape[1],
                "cic",
                nthreads,
                np.dtype(np.float64),
            )
            out[:, absorbed] = np.exp(-np.exp(logtau_z))

        # Finish with the table's own wavelengths (which match lam_rest), a
        # stable array anything depending only on them can be cached for
        return igm._finish_tabulated(out, redshift, table_lam, params)


class IGMBase(Transformer):
    """Base class for IGM absorption models.

    Subclasses compute the transmission in _compute_transmission. Any model
    can also be tabulated (see tabulate), to get the transmission of many
    sources at different redshifts quickly.

    Attributes:
        name (str): Name of the model.
    """

    # The tables of the transmission, if tabulated (see tabulate)
    _tables = None

    def __init__(self, name, required_params=()):
        """Initialize the IGMBase class.

        Args:
            name (str): Name of the model.
            required_params (tuple): The parameters of the model. These are
                looked up on the emitter first, falling back to the values
                the model was initialised with (a string value names the
                attribute to use on the emitter).
        """
        self.name = name

        # Initialize the base class
        Transformer.__init__(self, required_params=required_params)

    def __repr__(self):
        """Return a string representation of the IGMBase object."""
        return f"{self.__class__.__name__}(name={self.name})"

    def __eq__(self, other):
        """Compare IGM type and transmission-defining configuration."""
        if type(self) is not type(other):
            return NotImplemented
        return self._tables is other._tables and all(
            np.array_equal(getattr(self, key), getattr(other, key))
            for key in getattr(self, "_equality_params", self._required_params)
        )

    def __hash__(self):
        """Hash the IGM type and transmission-defining configuration."""
        return hash(
            (
                type(self),
                self._tables is None,
                obj_to_hashable(
                    [
                        getattr(self, key)
                        for key in getattr(
                            self, "_equality_params", self._required_params
                        )
                    ]
                ),
            )
        )

    def tabulate(self, lam, z_max=20.0, dz=0.02, z_min=0.0, dtype=np.float32):
        """Tabulate the transmission, to get it quickly at any redshift.

        Computing the transmission at a new redshift costs several
        milliseconds on an SPS grid (5 ms for Inoue14 on a 9244 point BPASS
        grid), and the cache in get_transmission only helps when the
        redshift and wavelengths repeat exactly. Observing many sources at
        different redshifts therefore spends most of its time here.

        A tabulated model instead tabulates log(tau) on rest-frame
        wavelength arrays (e.g. grid.lam), at every redshift of a grid, and
        interpolates it linearly in log(1 + z) (at fixed rest wavelength the
        optical depths are power laws in 1 + z, so this is accurate except
        near the redshifts where they switch). Spectra observed at redshift
        z have observed wavelengths lam * (1 + z), so every redshift maps
        back to the same rest-frame array. With the defaults, on that grid
        tabulating takes ~2 s, a lookup ~0.1 ms, and above 100 A in the rest
        frame the transmission differs from the exact one by at most 4e-4
        (band magnitudes by < 1e-4).

        Anything the tables can't answer is computed exactly: redshifts
        outside the tables (z_min to z_max, rounded up to a whole number of
        steps of dz), observed wavelengths that aren't a tabulated
        array times 1 + z (e.g. spectra with a peculiar velocity or on
        another wavelength array), and parameters other than the model's own
        (e.g. a scale_tau set on the emitter).

        A tabulated model is only equal to itself (and its copies), since
        its transmission differs slightly from an exact one.

        Args:
            lam (unyt_array/list): The rest-frame wavelength array(s) to
                tabulate (Angstrom if unitless). Each table holds n_z values
                of dtype for every wavelength the model absorbs, e.g. 14 MB
                for a BPASS grid with the defaults.
            z_max (float): The highest redshift the tables must reach (the
                last is the first step of dz at or above it).
            dz (float): The redshift spacing of the tables.
            z_min (float): The lowest redshift of the tables.
            dtype (np.dtype): The storage type of the tables.

        Returns:
            IGMBase: This model, e.g. igm = Inoue14().tabulate(grid.lam).

        Raises:
            InconsistentArguments: If a parameter of the model names an
                attribute of the emitter rather than holding a value.
        """
        try:
            self._tables = _IGMTables(
                self,
                lam if isinstance(lam, (list, tuple)) else [lam],
                z_min,
                z_max,
                dz,
                dtype,
            )
        except exceptions.MissingAttribute as err:
            raise exceptions.InconsistentArguments(
                f"Can't tabulate {self!r}: its parameters must be values, "
                "not names of attributes of the emitter."
            ) from err
        return self

    def get_transmission(
        self, redshift, lam_obs, emitter=None, *, model=None, emission=None
    ):
        """Compute the IGM transmission.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            emitter (Galaxy/Stars/BlackHoles, optional): The emitter to look
                for the model parameters on before falling back to the values
                the model was initialised with.
            model (EmissionModel, optional): Model with highest-priority fixed
                parameters when applying the IGM as a transformer.
            emission (Sed/LineCollection, optional): Emission to look up
                parameters on after the model and before the emitter.

        Returns:
            array: IGM transmission. If computed exactly it is read-only,
                since it is cached and shared between calls with matching
                inputs.
        """
        params = self._get_igm_params(emitter, model, emission)

        # Look the transmission up if the model is tabulated (see tabulate)
        tables = self._tables
        if (
            tables is not None
            and np.ndim(redshift) == 0
            and np.ndim(lam_obs) == 1
            and tables.inside(redshift)
        ):
            lam_rest = get_values_in_unit(lam_obs, angstrom) / (1 + redshift)
            table = tables.find(lam_rest, params)
            if table is not None:
                return tables.interpolate(
                    self, table, np.array([float(redshift)]), lam_rest, params
                )[0]

        return self._cached_transmission(
            _TransmissionKey(redshift, lam_obs, params)
        )

    def get_transmission_batch(
        self,
        redshift,
        lam_rest,
        emitter=None,
        *,
        model=None,
        emission=None,
        nthreads=1,
    ):
        """Compute the transmission of many sources on one rest-frame grid.

        Row i is the transmission of a source at redshift[i] observed at
        lam_rest * (1 + redshift[i]), i.e. what get_transmission gives for
        a spectrum with these rest-frame wavelengths observed at that
        redshift. A tabulated model (see tabulate) interpolates every row
        its tables cover at once; any other row is computed on its own.

        Args:
            redshift (array): The redshift of each source.
            lam_rest (unyt_array/array): The rest-frame wavelengths of every
                source (Angstrom if unitless).
            emitter (Galaxy/Stars/BlackHoles, optional): The emitter to look
                for the model parameters on (shared by every source).
            model (EmissionModel, optional): Model with highest-priority fixed
                parameters.
            emission (Sed/LineCollection, optional): Emission to look up
                parameters on after the model and before the emitter.
            nthreads (int): The number of threads to interpolate with.

        Returns:
            np.ndarray: The transmission, with shape (n_sources, n_lam).
        """
        z = np.asarray(redshift, dtype=np.float64).reshape(-1)
        lam = get_values_in_unit(lam_rest, angstrom).reshape(-1)
        params = self._get_igm_params(emitter, model, emission)
        out = np.empty((z.size, lam.size))
        exact = np.ones(z.size, dtype=bool)

        tables = self._tables
        table = tables.find(lam, params) if tables is not None else None
        if table is not None:
            inside = tables.inside(z)
            out[inside] = tables.interpolate(
                self, table, z[inside], lam, params, nthreads
            )
            exact = ~inside

        for row in np.flatnonzero(exact):
            out[row] = self._cached_transmission(
                _TransmissionKey(
                    z[row],
                    unyt_array(
                        lam * (1.0 + z[row]), angstrom, bypass_validation=True
                    ),
                    params,
                )
            )
        return out

    @lru_cache(maxsize=8)
    def _cached_transmission(self, key):
        """Compute the transmission, reusing it for matching inputs.

        Every Sed of a galaxy shares the redshift, wavelengths and
        parameters, so this avoids recomputing the transmission for each.

        Args:
            key (_TransmissionKey): The inputs defining the transmission.

        Returns:
            array: The (read-only) IGM transmission.
        """
        transmission = self._compute_transmission(
            key.redshift, key.lam_obs, key.params
        )
        transmission.setflags(write=False)
        return transmission

    def _compute_transmission(self, redshift, lam_obs, params):
        """Compute the IGM transmission.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            params (dict): The resolved model parameters.

        Returns:
            array: IGM transmission.
        """
        raise UnimplementedFunctionality(
            "_compute_transmission() must be implemented in a subclass."
        )

    def _tabulated_transmission(self, redshift, lam_obs, params):
        """Compute the part of the transmission that is tabulated.

        By default the whole transmission. A model with a part that is cheap
        to compute exactly but poorly interpolated in redshift (e.g. the CGM
        of Asada25) can tabulate the rest and add that part in
        _finish_tabulated.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            params (dict): The resolved model parameters.

        Returns:
            array: The tabulated part of the transmission.
        """
        return self._compute_transmission(redshift, lam_obs, params)

    def _prepare_table(self, lam_rest, z_grid, logtau):
        """Adjust a newly built table of log(tau) in place.

        By default the table is used as it is.

        Args:
            lam_rest (np.ndarray): The tabulated rest-frame wavelengths
                (Angstrom).
            z_grid (np.ndarray): The redshifts of the table.
            logtau (np.ndarray): log(tau), with shape (n_z, n_lam).
        """

    def _finish_tabulated(self, transmission, redshift, lam_rest, params):
        """Finish transmissions interpolated from the tables.

        By default they are returned as they are.

        Args:
            transmission (np.ndarray): The interpolated transmission, with
                shape (n_z, n_lam).
            redshift (np.ndarray): The redshift of each row.
            lam_rest (np.ndarray): The rest-frame wavelengths (Angstrom).
            params (dict): The resolved model parameters.

        Returns:
            np.ndarray: The transmission.
        """
        return transmission

    def _get_igm_params(self, emitter, model=None, emission=None):
        """Get the model parameters in model, emission, emitter order.

        Args:
            emitter (Galaxy/Stars/BlackHoles): The emitter to look for the
                parameters on (can be None).
            model (EmissionModel, optional): Model to look for parameters on
                first.
            emission (Sed/LineCollection, optional): Emission to look for
                parameters on after the model.

        Returns:
            dict: The model parameters.
        """
        return self._extract_params(
            model, emission, emitter, obj=self, preserve_units=True
        )

    def plot_transmission(
        self,
        redshift,
        lam_obs,
        show=False,
        fig=None,
        ax=None,
        figsize=(8, 6),
    ):
        """Plot the IGM transmission.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            show (bool): Whether to show the plot.
            fig (matplotlib.figure.Figure): Figure to plot on.
            ax (matplotlib.axes.Axes): Axes to plot on.
            figsize (tuple): Figure size.

        Returns:
            tuple: Figure and Axes objects.
        """
        if fig is None:
            fig = plt.figure(figsize=figsize)
        if ax is None:
            ax = fig.add_subplot(111)

        # Compute the transmission
        transmission = self.get_transmission(redshift, lam_obs)

        # Plot the transmission
        ax.plot(lam_obs, transmission, label=self.name)

        # Set the plot labels
        ax.set_xlabel(r"Wavelength ($\AA$)")
        ax.set_ylabel("Transmission")
        ax.legend()

        if show:
            plt.show()

        return fig, ax

    @timed("IGMBase._transform")
    def _transform(
        self,
        emission,
        emitter,
        model,
        mask=None,
        lam_mask=None,
        nthreads=1,
    ):
        """Apply the IGM to either a Line or Sed object.

        Args:
            emission (Line/Sed): The emission to transform.
            emitter (Stars/Gas/BlackHole/Galaxy): The object emitting the
                emission.
            model (EmissionModel): The emission model generating the emission.
            mask (np.ndarray): The mask to apply to the emission.
            lam_mask (np.ndarray): The wavelength mask to apply to the
                emission.
            nthreads (int):
                The number of threads to use for compatible scaling kernels.

        Returns:
            Line/Sed: The transformed emission.
        """
        # Extract the redshift and observed wavelengths.
        params = get_params(
            ("redshift", "obslam"),
            model,
            emission,
            emitter,
            preserve_units=True,
        )

        # Compute the transmission
        transmission = self.get_transmission(
            params["redshift"],
            params["obslam"],
            emitter,
            model=model,
            emission=emission,
        )

        # Masking is not supported for IGM absorption (it also doesn't really
        # make sense to mask the IGM absorption)
        if mask is not None:
            raise UnimplementedFunctionality(
                "Masking is not supported for IGM absorption. "
                "Are you sure you meant to do this?"
            )

        # Apply the transmission to the emission (here we can use the
        # overloaded multiplication operator regardless of the type of
        # emission object)
        return emission.scale(
            transmission,
            lam_mask=lam_mask,
            mask=mask,
            nthreads=nthreads,
        )


class Inoue14(IGMBase):
    r"""IGM absorption from Inoue et al. (2014).

    Adapted from py-eazy.

    Attributes:
        scale_tau (float): Parameter multiplied to the IGM :math:`\tau` values
            (exponential in the linear absorption fraction). I.e.,
            :math:`f_{\\mathrm{igm}} = e^{-\\mathrm{scale_\tau} \tau}`.
        name (str): Name of the model.
        lam (array): Wavelengths for the model.
        alf1 (array): Coefficients for the Lyman-alpha forest.
        alf2 (array): Coefficients for the Lyman-alpha forest.
        alf3 (array): Coefficients for the Lyman-alpha forest.
        adla1 (array): Coefficients for the Damped Lyman-alpha absorption.
        adla2 (array): Coefficients for the Damped Lyman-alpha absorption.
    """

    def __init__(self, scale_tau=1.0):
        """Initialize the Inoue14 class with a scaling factor for tau."""
        # Initialize the base class
        IGMBase.__init__(self, "Inoue14", required_params=("scale_tau",))

        # Prepare attributes that will be loaded from data files
        self.lam = None
        self.alf1 = None
        self.alf2 = None
        self.alf3 = None
        self.adla1 = None
        self.adla2 = None

        # Load the data
        self._load_data()

        # Set the scale factor for the IGM absorption
        self.scale_tau = scale_tau

    def __repr__(self):
        """Return a string representation of the Inoue14 object."""
        return f"Inoue14(scale_tau={self.scale_tau})"

    def _load_data(self):
        """Load the coefficient data.

        This will load the Lyman-alpha forest (LAF) and Damped
        Lyman-alpha (DLA) coefficients from the data files.
        """
        data_path = os.path.join(os.path.dirname(filepath), "../../data")

        # Load LAF coefficients
        laf_file = os.path.join(data_path, "LAFcoeff.txt")
        data = np.loadtxt(laf_file, unpack=True)
        _, lam, alf1, alf2, alf3 = data
        self.lam = lam[:, np.newaxis] * angstrom
        self.alf1 = alf1[:, np.newaxis]
        self.alf2 = alf2[:, np.newaxis]
        self.alf3 = alf3[:, np.newaxis]

        # Load DLA coefficients
        dla_file = os.path.join(data_path, "DLAcoeff.txt")
        data = np.loadtxt(dla_file, unpack=True)
        _, lam, adla1, adla2 = data
        self.adla1 = adla1[:, np.newaxis]
        self.adla2 = adla2[:, np.newaxis]

        return True

    @accepts(lam_obs=angstrom)
    def tau_laf(self, redshift, lam_obs):
        """Compute the Lyman series and Lyman-alpha forest optical depth.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to the Lyman-alpha forest.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value
        lam = self.lam.value

        z1_laf = 1.2
        z2_laf = 4.7

        tau_laf_value = np.zeros_like(lam_obs * lam).T

        # Conditions based on observed lam and redshift
        cond0 = lam_obs < lam * (1 + redshift)
        cond1 = cond0 & (lam_obs < lam * (1 + z1_laf))
        cond2 = cond0 & (
            (lam_obs >= lam * (1 + z1_laf)) & (lam_obs < lam * (1 + z2_laf))
        )
        cond3 = cond0 & (lam_obs >= lam * (1 + z2_laf))

        tau_laf_value = np.zeros_like(lam_obs * lam)
        tau_laf_value[cond1] += ((self.alf1 / lam**1.2) * lam_obs**1.2)[cond1]
        tau_laf_value[cond2] += ((self.alf2 / lam**3.7) * lam_obs**3.7)[cond2]
        tau_laf_value[cond3] += ((self.alf3 / lam**5.5) * lam_obs**5.5)[cond3]

        return tau_laf_value.sum(axis=0)

    @accepts(lam_obs=angstrom)
    def tau_dla(self, redshift, lam_obs):
        """Compute the Lyman series and Damped Lyman-alpha (DLA) optical depth.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to DLA.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value
        lam = self.lam.value

        z1_dla = 2.0

        tau_dla_value = np.zeros_like(lam_obs * lam)

        # Conditions based on observed wavelength and redshift
        cond0 = (lam_obs < lam * (1 + redshift)) & (
            lam_obs < lam * (1.0 + z1_dla)
        )
        cond1 = (lam_obs < lam * (1 + redshift)) & ~(
            lam_obs < lam * (1.0 + z1_dla)
        )

        tau_dla_value[cond0] += ((self.adla1 / lam**2) * lam_obs**2)[cond0]
        tau_dla_value[cond1] += ((self.adla2 / lam**3) * lam_obs**3)[cond1]

        return tau_dla_value.sum(axis=0)

    @accepts(lam_obs=angstrom)
    def tau_lc_dla(self, redshift, lam_obs):
        """Compute the Lyman continuum optical depth for DLA.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to Lyman continuum for DLA.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value

        z1_dla = 2.0
        lam_l = 911.8

        tau_lc_dla_value = np.zeros_like(lam_obs)

        cond0 = lam_obs < lam_l * (1.0 + redshift)
        if redshift < z1_dla:
            tau_lc_dla_value[cond0] = (
                0.2113 * (1.0 + redshift) ** 2
                - 0.07661
                * (1.0 + redshift) ** 2.3
                * (lam_obs[cond0] / lam_l) ** (-0.3)
                - 0.1347 * (lam_obs[cond0] / lam_l) ** 2
            )
        else:
            cond1 = lam_obs >= lam_l * (1.0 + z1_dla)

            tau_lc_dla_value[cond0 & cond1] = (
                0.04696 * (1.0 + redshift) ** 3
                - 0.01779
                * (1.0 + redshift) ** 3.3
                * (lam_obs[cond0 & cond1] / lam_l) ** (-0.3)
                - 0.02916 * (lam_obs[cond0 & cond1] / lam_l) ** 3
            )
            tau_lc_dla_value[cond0 & ~cond1] = (
                0.6340
                + 0.04696 * (1.0 + redshift) ** 3
                - 0.01779
                * (1.0 + redshift) ** 3.3
                * (lam_obs[cond0 & ~cond1] / lam_l) ** (-0.3)
                - 0.1347 * (lam_obs[cond0 & ~cond1] / lam_l) ** 2
                - 0.2905 * (lam_obs[cond0 & ~cond1] / lam_l) ** (-0.3)
            )

        return tau_lc_dla_value

    @accepts(lam_obs=angstrom)
    def tau_lc_laf(self, redshift, lam_obs):
        """Compute the Lyman continuum optical depth for LAF.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to Lyman continuum for LAF.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value

        z1_laf = 1.2
        z2_laf = 4.7
        lam_l = 911.8

        tau_lc_laf_value = np.zeros_like(lam_obs)

        cond0 = lam_obs < lam_l * (1.0 + redshift)

        if redshift < z1_laf:
            tau_lc_laf_value[cond0] = 0.3248 * (
                (lam_obs[cond0] / lam_l) ** 1.2
                - (1.0 + redshift) ** -0.9 * (lam_obs[cond0] / lam_l) ** 2.1
            )
        elif redshift < z2_laf:
            cond1 = lam_obs >= lam_l * (1 + z1_laf)
            tau_lc_laf_value[cond0 & cond1] = 2.545e-2 * (
                (1.0 + redshift) ** 1.6
                * (lam_obs[cond0 & cond1] / lam_l) ** 2.1
                - (lam_obs[cond0 & cond1] / lam_l) ** 3.7
            )
            tau_lc_laf_value[cond0 & ~cond1] = (
                2.545e-2
                * (1.0 + redshift) ** 1.6
                * (lam_obs[cond0 & ~cond1] / lam_l) ** 2.1
                + 0.3248 * (lam_obs[cond0 & ~cond1] / lam_l) ** 1.2
                - 0.2496 * (lam_obs[cond0 & ~cond1] / lam_l) ** 2.1
            )
        else:
            cond1 = lam_obs >= lam_l * (1.0 + z2_laf)
            cond2 = (lam_obs >= lam_l * (1.0 + z1_laf)) & (
                lam_obs < lam_l * (1.0 + z2_laf)
            )
            cond3 = lam_obs < lam_l * (1.0 + z1_laf)

            tau_lc_laf_value[cond0 & cond1] = 5.221e-4 * (
                (1.0 + redshift) ** 3.4
                * (lam_obs[cond0 & cond1] / lam_l) ** 2.1
                - (lam_obs[cond0 & cond1] / lam_l) ** 5.5
            )
            tau_lc_laf_value[cond0 & cond2] = (
                5.221e-4
                * (1.0 + redshift) ** 3.4
                * (lam_obs[cond0 & cond2] / lam_l) ** 2.1
                + 0.2182 * (lam_obs[cond0 & cond2] / lam_l) ** 2.1
                - 2.545e-2 * (lam_obs[cond0 & cond2] / lam_l) ** 3.7
            )
            tau_lc_laf_value[cond0 & cond3] = (
                5.221e-4
                * (1.0 + redshift) ** 3.4
                * (lam_obs[cond0 & cond3] / lam_l) ** 2.1
                + 0.3248 * (lam_obs[cond0 & cond3] / lam_l) ** 1.2
                - 3.140e-2 * (lam_obs[cond0 & cond3] / lam_l) ** 2.1
            )

        return tau_lc_laf_value

    def tau(self, redshift, lam_obs, scale_tau=None):
        """Compute the total IGM optical depth.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            scale_tau (float, optional): The scaling of the optical depth.
                Defaults to the value the model was initialised with.

        Returns:
            array: Total IGM absorption optical depth.
        """
        if scale_tau is None:
            scale_tau = self.scale_tau

        tau_ls = self.tau_laf(redshift, lam_obs) + self.tau_dla(
            redshift, lam_obs
        )
        tau_lc = self.tau_lc_laf(redshift, lam_obs) + self.tau_lc_dla(
            redshift, lam_obs
        )

        # Upturn at short wavelengths, low-z
        # k = 1./100
        # l0 = 600-6/k
        # clip = lam_obs/(1+redshift) < 600.
        # tau_clip = 100*(1-1./(1+np.exp(-k*(lam_obs/(1+redshift)-l0))))
        tau_clip = 0.0

        return scale_tau * (tau_lc + tau_ls + tau_clip)

    def _compute_transmission(self, redshift, lam_obs, params):
        """Compute the IGM transmission.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            params (dict): The resolved model parameters (scale_tau).

        Returns:
            array: IGM transmission.
        """
        tau = self.tau(redshift, lam_obs, scale_tau=params["scale_tau"])
        transmission = np.exp(-tau)

        # Handle NaNs and values greater than 1
        transmission[transmission != transmission] = 0.0  # squash NaNs
        transmission[transmission > 1] = 1

        return transmission


class Madau96(IGMBase):
    """IGM absorption from Madau et al. (1996).

    Attributes:
        lams (list): List of wavelengths for the model.
        coefficients (list): List of coefficients for the model.
        name (str): Name of the model.
    """

    _equality_params = ("lams", "coefficients")

    def __init__(self):
        """Initialize the Madau96 class."""
        # Initialize the base class
        IGMBase.__init__(self, "Madau96")

        self.lams = [1216.0, 1026.0, 973.0, 950.0]
        self.coefficients = [0.0036, 0.0017, 0.0012, 0.00093]

    def __repr__(self):
        """Return a string representation of the Madau96 object."""
        return "Madau96()"

    def tau_lc(self, redshift, lam_obs):
        """Compute the Lyman continuum optical depth.

        This is the approximate integration of Madau (1995) Eq. 16 given in
        that paper's footnote 3, with x_c = lam_obs / lam_l and
        x_em = 1 + redshift. The continuum only absorbs at observed
        wavelengths below the Lyman limit of the emitter (x_c < x_em, the
        optical depth is 0 at x_c = x_em). Once the observed wavelength is
        itself below the limit the absorbers reach all the way down to
        redshift 0, so the integration's lower bound x_b stops at 1 while
        x_c carries on falling in the cross section.

        Args:
            redshift (float/array): Redshift of the emitter.
            lam_obs (float/array): Observed-frame wavelengths in Angstroms.

        Returns:
            float/array: The Lyman continuum optical depth.
        """
        # The Lyman limit (Madau 1995, Sect. 2.5)
        lam_l = 912.0

        # The continuum is redshifted out above the emitter's Lyman limit
        x_em = 1 + redshift
        x_c = np.minimum(lam_obs / lam_l, x_em)

        # The lowest redshift absorber is at redshift 0
        x_b = np.maximum(x_c, 1.0)

        return (
            0.25 * x_c**3 * (x_em**0.46 - x_b**0.46)
            + 9.4 * x_c**1.5 * (x_em**0.18 - x_b**0.18)
            - 0.7 * x_c**3 * (x_b ** (-1.32) - x_em ** (-1.32))
            + 0.023 * (x_b**1.68 - x_em**1.68)
        )

    @accepts(lam_obs=angstrom)
    def _compute_transmission(self, redshift, lam_obs, params):
        """Compute the IGM transmission.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            params (dict): Unused, Madau96 has no parameters.

        Returns:
            array: IGM transmission.
        """
        # Strip off units for the following calculations (we know the units
        # are Angstroms from the decorator)
        lam_obs = lam_obs.value

        exp_teff = np.array([])
        for wl in lam_obs:
            if wl > self.lams[0] * (1 + redshift):
                exp_teff = np.append(exp_teff, 1)
                continue

            if wl <= self.lams[-1] * (1 + redshift) - 1500:
                exp_teff = np.append(exp_teff, 0)
                continue

            teff = 0
            for i in range(0, len(self.lams) - 1, 1):
                teff += self.coefficients[i] * (wl / self.lams[i]) ** 3.46
                if (
                    self.lams[i + 1] * (1 + redshift)
                    < wl
                    <= self.lams[i] * (1 + redshift)
                ):
                    exp_teff = np.append(exp_teff, np.exp(-teff))
                    continue

            # Blueward of Lyman-delta the last line of the series absorbs
            # too, as does the continuum (which is 0 down to the Lyman limit)
            if wl <= self.lams[-1] * (1 + redshift):
                teff += self.coefficients[-1] * (wl / self.lams[-1]) ** 3.46
                teff += self.tau_lc(redshift, wl)
                exp_teff = np.append(exp_teff, np.exp(-teff))
                continue

        return exp_teff

    def _prepare_table(self, lam_rest, z_grid, logtau):
        """Continue log(tau) smoothly past the cut to zero transmission.

        The transmission is set to 0 at lam_obs <= lams[-1] (1 + z) - 1500
        A, so at fixed rest wavelength it drops to 0 above some redshift.
        Interpolating across that edge would pull the transmission towards
        0 just below it, so log(tau) is instead extrapolated linearly in
        log(1 + z) past the edge, and _finish_tabulated reapplies the cut.

        Args:
            lam_rest (np.ndarray): The tabulated rest-frame wavelengths
                (Angstrom).
            z_grid (np.ndarray): The redshifts of the table.
            logtau (np.ndarray): log(tau), with shape (n_z, n_lam).
        """
        log1pz = np.log1p(z_grid)
        cut = lam_rest[None, :] <= (
            self.lams[-1] - 1500.0 / (1.0 + z_grid[:, None])
        )
        first = np.where(cut.any(axis=0), cut.argmax(axis=0), z_grid.size)

        # With a single sample before the cut there's no slope to follow,
        # so log(tau) is held at that sample's value instead
        for j in np.flatnonzero(first == 1):
            logtau[1:, j] = logtau[0, j]

        for j in np.flatnonzero((first >= 2) & (first < z_grid.size)):
            k = first[j]
            slope = (logtau[k - 1, j] - logtau[k - 2, j]) / (
                log1pz[k - 1] - log1pz[k - 2]
            )
            logtau[k:, j] = logtau[k - 1, j] + slope * (
                log1pz[k:] - log1pz[k - 1]
            )

    def _finish_tabulated(self, transmission, redshift, lam_rest, params):
        """Reapply the cut to zero transmission (see _prepare_table).

        Below the Lyman limit in the observed frame the continuum absorbs
        down to redshift 0 (see tau_lc), which isn't a power law in 1 + z
        and leaves a kink in log(tau) at lam_rest (1 + z) = 912 A. The
        transmission is computed exactly there and in the table's cells
        beside the kink rather than interpolated.

        Args:
            transmission (np.ndarray): The interpolated transmission, with
                shape (n_z, n_lam).
            redshift (np.ndarray): The redshift of each row.
            lam_rest (np.ndarray): The rest-frame wavelengths (Angstrom).
            params (dict): The resolved model parameters (none).

        Returns:
            np.ndarray: The transmission.
        """
        one_plus_z = 1.0 + redshift[:, None]

        # Find the wavelengths at or within two steps of the table of the
        # kink at the Lyman limit in the observed frame, so no interpolation
        # (or extrapolation past the cut) uses a sample from the other side
        dz = self._tables.z_grid[1] - self._tables.z_grid[0]
        exact = (lam_rest[None, :] < 912.0) & (
            lam_rest[None, :] * (one_plus_z - 2.0 * dz) < 912.0
        )

        # Compute these exactly, every line absorbs blueward of the limit
        if exact.any():
            lam_obs = (lam_rest[None, :] * one_plus_z)[exact]
            tau = self.tau_lc(
                np.broadcast_to(redshift[:, None], exact.shape)[exact],
                lam_obs,
            )
            for lam, coefficient in zip(self.lams, self.coefficients):
                tau += coefficient * (lam_obs / lam) ** 3.46
            transmission[exact] = np.exp(-tau)

        cut = lam_rest[None, :] * one_plus_z <= (
            self.lams[-1] * one_plus_z - 1500.0
        )
        transmission[cut] = 0.0
        return transmission


def sigma_a(nu_rest):
    """Lyα absorption cross section for the restframe frequency.

    Based on Totani+06, eqn (1) for CGM damping wing calculation.

    Args:
        nu_rest (float): Rest-frame frequency in Hz.

    Returns:
        float: Lyα absorption cross section at the restframe frequency [cm²].
    """
    Lam_a = 6.255486e8  # Hz
    nu_lya = 2.46607e15  # Hz
    C = 6.9029528e22  # Constant factor [Ang²/s²]

    sig = (
        C
        * (nu_rest / nu_lya) ** 4
        / (
            4 * np.pi**2 * (nu_rest - nu_lya) ** 2
            + Lam_a**2 * (nu_rest / nu_lya) ** 6 / 4
        )
    )

    s = sig * 1e-16  # convert Å⁻² to cm⁻²

    return s


class Asada25(IGMBase):
    r"""IGM+CGM absorption from Asada et al. 2025.

    If you use this model please cite the following paper:
    https://iopscience.iop.org/article/10.3847/2041-8213/adc388

    The IGM model is from Inoue+ (2014), with additional Lya damping
    absorption at z>6 as described in Asada+25. This model includes both
    Intergalactic Medium (IGM) and Circumgalactic Medium (CGM) effects.

    Attributes:
        sigmoid_params (tuple): Parameters that control the redshift evolution
            of the CGM HI gas column density (A, a, c). Default values are
            from Asada et al. (2025): (3.5918, 1.8414, 18.001).
        scale_tau (float): Scalar multiplied to tau_igm. I.e.,
            :math:`f_{\\mathrm{igm}} = e^{-\\mathrm{scale_\\tau} \\tau}`.
        add_cgm (bool): Add the additional LyA damping absorption at z>6 as
            described in Asada+25. If False, the transmission will be
            identical to Inoue+2014.
        name (str): Name of the model.
        lam (array): Wavelengths for the model.
        alf1 (array): Coefficients for the Lyman-alpha forest.
        alf2 (array): Coefficients for the Lyman-alpha forest.
        alf3 (array): Coefficients for the Lyman-alpha forest.
        adla1 (array): Coefficients for the Damped Lyman-alpha absorption.
        adla2 (array): Coefficients for the Damped Lyman-alpha absorption.
    """

    def __init__(
        self,
        sigmoid_params=(3.5918, 1.8414, 18.001),
        scale_tau=1.0,
        add_cgm=True,
    ):
        """Initialize the Asada25 class.

        Args:
            sigmoid_params (tuple): Parameters that control the redshift
                evolution of the CGM HI gas column density (A, a, c).
                Default values are from Asada et al. (2025).
            scale_tau (float): Scalar multiplied to tau_igm.
            add_cgm (bool): Add the additional LyA damping absorption at z>6.
                If False, the transmission will be identical to Inoue+2014.
        """
        # Initialize the base class
        IGMBase.__init__(
            self,
            "Asada25",
            required_params=("sigmoid_params", "scale_tau", "add_cgm"),
        )

        # Prepare attributes that will be loaded from data files
        self.lam = None
        self.alf1 = None
        self.alf2 = None
        self.alf3 = None
        self.adla1 = None
        self.adla2 = None

        # Load the data
        self._load_data()

        # Set the parameters
        self.sigmoid_params = sigmoid_params
        self.scale_tau = scale_tau
        self.add_cgm = add_cgm

    def __repr__(self):
        """Return a string representation of the Asada25 object."""
        parts = [
            f"scale_tau={self.scale_tau}",
            f"add_cgm={self.add_cgm}",
        ]
        return f"Asada25({', '.join(parts)})"

    def _load_data(self):
        """Load the coefficient data.

        This will load the Lyman-alpha forest (LAF) and Damped
        Lyman-alpha (DLA) coefficients from the data files.
        """
        data_path = os.path.join(os.path.dirname(filepath), "../../data")

        # Load LAF coefficients
        laf_file = os.path.join(data_path, "LAFcoeff.txt")
        data = np.loadtxt(laf_file, unpack=True)
        _, lam, alf1, alf2, alf3 = data
        self.lam = lam[:, np.newaxis] * angstrom
        self.alf1 = alf1[:, np.newaxis]
        self.alf2 = alf2[:, np.newaxis]
        self.alf3 = alf3[:, np.newaxis]

        # Load DLA coefficients
        dla_file = os.path.join(data_path, "DLAcoeff.txt")
        data = np.loadtxt(dla_file, unpack=True)
        _, lam, adla1, adla2 = data
        self.adla1 = adla1[:, np.newaxis]
        self.adla2 = adla2[:, np.newaxis]

        return True

    @accepts(lam_obs=angstrom)
    def tau_laf(self, redshift, lam_obs):
        """Compute the Lyman series and Lyman-alpha forest optical depth.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to the Lyman-alpha forest.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value
        lam = self.lam.value

        z1_laf = 1.2
        z2_laf = 4.7

        tau_laf_value = np.zeros_like(lam_obs * lam).T

        # Conditions based on observed lam and redshift
        cond0 = lam_obs < lam * (1 + redshift)
        cond1 = cond0 & (lam_obs < lam * (1 + z1_laf))
        cond2 = cond0 & (
            (lam_obs >= lam * (1 + z1_laf)) & (lam_obs < lam * (1 + z2_laf))
        )
        cond3 = cond0 & (lam_obs >= lam * (1 + z2_laf))

        tau_laf_value = np.zeros_like(lam_obs * lam)
        tau_laf_value[cond1] += ((self.alf1 / lam**1.2) * lam_obs**1.2)[cond1]
        tau_laf_value[cond2] += ((self.alf2 / lam**3.7) * lam_obs**3.7)[cond2]
        tau_laf_value[cond3] += ((self.alf3 / lam**5.5) * lam_obs**5.5)[cond3]

        return tau_laf_value.sum(axis=0)

    @accepts(lam_obs=angstrom)
    def tau_dla(self, redshift, lam_obs):
        """Compute the Lyman series and Damped Lyman-alpha (DLA) optical depth.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to DLA.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value
        lam = self.lam.value

        z1_dla = 2.0

        tau_dla_value = np.zeros_like(lam_obs * lam)

        # Conditions based on observed wavelength and redshift
        cond0 = (lam_obs < lam * (1 + redshift)) & (
            lam_obs < lam * (1.0 + z1_dla)
        )
        cond1 = (lam_obs < lam * (1 + redshift)) & ~(
            lam_obs < lam * (1.0 + z1_dla)
        )

        tau_dla_value[cond0] += ((self.adla1 / lam**2) * lam_obs**2)[cond0]
        tau_dla_value[cond1] += ((self.adla2 / lam**3) * lam_obs**3)[cond1]

        return tau_dla_value.sum(axis=0)

    @accepts(lam_obs=angstrom)
    def tau_lc_dla(self, redshift, lam_obs):
        """Compute the Lyman continuum optical depth for DLA.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to Lyman continuum for DLA.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value

        z1_dla = 2.0
        lam_l = 911.8

        tau_lc_dla_value = np.zeros_like(lam_obs)

        cond0 = lam_obs < lam_l * (1.0 + redshift)
        if redshift < z1_dla:
            tau_lc_dla_value[cond0] = (
                0.2113 * (1.0 + redshift) ** 2
                - 0.07661
                * (1.0 + redshift) ** 2.3
                * (lam_obs[cond0] / lam_l) ** (-0.3)
                - 0.1347 * (lam_obs[cond0] / lam_l) ** 2
            )
        else:
            cond1 = lam_obs >= lam_l * (1.0 + z1_dla)

            tau_lc_dla_value[cond0 & cond1] = (
                0.04696 * (1.0 + redshift) ** 3
                - 0.01779
                * (1.0 + redshift) ** 3.3
                * (lam_obs[cond0 & cond1] / lam_l) ** (-0.3)
                - 0.02916 * (lam_obs[cond0 & cond1] / lam_l) ** 3
            )
            tau_lc_dla_value[cond0 & ~cond1] = (
                0.6340
                + 0.04696 * (1.0 + redshift) ** 3
                - 0.01779
                * (1.0 + redshift) ** 3.3
                * (lam_obs[cond0 & ~cond1] / lam_l) ** (-0.3)
                - 0.1347 * (lam_obs[cond0 & ~cond1] / lam_l) ** 2
                - 0.2905 * (lam_obs[cond0 & ~cond1] / lam_l) ** (-0.3)
            )

        return tau_lc_dla_value

    @accepts(lam_obs=angstrom)
    def tau_lc_laf(self, redshift, lam_obs):
        """Compute the Lyman continuum optical depth for LAF.

        Args:
            redshift (float): Source redshift.
            lam_obs (array): Observed-frame wavelengths in Angstroms.

        Returns:
            array: Optical depth due to Lyman continuum for LAF.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value

        z1_laf = 1.2
        z2_laf = 4.7
        lam_l = 911.8

        tau_lc_laf_value = np.zeros_like(lam_obs)

        cond0 = lam_obs < lam_l * (1.0 + redshift)

        if redshift < z1_laf:
            tau_lc_laf_value[cond0] = 0.3248 * (
                (lam_obs[cond0] / lam_l) ** 1.2
                - (1.0 + redshift) ** (-0.9) * (lam_obs[cond0] / lam_l) ** 2.1
            )
        elif redshift < z2_laf:
            cond1 = lam_obs >= lam_l * (1 + z1_laf)
            tau_lc_laf_value[cond0 & cond1] = 2.545e-2 * (
                (1.0 + redshift) ** 1.6
                * (lam_obs[cond0 & cond1] / lam_l) ** 2.1
                - (lam_obs[cond0 & cond1] / lam_l) ** 3.7
            )
            tau_lc_laf_value[cond0 & ~cond1] = (
                2.545e-2
                * (1.0 + redshift) ** 1.6
                * (lam_obs[cond0 & ~cond1] / lam_l) ** 2.1
                + 0.3248 * (lam_obs[cond0 & ~cond1] / lam_l) ** 1.2
                - 0.2496 * (lam_obs[cond0 & ~cond1] / lam_l) ** 2.1
            )
        else:
            cond1 = lam_obs >= lam_l * (1.0 + z2_laf)
            cond2 = (lam_obs >= lam_l * (1.0 + z1_laf)) & (
                lam_obs < lam_l * (1.0 + z2_laf)
            )
            cond3 = lam_obs < lam_l * (1.0 + z1_laf)

            tau_lc_laf_value[cond0 & cond1] = 5.221e-4 * (
                (1.0 + redshift) ** 3.4
                * (lam_obs[cond0 & cond1] / lam_l) ** 2.1
                - (lam_obs[cond0 & cond1] / lam_l) ** 5.5
            )
            tau_lc_laf_value[cond0 & cond2] = (
                5.221e-4
                * (1.0 + redshift) ** 3.4
                * (lam_obs[cond0 & cond2] / lam_l) ** 2.1
                + 0.2182 * (lam_obs[cond0 & cond2] / lam_l) ** 2.1
                - 2.545e-2 * (lam_obs[cond0 & cond2] / lam_l) ** 3.7
            )
            tau_lc_laf_value[cond0 & cond3] = (
                5.221e-4
                * (1.0 + redshift) ** 3.4
                * (lam_obs[cond0 & cond3] / lam_l) ** 2.1
                + 0.3248 * (lam_obs[cond0 & cond3] / lam_l) ** 1.2
                - 3.140e-2 * (lam_obs[cond0 & cond3] / lam_l) ** 2.1
            )

        return tau_lc_laf_value

    def tau_igm(self, redshift, lam_obs, scale_tau=None):
        """Compute the total IGM optical depth.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            scale_tau (float, optional): The scaling of the optical depth.
                Defaults to the value the model was initialised with.

        Returns:
            array: Total IGM absorption optical depth.
        """
        if scale_tau is None:
            scale_tau = self.scale_tau

        tau_ls = self.tau_laf(redshift, lam_obs) + self.tau_dla(
            redshift, lam_obs
        )
        tau_lc = self.tau_lc_laf(redshift, lam_obs) + self.tau_lc_dla(
            redshift, lam_obs
        )
        tau_clip = 0.0

        return scale_tau * (tau_lc + tau_ls + tau_clip)

    def lgNHI_z(self, redshift, sigmoid_params=None):
        """HI column density as a function of redshift.

        Calibrated in Asada+ 2025. Only valid at z>=6.

        Args:
            redshift (float): Redshift of the source.
            sigmoid_params (tuple, optional): The (A, a, c) parameters of the
                column density evolution. Defaults to the values the model
                was initialised with.

        Returns:
            float: log10(HI column density [cm⁻²]).
        """
        if sigmoid_params is None:
            sigmoid_params = self.sigmoid_params

        lgN_HI = sigmoid(
            redshift,
            sigmoid_params[0],
            sigmoid_params[1],
            sigmoid_params[2],
            6,
        )

        return lgN_HI

    @accepts(lam_obs=angstrom)
    def tau_cgm(self, N_HI, redshift, lam_obs):
        """CGM optical depth given by Totani+06, eqn (1).

        This is inspired by the eazy-py implementation. NOTE: unlike eazy-py
        (which rounds the speed of light to 3e18 Å/s) we use the full value,
        which centres the damping wing on Lyman-alpha rather than 0.84 Å
        redward of it.

        Args:
            N_HI (float): HI column density [cm⁻²].
            redshift (float): Redshift of the source.
            lam_obs (array): Observed-frame wavelength array [Å].

        Returns:
            array: tau_CGM values.
        """
        # Strip units for the following calculations
        lam_obs = lam_obs.value

        lam_rest = lam_obs / (1 + redshift)
        nu_rest = 2.99792458e18 / lam_rest  # Convert Å to Hz

        # sigma_a is elementwise so we can evaluate every frequency at once
        return N_HI * sigma_a(nu_rest)

    def _compute_transmission(self, redshift, lam_obs, params):
        """Compute the IGM+CGM transmission.

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            params (dict): The resolved model parameters (sigmoid_params,
                scale_tau and add_cgm).

        Returns:
            array: IGM+CGM transmission.
        """
        # Compute IGM transmission
        tau_igm_val = self.tau_igm(
            redshift, lam_obs, scale_tau=params["scale_tau"]
        )
        igmz = np.exp(-tau_igm_val)

        # Compute CGM transmission if requested
        if params["add_cgm"]:
            if redshift < 6:
                tau_C = 0.0
            else:
                NHI = 10 ** (
                    self.lgNHI_z(
                        redshift, sigmoid_params=params["sigmoid_params"]
                    )
                )
                tau_C = self.tau_cgm(NHI, redshift, lam_obs)

            cgmz = np.exp(-tau_C)
        else:
            cgmz = 1.0

        transmission = igmz * cgmz

        # Handle NaNs and values greater than 1
        transmission[transmission != transmission] = 0.0  # squash NaNs
        transmission[transmission > 1] = 1

        return transmission

    def _tabulated_transmission(self, redshift, lam_obs, params):
        """Compute the IGM part of the transmission (without the CGM).

        Args:
            redshift (float): Redshift to evaluate IGM absorption.
            lam_obs (array): Observed-frame wavelengths in Angstroms.
            params (dict): The resolved model parameters.

        Returns:
            array: The IGM transmission.
        """
        return self._compute_transmission(
            redshift, lam_obs, {**params, "add_cgm": False}
        )

    def _finish_tabulated(self, transmission, redshift, lam_rest, params):
        """Add the CGM absorption to interpolated IGM transmissions.

        The CGM damping wing reaches redward of Lyman-alpha and starts
        abruptly at z = 6, so rather than being interpolated it is computed
        for each redshift, which is cheap.

        Args:
            transmission (np.ndarray): The interpolated IGM transmission,
                with shape (n_z, n_lam).
            redshift (np.ndarray): The redshift of each row.
            lam_rest (np.ndarray): The rest-frame wavelengths (Angstrom).
            params (dict): The resolved model parameters.

        Returns:
            np.ndarray: The IGM+CGM transmission.
        """
        high = redshift >= 6
        if params["add_cgm"] and high.any():
            # The CGM optical depth per unit column density only depends on
            # the rest-frame wavelengths, which are a table's own array, so
            # we only compute it again for a different table (the cache is
            # replaced in one assignment, so it is safe across threads)
            cache = getattr(self, "_cgm_tau_cache", None)
            if cache is None or cache[0] is not lam_rest:
                cache = (
                    lam_rest,
                    np.asarray(
                        self.tau_cgm(
                            1.0,
                            0.0,
                            unyt_array(
                                lam_rest, angstrom, bypass_validation=True
                            ),
                        )
                    ),
                )
                self._cgm_tau_cache = cache
            tau_per_column = cache[1]
            n_hi = 10 ** self.lgNHI_z(
                redshift[high], sigmoid_params=params["sigmoid_params"]
            )
            transmission[high] *= np.exp(
                -n_hi[:, None] * tau_per_column[None, :]
            )
        return transmission
