"""A module for computing Intergalactic Medium (IGM) absorption.

This module contains classes for computing IGM absorption from Inoue et al.
(2014), Madau et al. (1996), and Asada et al. (2025) models.

These are used when observer frame fluxes are computed using Sed.get_fnu(...)
and are not designed to be used directly by the user.
"""

import copy
import os
import threading
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from unyt import angstrom

from synthesizer import exceptions
from synthesizer.emission_models.transformers.transformer import Transformer
from synthesizer.emission_models.utils import get_params
from synthesizer.exceptions import UnimplementedFunctionality
from synthesizer.units import accepts
from synthesizer.utils import sigmoid
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.util_funcs import obj_to_hashable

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
            and self.params.keys() == other.params.keys()
            and all(
                np.array_equal(self.params[key], other.params[key])
                for key in self.params
            )
            and np.array_equal(self.lam_obs, other.lam_obs)
        )


def _same_params(a, b):
    """Check two resolved IGM parameter dicts hold the same values.

    Args:
        a (dict): Resolved parameters.
        b (dict): Resolved parameters.

    Returns:
        bool: Whether they hold the same values.
    """
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def _angstrom_values(lam):
    """Get wavelengths as a float64 array in Angstrom.

    Args:
        lam (unyt_array/array): Wavelengths (Angstrom if unitless).

    Returns:
        np.ndarray: The wavelengths in Angstrom.
    """
    if hasattr(lam, "units"):
        return np.asarray(lam.to_value(angstrom), dtype=np.float64)
    return np.asarray(lam, dtype=np.float64)


class _TableEntry:
    """The tabulated transmission for one rest-frame wavelength array.

    Attributes:
        lam_rest (np.ndarray): The rest-frame wavelengths (Angstrom).
        blue (slice/np.ndarray): The wavelengths that are tabulated (those
            blueward of the model's _tabulated_lam_rest_max).
        logtau (np.ndarray): log(tau) at each redshift of the table and
            each tabulated wavelength, with shape (n_z, n_blue).
        atol (np.ndarray): How far a wavelength array can be from lam_rest
            and still match it.
    """

    __slots__ = ("lam_rest", "blue", "logtau", "atol")

    def __init__(self, lam_rest, blue, logtau, rtol):
        """Store the table for one wavelength array.

        Args:
            lam_rest (np.ndarray): The rest-frame wavelengths (Angstrom).
            blue (slice/np.ndarray): The tabulated wavelengths.
            logtau (np.ndarray): log(tau), with shape (n_z, n_blue).
            rtol (float): The relative tolerance for matching wavelengths.
        """
        self.lam_rest = lam_rest
        self.blue = blue
        self.logtau = logtau
        self.atol = rtol * np.abs(lam_rest)

    def matches(self, lam_rest):
        """Check a wavelength array is this entry's (within tolerance).

        Args:
            lam_rest (np.ndarray): Rest-frame wavelengths (Angstrom).

        Returns:
            bool: Whether the arrays match.
        """
        ref, atol = self.lam_rest, self.atol
        if lam_rest.shape != ref.shape:
            return False
        if abs(lam_rest[0] - ref[0]) > atol[0]:
            return False
        if abs(lam_rest[-1] - ref[-1]) > atol[-1]:
            return False
        return bool(np.all(np.abs(lam_rest - ref) <= atol))


class _IGMTable:
    """Tables of an IGM model's transmission (see IGMBase.tabulate).

    For each rest-frame wavelength array seen, log(tau) is tabulated on a
    grid of redshifts and interpolated linearly in log(1 + z). The tables
    hold the model's own parameters at the time it was tabulated.

    Attributes:
        params (dict): The model parameters the tables are built with.
        z_grid (np.ndarray): The redshifts of the table.
        z_min (float): The lowest redshift of the table.
        z_max (float): The highest redshift of the table.
        dz (float): The redshift spacing of the table.
        min_hits (int): How many times a wavelength array must be seen
            before it is tabulated.
        max_tables (int): The most wavelength arrays held at once.
        dtype (np.dtype): The storage type of log(tau).
        rtol (float): The relative tolerance for matching wavelengths.
    """

    def __init__(
        self, params, z_min, z_max, dz, min_hits, max_tables, dtype, rtol
    ):
        """Set up empty tables (see IGMBase.tabulate for the arguments).

        Args:
            params (dict): The model parameters the tables are built with.
            z_min (float): The lowest redshift of the table.
            z_max (float): The highest redshift of the table.
            dz (float): The redshift spacing of the table.
            min_hits (int): How many times a wavelength array must be seen
                before it is tabulated.
            max_tables (int): The most wavelength arrays held at once.
            dtype (np.dtype): The storage type of log(tau).
            rtol (float): The relative tolerance for matching wavelengths.
        """
        if z_max <= z_min or dz <= 0:
            raise exceptions.InconsistentArguments(
                "Tabulating an IGM needs z_max > z_min and dz > 0."
            )
        n_z = int(np.ceil((z_max - z_min) / dz - 1e-9)) + 1
        self.params = params
        self.z_min = float(z_min)
        self.dz = float(dz)
        self.z_grid = self.z_min + self.dz * np.arange(n_z)
        self.z_max = float(self.z_grid[-1])
        self._log1pz = np.log1p(self.z_grid)
        self.min_hits = int(min_hits)
        self.max_tables = int(max_tables)
        self.dtype = np.dtype(dtype)
        self.rtol = float(rtol)

        # The entries are replaced (never modified) so that lookups can
        # read them without a lock
        self._entries = ()
        self._pending = []
        self._lock = threading.Lock()

    @property
    def key(self):
        """The settings defining the tabulated transmissions."""
        return (self.z_min, self.z_max, self.dz, self.dtype.str)

    def __deepcopy__(self, memo):
        """Share the tables between copies (they are never modified)."""
        return self

    def __getstate__(self):
        """Drop the lock (and arrays seen too few times) when pickling."""
        state = self.__dict__.copy()
        del state["_lock"]
        state["_pending"] = []
        return state

    def __setstate__(self, state):
        """Restore the tables and recreate the lock."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def covers(self, redshift, params):
        """Check the tables can give a transmission.

        Args:
            redshift (float/np.ndarray): The redshift(s).
            params (dict): The resolved model parameters.

        Returns:
            bool/np.ndarray: Whether each redshift is covered (all False if
                the parameters aren't the ones tabulated).
        """
        inside = (redshift >= self.z_min) & (redshift <= self.z_max)
        if not _same_params(params, self.params):
            return inside & False
        return inside

    def _find(self, lam_rest):
        """Get the entry for a wavelength array if there is one."""
        for entry in self._entries:
            if entry.matches(lam_rest):
                return entry
        return None

    def entry(self, igm, lam_rest, hits=1):
        """Get the entry for a wavelength array, tabulating it if due.

        Args:
            igm (IGMBase): The model to tabulate.
            lam_rest (np.ndarray): Rest-frame wavelengths (Angstrom).
            hits (int): How many times the array is being seen.

        Returns:
            _TableEntry: The entry, or None if the array hasn't been seen
                min_hits times yet.
        """
        found = self._find(lam_rest)
        if found is not None:
            return found
        with self._lock:
            found = self._find(lam_rest)
            if found is not None:
                return found
            for pending in self._pending:
                if pending[0].matches(lam_rest):
                    pending[1] += hits
                    break
            else:
                pending = [
                    _TableEntry(lam_rest.copy(), None, None, self.rtol),
                    hits,
                ]
                self._pending = (self._pending + [pending])[-32:]
            if pending[1] < self.min_hits:
                return None
            self._pending = [p for p in self._pending if p is not pending]
            found = self._build(igm, lam_rest.copy())
            self._entries = (self._entries + (found,))[-self.max_tables :]
            return found

    def _build(self, igm, lam_rest):
        """Tabulate log(tau) for one rest-frame wavelength array.

        Args:
            igm (IGMBase): The model to tabulate.
            lam_rest (np.ndarray): Rest-frame wavelengths (Angstrom).

        Returns:
            _TableEntry: The table.
        """
        lam_max = igm._tabulated_lam_rest_max
        is_blue = lam_rest < lam_max
        blue = np.flatnonzero(is_blue)
        if blue.size and blue[-1] - blue[0] + 1 == blue.size:
            blue = slice(int(blue[0]), int(blue[-1]) + 1)

        # The models overflow far blueward of the Lyman limit (e.g. below
        # ~1 A), which they handle by clipping, so don't warn for each
        # redshift of the table
        with np.errstate(over="ignore", invalid="ignore"):
            # Check the transmission is 1 redward of the tabulated wavelengths
            if not is_blue.all():
                lam_red = lam_rest[~is_blue]
                for z in (self.z_grid[-1], 0.5 * (self.z_min + self.z_max)):
                    transmission = igm._tabulated_transmission(
                        z, lam_red * (1.0 + z) * angstrom, self.params
                    )
                    if np.any(np.abs(np.asarray(transmission) - 1.0) > 1e-12):
                        raise exceptions.InconsistentArguments(
                            f"{igm!r} absorbs redward of the {lam_max} A it "
                            "tabulates up to."
                        )

            lam_blue = lam_rest[blue]
            logtau = np.empty(
                (self.z_grid.size, lam_blue.size), dtype=self.dtype
            )
            if lam_blue.size:
                for i, z in enumerate(self.z_grid):
                    transmission = np.asarray(
                        igm._tabulated_transmission(
                            float(z),
                            lam_blue * (1.0 + z) * angstrom,
                            self.params,
                        ),
                        dtype=np.float64,
                    )
                    tau = -np.log(np.clip(transmission, 1e-300, 1.0))
                    logtau[i] = np.log(np.maximum(tau, 1e-30))
                igm._prepare_table(lam_blue, self.z_grid, logtau)
        return _TableEntry(lam_rest, blue, logtau, self.rtol)

    def transmission(self, igm, redshift, lam_rest, params, entry):
        """Interpolate the transmission at many redshifts.

        Args:
            igm (IGMBase): The tabulated model.
            redshift (np.ndarray): The redshifts (all covered by the table).
            lam_rest (np.ndarray): Rest-frame wavelengths (Angstrom).
            params (dict): The resolved model parameters.
            entry (_TableEntry): The entry for lam_rest.

        Returns:
            np.ndarray: The transmission, with shape (n_z, n_lam).
        """
        out = np.ones((redshift.size, lam_rest.size))
        if entry.logtau.shape[1]:
            # Interpolate log(tau) linearly in log(1 + z): at fixed rest
            # wavelength the optical depths are power laws in (1 + z)
            index = ((redshift - self.z_min) / self.dz).astype(np.int64)
            index = np.clip(index, 0, self.z_grid.size - 2)
            weight = (np.log1p(redshift) - self._log1pz[index]) / (
                self._log1pz[index + 1] - self._log1pz[index]
            )
            logtau = entry.logtau[index].astype(np.float64)
            logtau *= (1.0 - weight)[:, None]
            logtau += weight[:, None] * entry.logtau[index + 1]
            out[:, entry.blue] = np.exp(-np.exp(logtau))
        return igm._finish_tabulated(out, redshift, lam_rest, params)


class IGMBase(Transformer):
    """Base class for IGM absorption models.

    Subclasses compute the transmission in _compute_transmission. Any model
    can also be tabulated (see tabulate), to get the transmission of many
    sources at different redshifts quickly.

    Attributes:
        name (str): Name of the model.
    """

    # The rest-frame wavelength (Angstrom) redward of which the tabulated
    # part of the transmission (_tabulated_transmission) is exactly 1, so
    # that only bluer wavelengths are tabulated (infinite tabulates all)
    _tabulated_lam_rest_max = np.inf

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

        # The tables of the transmission, if tabulated (see tabulate)
        self._table = None

        # Initialize the base class
        Transformer.__init__(self, required_params=required_params)

    def __repr__(self):
        """Return a string representation of the IGMBase object."""
        return f"{self.__class__.__name__}(name={self.name})"

    def __eq__(self, other):
        """Compare IGM type and transmission-defining configuration."""
        if type(self) is not type(other):
            return NotImplemented
        return self._tabulation_key() == other._tabulation_key() and all(
            np.array_equal(getattr(self, key), getattr(other, key))
            for key in getattr(self, "_equality_params", self._required_params)
        )

    def __hash__(self):
        """Hash the IGM type and transmission-defining configuration."""
        return hash(
            (
                type(self),
                self._tabulation_key(),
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

    def _tabulation_key(self):
        """Get the settings of the tables (None if not tabulated)."""
        table = getattr(self, "_table", None)
        return None if table is None else table.key

    @property
    def is_tabulated(self):
        """Whether the transmission is tabulated (see tabulate)."""
        return getattr(self, "_table", None) is not None

    def tabulate(
        self,
        z_max=20.0,
        dz=0.02,
        lam=None,
        z_min=0.0,
        min_hits=2,
        max_tables=8,
        dtype=np.float32,
    ):
        """Tabulate the transmission, to get it quickly at any redshift.

        Computing the transmission at a new redshift costs several
        milliseconds on an SPS grid (5 ms for Inoue14 on a 9244 point BPASS
        grid), and the cache in get_transmission only helps when the
        redshift and wavelengths repeat exactly. Observing many sources at
        different redshifts therefore spends most of its time here.

        A tabulated model instead tabulates log(tau) on each rest-frame
        wavelength array it is used with, at every redshift of a grid, and
        interpolates it linearly in log(1 + z) (at fixed rest wavelength the
        optical depths are power laws in 1 + z, so this is accurate except
        near the redshifts where they switch). Spectra observed at redshift
        z have observed wavelengths lam * (1 + z), so every redshift maps
        back to the same rest-frame array. With the defaults, on that grid
        a lookup takes ~0.08 ms (~70 times faster than Inoue14), and above
        100 A in the rest frame the transmission differs from the exact one
        by at most 4e-4 (band magnitudes by < 1e-4).

        A wavelength array is tabulated the min_hits-th time it is seen,
        which costs one exact evaluation per redshift of the table (~2 s
        for Inoue14 on that grid), or straight away if given as lam. Anything
        the tables can't answer is computed exactly: redshifts outside
        [z_min, z_max], observed wavelengths that aren't a tabulated array
        times 1 + z (e.g. spectra with a peculiar velocity), and parameters
        other than the model's own (e.g. a scale_tau set on the emitter).

        A tabulated model isn't equal to an exact one (or one tabulated with
        different settings), since their transmissions differ slightly.

        Args:
            z_max (float): The highest redshift of the table.
            dz (float): The redshift spacing of the table.
            lam (unyt_array/list): Rest-frame wavelength array(s) to tabulate
                straight away, e.g. grid.lam.
            z_min (float): The lowest redshift of the table.
            min_hits (int): Tabulate a wavelength array the min_hits-th time
                it is seen (computing it exactly until then), so arrays only
                seen once don't cost a table.
            max_tables (int): The most wavelength arrays tabulated at once
                (the oldest is dropped). Each table holds n_z x n_lam values
                of dtype for the wavelengths blueward of Lyman-alpha, e.g.
                14 MB for a BPASS grid with the defaults.
            dtype (np.dtype): The storage type of the tables.

        Returns:
            IGMBase: This model, e.g. igm = Inoue14().tabulate().

        Raises:
            InconsistentArguments: If a parameter of the model names an
                attribute of the emitter rather than holding a value.
        """
        try:
            params = copy.deepcopy(self._get_igm_params(None))
        except exceptions.MissingAttribute as err:
            raise exceptions.InconsistentArguments(
                f"Can't tabulate {self!r}: its parameters must be values, "
                "not names of attributes of the emitter."
            ) from err
        self._table = _IGMTable(
            params,
            z_min,
            z_max,
            dz,
            min_hits,
            max_tables,
            dtype,
            rtol=1e-8,
        )
        if lam is not None:
            for this_lam in lam if isinstance(lam, (list, tuple)) else [lam]:
                self._table.entry(
                    self,
                    _angstrom_values(this_lam).reshape(-1),
                    hits=self._table.min_hits,
                )
        return self

    def untabulate(self):
        """Compute the transmission exactly again, dropping any tables.

        Returns:
            IGMBase: This model.
        """
        self._table = None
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
        table = getattr(self, "_table", None)
        if (
            table is not None
            and np.ndim(redshift) == 0
            and np.ndim(lam_obs) == 1
            and len(lam_obs) > 0
            and table.covers(float(redshift), params)
        ):
            z = float(redshift)
            lam_rest = _angstrom_values(lam_obs) / (1.0 + z)
            entry = table.entry(self, lam_rest)
            if entry is not None:
                return table.transmission(
                    self, np.array([z]), lam_rest, params, entry
                )[0]

        return self._cached_transmission(
            _TransmissionKey(redshift, lam_obs, params)
        )

    def get_transmission_batch(
        self, redshift, lam_rest, emitter=None, *, model=None, emission=None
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

        Returns:
            np.ndarray: The transmission, with shape (n_sources, n_lam).
        """
        z = np.asarray(redshift, dtype=np.float64).reshape(-1)
        lam = _angstrom_values(lam_rest).reshape(-1)
        params = self._get_igm_params(emitter, model, emission)
        out = np.empty((z.size, lam.size))
        exact = np.ones(z.size, dtype=bool)

        table = getattr(self, "_table", None)
        if table is not None and z.size and lam.size:
            covered = table.covers(z, params)
            if covered.any():
                entry = table.entry(self, lam, hits=int(covered.sum()))
                if entry is not None:
                    out[covered] = table.transmission(
                        self, z[covered], lam, params, entry
                    )
                    exact = ~covered

        for row in np.flatnonzero(exact):
            out[row] = self._cached_transmission(
                _TransmissionKey(
                    z[row], lam * (1.0 + z[row]) * angstrom, params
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

    # Every optical depth term only absorbs at lam_obs < lam_j (1 + z), and
    # the longest lam_j is Lyman-alpha (1215.67 A)
    _tabulated_lam_rest_max = 1216.0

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
            cond1 = lam_obs > lam_l * (1.0 + z2_laf)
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

    # Wavelengths beyond lams[0] (1 + z) are transmitted
    _tabulated_lam_rest_max = 1216.0

    def __init__(self):
        """Initialize the Madau96 class."""
        # Initialize the base class
        IGMBase.__init__(self, "Madau96")

        self.lams = [1216.0, 1026.0, 973.0, 950.0]
        self.coefficients = [0.0036, 0.0017, 0.0012, 0.00093]

    def __repr__(self):
        """Return a string representation of the Madau96 object."""
        return "Madau96()"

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

            if wl <= self.lams[-1] * (1 + redshift):
                exp_teff = np.append(
                    exp_teff,
                    np.exp(
                        -(
                            teff
                            + 0.25
                            * (wl / self.lams[-1]) ** 3
                            * (
                                (1 + redshift) ** 0.46
                                - (wl / self.lams[-1]) ** 0.46
                            )
                            + 9.4
                            * (wl / self.lams[-1]) ** 1.5
                            * (
                                (1 + redshift) ** 0.18
                                - (wl / self.lams[-1]) ** 0.18
                            )
                            - 0.7
                            * (wl / self.lams[-1]) ** 3
                            * (
                                (wl / self.lams[-1]) ** (-1.32)
                                - (1 + redshift) ** (-1.32)
                            )
                            + 0.023
                            * (
                                (wl / self.lams[-1]) ** 1.68
                                - (1 + redshift) ** 1.68
                            )
                        )
                    ),
                )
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

    # The IGM part is Inoue14's, which only absorbs blueward of Lyman-alpha
    # (the CGM, which reaches redward, is computed exactly when tabulated)
    _tabulated_lam_rest_max = 1216.0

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
            cond1 = lam_obs > lam_l * (1.0 + z2_laf)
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
        nu_rest = 3e18 / lam_rest  # Convert Å to Hz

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
            # the rest-frame wavelength
            tau_per_column = np.asarray(
                self.tau_cgm(1.0, 0.0, lam_rest * angstrom)
            )
            n_hi = 10 ** self.lgNHI_z(
                redshift[high], sigmoid_params=params["sigmoid_params"]
            )
            transmission[high] *= np.exp(
                -n_hi[:, None] * tau_per_column[None, :]
            )
        return transmission
