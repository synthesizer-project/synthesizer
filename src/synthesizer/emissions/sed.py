"""Functionality related to spectra storage and manipulation.

When a spectra is computed from a `Galaxy` or a Galaxy component the resulting
calculated spectra are stored in `Sed` objects. These provide helper functions
for quick manipulation of the spectra. Seds can contain a single spectra or
arbitrarily many, with all methods capable of acting on both consistently.

Example usage:

    sed = Sed(lams, lnu)
    sed.get_fnu(redshift)
    sed.apply_attenuation(tau_v=0.7)
    sed.get_photo_fnu(filters, nthreads=4)
"""

import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve
from scipy.stats import linregress
from spectres import spectres
from unyt import (
    Hz,
    K,
    amu,
    angstrom,
    c,
    cm,
    erg,
    eV,
    h,
    kb,
    km,
    nJy,
    s,
    unyt_array,
    unyt_quantity,
)

from synthesizer import exceptions
from synthesizer.cosmology import get_luminosity_distance
from synthesizer.emissions.scaling import (
    normalise_scaling_for_units,
    scale_inplace,
    scale_to_quantity,
)
from synthesizer.emissions.utils import (
    evaluate_dust_curve_at_dtype,
    get_inverse_lam_bin_edges,
    get_shared_observed_lam,
    nansum_leading_axes,
)
from synthesizer.extensions.observed_spectra import (
    compute_fnu,
    compute_fnu_per_row,
)
from synthesizer.extensions.spectra_operations import (
    apply_separable_attenuation_2d,
    multiply_array_by_vector_1d,
    scale_spectra_2d,
)
from synthesizer.photometry import PhotometryCollection
from synthesizer.synth_warnings import deprecated, warn
from synthesizer.units import (
    Quantity,
    Units,
    accepts,
    convert_in_place,
    deepcopy_with_shared_units,
    get_array_quantity_view,
    get_quantity_unit,
)
from synthesizer.utils import TableFormatter, rebin_1d, wavelength_to_rgba
from synthesizer.utils.integrate import integrate_last_axis, trapezoid
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import get_float_dtype
from synthesizer.utils.util_funcs import (
    ensure_array_buffer,
    get_attr_unit_conversion,
    get_distance_in_cm,
)


class Sed:
    """A class representing a spectral energy distribution (SED).

    Attributes:
        lam (Quantity, np.ndarray of float)
            The rest frame wavelength array.
        nu (Quantity, np.ndarray of float)
            The rest frame frequency array.
        lnu (Quantity, np.ndarray of float)
            The spectral luminosity density.
        bolometric_luminosity (Quantity, float)
            The bolometric luminosity.
        fnu (Quantity, np.ndarray of float)
            The spectral flux density.
        obslam (Quantity, np.ndarray of float)
            The observed wavelength array.
        obsnu (Quantity, np.ndarray of float)
            The observed frequency array.
        description (str):
            An optional descriptive string defining the Sed.
        redshift (float/np.ndarray of float):
            The redshift of the Sed's observer frame arrays (including any
            peculiar velocity shift). This is an array when each spectrum
            has its own redshift (see get_fnu), and None on the sum of such
            spectra.
        vel_shifted (bool):
            Whether the spectra include particle velocity shifts (from
            vel_shift=True on an EmissionModel).
        photo_lnu (dict, float)
            The rest frame broadband photometry in arbitrary filters
            (filter_code: photometry).
        photo_fnu (dict, float)
            The observed broadband photometry in arbitrary filters
            (filter_code: photometry).
    """

    # Define Quantities, for details see units.py
    lam = Quantity("wavelength")
    nu = Quantity("frequency")
    lnu = Quantity("luminosity_density_frequency")
    fnu = Quantity("flux_density_frequency")
    obsnu = Quantity("frequency")
    obslam = Quantity("wavelength")

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    # The speed of light in (wavelength unit) * (frequency unit), set on first
    # use, so frequencies can be computed from the raw wavelength array.
    _c_lam_nu = None

    @accepts(lam=angstrom, lnu=erg / s / Hz)
    @timed("Sed.__init__")
    def __init__(self, lam, lnu=None, description=None):
        """Initialise a new spectral energy distribution object.

        Args:
            lam (np.ndarray of float):
                The rest frame wavelength array. Default units are defined
                in `synthesizer.units`. If unmodified these will be Angstroms.
            lnu (np.ndarray of float):
                The spectral luminosity density. Default units are defined in
                `synthesizer.units`. If unmodified these will be erg/s/Hz
            description (str):
                An optional descriptive string defining the Sed.
        """
        # Set the description
        self.description = description

        # Set the wavelength (the frequencies are computed from it when they
        # are first needed, see __getattr__)
        self.lam = lam

        # If no lnu is provided create an empty array with the same shape as
        # lam.
        if lnu is None:
            self.lnu = np.zeros(self.lam.shape)
        else:
            self.lnu = lnu

        # Redshift of the SED
        self.redshift = 0

        # Have particle velocity shifts already been applied?
        self.vel_shifted = False

        # The wavelengths and frequencies in the observer frame
        self.obslam = None
        self.obsnu = None
        self.fnu = None

        # Broadband photometry
        self.photo_lnu = None
        self.photo_fnu = None

    @classmethod
    @accepts(
        observed_lam=angstrom,
        observed_fnu=nJy,
        rest_frame_lnu=erg / s / Hz,
    )
    def from_observed(
        cls,
        observed_lam,
        observed_fnu,
        redshift,
        rest_frame_lnu=None,
        description=None,
    ):
        """Create an Sed from observer frame wavelengths and fluxes.

        The wavelengths passed here are always interpreted as observer frame
        wavelengths. The rest frame wavelengths are derived from them as
        observed_lam / (1 + redshift), while the observer frame wavelengths
        and fluxes are stored exactly as given (the observer frame
        frequencies are computed from the wavelengths).

        The rest frame luminosity is never derived from the flux, since the
        flux can include IGM absorption and peculiar velocity shifts, and the
        Sed does not store the cosmology needed to invert the luminosity
        distance. If it is not passed, the rest frame luminosity is NaN.
        Rest frame operations (e.g. sum and get_resampled_sed) treat NaN as
        zero, so this unknown luminosity only survives observer frame work.

        Args:
            observed_lam (unyt_array of float):
                The observer frame wavelength array.
            observed_fnu (unyt_array of float):
                The observer frame spectral flux density, defined on
                observed_lam (the final axis must match observed_lam).
            redshift (float):
                The redshift of the spectra, used to derive the rest frame
                wavelengths from the observer frame wavelengths.
            rest_frame_lnu (unyt_array of float, optional):
                The rest frame spectral luminosity density, defined on the
                rest frame wavelengths observed_lam / (1 + redshift) (i.e. the
                same shape as observed_fnu). If None the luminosity is NaN.
            description (str, optional):
                An optional descriptive string defining the Sed.

        Returns:
            Sed
                A new Sed holding the observer frame spectra.

        Raises:
            InconsistentArguments
                If the shapes of the fluxes, luminosities and wavelengths are
                incompatible.
        """
        # The fluxes must be defined on the observer frame wavelengths
        if observed_fnu.shape[-1] != observed_lam.size:
            raise exceptions.InconsistentArguments(
                "observed_fnu must be defined on observed_lam "
                f"(got {observed_fnu.shape} and {observed_lam.shape})"
            )

        # The luminosities must match the fluxes element for element
        if rest_frame_lnu is not None and (
            rest_frame_lnu.shape != observed_fnu.shape
        ):
            raise exceptions.InconsistentArguments(
                "rest_frame_lnu must have the same shape as observed_fnu "
                f"(got {rest_frame_lnu.shape} and {observed_fnu.shape})"
            )

        # Without a rest frame luminosity we flag it as unknown with NaNs
        # rather than deriving it from the flux
        if rest_frame_lnu is None:
            rest_frame_lnu = unyt_array(
                np.full(observed_fnu.shape, np.nan, dtype=observed_fnu.dtype),
                erg / s / Hz,
            )

        # Create the Sed on the rest frame wavelengths
        sed = cls(
            observed_lam / (1.0 + redshift),
            rest_frame_lnu,
            description=description,
        )

        # Store the observer frame spectra exactly as given
        sed.redshift = redshift
        sed.obslam = observed_lam
        sed.obsnu = sed.nu / (1.0 + redshift)
        sed.fnu = observed_fnu

        return sed

    def __setattr__(self, name, value):
        """Set an attribute, dropping cached frequencies with the wavelengths.

        Args:
            name (str):
                The name of the attribute.
            value (Any):
                The value to set.
        """
        # The frequencies are computed lazily from the wavelengths (see
        # __getattr__), so new wavelengths make them stale
        if name in ("lam", "_lam"):
            self.__dict__.pop("_nu", None)
        object.__setattr__(self, name, value)

    def __getattr__(self, name):
        """Compute the frequencies the first time they are needed.

        Most Seds made while generating emission never use their frequencies,
        so they are not computed on initialisation. This is only called when
        normal attribute lookup fails, i.e. when nu hasn't been stored yet.

        Args:
            name (str):
                The name of the attribute being accessed.

        Returns:
            The value of the attribute.

        Raises:
            AttributeError:
                If the attribute is anything other than an uncomputed nu.
        """
        if name in ("nu", "_nu") and "_lam" in self.__dict__:
            # Convert c once for the configured wavelength and frequency units
            if Sed._c_lam_nu is None:
                Sed._c_lam_nu = float(
                    c.to(
                        Sed.__dict__["lam"].unit * Sed.__dict__["nu"].unit
                    ).value
                )

            # Divide in the wavelength dtype (at least float32 for integer
            # wavelengths); unyt would promote to float64.
            nu = np.empty(
                self._lam.shape,
                dtype=np.result_type(self._lam.dtype, np.float32),
            )
            np.divide(Sed._c_lam_nu, self._lam, out=nu)
            self._nu = nu
            return getattr(self, name)

        raise AttributeError(
            f"{type(self).__name__} object has no attribute '{name}'"
        )

    @timed("Sed.sum")
    def sum(self, nthreads=1):
        """Sum the SED over all dimensions.

        For multidimensional `sed`'s, sum the luminosity to provide a 1D
        integrated SED.

        Args:
            nthreads (int):
                The number of threads to use for the reduction. If -1 all
                available CPU cores will be used.

        Returns:
            sed (object, Sed):
                Summed 1D SED.
        """
        # Check that the lnu array is multidimensional
        if len(self._lnu.shape) > 1:
            # Create a new sed object with the first Lnu dimension collapsed
            new_sed = Sed(
                self.lam,
                nansum_leading_axes(self._lnu, nthreads)
                * get_quantity_unit(self, "lnu"),
            )
            new_sed.vel_shifted = self.vel_shifted

            # If fnu exists, sum that too
            if self.fnu is not None:
                new_sed.fnu = nansum_leading_axes(
                    self._fnu, nthreads
                ) * get_quantity_unit(self, "fnu")
                new_sed.obsnu = self.obsnu
                new_sed.obslam = self.obslam
                new_sed.redshift = self.redshift

                # The sum of spectra at different redshifts has no single
                # redshift
                if np.ndim(self.redshift) != 0:
                    new_sed.redshift = None

            return new_sed
        else:
            # If 1D, just return the original array
            return self

    def concat(self, *other_seds):
        """Concatenate the spectra arrays of multiple Sed objects.

        This will combine the arrays along the first axis. For example
        concatenating two Seds with Sed.lnu.shape = (10, 1000) and
        Sed.lnu.shape = (20, 1000) will result in a new Sed with
        Sed.lnu.shape = (30, 1000). The wavelength array of
        the resulting Sed will be the array on self.

        Incompatible spectra shapes will raise an error.

        Args:
            other_seds (object, Sed):
                Any number of Sed objects to concatenate with self. These must
                have the same wavelength array.

        Returns:
            Sed
                A new instance of Sed with the concatenated lnu arrays.

        Raises:
            InconsistentAddition
                If wavelength arrays are incompatible an error is raised.
        """
        # Define the new lnu to accumalate in
        new_lnu = self._lnu

        # Loop over the other seds
        for other_sed in other_seds:
            # Ensure the wavelength arrays are compatible
            # NOTE: this is probably overkill and too costly. We
            # could instead check the first and last entry and the shape.
            # In rare instances this could fail though.
            if not np.array_equal(self._lam, other_sed._lam):
                raise exceptions.InconsistentAddition(
                    "Wavelength grids must be identical"
                )

            # Get the other lnu array
            other_lnu = other_sed._lnu

            # If the the number of dimensions differ between the lnu arrays we
            # need to promote the smaller one
            if new_lnu.ndim < other_lnu.ndim:
                new_lnu = np.array((new_lnu,))
            elif new_lnu.ndim > other_lnu.ndim:
                other_lnu = np.array((other_lnu,))
            elif new_lnu.ndim == other_lnu.ndim == 1:
                new_lnu = np.array((new_lnu,))
                other_lnu = np.array((other_lnu,))

            # Concatenate this lnu array
            new_lnu = np.concatenate((new_lnu, other_lnu))

        new_sed = Sed(self.lam, new_lnu * get_quantity_unit(self, "lnu"))
        new_sed.vel_shifted = self.vel_shifted or any(
            other_sed.vel_shifted for other_sed in other_seds
        )

        return new_sed

    def __sub__(self, second_sed):
        """Subtract one Sed from another.

        Overloads the subtraction operator to allow one Sed to be subtracted
        from the other.

        Args:
            second_sed (object, Sed):
                The Sed object to subtract from self.

        Returns:
            Sed
                A new instance of Sed with subtracted lnu and fnu arrays.

        Raises:
            InconsistentAddition
                If wavelength arrays or lnu arrays are incompatible an error
                is raised.
        """
        # Ensure the wavelength arrays are compatible
        if not (
            self._lam[0] == second_sed._lam[0]
            and self._lam[-1] == second_sed._lam[-1]
        ):
            raise exceptions.InconsistentAddition(
                "Wavelength grids must be identical "
                f"({self.lam.min()} -> {self.lam.max()} "
                f"with shape {self._lam.shape} != "
                f"{second_sed.lam.min()} -> {second_sed.lam.max()} "
                f"with shape {second_sed._lam.shape})"
            )

        # Ensure the lnu arrays are compatible
        # This check is redudant for Sed.lnu.shape = (nlam, ) spectra but will
        # not erroneously error. Nor is it expensive.
        if self._lnu.shape[0] != second_sed._lnu.shape[0]:
            raise exceptions.InconsistentAddition(
                "SEDs must have same dimensions "
                f"({self._lnu.shape} != {second_sed._lnu.shape})"
            )

        # They're compatible, subtract the second_sed from the first and make
        # a new Sed
        new_sed = Sed(self.lam, lnu=self.lnu - second_sed.lnu)
        new_sed.vel_shifted = self.vel_shifted or second_sed.vel_shifted

        # If fnu exists on both then we need to subtract the second from the
        # original too
        if (self.fnu is not None) and (second_sed.fnu is not None):
            # The fluxes must be on the same observed wavelengths
            if self._fnu.shape != second_sed._fnu.shape:
                raise exceptions.InconsistentAddition(
                    "Observed spectra must have the same shape "
                    f"({self._fnu.shape} != {second_sed._fnu.shape})"
                )
            new_sed.fnu = self.fnu - second_sed.fnu
            new_sed.obsnu = self.obsnu
            new_sed.obslam = self.obslam
            new_sed.redshift = self.redshift

        return new_sed

    def __add__(self, second_sed):
        """Add two Sed objects together.

        Overloads the addition operator to allow two Sed objects to be added
        together.

        Args:
            second_sed (object, Sed):
                The Sed object to combine with self.

        Returns:
            Sed
                A new instance of Sed with added lnu and fnu arrays.

        Raises:
            InconsistentAddition
                If wavelength arrays or lnu arrays are incompatible an error
                is raised.
        """
        # Ensure the wavelength arrays are compatible
        if not (
            self._lam[0] == second_sed._lam[0]
            and self._lam[-1] == second_sed._lam[-1]
        ):
            raise exceptions.InconsistentAddition(
                "Wavelength grids must be identical "
                f"({self.lam.min()} -> {self.lam.max()} "
                f"with shape {self._lam.shape} != "
                f"{second_sed.lam.min()} -> {second_sed.lam.max()} "
                f"with shape {second_sed._lam.shape})"
            )

        # Ensure the lnu arrays are compatible
        # This check is redudant for Sed.lnu.shape = (nlam, ) spectra but will
        # not erroneously error. Nor is it expensive.
        if self._lnu.shape[0] != second_sed._lnu.shape[0]:
            raise exceptions.InconsistentAddition(
                "SEDs must have same dimensions "
                f"({self._lnu.shape} != {second_sed._lnu.shape})"
            )

        # They're compatible, add them and make a new Sed
        new_sed = Sed(self.lam, lnu=self.lnu + second_sed.lnu)
        new_sed.vel_shifted = self.vel_shifted or second_sed.vel_shifted

        # If fnu exists on both then we need to add those too
        if (self.fnu is not None) and (second_sed.fnu is not None):
            # The fluxes must be on the same observed wavelengths
            if self._fnu.shape != second_sed._fnu.shape:
                raise exceptions.InconsistentAddition(
                    "Observed spectra must have the same shape "
                    f"({self._fnu.shape} != {second_sed._fnu.shape})"
                )
            new_sed.fnu = self.fnu + second_sed.fnu
            new_sed.obsnu = self.obsnu
            new_sed.obslam = self.obslam
            new_sed.redshift = self.redshift

        return new_sed

    def __radd__(self, second_sed):
        """Add two Sed objects together (reverse order).

        Overloads "reflected" addition to allow sed objects to be added
        together when in reverse order, i.e. second_sed + self.

        This may seem superfluous, but it is needed to enable the use of sum()
        on lists of Seds.

        Args:
            second_sed (object, Sed):
                The Sed object to combine with self.

        Returns:
            Sed:
                A new instance of Sed with added lnu arrays.

        Raises:
            InconsistentAddition
                If wavelength arrays or lnu arrays are incompatible an error
                is raised.
        """
        # Handle the int case explictly which is triggered by the use of sum
        if isinstance(second_sed, int) and second_sed == 0:
            return self
        return self.__add__(second_sed)

    @timed("Sed.scale")
    def scale(
        self,
        scaling,
        inplace=False,
        mask=None,
        lam_mask=None,
        nthreads=1,
    ):
        """Scale the lnu of the Sed object.

        Note: only acts on the rest frame spectra. To get the
        scaled fnu get_fnu must be called on the newly scaled
        Sed object.

        Args:
            scaling (float, np.ndarray, or unyt quantity):
                The scaling to apply to lnu.
            inplace (bool):
                If True, the Sed object is modified in place. If False, a new
                Sed object is returned with the scaled lnu.
            mask (array-like, bool):
                A mask for the lnu array to apply the scaling to. This must
                be the same shape as the lnu array excluding the wavelength
                axis.
            lam_mask (array-like, bool):
                A mask for the wavelength array to apply the scaling to.
            nthreads (int):
                The number of threads to use for compatible scaling kernels.

        Returns:
            Sed
                A new instance of Sed with scaled lnu.
        """
        # Get the units without making a copy
        units = get_quantity_unit(self, "lnu")

        # Get the scaling based on the units we just unpacked. Safe for
        # unitless scaling
        scaling = normalise_scaling_for_units(scaling, units)

        # If we are scaling in place we can write directly into the existing
        # buffer, avoiding an allocation of a new array. The shared scaling
        # helpers handle the dispatch to the compatible kernels for us.
        if inplace:
            scale_inplace(
                self._lnu,
                scaling,
                mask=mask,
                lam_mask=lam_mask,
                nthreads=nthreads,
            )
            return self

        # Otherwise we need to create a new array with the scaled values and
        # return a new Sed object
        new_lnu = scale_to_quantity(
            self._lnu,
            scaling,
            units,
            mask=mask,
            lam_mask=lam_mask,
            nthreads=nthreads,
        )

        return Sed(self.lam, lnu=new_lnu)

    def __mul__(self, scaling):
        """Scale the lnu of the Sed object.

        Overide multiplication operator to allow lnu to be scaled.
        This only works scaling * x.

        Note: only acts on the rest frame spectra. To get the
        scaled fnu get_fnu must be called on the newly scaled
        Sed object.

        Args:
            scaling (float):
                The scaling to apply to lnu.

        Returns:
            Sed
                A new instance of Sed with scaled lnu.
        """
        return self.scale(scaling)

    def __rmul__(self, scaling):
        """Scale the lnu of the Sed object.

        As above but for x * scaling.

        Note: only acts on the rest frame spectra. To get the
        scaled fnu get_fnu must be called on the newly scaled
        Sed object.

        Args:
            scaling (float, np.ndarray, or unyt quantity):
                The scaling to apply to lnu.

        Returns:
            Sed
                A new instance of Sed with scaled lnu.
        """
        return self.scale(scaling)

    def __str__(self):
        """Return a string representation of the SED object.

        Returns:
            table (str):
                A string representation of the SED object.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("SED")

    @property
    def luminosity(self):
        """Get the spectra in terms of luminosity.

        Returns:
            luminosity (unyt_array):
                The luminosity array in the internal luminosity unit, at
                the precision of lnu.
        """
        lum_units = Units().luminosity
        return get_array_quantity_view(
            self._lnu * self._get_lnu_factor(self.nu, lum_units),
            lum_units,
        )

    def _get_integrated_luminosity(
        self,
        lnu,
        integration_method="trapz",
        nthreads=1,
    ):
        """Get the luminosity from integrating lnu over frequency.

        The luminosity is in the internal luminosity unit, at the precision
        of lnu.

        Args:
            lnu (np.ndarray):
                The luminosity density to integrate (e.g. lnu with a window
                applied).
            integration_method (str):
                The integration method, 'trapz' or 'simps'.
            nthreads (int):
                The number of threads to use for the integration.

        Returns:
            unyt_array:
                The integrated luminosity.

        Raises:
            PrecisionOverflow:
                If the luminosity doesn't fit in the precision of lnu.
        """
        # NOTE: the integration is done "backwards" when integrating over
        # frequency. It's faster to just multiply by -1 than to reverse the
        # array.
        integral = -integrate_last_axis(
            self._get_lnu_factor(self.nu, Units().luminosity),
            lnu,
            nthreads=nthreads,
            method=integration_method,
            out_dtype=lnu.dtype,
        )
        if lnu.dtype.itemsize < 8 and np.isinf(integral).any():
            raise exceptions.PrecisionOverflow(
                f"Luminosities are too large to be stored at {lnu.dtype} in "
                f"{Units().luminosity}. Use float64 spectra or a larger "
                "luminosity unit (e.g. Lsun).",
            )
        return integral * Units().luminosity

    def _get_lnu_factor(self, factor, units):
        """Get a per-wavelength factor converting lnu into other units.

        Multiplying (or integrating) lnu by the returned array gives
        lnu * factor directly in ``units`` (e.g. nu gives luminosities in
        Lsun). Folding the unit conversion into this small wavelength sized
        array means the product is never formed in cgs units, which would
        overflow float32, so the result keeps the precision of lnu.

        Args:
            factor (unyt_array):
                The per-wavelength factor (e.g. nu, or nu / lam).
            units (unyt.Unit):
                The units of lnu * factor.

        Returns:
            np.ndarray:
                The factor including the unit conversion, at the precision
                of lnu.
        """
        return (
            (factor * get_quantity_unit(self, "lnu"))
            .to_value(units)
            .astype(self._lnu.dtype)
        )

    @property
    def flux(self):
        """Get the spectra in terms fo flux.

        Returns:
            flux (unyt_array):
                The flux array.
        """
        return self.fnu * self.obsnu

    @property
    def llam(self):
        """Get the spectral luminosity density per Angstrom.

        Returns:
            luminosity (unyt_array):
                The spectral luminosity density per Angstrom array in the
                internal units, at the precision of lnu.
        """
        llam_units = Units().luminosity_density_wavelength
        return get_array_quantity_view(
            self._lnu * self._get_lnu_factor(self.nu / self.lam, llam_units),
            llam_units,
        )

    @property
    def flam(self):
        """Get the spectral flux density per Angstrom.

        Returns:
            flux (unyt_array):
                The spectral flux density per Angstrom array.
        """
        return convert_in_place(
            self.obsnu * self.fnu / self.obslam, "erg/s/cm**2/angstrom"
        )

    @property
    def _flam(self):
        """Get the unitless spectral flux density per Angstrom.

        Returns:
            flux (np.ndarray):
                The unitless spectral flux density per Angstrom array.
        """
        return self.flam.value

    @property
    def luminosity_nu(self):
        """Alias to lnu.

        Returns:
            luminosity (unyt_array):
                The spectral luminosity density per Hz array.
        """
        return self.lnu

    @property
    def luminosity_lambda(self):
        """Alias to llam.

        Returns:
            luminosity (unyt_array):
                The spectral luminosity density per Angstrom array.
        """
        return self.llam

    @property
    def wavelength(self):
        """Alias to lam (wavelength array).

        Returns:
            wavelength (unyt_array):
                The wavelength array.
        """
        return self.lam

    @property
    def frequency(self):
        """Alias to nu (frequency array).

        Returns:
            frequency (unyt_array):
                The frequency array.
        """
        return self.nu

    @property
    def energy(self):
        """Get the wavelengths in terms of photon energies in eV.

        Returns:
            energy (unyt_array):
                The energy coordinate.
        """
        return (h * c / self.lam).to(eV)

    @property
    def ndim(self):
        """Get the dimensions of the spectra array.

        Returns:
            Tuple
                The shape of self.lnu
        """
        return np.ndim(self.lnu)

    @property
    def shape(self):
        """Get the shape of the spectra array.

        Returns:
            Tuple
                The shape of self.lnu
        """
        return self.lnu.shape

    @property
    def nlam(self):
        """Get the number of wavelength elements.

        Returns:
            int: The number of wavelength elements.
        """
        return self.lam.size

    @property
    def bolometric_luminosity(self):
        """Return the bolometric luminosity of the SED with units.

        This will integrate the SED using the trapezium method over the
        final axis (which is always the wavelength axis) for an arbitrary
        number of dimensions.

        Returns:
            bolometric_luminosity (unyt_array):
                The bolometric luminosity.
        """
        # Calculate the bolometric luminosity using the trapezium rule
        return self._get_integrated_luminosity(self._lnu)

    @property
    def _bolometric_luminosity(self):
        """Return the bolometric luminosity of the SED without units.

        This will integrate the SED using the trapezium method over the
        final axis (which is always the wavelength axis) for an arbitrary
        number of dimensions.

        Returns:
            bolometric_luminosity (float):
                The bolometric luminosity.
        """
        return self.bolometric_luminosity.value

    @accepts(nu=Hz)
    def get_lnu_at_nu(self, nu, kind=False):
        """Return lnu at a provided frequency using 1d interpolation.

        Args:
            nu (float/np.ndarray of float):
                The frequency(s) of interest.
            kind (str):
                Interpolation kind, see scipy.interp1d docs for more
                information. Possible values are 'linear', 'nearest',
                'zero', 'slinear', 'quadratic', 'cubic', 'previous', and
                'next'.

        Returns:
            unyt_array:
                The luminosity (lnu) at the provided wavelength.
        """
        return interp1d(self._nu, self._lnu, kind=kind)(
            nu
        ) * get_quantity_unit(self, "lnu")

    @accepts(lam=angstrom)
    def get_lnu_at_lam(self, lam, kind=False):
        """Return lnu at a provided wavelength.

        Args:
            lam (float/np.ndarray of float):
                The wavelength(s) of interest.
            kind (str):
                Interpolation kind, see scipy.interp1d docs for more
                information. Possible values are 'linear', 'nearest',
                'zero', 'slinear', 'quadratic', 'cubic', 'previous', and
                'next'.

        Returns:
            luminosity (unyt-array):
                The luminosity (lnu) at the provided wavelength, at the
                precision of this Sed's lnu.
        """
        # interp1d returns float64 unless every input is float32, so the
        # (wavelength sized) result is returned at the precision of lnu
        lnu = interp1d(self._lam, self._lnu, kind=kind)(lam)
        return lnu.astype(self._lnu.dtype, copy=False) * get_quantity_unit(
            self,
            "lnu",
        )

    @timed("Sed.measure_bolometric_luminosity")
    def measure_bolometric_luminosity(
        self,
        integration_method="trapz",
        nthreads=1,
    ):
        """Calculate the bolometric luminosity of the SED.

        This will integrate the SED over the final axis (which is always the
        wavelength axis) for an arbitrary number of dimensions.

        Args:
            integration_method (str):
                The integration method used to calculate the bolometric
                luminosity. Options include 'trapz' and 'simps'.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.

        Returns:
            bolometric_luminosity (float):
                The bolometric luminosity.

        Raises:
            InconsistentArguments
                If `integration_method` is an incompatible option an error
                is raised.
        """
        return self._get_integrated_luminosity(
            self._lnu,
            integration_method,
            nthreads,
        )

    @accepts(window=angstrom)
    def measure_window_luminosity(
        self, window, integration_method="trapz", nthreads=1
    ):
        """Measure the luminosity in a spectral window.

        Args:
            window (tuple, float):
                The window in wavelength.
            integration_method (str):
                The integration method used to calculate the window
                luminosity. Options include 'trapz' and 'simps'.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.

        Returns:
            luminosity (float):
                The luminosity in the window.

        Raises:
            UnrecognisedOption
                If `integration_method` is an incompatible option
                an error is raised.
        """
        # Define the "transmission" for the window
        transmission = (self.lam > window[0]) & (self.lam < window[1])

        # Integrate the window
        return self._get_integrated_luminosity(
            self._lnu * transmission,
            integration_method,
            nthreads,
        )

    @accepts(window=angstrom)
    def measure_window_lnu(
        self, window, integration_method="trapz", nthreads=1
    ):
        """Measure lnu in a spectral window.

        Args:
            window (tuple, float):
                The window in wavelength.
            integration_method (str):
                The integration method to use on the window. Options include
                'average', or for integration 'trapz', and 'simps'.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.

        Returns:
            luminosity (float):
                The luminosity in the window.

        Raises:
            UnrecognisedOption
                If `integration_method` is an incompatible option an error
                is raised.
        """
        # Define a pseudo transmission function (at the precision of lnu, or
        # float64 if it isn't floating point, so the measurement keeps that
        # precision)
        transmission = (self.lam > window[0]) & (self.lam < window[1])
        dtype = get_float_dtype(self._lnu.dtype)
        transmission = transmission.astype(dtype)

        # Apply the correct method
        if integration_method == "average":
            # Average over the window along the wavelength axis (the final
            # axis, whatever the number of dimensions)
            lnu = (
                np.sum(self._lnu * transmission, axis=-1)
                / np.sum(transmission)
                * get_quantity_unit(self, "lnu")
            )

        else:
            # Luminosity integral
            lum = integrate_last_axis(
                self._nu,
                self._lnu * transmission / self.nu,
                nthreads=nthreads,
                method=integration_method,
                out_dtype=dtype,
            )

            # Transmission integral
            tran = integrate_last_axis(
                self._nu,
                transmission / self.nu,
                nthreads=nthreads,
                method=integration_method,
                out_dtype=dtype,
            )

            # Compute lnu
            lnu = lum / tran * get_quantity_unit(self, "lnu")

        return convert_in_place(lnu, get_quantity_unit(self, "lnu"))

    @accepts(blue=angstrom, red=angstrom)
    def measure_break(self, blue, red, nthreads=1, integration_method="trapz"):
        """Measure a spectral break (e.g. the Balmer break) using two windows.

        Args:
            blue (tuple, float):
                The wavelength limits of the blue window.
            red (tuple, float):
                The wavelength limits of the red window.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.
            integration_method (str):
                The integration method used. Options include 'trapz'
                and 'simps'.

        Returns:
            float:
                The ratio of the luminosity in the two windows.

        Raises:
            UnrecognisedOption
                If `integration_method` is an incompatible option an error
                is raised.
        """
        return (
            self.measure_window_lnu(
                red,
                nthreads=nthreads,
                integration_method=integration_method,
            ).value
            / self.measure_window_lnu(
                blue,
                nthreads=nthreads,
                integration_method=integration_method,
            ).value
        )

    def measure_balmer_break(self, nthreads=1, integration_method="trapz"):
        """Measure the Balmer break.

        This will use two windows at (3400,3600) and (4150,4250).

        Args:
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.
            integration_method (str):
                The integration method used. Options include 'trapz'
                and 'simps'.

        Returns:
            float
                The Balmer break strength

        Raises:
            UnrecognisedOption
                If `integration_method` is an incompatible option an error
                is raised.
        """
        blue = (3400, 3600) * angstrom
        red = (4150, 4250) * angstrom

        return self.measure_break(
            blue, red, nthreads=nthreads, integration_method=integration_method
        )

    def measure_d4000(
        self,
        definition="Bruzual83",
        nthreads=1,
        integration_method="trapz",
    ):
        """Measure the D4000 index.

        This can optionally use either the Bruzual83 or Balogh definitions.

        Args:
            definition (str):
                The choice of definition: 'Bruzual83' or 'Balogh'.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.
            integration_method (str):
                The integration method used. Options include 'trapz'
                and 'simps'.

        Returns:
            float
                The Balmer break strength.

        Raises:
            UnrecognisedOption
                If `definition` or `integration_method` is an
                incompatible option an error is raised.
        """
        # Define the requested definition
        if definition == "Bruzual83":
            blue = (3750, 3950) * angstrom
            red = (4050, 4250) * angstrom

        elif definition == "Balogh":
            blue = (3850, 3950) * angstrom
            red = (4000, 4100) * angstrom
        else:
            raise exceptions.UnrecognisedOption(
                f"Unrecognised definition ({definition}). "
                "Options are 'Bruzual83' or 'Balogh'"
            )

        return self.measure_break(
            blue,
            red,
            nthreads=nthreads,
            integration_method=integration_method,
        )

    @accepts(window=angstrom)
    def measure_beta(
        self,
        window=(1250.0 * angstrom, 3000.0 * angstrom),
        nthreads=1,
        integration_method="trapz",
    ):
        """Measure the UV continuum slope (beta).

        If the provided window is len(2) a full fit to the spectra is performed
        otherwise the luminosity in two windows is calculated and used to
        determine the slope, similar to observations.

        Args:
            window (tuple, float):
                The window in which to measure in terms of wavelength.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.
            integration_method (str):
                The integration method used to calculate the window luminosity.
                Options include 'trapz' and 'simps'.

        Returns:
            float:
                The UV continuum slope (beta)

        Raises:
            UnrecognisedOption
                If `integration_method` is an incompatible option an error
                is raised.
        """
        # If a single window is provided
        if len(window) == 2:
            s = (self.lam > window[0]) & (self.lam < window[1])

            # Handle different spectra dimensions
            if self.ndim >= 2:
                beta = np.array(
                    [
                        linregress(
                            np.log10(self._lam[s]), np.log10(_lnu[..., s])
                        )[0]
                        - 2.0
                        for _lnu in self.lnu.reshape(-1, self.lnu.shape[-1])
                    ]
                )

                beta = beta.reshape(self.lnu.shape[:-1])

            else:
                beta = (
                    linregress(np.log10(self._lam[s]), np.log10(self._lnu[s]))[
                        0
                    ]
                    - 2.0
                )

        # If two windows are provided
        elif len(window) == 4:
            # Define the red and blue windows
            blue = window[:2]
            red = window[2:]

            # Measure the red and blue windows
            lnu_blue = self.measure_window_lnu(
                blue,
                nthreads=nthreads,
                integration_method=integration_method,
            )
            lnu_red = self.measure_window_lnu(
                red,
                nthreads=nthreads,
                integration_method=integration_method,
            )

            # Measure beta
            beta = (
                np.log10(lnu_blue / lnu_red)
                / np.log10(np.mean(blue) / np.mean(red))
                - 2.0
            )

        else:
            raise exceptions.InconsistentArguments(
                "A window of len 2 or 4 must be provided"
            )

        # Ensure the beta we return is a real number
        if np.any(np.isnan(beta)):
            if isinstance(beta, np.ndarray):
                beta[np.isnan(beta)] = 0.0
            elif isinstance(beta, (list, tuple)):
                beta = [0.0 if np.isnan(b) else b for b in beta]
            elif isinstance(beta, float):
                beta = 0.0

        return beta

    @timed("Sed.get_fnu0")
    def get_fnu0(self, out_dtype=None):
        """Calculate the rest frame spectral flux density.

        Uses a standard distance of 10 pc.

        This will also populate the observed wavelength and frequency arrays
        which in this case are the same as the emitted arrays.

        Args:
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the flux array. If None
                the flux inherits the luminosity's dtype.

        Returns:
            fnu (ndarray):
                Spectral flux density calculated at 10 pc.
        """
        # Resolve the output dtype (inherit the luminosity dtype by default)
        fnu_dtype = (
            self._lnu.dtype if out_dtype is None else np.dtype(out_dtype)
        )

        # Set the observed wavelength and frequency
        self.obslam = self.lam
        self.obsnu = self.nu

        # Get the conversion factor from luminosity to flux at 10 pc
        conversion = get_attr_unit_conversion(
            self.__class__.__dict__["lnu"].unit,
            self.__class__.__dict__["fnu"].unit * cm**2,
        ) / (4 * np.pi * get_distance_in_cm() ** 2)

        # Call the threaded C++ function to compute fnu
        compute_fnu(
            self._lnu,
            self._lam,
            self._nu,
            1.0,
            conversion,
            1,
            ensure_array_buffer(self, "_fnu", self._lnu, dtype=fnu_dtype),
            None,
            None,
            fnu_dtype,
        )

        # Return the fnu with units, without making a copy
        return self.fnu

    def _check_single_redshift(self, operation):
        """Ensure the observed arrays are at a single redshift.

        Spectra observed with one redshift each sit on a shared observed
        wavelength grid (see get_fnu), which is not the rest frame grid
        shifted by a single 1 + z. Operations relying on that relation call
        this first.

        Args:
            operation (str):
                A description of the operation, for the error message.

        Raises:
            InconsistentArguments
                If the redshift is an array, or None (the sum of spectra at
                different redshifts).
        """
        # An array of redshifts, or the sum of spectra observed with one,
        # is on a shared grid
        if self.redshift is None or np.ndim(self.redshift) != 0:
            raise exceptions.InconsistentArguments(
                f"{operation} needs observed spectra at a single redshift, "
                "but these spectra were observed with one redshift each "
                "and are on a shared observed wavelength grid."
            )

    def _get_fnu_per_row(
        self,
        cosmo,
        z,
        nthreads,
        out_dtype,
        z_range,
        igm=None,
        emitter=None,
        peculiar_velocity=None,
    ):
        """Calculate the observed spectra with one redshift per spectrum.

        Every spectrum is redshifted and rebinned onto one shared observed
        wavelength grid derived from the rest frame grid and the redshift
        range (see get_shared_observed_lam), so obslam and obsnu stay one
        dimensional. Each sample is taken as the average over a bin whose
        edges lie midway to its neighbours in frequency (see
        get_inverse_lam_bin_edges), so the rebin conserves the trapezium
        rule integral of each spectrum over frequency.

        An IGM model attenuates each spectrum with the transmission at its
        own redshift, applied on the rest frame wavelengths before the
        rebin. The transmissions are computed a block of spectra at a time
        (see IGMBase.get_transmission_batch), so only a block's worth is
        ever held.

        A line of sight peculiar velocity v (positive receding) moves each
        spectrum to the observed redshift 1 + z_obs = (1 + z)(1 + v / c) in
        the same rebin, exactly as get_fnu does for a single redshift: the
        luminosity distance and the IGM stay at the cosmological z, and the
        flux is divided by 1 + v / c. The IGM acts on a spectrum at the
        wavelengths it has in the cosmological frame, lam * (1 + v / c), so
        its transmission is interpolated linearly to those wavelengths.

        Args:
            cosmo (astropy.cosmology):
                astropy cosmology instance.
            z (np.ndarray of float):
                The redshift of each spectrum, with the shape of the leading
                axes of lnu.
            nthreads (int):
                The number of threads to use.
            out_dtype (np.dtype):
                Requested floating-point dtype for the flux array. If None
                the flux inherits the luminosity's dtype.
            z_range (tuple of float):
                The (lowest, highest) redshift the shared grid should hold.
                If None the range of z is used. With peculiar velocities
                these are observed redshifts (z_obs above), so the lowest
                can be below zero (but above -1).
            igm (IGMBase):
                The IGM model (a class or an instance), or None for no IGM
                absorption.
            emitter (Galaxy/Stars/BlackHoles):
                The emitter of the spectra, which the IGM looks for its
                parameters on before falling back to its own.
            peculiar_velocity (unyt_quantity/unyt_array):
                The line of sight peculiar velocity in km/s (positive
                receding), either one for every spectrum or one for each
                (with the shape of z). None for no velocity.

        Returns:
            fnu (unyt_array)
                Spectral flux density in the observer frame, shape
                (..., obslam.size).

        Raises:
            InconsistentArguments
                If the redshifts don't match the spectra, aren't all
                positive and finite, or fall outside z_range, if the
                peculiar velocities don't match the redshifts or aren't all
                finite and above -c, or if the spectra already include
                particle velocity shifts (vel_shift=True).
        """
        # We need one redshift per spectrum
        z = np.asarray(z)
        if self._lnu.ndim < 2 or z.shape != self._lnu.shape[:-1]:
            raise exceptions.InconsistentArguments(
                "An array of redshifts needs one redshift per spectrum "
                f"(got redshifts with shape {z.shape} for spectra with "
                f"shape {self._lnu.shape})."
            )

        # Zero is at 10 pc (see get_fnu0) and can't be mixed with distances
        z_min = z.min()
        z_max = z.max()
        if not (z_min > 0 and np.isfinite(z_max)):
            raise exceptions.InconsistentArguments(
                "An array of redshifts must be finite and greater than 0."
            )

        # Get the Doppler factor and the observed redshift of each spectrum
        vel_shifts = None
        if peculiar_velocity is not None:
            # Particle velocity shifts already include any bulk motion
            if self.vel_shifted:
                raise exceptions.InconsistentArguments(
                    "Can't apply a peculiar_velocity to spectra generated "
                    "with vel_shift=True; the velocities would be applied "
                    "twice."
                )

            # We need one velocity for all the spectra or one for each
            velocity = peculiar_velocity.ndview
            if velocity.ndim != 0 and velocity.shape != z.shape:
                raise exceptions.InconsistentArguments(
                    "An array of peculiar velocities needs one velocity per "
                    f"redshift (got velocities with shape {velocity.shape} "
                    f"for redshifts with shape {z.shape})."
                )

            # Get v / c (get_fnu's accepts decorator ensures km / s)
            vel_shifts = np.empty(z.size, dtype=np.float64)
            np.divide(
                velocity.reshape(-1),
                float(c.value) * get_attr_unit_conversion(c.units, km / s),
                out=vel_shifts,
            )

            # Get the observed redshifts, z + (1 + z) v / c, which is
            # exactly z for no velocity
            z_obs = np.add(z.reshape(-1), 1.0, dtype=np.float64)
            z_obs *= vel_shifts
            z_obs += z.reshape(-1)

            # Turn v / c into the Doppler factors in place
            vel_shifts += 1.0

            # The shared grid has to hold the observed redshifts
            z_min = z_obs.min()
            z_max = z_obs.max()
            if not (vel_shifts.min() > 0 and np.isfinite(z_max)):
                raise exceptions.InconsistentArguments(
                    "Peculiar velocities must be finite and greater than -c."
                )

        # Get the redshift range the shared grid covers
        if z_range is None:
            z_range = (z_min, z_max)
        elif not (z_range[0] <= z_min and z_max <= z_range[1]):
            raise exceptions.InconsistentArguments(
                f"The redshifts ({z_min} -> {z_max}) fall outside z_range "
                f"({z_range[0]} -> {z_range[1]})."
            )

        # Store the redshifts for later use (as for a single redshift these
        # are the observed ones if there are peculiar velocities)
        self.redshift = z if vel_shifts is None else z_obs.reshape(z.shape)

        # Resolve the output dtype (inherit the luminosity dtype by default)
        fnu_dtype = (
            self._lnu.dtype if out_dtype is None else np.dtype(out_dtype)
        )

        # Derive the shared observed wavelengths and their frequencies
        # (stored with the dtypes of their rest frame counterparts)
        self._obslam = get_shared_observed_lam(self._lam, *z_range).astype(
            self._lam.dtype, copy=False
        )
        obsnu = np.empty(self._obslam.shape, dtype=self._nu.dtype)
        np.divide(Sed._c_lam_nu, self._obslam, out=obsnu)
        self._obsnu = obsnu

        # Get the wavelength shift of each spectrum
        shifts = np.add(z.reshape(-1), 1.0, dtype=np.float64)

        # Get the luminosity to flux factor of each spectrum, converting
        # the distances in place
        dist = get_luminosity_distance(cosmo, z)
        factors = dist.ndview.reshape(-1)
        np.multiply(factors, factors, out=factors)
        np.divide(shifts, factors, out=factors)
        factors *= get_attr_unit_conversion(
            self.__class__.__dict__["lnu"].unit,
            self.__class__.__dict__["fnu"].unit * cm**2,
        ) / (4 * np.pi * get_attr_unit_conversion(dist.units, cm) ** 2)

        # A peculiar velocity moves the spectrum to its observed redshift
        # with the distance at the cosmological one, leaving 1 / (1 + v / c)
        # in the flux (as for a single redshift)
        if vel_shifts is not None:
            factors /= vel_shifts
            np.add(z_obs, 1.0, out=shifts)

        # Get the flux buffer, reusing it if it already fits
        fnu_shape = self._lnu.shape[:-1] + self._obslam.shape
        if (
            self._fnu is None
            or self._fnu.shape != fnu_shape
            or self._fnu.dtype != fnu_dtype
        ):
            self._fnu = np.empty(fnu_shape, dtype=fnu_dtype)

        # Get the spectra and fluxes as rows and the bin edges of both grids
        lnu = self._lnu.reshape(-1, self._lam.size)
        fnu = self._fnu.reshape(-1, self._obslam.size)
        src_inv_edges = get_inverse_lam_bin_edges(self._lam)
        tgt_inv_edges = get_inverse_lam_bin_edges(self._obslam)
        nrows = lnu.shape[0]

        # Without an IGM every spectrum is done in one call. With one the
        # transmissions are computed a block of spectra at a time, so we
        # never hold a transmission for every element of the spectra
        block = nrows
        src_lam = None
        if igm is not None:
            block = 256

            # The IGM acts at the wavelengths the spectra have in the
            # cosmological frame, which a peculiar velocity moves off the
            # rest frame wavelengths the transmissions are computed at
            if vel_shifts is not None:
                src_lam = np.asarray(self._lam, dtype=np.float64)

            # Support both class references and instantiated objects
            if callable(igm):
                igm = igm()

            # Without tables each transmission is computed from scratch
            if getattr(igm, "_tables", None) is None:
                warn(
                    f"{igm!r} is not tabulated, so the transmission of each "
                    f"of the {nrows} spectra is computed exactly, which is "
                    "slow. Tabulate it on the rest frame wavelengths first "
                    "(e.g. igm.tabulate(sed.lam))."
                )

        # Loop over the blocks of spectra
        for start in range(0, nrows, block):
            stop = min(start + block, nrows)

            # Get the transmission of each spectrum in this block at its
            # own redshift, on the rest frame wavelengths
            transmission = None
            if igm is not None:
                transmission = igm.get_transmission_batch(
                    z.reshape(-1)[start:stop],
                    self.lam,
                    emitter,
                    nthreads=nthreads,
                )

            # Call the threaded C++ function to redshift, attenuate and
            # rebin each spectrum
            compute_fnu_per_row(
                lnu[start:stop],
                src_inv_edges,
                tgt_inv_edges,
                shifts[start:stop],
                factors[start:stop],
                nthreads,
                fnu[start:stop],
                fnu_dtype,
                transmission,
                src_lam,
                vel_shifts[start:stop] if src_lam is not None else None,
            )

        # Return the fnu with units, without making a copy
        return self.fnu

    @accepts(peculiar_velocity=km / s)
    @timed("Sed.get_fnu")
    def get_fnu(
        self,
        cosmo,
        z,
        igm=None,
        nthreads=1,
        out_dtype=None,
        peculiar_velocity=None,
        emitter=None,
        z_range=None,
    ):
        """Calculate the observed frame spectral energy distribution.

        This will also populate the observed wavelength and frequency arrays
        with the observer frame values.

        If an array of redshifts is passed (one per spectrum) every spectrum
        is rebinned onto one shared observed wavelength grid, so obslam and
        obsnu stay one dimensional and fnu has shape (..., obslam.size)
        rather than the shape of lnu. The grid follows the resolving power
        of the rest frame grid over the redshift range (see
        synthesizer.emissions.utils.get_shared_observed_lam). The rebin
        treats each sample as the average over a bin whose edges lie midway
        to its neighbours in frequency, and conserves the trapezium rule
        integral of each spectrum over frequency. An array of equal
        redshifts therefore does not exactly reproduce the result for a
        single redshift: sharp features (e.g. emission lines stored in one
        element) are spread over up to two elements. An IGM model attenuates
        each spectrum with the transmission at its own redshift before the
        rebin. This needs a transmission per spectrum, so the model should
        be tabulated on the rest frame wavelengths first (see
        IGMBase.tabulate, whose dz sets the accuracy); an untabulated model
        warns and computes each transmission exactly, which is much slower.

        A line of sight peculiar velocity v (positive = receding from the
        observer, in the frame the redshift is cosmological in) is a
        Doppler shift on top of the cosmological redshift, using the first
        order factor 1 + v / c. The observed wavelengths become
        lam * (1 + z)(1 + v / c) and the observed frequencies
        nu / ((1 + z)(1 + v / c)), with redshift set to this z_obs. The
        luminosity distance and the IGM are evaluated at the cosmological z
        (the IGM at the wavelengths the light has there,
        lam * (1 + v / c)). The flux density is divided by 1 + v / c, so
        the flux integrated over observed frequency falls by
        (1 + v / c)^2; no other beaming or relativistic term is applied.
        With an array of redshifts the velocity can be one for every
        spectrum or one for each, and is applied in the same rebin; z_range
        must then hold the observed redshifts z_obs, which the velocities
        move slightly outside the range of z. An array of velocities needs
        an array of redshifts.

        NOTE: if a redshift of 0 is passed the flux return will be calculated
        assuming a distance of 10 pc omitting IGM (and any peculiar velocity)
        since at this distance IGM contribution makes no sense.

        Args:
            cosmo (astropy.cosmology):
                astropy cosmology instance.
            z (float/np.ndarray of float):
                The cosmological redshift of the spectra (sets luminosity
                distance and IGM). Either a single redshift or one for each
                spectrum (matching the leading axes of lnu), which must all
                be greater than 0.
            igm (igm):
                The IGM class. e.g. `synthesizer.igm.Inoue14`.
                Defaults to None.
            nthreads (int):
                The number of threads to use for the bulk flux conversion.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the flux array. If None
                the flux inherits the luminosity's dtype.
            peculiar_velocity (unyt_quantity/unyt_array):
                Line-of-sight peculiar velocity (positive = receding). Shifts
                the spectrum to z_obs with 1 + z_obs = (1 + z)(1 + v / c);
                distance and IGM stay at z. With an array of redshifts this
                can also be one velocity for each spectrum (with the shape
                of z). Defaults to None (no shift).
            emitter (Galaxy/Stars/BlackHoles, optional):
                The emitter of the spectra. The IGM looks for its parameters
                on this before falling back to its own. Defaults to None.
            z_range (tuple of float, optional):
                The (lowest, highest) redshift the shared observed wavelength
                grid should hold, for an array of redshifts only. Calls with
                the same z_range (and rest frame wavelengths) share the same
                observed wavelengths. Defaults to the range of z (of z_obs
                with a peculiar velocity, which can be below zero for a
                nearby approaching source).

        Returns:
            fnu (ndarray)
                Spectral flux density in the observer frame.

        Raises:
            InconsistentArguments
                If a peculiar_velocity is passed for spectra that already
                include particle velocity shifts (vel_shift=True), if an
                array of redshifts doesn't match the spectra, isn't all
                positive or falls outside z_range, if z_range is passed
                with a single redshift, or if an array of peculiar
                velocities doesn't match an array of redshifts.
        """
        # With one redshift per spectrum everything is rebinned onto a
        # shared observed wavelength grid
        if np.ndim(z) != 0:
            return self._get_fnu_per_row(
                cosmo,
                z,
                nthreads,
                out_dtype,
                z_range,
                igm,
                emitter,
                peculiar_velocity,
            )

        # One velocity per spectrum needs the shared grid too, which only
        # an array of redshifts gives
        if np.ndim(peculiar_velocity) != 0:
            raise exceptions.InconsistentArguments(
                "An array of peculiar velocities needs an array of "
                "redshifts (one per spectrum)."
            )

        # A single redshift has no need of a shared grid
        if z_range is not None:
            raise exceptions.InconsistentArguments(
                "z_range can only be used with an array of redshifts."
            )

        # Store the redshift for later use
        self.redshift = z

        # If we have a redshift of 0 then the below will break since the
        # distance will be 0. Instead call get_fnu0 to get the flux at 10 pc
        if self.redshift == 0:
            return self.get_fnu0(out_dtype=out_dtype)

        # Resolve the output dtype (inherit the luminosity dtype by default)
        fnu_dtype = (
            self._lnu.dtype if out_dtype is None else np.dtype(out_dtype)
        )

        # Peculiar velocity shifts the spectrum to z_obs without moving the
        # source; z_obs == z when no velocity is given.
        z_obs = float(z)
        if peculiar_velocity is not None:
            # Particle velocity shifts already include any bulk motion
            if self.vel_shifted:
                raise exceptions.InconsistentArguments(
                    "Can't apply a peculiar_velocity to spectra generated "
                    "with vel_shift=True; include any bulk motion in the "
                    "particle velocities instead."
                )
            beta = float(peculiar_velocity.value) / c.to_value(km / s)
            z_obs = (1.0 + z_obs) * (1.0 + beta) - 1.0

        # The observer frame arrays are at z_obs (e.g. for resampling)
        self.redshift = z_obs

        # NOTE: get_fnu0 shares the rest frame arrays, which compute_fnu
        # would overwrite, so those need fresh buffers too.
        if (
            self._obslam is None
            or self._obslam.shape != self._lam.shape
            or np.shares_memory(self._obslam, self._lam)
        ):
            self._obslam = np.empty_like(self._lam)
        if (
            self._obsnu is None
            or self._obsnu.shape != self._nu.shape
            or np.shares_memory(self._obsnu, self._nu)
        ):
            self._obsnu = np.empty_like(self._nu)

        # Calculate the observed wavelength and frequency
        one_plus_z = 1.0 + z_obs
        # d_L is set by the cosmological z, rescaled to the observed frame
        # (factor 1 when there is no peculiar velocity).
        luminosity_distance_cm = get_luminosity_distance(cosmo, z).to_value(cm)
        luminosity_distance_cm *= one_plus_z / (1.0 + float(z))
        conversion = (
            get_attr_unit_conversion(
                self.__class__.__dict__["lnu"].unit,
                self.__class__.__dict__["fnu"].unit * cm**2,
            )
            * one_plus_z
            / (4 * np.pi * luminosity_distance_cm**2)
        )

        # Call the threaded C++ function to compute fnu
        compute_fnu(
            self._lnu,
            self._lam,
            self._nu,
            one_plus_z,
            conversion,
            nthreads,
            ensure_array_buffer(self, "_fnu", self._lnu, dtype=fnu_dtype),
            self._obslam,
            self._obsnu,
            fnu_dtype,
        )

        # If we are applying an IGM model apply it
        if igm is not None:
            obslam = self.obslam

            # Support bot class references and instantiated objects
            if callable(igm):
                self._fnu *= igm().get_transmission(z, obslam, emitter)
            else:
                self._fnu *= igm.get_transmission(z, obslam, emitter)

        # Return the fnu with units, without making a copy
        return self.fnu

    @timed("Sed.get_photo_lnu")
    def get_photo_lnu(
        self,
        filters,
        verbose=True,
        nthreads=1,
        integration_method="trapz",
        out_dtype=None,
    ):
        """Calculate broadband luminosities using a FilterCollection object.

        Args:
            filters (FilterCollection):
                A FilterCollection object.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.
            integration_method (str):
                The integration method used to calculate the luminosities over
                the filter profile. Options include "trapz" and "simps".
            out_dtype (np.dtype):
                Requested floating-point dtype for the returned photometry.

        Returns:
            (PhotometryCollection):
                Rest-frame broadband luminosities.
        """
        # Apply all filters in one batched integration call.
        bb_lums = filters.apply_filters(
            self._lnu,
            nu=self._nu,
            nthreads=nthreads,
            integration_method=integration_method,
            out_dtype=out_dtype,
        )

        # Create the photometry collection and store it in the object
        self.photo_lnu = PhotometryCollection(
            filters,
            photometry=unyt_array(
                bb_lums,
                self.__class__.__dict__["lnu"].unit,
                bypass_validation=True,
            ),
        )

        return self.photo_lnu

    @timed("Sed.get_photo_fnu")
    def get_photo_fnu(
        self,
        filters,
        verbose=True,
        nthreads=1,
        integration_method="trapz",
        out_dtype=None,
    ):
        """Calculate broadband fluxes using a FilterCollection object.

        Args:
            filters (FilterCollection):
                A FilterCollection object.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.
            integration_method (str):
                The integration method used to calculate the fluxes over the
                filter profile. Options include "trapz" and "simps".
            out_dtype (np.dtype):
                Requested floating-point dtype for the returned photometry.

        Returns:
            (PhotometryCollection):
                Fluxes in each filter in filters.
        """
        # Ensure fluxes actually exist
        if self._obslam is None or self._fnu is None:
            raise ValueError(
                (
                    "Fluxes not calculated, run `get_fnu` or "
                    "`get_fnu0` for observer frame or rest-frame "
                    "fluxes, respectively"
                )
            )

        # Apply all filters in one batched integration call.
        bb_fluxes = filters.apply_filters(
            self._fnu,
            nu=self._obsnu,
            nthreads=nthreads,
            integration_method=integration_method,
            out_dtype=out_dtype,
        )

        # Create the photometry collection and store it in the object
        self.photo_fnu = PhotometryCollection(
            filters,
            photometry=unyt_array(
                bb_fluxes,
                self.__class__.__dict__["fnu"].unit,
                bypass_validation=True,
            ),
        )

        return self.photo_fnu

    def measure_colour(self, f1, f2):
        """Measure a broadband colour.

        Args:
            f1 (str):
                The blue filter code.
            f2 (str):
                The red filter code.

        Returns:
            (float):
                The broadband colour.
        """
        # Ensure fluxes exist
        if not bool(self.photo_fnu):
            raise ValueError(
                (
                    "Broadband fluxes not yet calculated, "
                    "run `get_photo_fnu` with a "
                    "FilterCollection"
                )
            )

        return 2.5 * np.log10(self.photo_fnu[f2] / self.photo_fnu[f1])

    @accepts(feature=angstrom, blue=angstrom, red=angstrom)
    def measure_index(self, feature, blue, red):
        """Measure an absorption feature index.

        Args:
            feature (tuple):
                Absorption feature window.
            blue (tuple):
                Blue continuum window for fitting.
            red (tuple):
                Red continuum window for fitting.

        Returns:
            index (float):
               Absorption feature index in units of wavelength
        """
        # self.lnu = np.array([self.lnu, self.lnu*2])

        # Measure the red and blue windows
        lnu_blue = self.measure_window_lnu(blue)
        lnu_red = self.measure_window_lnu(red)

        # Define the wavelength grid over the feature
        transmission = (self.lam > feature[0]) & (self.lam < feature[1])
        feature_lam = self.lam[transmission]

        # Extract mean values
        mean_blue = np.mean(blue)
        mean_red = np.mean(red)

        # Handle different spectra shapes
        if self.ndim >= 2:
            # Multiple spectra case

            # Perform polyfit for the continuum fit for all spectra
            continuum_fits = np.polyfit(
                [mean_blue, mean_red], [lnu_blue, lnu_red], 1
            )
            # Use the continuum fit to define the continuum for all spectra
            continuum = (
                np.column_stack(
                    continuum_fits[0]
                    * feature_lam.to(get_quantity_unit(self, "lam")).value[
                        :, np.newaxis
                    ]
                )
                + continuum_fits[1][:, np.newaxis]
            ) * get_quantity_unit(self, "lnu")

            # Define the continuum subtracted spectrum for all SEDs
            feature_lum = self.lnu[:, transmission]
            feature_lum_continuum_subtracted = (
                -(feature_lum - continuum) / continuum
            )

            # Measure index for all SEDs
            index = trapezoid(
                feature_lum_continuum_subtracted, x=feature_lam, axis=1
            )

        else:
            # Single spectra case

            # Perform polyfit for the continuum fit
            continuum_fit = np.polyfit(
                [mean_blue, mean_red], [lnu_blue, lnu_red], 1
            )

            # Use the continuum fit to define the continuum
            continuum = (
                (
                    continuum_fit[0]
                    * feature_lam.to(get_quantity_unit(self, "lam")).value
                )
                + continuum_fit[1]
            ) * get_quantity_unit(self, "lnu")

            # Define the continuum subtracted spectrum
            feature_lum = self.lnu[transmission]
            feature_lum_continuum_subtracted = (
                -(feature_lum - continuum) / continuum
            )

            # Measure index
            index = trapezoid(feature_lum_continuum_subtracted, x=feature_lam)

        return index

    def cast(self, dtype):
        """Cast the spectra arrays to a new floating-point dtype in place.

        Only the luminosity and flux arrays are cast; the wavelength and
        frequency grids keep their existing dtype. Arrays already at the
        requested dtype are left untouched.

        Args:
            dtype (np.dtype/type):
                The dtype to cast to.

        Returns:
            Sed:
                This Sed (to allow chaining).
        """
        dtype = np.dtype(dtype)
        if self._lnu is not None and self._lnu.dtype != dtype:
            self._lnu = self._lnu.astype(dtype)
        if self._fnu is not None and self._fnu.dtype != dtype:
            self._fnu = self._fnu.astype(dtype)
        return self

    @timed("Sed.get_resampled_sed")
    def get_resampled_sed(self, resample_factor=None, new_lam=None):
        """Resample the spectra onto a new set of wavelength points.

        This resampling can either be done by an integer number of wavelength
        elements per original wavelength element (i.e. up sampling),
        or by providing a new wavelength grid to resample on to.

        Args:
            resample_factor (int):
                The number of additional wavelength elements to
                resample to.
            new_lam (np.ndarray of float):
                The rest frame wavelength array to resample onto. To resample
                onto observer frame wavelengths use
                get_resampled_observed_sed instead.

        Returns:
            Sed
                A new Sed with the rebinned rest frame spectra.

        Raises:
            InconsistentArgument
                Either resample factor or new_lam must be supplied. If neither
                or both are passed an error is raised. Also raised if the
                fluxes are on a shared observed grid (one redshift per
                spectrum).
        """
        # Ensure we have what we need
        if resample_factor is None and new_lam is None:
            raise exceptions.InconsistentArguments(
                "Either resample_factor or new_lam must be specified"
            )

        # Both arguments are unecessary, tell the user what we will do
        if resample_factor is not None and new_lam is not None:
            warn("Got resample_factor and new_lam, ignoring resample_factor")

        # Resample the wavelength array
        if new_lam is None:
            new_lam = rebin_1d(self.lam, resample_factor, func=np.mean)

        # Evaluate the function at the desired wavelengths
        new_spectra = spectres(
            new_lam,
            self._lam,
            self._lnu,
            fill=0,
            verbose=False,
        )

        # Instantiate the new Sed (spectres always returns float64, so
        # restore the input precision)
        sed = Sed(
            new_lam,
            new_spectra.astype(self._lnu.dtype, copy=False)
            * get_quantity_unit(self, "lnu"),
        )
        sed.vel_shifted = self.vel_shifted

        # If self also has fnu we should resample those too and store the
        # shifted wavelengths and frequencies
        if self.fnu is not None:
            self._check_single_redshift("Resampling the observed spectra")
            sed.obslam = sed.lam * (1.0 + self.redshift)
            sed.obsnu = sed.nu / (1.0 + self.redshift)
            sed.fnu = spectres(
                sed._obslam,
                self._obslam,
                self._fnu,
                fill=0.0,
                verbose=False,
            ).astype(self._fnu.dtype, copy=False) * get_quantity_unit(
                self,
                "fnu",
            )
            sed.redshift = self.redshift

        # Clean up nans, we shouldn't get them but they do appear sometimes...
        sed._lnu = np.nan_to_num(sed._lnu)
        sed._fnu = np.nan_to_num(sed._fnu)
        sed._lam = np.nan_to_num(sed._lam)
        sed._nu = np.nan_to_num(sed._nu)
        sed._obslam = np.nan_to_num(sed._obslam)
        sed._obsnu = np.nan_to_num(sed._obsnu)

        # The resampler computes in float64 for flux conservation accuracy;
        # cast the result back so the resampled Sed keeps the source dtype.
        sed.cast(self._lnu.dtype)

        return sed

    @timed("Sed.get_resampled_observed_sed")
    def get_resampled_observed_sed(self, new_observed_lam):
        """Resample the spectra onto a new set of observer frame wavelengths.

        The fluxes are resampled directly onto new_observed_lam, so the
        observer frame wavelengths of the result are exactly
        new_observed_lam. The luminosities are resampled onto the matching
        rest frame wavelengths, new_observed_lam / (1 + redshift).

        Args:
            new_observed_lam (unyt_array of float):
                The observer frame wavelength array to resample onto.

        Returns:
            Sed
                A new Sed with the resampled spectra.

        Raises:
            MissingSpectraType
                If the observer frame fluxes have not been computed.
            InconsistentArguments
                If the fluxes are on a shared observed grid (one redshift
                per spectrum).
        """
        # We can only resample in the observer frame if we have fluxes
        if self.fnu is None:
            raise exceptions.MissingSpectraType(
                "Observer frame resampling needs fluxes, call get_fnu first."
            )

        # The rest frame wavelengths are found with a single redshift
        self._check_single_redshift("Observer frame resampling")

        # Resample the fluxes directly onto the observer frame wavelengths
        # (spectres always returns float64, so restore the input precision)
        fnu = spectres(
            new_observed_lam,
            self._obslam,
            self._fnu,
            fill=0.0,
            verbose=False,
        ).astype(self._fnu.dtype, copy=False)

        # Resample the luminosities onto the matching rest frame wavelengths
        lnu = spectres(
            new_observed_lam / (1.0 + self.redshift),
            self._lam,
            self._lnu,
            fill=0.0,
            verbose=False,
        ).astype(self._lnu.dtype, copy=False)

        # Clean up nans in the fluxes, we shouldn't get them but they do
        # appear sometimes. The luminosities are left as they are so unknown
        # (NaN) luminosities from from_observed stay unknown.
        np.nan_to_num(fnu, copy=False)

        # Build the new Sed from the observer frame spectra
        sed = Sed.from_observed(
            new_observed_lam,
            fnu * get_quantity_unit(self, "fnu"),
            self.redshift,
            rest_frame_lnu=lnu * get_quantity_unit(self, "lnu"),
        )
        sed.vel_shifted = self.vel_shifted

        return sed

    @deprecated(
        "is deprecated and will be removed in version 1.4.0. "
        "Use instrument.apply_lam_array_fnu(sed) (observer frame) or "
        "instrument.apply_lam_array_lnu(sed) (rest frame) instead."
    )
    def apply_instrument_lams(self, instrument, nthreads=1):
        """Apply an instrument to the spectra.

        Deprecated alias for instrument.apply_lam_array_fnu, which treats the
        instrument wavelengths as observer frame wavelengths.

        Args:
            instrument (Instrument):
                An instance of the Instrument class.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.

        Returns:
            Sed
                A new Sed with the instrument applied.
        """
        # Ensure the instrument can actually do spectroscopy
        if not instrument.can_do_spectroscopy:
            raise exceptions.InconsistentArguments(
                f"{instrument.label} Instrument cannot do spectroscopy"
            )

        # Defer to the instrument's observer frame resampling
        return instrument.apply_lam_array_fnu(self, nthreads=nthreads)

    @timed("Sed.apply_attenuation")
    def apply_attenuation(
        self,
        tau_v=None,
        dust_curve=None,
        mask=None,
        nthreads=1,
        **dust_curve_kwargs,
    ):
        """Apply attenuation to spectra.

        Args:
            tau_v (float/np.ndarray of float):
                The V-band optical depth for every star particle. Optional for
                attenuation laws that do not require it.
            dust_curve (synthesizer.emission_models.attenuation.*):
                An instance of one of the dust attenuation models. (defined in
                synthesizer/emission_models.attenuation.py)
            mask (array-like, bool):
                A mask array with an entry for each spectra. Masked out
                spectra will be ignored when applying the attenuation. Only
                applicable for Sed's holding an (N, Nlam) array.
            nthreads (int):
                The number of threads to use for compatible array kernels.
            dust_curve_kwargs (dict):
                A dictionary of extra parameters set at runtime on the
                attenuation model.

        Returns:
            Sed
                A new Sed containing the rest frame spectra of self attenuated
                by the transmission defined from tau_v and the dust curve.
        """
        # Avoid cyclic imports.
        from synthesizer.emission_models.transformers.dust_attenuation import (
            AttenuationLaw,
        )
        from synthesizer.emission_models.utils import (
            check_per_particle_params,
        )

        # Ensure we have a dust curve
        if dust_curve is None:
            raise exceptions.MissingArgument("dust_curve must be provided")

        # Ensure we have tau_v if the dust curve requires it
        if tau_v is None and "tau_v" in getattr(
            dust_curve, "_required_params", ()
        ):
            raise exceptions.MissingArgument(
                "tau_v is required by the selected attenuation law: "
                f"{dust_curve.__class__.__name__}"
            )

        # Ensure the mask is compatible with the spectra
        if mask is not None:
            if self._lnu.ndim < 2:
                raise exceptions.InconsistentArguments(
                    "Masks are only applicable for Seds containing "
                    "multiple spectra"
                )
            if self._lnu.shape[: mask.ndim] != mask.shape:
                raise exceptions.InconsistentArguments(
                    "Mask and spectra are incompatible shapes "
                    f"({mask.shape}, {self._lnu.shape})"
                )

        # If tau_v is an array it needs to match the spectra shape, note
        # that we need a special case here because unyt_quantity resolves
        # to true in isinstance checks despite being a scalar quantity
        if isinstance(tau_v, np.ndarray) and not isinstance(
            tau_v, unyt_quantity
        ):
            if self._lnu.ndim < 2:
                raise exceptions.InconsistentArguments(
                    "Arrays of tau_v values are only applicable for Seds"
                    " containing multiple spectra"
                )
            if self._lnu.shape[0] != tau_v.size:
                raise exceptions.InconsistentArguments(
                    "tau_v and spectra are incompatible shapes "
                    f"({tau_v.shape}, {self._lnu.shape})"
                )

        # Likewise dust curve parameters holding one value per particle need
        # one row per particle
        per_particle = check_per_particle_params(
            dust_curve_kwargs,
            self._lnu.shape[0] if self._lnu.ndim > 1 else None,
            "the Sed",
        )

        # Get the unit without making a copy
        units = get_quantity_unit(self, "lnu")

        # For the standard AttenuationLaw-style implementations with per-row
        # tau_v we can avoid materialising a full 2D transmission array and
        # instead use the separable attenuation kernel directly.
        # This is the main new fast path: one tau_v per spectrum row plus the
        # stock AttenuationLaw transmission formula means we can keep the work
        # separable as tau_v[row] * tau_x_v[lam].
        if (
            self._lnu.ndim == 2
            and isinstance(tau_v, np.ndarray)
            and tau_v.ndim == 1
            and tau_v.shape[0] == self._lnu.shape[0]
            and type(dust_curve).get_transmission
            is AttenuationLaw.get_transmission
            # NOTE: a dust curve parameter with one value per particle gives
            # every particle its own curve, which the separable kernel can't
            # take, so these fall back to the full (nparticles, nlam)
            # transmission below (slower, and with more memory)
            and len(per_particle) == 0
        ):
            # Ask the dust law for just the wavelength part of the attenuation
            # so the kernel can combine it with tau_v on the fly. The curve is
            # evaluated at the spectra dtype (with overflow trapped) so the
            # attenuation arrays are born at the right precision.
            spec_dtype = self._lnu.dtype
            tau_x_v = evaluate_dust_curve_at_dtype(
                dust_curve.get_extinction_curve,
                spec_dtype,
                self.lam,
                **dust_curve_kwargs,
            )
            if isinstance(tau_v, np.ndarray) and tau_v.dtype != spec_dtype:
                tau_v = tau_v.astype(spec_dtype, copy=False)
            # The kernel both attenuates and respects the optional row mask, so
            # we avoid ever materialising the full transmission matrix.
            out = apply_separable_attenuation_2d(
                self._lnu,
                tau_v,
                tau_x_v,
                mask,
                nthreads,
            )
            return Sed(
                self.lam,
                lnu=get_array_quantity_view(out, units),
            )

        # Compute the transmission for the remaining generic cases. The curve
        # is evaluated at the spectra dtype (with overflow trapped) so the
        # potentially large transmission array is born at the right precision
        # rather than computed at float64 and downcast.
        transmission = evaluate_dust_curve_at_dtype(
            dust_curve.get_transmission,
            self._lnu.dtype,
            tau_v,
            self.lam,
            **dust_curve_kwargs,
        )

        # When attenuation reduces to a per-row transmission curve we can use
        # the dedicated 2D scaling kernel with mask support. This applies when
        # the 1D transmission matches the first array dimension (one factor per
        # row).
        if (
            self._lnu.ndim == 2
            and isinstance(transmission, np.ndarray)
            and transmission.ndim == 1
            and transmission.shape[0] == self._lnu.shape[0]
            and mask is not None
        ):
            # Here the transmission is really one factor per spectrum row, so
            # we reuse the same masked row-scaling kernel as Sed.scale.
            out = scale_spectra_2d(
                self._lnu,
                transmission,
                mask,
                None,
                nthreads,
            )
            return Sed(
                self.lam,
                lnu=get_array_quantity_view(out, units),
            )

        # If we don't have a row mask but the transmission is still wavelength-
        # only we can use the dedicated 1D scaling kernel instead
        if (
            self._lnu.ndim == 2
            and isinstance(transmission, np.ndarray)
            and transmission.ndim == 1
            and mask is None
        ):
            # This is the wavelength-only case: every row sees the same vector,
            # so the last-axis multiply kernel is the natural fit.
            out = multiply_array_by_vector_1d(
                self._lnu,
                transmission,
                nthreads,
            )
            return Sed(
                self.lam,
                lnu=get_array_quantity_view(out, units),
            )

        # If neither fast path applies we fall back to NumPy broadcasting.
        # We need a copy here so we don't modify the original
        out = np.copy(self._lnu)

        # Apply the transmission with or without a mask
        if mask is None:
            out *= transmission
        elif transmission.ndim > 1:
            # A full transmission matrix already lines up with the row mask, so
            # we can mask both arrays in parallel.
            out[mask] *= transmission[mask]
        else:
            # Otherwise the transmission is shared across rows and NumPy will
            # broadcast it over the masked subset.
            out[mask] *= transmission

        return Sed(
            self.lam,
            lnu=get_array_quantity_view(out, units),
        )

    @accepts(ionisation_energy=eV)
    def calculate_ionising_photon_production_rate(
        self, ionisation_energy=13.6 * eV, limit=100, nthreads=1
    ):
        """Calculate the ionising photon production rate.

        Args:
            ionisation_energy (unyt_array):
                The ionisation energy.
            limit (float/int):
                An upper bound on the number of subintervals
                used in the integration adaptive algorithm.
            nthreads (int):
                The number of threads to use for the integration. If -1 then
                all available threads are used.

        Returns:
            float:
                Ionising photon luminosity (s^-1).
        """
        # Calculate ionisation wavelength
        ionisation_wavelength = h * c / ionisation_energy

        ionisation_mask = self.lam < ionisation_wavelength

        # Define the integration arrays: the photon rate per unit wavelength,
        # Lnu * nu / (h * c). This is done in float64 on just the ionising
        # part of the spectra, since photon rates (~1e53 s^-1 and beyond)
        # exceed the float32 range. Note that boolean masking along the final
        # axis produces a Fortran-ordered result, so we explicitly restore C
        # order for the C extension.
        x = self._lam[ionisation_mask].astype(np.float64)
        factor = (
            (
                self.nu[ionisation_mask].astype(np.float64)
                * self.lnu.units
                / (h * c)
            )
            .to(1 / s / angstrom)
            .value
        )
        y = np.ascontiguousarray(
            self._lnu[..., ionisation_mask],
            dtype=np.float64,
        )
        y *= factor

        # Add a final data point at the ionising energy to ensure full
        # coverage.
        x0 = ionisation_wavelength.to(angstrom).value
        if len(y.shape) == 1:
            y0 = np.interp(x0, x, y)
            y = np.append(y, y0)
        else:
            y0 = np.apply_along_axis(
                lambda y_: np.interp(x0, x, y_), axis=-1, arr=y
            )
            y0 = np.expand_dims(y0, -1)
            y = np.append(y, y0, axis=-1)

        x = np.append(x, x0)

        ion_photon_prod_rate = (
            integrate_last_axis(x, y, nthreads=nthreads, out_dtype=np.float64)
            / s
        )

        return ion_photon_prod_rate

    @accepts(sigma_v=km / s)
    def doppler_broaden(self, sigma_v, inplace=False, mask=None):
        """Doppler broaden the spectra.

        Doppler broadens the spectra either in place or returning a new Sed.

        Args:
            sigma_v (unyt_array):
                The velocity dispersion to broaden the spectra by.
            inplace (bool):
                Flag for whether to modify self or return a new Sed.
            mask (array-like, bool):
                A mask for the spectra to broaden. This must match the shape of
                the lnu array excluding the wavelength axis. Unmasked spectra
                are left unchanged. Only applicable for Sed's holding multiple
                spectra.

        Returns:
            Sed:
                A new Sed containing the rest frame spectra of self broadened
                by the provided velocity dispersion. Only returned if
                in_place is False.
        """
        # The final axis is wavelength; every leading element is an independent
        # spectrum that can receive its own velocity dispersion and mask value.
        leading_shape = self._lnu.shape[:-1]
        if mask is not None:
            if self._lnu.ndim < 2:
                raise exceptions.InconsistentArguments(
                    "Masks are only applicable for Seds containing "
                    "multiple spectra"
                )
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != leading_shape:
                raise exceptions.InconsistentArguments(
                    "Mask and spectra are incompatible shapes "
                    f"({mask.shape}, {self._lnu.shape})"
                )

        # Convert wavelength grid to log-lambda space and regrid to uniform
        # log-lambda spacing for velocity-space convolution.
        x = np.log(self.lam)
        x_uniform = np.linspace(x.min(), x.max(), 100000)
        dx = x_uniform[1] - x_uniform[0]
        n_uniform = len(x_uniform)
        half = n_uniform // 2
        kernel_x = (np.arange(n_uniform) - half) * dx

        def get_kernel(this_sigma_v):
            """Get the log-lambda broadening kernel."""
            # Convert velocity sigma to log-lambda sigma. Delta x = ln(lambda)
            # gives Delta v = c * Delta x.
            sigma_x = (this_sigma_v / c).to_value("")
            kernel = np.exp(-(kernel_x**2) / (2 * sigma_x**2))
            kernel /= kernel.sum()
            return kernel

        # Flatten all non-wavelength dimensions so array-valued sigma_v can be
        # applied independently to each spectrum.
        lnu = np.array(self._lnu, copy=True)
        flat_lnu = lnu.reshape(-1, lnu.shape[-1])
        flat_mask = (
            np.ones(flat_lnu.shape[0], dtype=bool)
            if mask is None
            else mask.reshape(-1)
        )

        # Broadcast scalar sigma_v to all spectra, otherwise validate the array
        # shape against the spectra dimensions excluding wavelength.
        if getattr(sigma_v, "shape", ()) == ():
            flat_sigma_v = np.full(flat_lnu.shape[0], sigma_v) * sigma_v.units
        else:
            if sigma_v.shape != leading_shape:
                raise exceptions.InconsistentArguments(
                    "sigma_v and spectra are incompatible shapes "
                    f"({sigma_v.shape}, {self._lnu.shape})"
                )
            flat_sigma_v = sigma_v.reshape(-1)

        # The convolution kernel has constant width in velocity, so all spectra
        # are first sampled on the same uniform log(lambda) grid. Do this once
        # for the whole SED rather than once per spectrum.
        flat_lnu_uniform = spectres(
            x_uniform,
            x,
            flat_lnu,
            fill=0.0,
            verbose=False,
        )

        if getattr(sigma_v, "shape", ()) == ():
            # A scalar velocity dispersion uses one kernel for every selected
            # spectrum, so the convolution can also be vectorised.
            kernel = get_kernel(sigma_v)
            flat_lnu_uniform[flat_mask] = fftconvolve(
                flat_lnu_uniform[flat_mask],
                kernel[np.newaxis, :],
                axes=-1,
                mode="same",
            )
        else:
            # Array-valued velocity dispersions need a different kernel per
            # selected spectrum. The spectra are already on the uniform grid,
            # so this loop only performs the unavoidable per-spectrum
            # convolution.
            for ind in np.where(flat_mask)[0]:
                flat_lnu_uniform[ind] = fftconvolve(
                    flat_lnu_uniform[ind],
                    get_kernel(flat_sigma_v[ind]),
                    mode="same",
                )

        # Interpolate every broadened spectrum back to the original wavelength
        # grid in one call, then restore the original Sed layout.
        new_flat_lnu = spectres(
            x,
            x_uniform,
            flat_lnu_uniform,
            fill=0.0,
            verbose=False,
        )
        new_flat_lnu[~flat_mask] = flat_lnu[~flat_mask]

        # spectres always returns float64, so restore the input precision
        new_lnu = new_flat_lnu.astype(self._lnu.dtype, copy=False).reshape(
            self._lnu.shape,
        ) * get_quantity_unit(self, "lnu")

        # Return new Sed or modify in place
        if inplace:
            self.lnu = new_lnu
            return self
        else:
            return Sed(self.lam, new_lnu)

    @accepts(temperature=K, mu=amu)
    def thermally_broaden(
        self, temperature, mu=1.0 * amu, inplace=False, mask=None
    ):
        """Create a spectra including the thermal broadening.

        This simply calculates the velocity dispersion from the temperature
        and mean molecular weight.

        Args:
            temperature (unyt_array):
                The temperature to broaden the spectra by.
            mu (unyt_array):
                The mean molecular weight of the gas. By default assumed to be
                1 amu.
            inplace (bool):
                Flag for whether to modify self or return a new Sed.
            mask (array-like, bool):
                A mask for the spectra to broaden. This must match the shape of
                the lnu array excluding the wavelength axis. Unmasked spectra
                are left unchanged. Only applicable for Sed's holding multiple
                spectra.

        Returns:
            Sed:
                A new Sed containing the rest frame spectra of self
                broadened by the provided velocity dispersion. Only returned if
                inplace is False.
        """
        # Calculate the velocity dispersion
        sigma_v = np.sqrt(kb * temperature / mu)

        return self.doppler_broaden(sigma_v, inplace=inplace, mask=mask)

    def plot_spectra(self, **kwargs):
        """Plot the spectra.

        A wrapper for synthesizer.emissions.plot_spectra()
        """
        return plot_spectra(self, **kwargs)

    def plot_observed_spectra(self, **kwargs):
        """Plot the observed spectra.

        A wrapper for synthesizer.emissions.plot_observed_spectra()
        """
        return plot_observed_spectra(self, self.redshift, **kwargs)

    def plot_spectra_as_rainbow(self, **kwargs):
        """Plot the spectra as a rainbow.

        A wrapper for synthesizer.emissions.plot_spectra_as_rainbow()
        """
        return plot_spectra_as_rainbow(self, **kwargs)

    def plot_spectra_stack(
        self,
        nbin=100,
        fig=None,
        ax=None,
        show=False,
        order=None,
        quantity_to_plot="lnu",
        cmap="magma",
        vmin=None,
        vmax=None,
        xlimits=(),
    ):
        """Plot a stack of the top nbin spectra in a multi-spectra sed.

        This is only applicable for Sed object with ndim == 2. It will plot
        bin the top nbin spectra into nbin wavelength bins, populate a grid
        where x is the wavelength and each y row is one of the spectra, and
        then plot this grid as an image.

        This stack can optionally be ordered by their peak (from bluest
        peak to reddest peak), by their bolometric_luminosity (from dimmest to
        brightest), or by their luminosity at a specific wavelength (from
        dimmest to brightest). This is defined by the order keyword, "peak",
        "bolometric_luminosity", or a wavelength with units respectively.

        Args:
            nbin (int):
                The number of bins to use for the stacking.
            fig (matplotlib.pyplot.figure):
                The figure containing the axis. By default one is created in
                this function.
            ax (matplotlib.axes):
                The axis to plot the data on. By default one is created in
                this function.
            show (bool):
                Flag for whether to show the plot or just return the
                figure and axes.
            order (str/unyt_quantity):
                The order to stack the spectra by. Can be "peak",
                "bolometric_luminosity", a wavelength with units, or None. By
                default the spectra will be plotted with the same order they
                have in the Sed object.
            quantity_to_plot (str):
                The sed property to plot. Can be "lnu", "luminosity" or
                "llam" for rest frame spectra or "fnu", "flam" or "flux"
                for observed spectra. Defaults to "lnu".
            cmap (str):
                The matplotlib colormap to use for the plot. Defaults to
                "magma".
            vmin (float):
                The minimum value for the color scale. If None, then we will
                use 3 orders of magnitude below the maximum value.
            vmax (float):
                The maximum value for the color scale. If None, then we will
                use the maximum value of the spectra.
            xlimits (tuple of unyt_quantity):
                The limits for the x axis. If None, then we will use the
                minimum and maximum wavelength of the spectra.

        Returns:
            tuple:
                fig (matplotlib.pyplot.figure):
                    The matplotlib figure object for the plot.
                ax (matplotlib.axes):
                    The matplotlib axes object containing the plotted data.
        """
        # First ensure we have a valid Sed object to work with
        if self.ndim != 2:
            raise exceptions.InconsistentArguments(
                "This Sed object does not contain multiple spectra and thus "
                "cannot be stacked. Please use a Sed object with ndim > 1."
            )

        # Are we plotting in the rest_frame?
        rest_frame = quantity_to_plot in ("lnu", "llam", "luminosity")

        # If we aren't doing rest frame... check we actually have the
        # observed spectra
        if not rest_frame and self.fnu is None:
            raise exceptions.InconsistentArguments(
                "This Sed object does not contain observed spectra and thus "
                "cannot be stacked. Please use a Sed object with fnu."
            )

        # Define the wavelength bins based on nbin
        if len(xlimits) == 0:
            xlimits = (self.lam.min(), self.lam.max())
        elif len(xlimits) != 2:
            raise exceptions.InconsistentArguments(
                "xlimits must be a tuple of length 2!"
            )
        if not isinstance(xlimits[0], unyt_quantity):
            raise exceptions.InconsistentArguments(
                "xlimits must be a tuple of unyt_quantity!"
            )
        if not isinstance(xlimits[1], unyt_quantity):
            raise exceptions.InconsistentArguments(
                "xlimits must be a tuple of unyt_quantity!"
            )
        new_lams = (
            np.logspace(
                np.log10(xlimits[0]),
                np.log10(xlimits[1]),
                nbin,
            )
            * xlimits[0].units
        )

        # Resample the spectra to the new wavelength grid
        low_res_sed = self.get_resampled_sed(new_lam=new_lams)

        # Get the order of the spectra to stack
        if order == "peak":
            # Get the peak and it's index for each spectra
            peak_inds = np.argmax(low_res_sed._lnu, axis=-1)
            peak_lams = low_res_sed.lam[peak_inds].value

            # Sort the spectra by peak wavelength
            order = np.argsort(peak_lams)

            # Limit to the top nbin spectra
            order = order[:nbin]

        elif order == "bolometric_luminosity":
            # Get the bolometric luminosity for each spectra
            bolometric_luminosity = low_res_sed.bolometric_luminosity.value

            # Sort the spectra by bolometric luminosity
            order = np.argsort(bolometric_luminosity)[::-1]

            # Limit to the top nbin spectra
            order = order[:nbin]

        elif isinstance(order, unyt_quantity):
            # Ensure the wavelength is within the spectra range
            if order < low_res_sed.lam.min() or order > low_res_sed.lam.max():
                raise exceptions.InconsistentArguments(
                    f"Requested wavelength ({order}) is outside the "
                    f"range of the spectra ({low_res_sed.lam.min()}, "
                    f"{low_res_sed.lam.max()})"
                )

            # Get the luminosity at the requested wavelength for each spectra
            lum_at_lam = low_res_sed.get_lnu_at_lam(order).value

            # Sort the spectra by luminosity at the requested wavelength
            order = np.argsort(lum_at_lam)[::-1]

            # Limit to the top nbin spectra
            order = order[:nbin]

        elif order is None:
            # If no order is provided just use the first nbin spectra
            order = np.arange(nbin)

        else:
            raise exceptions.InconsistentArguments(
                f"Unrecognised order ({order}). Options are 'peak', "
                "'bolometric_luminosity', or a wavelength with units."
            )

        # Get the spectra to plot
        spectra = getattr(low_res_sed, quantity_to_plot)

        # Set up the array that will hold the stacked spectra
        stacked_spectra = (
            np.zeros((nbin, nbin), dtype=spectra.dtype) * spectra.units
        )

        # Loop over the resampled spectra and populate the grid from bottom
        # to top
        for row, i in enumerate(order):
            # Ensure we aren't trying to extract a spectra that doesn't exist
            if i >= spectra.shape[0]:
                continue

            # Populate the grid with the spectra
            stacked_spectra[row, :] = spectra[i, :]

        # Define a sensible normalisation for the color scale if not provided
        if vmin is None:
            vmin = stacked_spectra.max() / 1000.0
        if vmax is None:
            vmax = stacked_spectra.max()

        # If we don't already have a figure, make one
        if fig is None:
            # Set up the figure
            fig = plt.figure(figsize=(3.5, 3.5))

        # If we don't already have an axis, make one
        if ax is None:
            # Create the axes
            ax = fig.add_subplot(111)

        # Plot the stacked spectra as a heatmap
        im = ax.pcolormesh(
            new_lams,
            np.arange(nbin),
            stacked_spectra,
            shading="auto",
            cmap=cmap,
            norm=LogNorm(vmin=vmin, vmax=vmax, clip=True),
        )

        # Set the x scale to log
        ax.set_xscale("log")

        # Parse the units for the labels and make them pretty
        x_units = self.lam.units.latex_repr
        y_units = spectra.units.latex_repr

        # Replace any \frac with a \ division
        pattern = r"\{(.*?)\}\{(.*?)\}"
        replacement = r"\1 \ / \ \2"
        x_units = re.sub(pattern, replacement, x_units).replace(r"\frac", "")
        y_units = re.sub(pattern, replacement, y_units).replace(r"\frac", "")

        # Label the x axis
        if rest_frame:
            ax.set_xlabel(r"$\lambda/[\mathrm{" + x_units + r"}]$")
        else:
            ax.set_xlabel(
                r"$\lambda_\mathrm{obs}/[\mathrm{" + x_units + r"}]$"
            )

        # Set the aspect ratio to be equal
        ax.set_aspect("auto")

        # Create a colorbar
        cbar = fig.colorbar(im, ax=ax)

        # Label the colorbar handling all possibilities
        if quantity_to_plot == "lnu":
            cbar.set_label(r"$L_{\nu}/[\mathrm{" + y_units + r"}]$")
        elif quantity_to_plot == "llam":
            cbar.set_label(r"$L_{\lambda}/[\mathrm{" + y_units + r"}]$")
        elif quantity_to_plot == "luminosity":
            cbar.set_label(r"$L/[\mathrm{" + y_units + r"}]$")
        elif quantity_to_plot == "fnu":
            cbar.set_label(r"$F_{\nu}/[\mathrm{" + y_units + r"}]$")
        elif quantity_to_plot == "flam":
            cbar.set_label(r"$F_{\lambda}/[\mathrm{" + y_units + r"}]$")
        else:
            cbar.set_label(r"$F/[\mathrm{" + y_units + r"}]$")

        # Are we showing the plot?
        if show:
            plt.show()

        return fig, ax


def plot_spectra(
    spectra,
    fig=None,
    ax=None,
    show=False,
    ylimits=(),
    xlimits=(),
    figsize=(3.5, 5),
    label=None,
    draw_legend=True,
    x_units=None,
    y_units=None,
    quantity_to_plot="lnu",
):
    """Plot a spectra or dictionary of spectra.

    Plots either a specific spectra or all spectra provided in a dictionary.
    The plotted "type" of spectra is defined by the quantity_to_plot keyword
    arrgument which defaults to "lnu".

    This is a generic plotting function to be used either directly or to be
    wrapped by helper methods through Synthesizer.

    Args:
        spectra (dict/Sed):
            The Sed objects from which to plot. This can either be a dictionary
            of Sed objects to plot multiple or a single Sed object to only plot
            one.
        fig (matplotlib.pyplot.figure):
            The figure containing the axis. By default one is created in this
            function.
        ax (matplotlib.axes):
            The axis to plot the data on. By default one is created in this
            function.
        show (bool):
            Flag for whether to show the plot or just return the
            figure and axes.
        ylimits (tuple):
            The limits to apply to the y axis. If not provided the limits
            will be calculated with the lower limit set to 1000 (100) times
            less than the peak of the spectrum for rest_frame (observed)
            spectra.
        xlimits (tuple):
            The limits to apply to the x axis. If not provided the optimal
            limits are found based on the ylimits.
        figsize (tuple):
            Tuple with size 2 defining the figure size.
        label (str):
            The label to give the spectra. Only applicable when Sed is a single
            spectra.
        draw_legend (bool):
            Whether to draw the legend.
        x_units (unyt.unit_object.Unit):
            The units of the x axis. This will be converted to a string
            and included in the axis label. By default the internal unit system
            is assumed unless this is passed.
        y_units (unyt.unit_object.Unit):
            The units of the y axis. This will be converted to a string
            and included in the axis label. By default the internal unit system
            is assumed unless this is passed.
        quantity_to_plot (str):
            The sed property to plot. Can be "lnu", "luminosity" or "llam"
            for rest frame spectra or "fnu", "flam" or "flux" for observed
            spectra. Defaults to "lnu".

    Returns:
        tuple:
            fig (matplotlib.pyplot.figure):
                The matplotlib figure object for the plot.
            ax (matplotlib.axes):
                The matplotlib axes object containing the plotted data.
    """
    # Check we have been given a valid quantity_to_plot
    if quantity_to_plot not in (
        "lnu",
        "llam",
        "luminosity",
        "fnu",
        "flam",
        "flux",
    ):
        raise exceptions.InconsistentArguments(
            f"{quantity_to_plot} is not a valid quantity_to_plot"
            "(can be 'fnu' or 'flam')"
        )

    # Are we plotting in the rest_frame?
    rest_frame = quantity_to_plot in ("lnu", "llam", "luminosity")

    # Make a singular Sed a dictionary for ease below
    if isinstance(spectra, Sed):
        spectra = {
            label if label is not None else "spectra": spectra,
        }

        # Don't draw a legend if not label given
        if label is None and draw_legend:
            draw_legend = False

    # If we don't already have a figure, make one
    if fig is None:
        # Set up the figure
        fig = plt.figure(figsize=figsize)

        # Define the axes geometry
        left = 0.15
        height = 0.6
        bottom = 0.1
        width = 0.8

        # Create the axes
        ax = fig.add_axes((left, bottom, width, height))

        # Set the scale to log log
        ax.loglog()

    # Loop over the dict we have been handed, we want to do this backwards
    # to ensure the most recent spectra are on top
    keys = list(spectra.keys())[::-1]
    seds = list(spectra.values())[::-1]
    for key, sed in zip(keys, seds):
        # Get the appropriate luminosity/flux and wavelengths
        if rest_frame:
            lam = sed.lam
        else:
            # Ensure we have fluxes
            if sed.fnu is None:
                raise exceptions.MissingSpectraType(
                    f"This Sed has no fluxes ({key})! Have you called "
                    "Sed.get_fnu()?"
                )

            # Ok everything is fine
            lam = sed.obslam

        plt_spectra = getattr(sed, quantity_to_plot)

        # Prettify the label if not latex
        if not any([c in key for c in ("$", "_")]):
            key = key.replace("_", " ").title()

        # Plot this spectra
        ax.plot(lam, plt_spectra, lw=1, alpha=0.8, label=key)

    # Do we not have y limtis?
    if len(ylimits) == 0:
        # Define initial xlimits
        ylimits = [np.inf, -np.inf]

        # Loop over spectra and get the total required limits
        for sed in spectra.values():
            # Get the maximum ignoring infinites
            okinds = np.logical_and(
                getattr(sed, quantity_to_plot) > 0,
                getattr(sed, quantity_to_plot) < np.inf,
            )
            if True not in okinds:
                continue
            max_val = np.nanmax(getattr(sed, quantity_to_plot)[okinds])

            # Derive the x limits
            y_up = 10 ** (np.log10(max_val) * 1.05)
            y_low = 10 ** (np.log10(max_val) - 5)

            # Update limits
            if y_low < ylimits[0]:
                ylimits[0] = y_low
            if y_up > ylimits[1]:
                ylimits[1] = y_up

    # Do we not have x limits?
    if len(xlimits) == 0:
        # Define initial xlimits
        xlimits = [np.inf, -np.inf]

        # Loop over spectra and get the total required limits
        for sed in spectra.values():
            # Derive the x limits from data above the ylimits
            plt_spectra = getattr(sed, quantity_to_plot)
            lam_mask = plt_spectra > ylimits[0]
            if rest_frame:
                lams_above = sed.lam[lam_mask]
            else:
                lams_above = sed.obslam[lam_mask]

            # Saftey skip if no values are above the limit
            if lams_above.size == 0:
                continue

            # Derive the x limits
            x_low = 10 ** (np.log10(np.min(lams_above)) * 0.9)
            x_up = 10 ** (np.log10(np.max(lams_above)) * 1.1)

            # Update limits
            if x_low < xlimits[0]:
                xlimits[0] = x_low
            if x_up > xlimits[1]:
                xlimits[1] = x_up

    # Set the limits
    if not np.isnan(xlimits[0]) and not np.isnan(xlimits[1]):
        ax.set_xlim(*xlimits)
    if not np.isnan(ylimits[0]) and not np.isnan(ylimits[1]):
        ax.set_ylim(*ylimits)

    # Make the legend
    if draw_legend and any(ax.get_legend_handles_labels()[1]):
        ax.legend(fontsize=8, labelspacing=0.0)

    # Parse the units for the labels and make them pretty
    if x_units is None:
        x_units = lam.units.latex_repr
    else:
        x_units = str(x_units)
    if y_units is None:
        y_units = plt_spectra.units.latex_repr
    else:
        y_units = str(y_units)

    # Replace any \frac with a \ division
    pattern = r"\{(.*?)\}\{(.*?)\}"
    replacement = r"\1 \ / \ \2"
    x_units = re.sub(pattern, replacement, x_units).replace(r"\frac", "")
    y_units = re.sub(pattern, replacement, y_units).replace(r"\frac", "")

    # Label the x axis
    if rest_frame:
        ax.set_xlabel(r"$\lambda/[\mathrm{" + x_units + r"}]$")
    else:
        ax.set_xlabel(r"$\lambda_\mathrm{obs}/[\mathrm{" + x_units + r"}]$")

    # Label the y axis handling all possibilities
    if quantity_to_plot == "lnu":
        ax.set_ylabel(r"$L_{\nu}/[\mathrm{" + y_units + r"}]$")
    elif quantity_to_plot == "llam":
        ax.set_ylabel(r"$L_{\lambda}/[\mathrm{" + y_units + r"}]$")
    elif quantity_to_plot == "luminosity":
        ax.set_ylabel(r"$L/[\mathrm{" + y_units + r"}]$")
    elif quantity_to_plot == "fnu":
        ax.set_ylabel(r"$F_{\nu}/[\mathrm{" + y_units + r"}]$")
    elif quantity_to_plot == "flam":
        ax.set_ylabel(r"$F_{\lambda}/[\mathrm{" + y_units + r"}]$")
    else:
        ax.set_ylabel(r"$F/[\mathrm{" + y_units + r"}]$")

    # Are we showing?
    if show:
        plt.show()

    return fig, ax


def plot_observed_spectra(
    spectra,
    redshift,
    fig=None,
    ax=None,
    show=False,
    ylimits=(),
    xlimits=(),
    figsize=(3.5, 5),
    label=None,
    draw_legend=True,
    x_units=None,
    y_units=None,
    filters=None,
    quantity_to_plot="fnu",
):
    """Plot a spectra or dictionary of spectra.

    Plots either a specific observed spectra or all observed spectra
    provided in a dictionary.

    This function is a wrapper around plot_spectra.

    This is a generic plotting function to be used either directly or to be
    wrapped by helper methods through Synthesizer.

    Args:
        spectra (dict/Sed):
            The Sed objects from which to plot. This can either be a dictionary
            of Sed objects to plot multiple or a single Sed object to only plot
            one.
        redshift (float):
            The redshift of the observation.
        fig (matplotlib.pyplot.figure):
            The figure containing the axis. By default one is created in this
            function.
        ax (matplotlib.axes):
            The axis to plot the data on. By default one is created in this
            function.
        show (bool):
            Flag for whether to show the plot or just return the
            figure and axes.
        ylimits (tuple):
            The limits to apply to the y axis. If not provided the limits
            will be calculated with the lower limit set to 1000 (100) times
            less than the peak of the spectrum for rest_frame (observed)
            spectra.
        xlimits (tuple):
            The limits to apply to the x axis. If not provided the optimal
            limits are found based on the ylimits.
        figsize (tuple):
            Tuple with size 2 defining the figure size.
        label (str):
            The label to give the spectra. Only applicable when Sed is a single
            spectra.
        draw_legend (bool):
            Whether to draw the legend.
        x_units (unyt.unit_object.Unit):
            The units of the x axis. This will be converted to a string
            and included in the axis label. By default the internal unit system
            is assumed unless this is passed.
        y_units (unyt.unit_object.Unit):
            The units of the y axis. This will be converted to a string
            and included in the axis label. By default the internal unit system
            is assumed unless this is passed.
        filters (FilterCollection):
            If given then the photometry is computed and both the photometry
            and filter curves are plotted
        quantity_to_plot (str):
            The sed property to plot. Can be "fnu", "flam", or "flux".
            Defaults to "fnu".

    Returns:
        fig (matplotlib.pyplot.figure)
            The matplotlib figure object for the plot.
        ax (matplotlib.axes)
            The matplotlib axes object containing the plotted data.
    """
    # Check we have been given a valid quantity_to_plot
    if quantity_to_plot not in ("fnu", "flam"):
        raise exceptions.InconsistentArguments(
            f"{quantity_to_plot} is not a valid quantity_to_plot"
            "(can be 'fnu' or 'flam')"
        )

    # Get the observed spectra plot
    fig, ax = plot_spectra(
        spectra,
        fig=fig,
        ax=ax,
        show=False,
        ylimits=ylimits,
        xlimits=xlimits,
        figsize=figsize,
        label=label,
        draw_legend=draw_legend,
        x_units=x_units,
        y_units=y_units,
        quantity_to_plot=quantity_to_plot,
    )

    # Are we including photometry and filters?
    if filters is not None:
        # The filters are placed with a single redshift
        if redshift is None or np.ndim(redshift) != 0:
            raise exceptions.InconsistentArguments(
                "Filters can only be plotted for a single redshift."
            )

        # Add a filter axis
        filter_ax = ax.twinx()
        filter_ax.set_ylim(0, None)

        # PLot each filter curve
        for f in filters:
            filter_ax.plot(f.lam * (1 + redshift), f.t)

        # Make a singular Sed a dictionary for ease below
        if isinstance(spectra, Sed):
            spectra = {
                label if label is not None else "spectra": spectra,
            }

        # Loop over spectra plotting photometry and filter curves
        for sed in spectra.values():
            # Get the photometry
            sed.get_photo_fnu(filters)

            # Plot the photometry for each filter
            for f in filters:
                piv_lam = f.pivwv()
                ax.scatter(
                    piv_lam * (1 + redshift),
                    sed.photo_fnu[f.filter_code],
                    zorder=4,
                )

    if show:
        plt.show()

    return fig, ax


def plot_spectra_as_rainbow(
    sed,
    figsize=(5, 0.5),
    lam_min=3000,
    lam_max=8000,
    include_xaxis=True,
    logged=False,
    min_log_lnu=-2.0,
    use_fnu=False,
):
    """Create a plot of the spectrum as a rainbow.

    Arguments:
        sed (synthesizer.emissions.Sed):
            A synthesizer.emissions object.
        figsize (tuple):
            Fig-size tuple (width, height).
        lam_min (float):
            The min wavelength to plot in Angstroms.
        lam_max (float):
            The max wavelength to plot in Angstroms.
        include_xaxis (bool):
            Flag whther to include x-axis ticks and label.
        logged (bool):
            Flag whether to use logged luminosity.
        min_log_lnu (float):
            Minium luminosity to plot relative to the maximum.
        use_fnu (bool):
            Whether to plot fluxes or luminosities. If True
            fluxes are plotted, otherwise luminosities.

    Returns:
        fig (matplotlib.pyplot.figure)
            The matplotlib figure object for the plot.
        ax (matplotlib.axes)
            The matplotlib axes object containing the plotted data.
    """
    # Take sum of Seds if two dimensional
    sed = sed.sum()

    if use_fnu:
        # Define filter for spectra
        wavelength_indices = np.logical_and(
            sed._obslam < lam_max, sed._obslam > lam_min
        )
        lam = sed.obslam[wavelength_indices].to("nm").value
        spectra = sed._fnu[wavelength_indices]
    else:
        # define filter for spectra
        wavelength_indices = np.logical_and(
            sed._lam < lam_max, sed._lam > lam_min
        )
        lam = sed.lam[wavelength_indices].to("nm").value
        spectra = sed._lnu[wavelength_indices]

    # Normalise spectrum
    max_val = np.max(spectra)
    if max_val > 0:
        spectra /= max_val

    # If logged rescale to between 0 and 1 using min_log_lnu
    if logged:
        spectra = (np.log10(spectra) - min_log_lnu) / (-min_log_lnu)
        spectra[spectra < min_log_lnu] = 0

    # initialise figure
    fig = plt.figure(figsize=figsize)

    # Initialise axes
    if include_xaxis:
        ax = fig.add_axes((0, 0.3, 1, 1))
        ax.set_xlabel(r"$\lambda/\AA$")
    else:
        ax = fig.add_axes((0, 0.0, 1, 1))
        ax.set_xticks([])

    # Set background
    ax.set_facecolor("black")

    # Always turn off y-ticks
    ax.set_yticks([])

    # Get an array of colours
    colours = np.array(
        [
            wavelength_to_rgba(lam_, alpha=spectra_)
            for lam_, spectra_ in zip(lam, spectra)
        ]
    )

    # Expand dimensions to get an image array
    im = np.expand_dims(colours, axis=0)

    # Show image
    ax.imshow(im, aspect="auto", extent=(lam_min, lam_max, 0, 1))

    return fig, ax
