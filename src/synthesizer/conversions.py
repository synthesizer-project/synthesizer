"""A module containing functions for conversions.

This module contains helpful conversions for converting between different
observables. This mainly covers conversions between flux, luminosity and
magnitude systems.

Example usage:

    lum = flux_to_luminosity(flux, cosmo, redshift)
    fnu = apparent_mag_to_fnu(m)
    lnu = absolute_mag_to_lnu(M)

"""

import numpy as np
from unyt import (
    Hz,
    Lsun,
    angstrom,
    arcsecond,
    c,
    cm,
    erg,
    kpc,
    nJy,
    pc,
    s,
)

from synthesizer import exceptions
from synthesizer.cosmology import (
    get_angular_diameter_distance,
    get_luminosity_distance,
)
from synthesizer.synth_warnings import warn
from synthesizer.units import Units, accepts, convert_in_place

# When converting between spatial and angular distances at z=0, we adopt a
# "local distance" convention of placing the object at 10 pc, this is also
# used for observer frame conversions at z=0
_LOCAL_DISTANCE = 10 * pc

# The units of the conversion factors between spatial and angular distances
# (dividing units is slow, so we do it once here rather than on every call)
_ARCSEC_PER_KPC = arcsecond / kpc
_KPC_PER_ARCSEC = kpc / arcsecond


def _get_arcsec_per_kpc_at_z(cosmo, redshift):
    """Return the angular conversion factor at a redshift.

    Args:
        cosmo (astropy.cosmology):
            The cosmology used to calculate the angular-diameter distance.
        redshift (float):
            The redshift at which to calculate the conversion factor.

    Returns:
        float:
            The number of arcseconds subtended by 1 proper kpc.

    Raises:
        InconsistentArguments:
            If the redshift is negative or the cosmology returns a non-finite
            conversion factor.
    """
    # Check that the redshift is non-negative
    if redshift < 0:
        raise exceptions.InconsistentArguments(
            "Cannot convert between spatial and angular distances at "
            f"negative redshift={redshift}."
        )

    if redshift == 0:
        # At z=0 the cosmological angular-diameter distance is zero. Follow
        # the existing local-object convention and place the source at 10 pc.
        warn(
            "Angular diameter distance is zero at redshift 0. Using the "
            "local-object convention of placing the object at 10 pc for "
            "spatial/angular conversions."
        )
        return (kpc / _LOCAL_DISTANCE).to("").value * (180 / np.pi) * 3600

    # Get the conversion factor from the (cached) angular diameter distance,
    # i.e. the number of arcseconds in a radian over the distance in kpc
    # NOTE: get_angular_diameter_distance always returns Mpc, hence the 1000.
    arcsec_per_kpc = (
        (180 / np.pi)
        * 3600
        / (get_angular_diameter_distance(cosmo, redshift).value * 1000)
    )

    # Ensure the conversion factor is finite and positive
    if not np.isfinite(arcsec_per_kpc) or arcsec_per_kpc <= 0:
        raise exceptions.InconsistentArguments(
            "Cannot convert between spatial and angular distances at "
            f"redshift={redshift}. The angular-diameter distance is "
            "non-finite, so angular image scales are undefined."
        )

    return arcsec_per_kpc


@accepts(flux=erg / s / cm**2)
def flux_to_luminosity(flux, cosmo, redshift):
    """Convert flux to luminosity.

    The conversion is done using the formula:

            L = F * 4 * pi * D_L**2 / (1 + z)

    The result will be in units of erg / s.

    Args:
        flux (unyt_quantity/unyt_array):
            The flux to be converted to luminosity, can either be a singular
            value or array.
        cosmo (astropy.cosmology):
            The cosmology object used to calculate luminosity distance.
        redshift (float):
            The redshift of the rest frame.

    Returns:
        unyt_quantity/unyt_array:
            The converted luminosity.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    # Calculate the luminosity distance (need to convert from astropy to unyt)
    lum_dist = get_luminosity_distance(cosmo, redshift).to("cm")

    # Calculate the luminosity in interim units
    lum = flux * 4 * np.pi * lum_dist**2

    # And redshift
    lum /= 1 + redshift

    return convert_in_place(lum, erg / s)


@accepts(fnu=nJy)
def fnu_to_lnu(fnu, cosmo, redshift):
    """Convert spectral flux density to spectral luminosity density.

    The conversion is done using the formula:

            L_nu = F_nu * 4 * pi * D_L**2 / (1 + z)

    The result will be in units of erg / s / Hz.

    Args:
        fnu (unyt_quantity/unyt_array):
            The spectral flux dnesity to be converted to luminosity, can
            either be a singular value or array.
        cosmo (astropy.cosmology):
            The cosmology object used to calculate luminosity distance.
        redshift (float):
            The redshift of the rest frame.

    Returns:
        unyt_quantity/unyt_array:
            The converted spectral luminosity density.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    # Calculate the luminosity distance (need to convert from astropy to unyt)
    lum_dist = get_luminosity_distance(cosmo, redshift).to("cm")

    # Calculate the luminosity in interim units
    lnu = fnu * 4 * np.pi * lum_dist**2

    # And redshift
    lnu /= 1 + redshift

    return convert_in_place(lnu, erg / s / Hz)


@accepts(lnu=erg / s / Hz)
def lnu_to_fnu(lnu, cosmo, redshift):
    """Convert spectral luminosity density to spectral flux density.

    The conversion is done using the formula:

            F_nu = L_nu * (1 + z) / 4 / pi / D_L**2

    The result will be in units of nJy.

    Args:
        lnu (unyt_quantity/unyt_array):
            The spectral luminosity density to be converted to flux, can
            either be a singular value or array.
        cosmo (astropy.cosmology):
            The cosmology object used to calculate luminosity distance.
        redshift (float):
            The redshift of the rest frame.

    Returns:
        unyt_quantity/unyt_array:
            The converted spectral flux density.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    # Calculate the luminosity distance (need to convert from astropy to unyt)
    lum_dist = get_luminosity_distance(cosmo, redshift).to("cm")

    # Calculate the flux in interim units
    fnu = lnu * (1 + redshift) / 4 / np.pi / lum_dist**2

    return convert_in_place(fnu, nJy)


@accepts(fnu=nJy)
def fnu_to_apparent_mag(fnu):
    """Convert flux to apparent AB magnitude.

    The conversion is done using the formula:

                m = -2.5 * log10(fnu / (10**9 * nJy)) + 8.9

    Args:
        fnu (unyt_quantity/unyt_array):
            The flux to be converted, can either be a singular value or array.

    Returns:
        float:
            The apparent AB magnitude.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    return -2.5 * np.log10(fnu / (10**9 * nJy)) + 8.9


def apparent_mag_to_fnu(app_mag):
    """Convert apparent AB magnitude to flux.

    The conversion is done using the formula:

                F_nu = 10**9 * 10**(-0.4 * (m - 8.9)) * nJy

    The result will be in units of nJy.

    Args:
        app_mag (float):
            The apparent AB magnitude to be converted, can either be a
            singular value or array.

    Returns:
        unyt_quantity/unyt_array:
            The flux.

    """
    return 10**9 * 10 ** (-0.4 * (app_mag - 8.9)) * nJy


@accepts(lam=angstrom, llam=Lsun / angstrom)
def llam_to_lnu(lam, llam):
    """Convert spectral luminosity density per wavelength to per frequency.

    The conversion is done using the formula:

                L_nu = L_lam * lam**2 / c

    The result will be in units of erg / s / Hz.

    Args:
        lam (unyt_quantity/unyt_array):
            The wavelength array the flux is defined at.
        llam (unyt_quantity/unyt_array):
            The spectral luminoisty density in terms of wavelength.

    Returns:
        unyt_quantity/unyt_array:
            The spectral luminosity in terms of frequency, in units of nJy.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    return convert_in_place(llam * lam**2 / c, "erg / s / Hz")


@accepts(lam=angstrom, lnu=erg / s / Hz)
def lnu_to_llam(lam, lnu):
    """Convert spectral luminoisty density per frequency to per wavelength.

    The conversion is done using the formula:

                    L_lam = L_nu * c / lam**2

    The result is in the internal luminosity density per wavelength unit
    (Lsun / A by default).

    Args:
        lam (unyt_quantity/unyt_array):
            The wavelength array the luminoisty density is defined at.
        lnu (unyt_quantity/unyt_array):
            The spectral luminoisty density in terms of frequency.

    Returns:
        unyt_quantity/unyt_array:
            The spectral luminoisty density in terms of wavelength, in the
            internal luminosity density per wavelength unit.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    return convert_in_place(
        (lnu * c) / lam**2, Units().luminosity_density_wavelength
    )


@accepts(lam=angstrom, flam=erg / s / cm**2 / angstrom)
def flam_to_fnu(lam, flam):
    """Convert spectral flux density per wavelength to per frequency.

    The conversion is done using the formula:

                    F_nu = F_lam * lam**2 / c

    The result will be in units of nJy.

    Args:
        lam (unyt_quantity/unyt_array):
            The wavelength array the flux is defined at.
        flam (unyt_quantity/unyt_array):
            The spectral flux in terms of wavelength.

    Returns:
        unyt_quantity/unyt_array:
            The spectral flux in terms of frequency, in units of nJy.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    return convert_in_place(flam * lam**2 / c, "nJy")


@accepts(lam=angstrom, fnu=nJy)
def fnu_to_flam(lam, fnu):
    """Convert spectral flux density per frequency to per wavelength.

    The conversion is done using the formula:

                    F_lam = F_nu * c / lam**2

    The result will be in units of erg / s / A.

    Args:
        lam (unyt_quantity/unyt_array):
            The wavelength array the flux density is defined at.
        fnu (unyt_quantity/unyt_array):
            The spectral flux density in terms of frequency.

    Returns:
        unyt_quantity/unyt_array:
            The spectral flux density in terms of wavelength, in units
            of erg / s / Hz / cm**2.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    return convert_in_place((fnu * c) / lam**2, "erg / s / angstrom / cm**2")


def absolute_mag_to_lnu(ab_mag):
    """Convert absolute magnitude (M) to luminosity.

    The conversion is done using the formula:

                    L_nu = 10**(-0.4 * (M + 48.6)) * dist_mod

    The result will be in units of erg / s / Hz.

    Args:
        ab_mag (float):
            The absolute magnitude to convert.

    Returns:
        unyt_quantity/unyt_array:
            The luminosity in erg / s / Hz.
    """
    # Define the distance modulus at 10 pcs
    dist_mod = 4 * np.pi * (10 * pc).to("cm").value ** 2

    return 10 ** (-0.4 * (ab_mag + 48.6)) * dist_mod * erg / s / Hz


@accepts(lnu=erg / s / Hz)
def lnu_to_absolute_mag(lnu):
    """Convert spectral luminosity density to absolute magnitude (M).

    The conversion is done using the formula:

                    M = -2.5 * log10(L_nu / dist_mod / (erg / s / Hz)) - 48.6

    Args:
        lnu (unyt_quantity/unyt_array):
            The luminosity to convert with units. Unyt

    Returns:
        float:
            The absolute magnitude.

    Raises:
        IncorrectUnits:
            If units are missing an error is raised.
    """
    # Define the distance modulus at 10 pcs
    dist_mod = 4 * np.pi * ((10 * pc).to("cm").value * cm) ** 2

    # Make sure the units are consistent
    lnu = lnu.to(erg / s / Hz)

    return -2.5 * np.log10(lnu / dist_mod / (erg / s / Hz)) - 48.6


@accepts(wavelength=angstrom)
def vacuum_to_air(wavelength):
    """Convert a vacuum wavelength into an air wavelength.

    Arguments:
        wavelength (float or unyt_array):
            A wavelength in air.

    Returns:
        unyt_array:
            A wavelength in vacuum.
    """
    # Calculate wavelenegth squared for simplicty
    wave2 = wavelength.to("angstrom").value ** 2.0

    # Calcualte conversion factor
    conversion = (
        1.0 + 2.735182e-4 + 131.4182 / wave2 + 2.76249e8 / (wave2**2.0)
    )

    return wavelength / conversion


@accepts(wavelength=angstrom)
def air_to_vacuum(wavelength):
    """Convert an air wavelength into a vacuum wavelength.

    Arguments:
        wavelength (float or unyt_array):
            A standard wavelength.

    Returns:
        unyt_array:
            A wavelength in vacuum.
    """
    # Convert to wavenumber squared
    sigma2 = (1.0e4 / wavelength.to("angstrom").value) ** 2.0

    # Compute conversion factor
    conversion = (
        1.0
        + 6.4328e-5
        + 2.94981e-2 / (146.0 - sigma2)
        + 2.5540e-4 / (41.0 - sigma2)
    )

    return wavelength * conversion


@accepts(wavelength=angstrom)
def standard_to_vacuum(wavelength):
    """Convert a standard wavelength into a vacuum wavelength.

    Standard wavelengths are defined in vacuum at <2000A and air at >= 2000A.

    Arguments:
        wavelength (float or unyt_array):
            A standard wavelength.

    Returns:
        unyt_array:
            A wavelength in vacuum.
    """
    # Treat scalars and arrays differently
    if np.isscalar(wavelength):
        # If wavelength is < 2000A simply return since no change required.
        if wavelength <= 2000.0 * angstrom:
            return wavelength

        # Otherwise, convert to vacuum
        else:
            return air_to_vacuum(wavelength)

    # Otherwise, we have an array and need to use a mask

    # Create a mask for the two cases
    mask = wavelength <= 2000.0 * angstrom

    # If all values are < 2000A simply return since no change required.
    if np.all(mask):
        return wavelength

    # Create an array to store the result
    result = np.zeros_like(wavelength)

    # Apply the mask
    result[mask] = wavelength[mask]

    # Apply the conversion where appropriate
    result[~mask] = air_to_vacuum(wavelength[~mask])

    return result


@accepts(wavelength=angstrom)
def vacuum_to_standard(wavelength):
    """Convert a vacuum wavelength into a standard wavelength.

    Standard wavelengths are defined in vacuum at <2000A and air at >= 2000A.

    Arguments:
        wavelength (float or unyt_array):
            A vacuum wavelength.

    Returns:
        unyt_array:
            A standard wavelength.
    """
    # Treat scalars and arrays differently
    if np.isscalar(wavelength):
        # If wavelength is < 2000A simply return since no change required.
        if wavelength <= 2000.0 * angstrom:
            return wavelength

        # Otherwise, convert to air
        else:
            return vacuum_to_air(wavelength)

    # Otherwise, we have an array and need to use a mask

    # Create a mask for the two cases
    mask = wavelength <= 2000.0 * angstrom

    # If all values are < 2000A simply return since no change required.
    if np.all(mask):
        return wavelength

    # Create an array to store the result
    result = np.zeros_like(wavelength)

    # Apply the mask
    result[mask] = wavelength[mask]

    # Apply the conversion where appropriate
    result[~mask] = vacuum_to_air(wavelength[~mask])

    return result


def attenuation_to_optical_depth(attenuation):
    """Convert attenuation to optical depth.

    Args:
        attenuation (float):
            The attenuation to convert.

    Return:
        float:
            The converted optical depth.
    """
    return attenuation / (2.5 * np.log10(np.e))


def optical_depth_to_attenuation(optical_depth):
    """Convert optical depth to attenuation.

    Args:
        optical_depth (float):
            The optical depth to convert.

    Return:
        float:
            The converted attenuation.
    """
    return 2.5 * np.log10(np.e) * optical_depth


@accepts(lam=angstrom)
def tau_lam_to_tau_v(dust_curve, tau_lam, lam):
    """Convert optical depth in any given band to v-band optical depth.

    Args:
        dust_curve (AttenuationBase):
            The attenutation law to use.
        tau_lam (float):
            The optical depth to convert.
        lam (unyt_quantity):
            The wavelength at which tau_lam was calculated.

    Return:
        float:
            The converted optical depth.
    """
    # Convert to angstrom
    lam = lam.to("angstrom")

    tau_norm = dust_curve.get_tau(lam)
    return tau_lam / tau_norm


@accepts(spatial=kpc)
def spatial_to_angular_at_z(spatial, cosmo, redshift):
    """Convert spatial distance to angular distance at a specified redshift.

    Args:
        spatial (unyt_quantity):
            The spatial distance to convert.
        cosmo (astropy.cosmology):
            The cosmology object used to calculate angular diameter distance.
        redshift (float):
            The redshift of the source.

    Returns:
        unyt_quantity:
            The converted angular distance in arcseconds.
    """
    # Get the conversion factor
    arcsec_per_kpc = _get_arcsec_per_kpc_at_z(cosmo, redshift)
    arcsec_per_kpc_at_z = arcsec_per_kpc * _ARCSEC_PER_KPC
    return spatial * arcsec_per_kpc_at_z


@accepts(angular=arcsecond)
def angular_to_spatial_at_z(angular, cosmo, redshift):
    """Convert angular distance to spatial distance at a specified redshift.

    Args:
        angular (unyt_quantity):
            The angular distance to convert.
        cosmo (astropy.cosmology):
            The cosmology object used to calculate angular diameter distance.
        redshift (float):
            The redshift of the source.

    Returns:
        unyt_quantity:
            The converted spatial distance in kpc.
    """
    # Get the conversion factor
    arcsec_per_kpc = _get_arcsec_per_kpc_at_z(cosmo, redshift)
    kpc_per_arcsec_at_z = 1 / arcsec_per_kpc * _KPC_PER_ARCSEC
    return angular * kpc_per_arcsec_at_z
