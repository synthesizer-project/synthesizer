"""A submodule containing generator functions for producing data cubes.

Synthesizer supports generating both histogram and smoothed data cubes
depending on the inputs. Particle based emitters can be histogram or
smoothed, while parametric emitters can only be smoothed. These functions
abstract away the complications of these different methods.

These can be accessed either by calling the low level SpectralCube class
directly, or by using the higher level functions on galaxies and their
components (get_data_cube).

The functions in this module are not intended to be called directly by the
user.
"""

from copy import deepcopy

import numpy as np
from scipy import sparse
from spectres.spectral_resampling import make_bins
from unyt import angstrom

from synthesizer import exceptions
from synthesizer.imaging.extensions.spectral_cube import make_spectral_cube
from synthesizer.imaging.image_generators import (
    _get_backend_geometry,
    _get_backend_scale,
    _get_image_profiles,
    _get_imaging_unit_scales,
    _make_parametric_images,
    _prepare_component_image_labels,
    _prepare_galaxy_image_labels,
    _standardize_imaging_units,
    _standardize_sph_kernel,
    _validate_centered_coordinates,
    _validate_coordinate_extent,
)
from synthesizer.units import (
    get_quantity_unit,
    unit_is_compatible,
)
from synthesizer.utils.operation_timers import timed, timer

# The Sed quantities defined in the observer frame. Data cubes of these are
# resampled onto the IFU wavelengths in the observer frame, all others in the
# rest frame.
_OBSERVER_FRAME_QUANTITIES = ("fnu", "flux", "flam")


def _resample_sed_onto_ifu(sed, ifu, quantity):
    """Resample an Sed onto the IFU wavelengths in the quantity's frame.

    Observer frame quantities (fnu, flux, flam) treat the IFU wavelengths as
    observer frame wavelengths, so the fluxes land exactly on them. All other
    quantities treat the IFU wavelengths as rest frame wavelengths.

    Args:
        sed (Sed):
            The Sed to resample.
        ifu (SpectralCube):
            The spectral cube whose wavelengths to resample onto.
        quantity (str):
            The Sed quantity the data cube will hold.

    Returns:
        Sed:
            The resampled Sed (the Sed itself if it is already on the IFU
            wavelengths).
    """
    # Which wavelengths is the Sed on in the quantity's frame?
    observed = quantity in _OBSERVER_FRAME_QUANTITIES
    lam = sed.obslam if observed else sed.lam

    # Already on the IFU's wavelengths? Then there's nothing to resample
    if (
        lam is not None
        and lam.shape == ifu.lam.shape
        and np.all(lam == ifu.lam)
    ):
        return sed

    if observed:
        return sed.get_resampled_observed_sed(ifu.lam)
    return sed.get_resampled_sed(new_lam=ifu.lam)


def _get_rebinning_weights(old_lam, new_lam):
    """Get the weights rebinning spectra from one wavelength grid to another.

    Each new bin holds the average of the spectra over the old bins it covers,
    weighted by how much of the new bin each old bin covers. This conserves
    the integral of the spectra and is what spectres does, but as a matrix it
    can be applied to anything linear in the spectra (e.g. the pixels of a
    spectral cube rather than every particle). New bins which stick out of
    the old wavelength range are left empty (as with spectres' fill=0).

    Args:
        old_lam (np.ndarray):
            The wavelengths the spectra are on.
        new_lam (np.ndarray):
            The wavelengths to rebin onto, in the same units.

    Returns:
        scipy.sparse.csr_matrix:
            The (new_lam.size, old_lam.size) weights, such that
            new_spectra = weights @ old_spectra.
    """
    # Get the edges of the old and new bins (exactly as spectres defines
    # them)
    old_edges, _ = make_bins(old_lam)
    new_edges, new_widths = make_bins(new_lam)

    # Which new bins lie wholly within the old wavelength range?
    rows = np.flatnonzero(
        (new_edges[:-1] >= old_edges[0]) & (new_edges[1:] <= old_edges[-1])
    )

    # Find the first and last old bin each of those new bins covers
    start = np.searchsorted(old_edges, new_edges[rows], side="right") - 1
    stop = np.searchsorted(old_edges, new_edges[rows + 1], side="left") - 1
    counts = stop - start + 1

    # Pair every new bin with each of the old bins it covers
    row = np.repeat(rows, counts)
    col = np.arange(counts.sum()) - np.repeat(
        np.cumsum(counts) - counts - start, counts
    )

    # The weight of each pair is the fraction of the new bin the old bin
    # covers
    overlap = np.minimum(old_edges[col + 1], new_edges[row + 1])
    overlap -= np.maximum(old_edges[col], new_edges[row])
    overlap /= new_widths[row]

    return sparse.csr_matrix(
        (overlap, (row, col)), shape=(new_lam.size, old_lam.size)
    )


def _get_ifu_rebinning(sed, ifu, quantity):
    """Get the spectra to make an IFU from and their rebinning weights.

    The spectra of an Sed need not be on the IFU's wavelengths, and the
    quantity the IFU holds need not be the one the Sed stores. Both are
    linear in the stored spectra, so rather than converting the spectra of
    every particle (or population) we return the stored spectra as they are
    along with the weights taking them to the quantity on the IFU's
    wavelengths, which can be applied to far fewer pixels instead.

    Observer frame quantities (fnu, flux, flam) treat the IFU wavelengths as
    observer frame wavelengths. All other quantities treat them as rest
    frame wavelengths.

    Args:
        sed (Sed):
            The Sed holding the spectra.
        ifu (SpectralCube):
            The spectral cube whose wavelengths to rebin onto.
        quantity (str):
            The Sed quantity the data cube will hold.

    Returns:
        tuple:
            The stored spectra (np.ndarray, a view), the weights
            (scipy.sparse.csr_matrix, or None if the spectra can be used as
            they are) and the units of the quantity.

    Raises:
        MissingSpectraType:
            If the Sed doesn't hold the spectra the quantity derives from.
    """
    # Which stored spectra does the quantity derive from, and what
    # wavelengths are they on?
    observed = quantity in _OBSERVER_FRAME_QUANTITIES
    spectra = sed._fnu if observed else sed._lnu
    old_lam = sed._obslam if observed else sed._lam

    # Stop early if the Sed doesn't have them
    if spectra is None:
        raise exceptions.MissingSpectraType(
            f"Can't make a data cube for {quantity}, the Sed has no fluxes. "
            "Call get_fnu first."
        )

    # Put a flat spectrum of 1 through the Sed machinery to get the factor
    # taking the stored spectra to the quantity at each IFU wavelength (and
    # its units)
    ones = np.ones(old_lam.size)
    lnu_unit = get_quantity_unit(sed, "lnu")
    if observed:
        unit_sed = sed.from_observed(
            sed.obslam,
            ones * get_quantity_unit(sed, "fnu"),
            sed.redshift,
            rest_frame_lnu=ones * lnu_unit,
        )
    else:
        unit_sed = type(sed)(sed.lam, ones * lnu_unit)
    factor = getattr(_resample_sed_onto_ifu(unit_sed, ifu, quantity), quantity)

    # Already the right quantity on the right wavelengths? Then the spectra
    # can be used as they are
    if (
        quantity in ("lnu", "fnu")
        and old_lam.shape == ifu._lam.shape
        and np.all(old_lam == ifu._lam)
    ):
        return spectra, None, factor.units

    # Otherwise, rebin onto the IFU wavelengths and convert in one go
    weights = _get_rebinning_weights(old_lam, ifu._lam)
    weights = sparse.csr_matrix(sparse.diags(factor.ndview) @ weights)

    return spectra, weights, factor.units


def _get_rebinning_arrays(weights):
    """Unpack rebinning weights into the arrays the extension wants.

    Args:
        weights (scipy.sparse.csr_matrix):
            The weights (or None if there's no rebinning to do).

    Returns:
        tuple:
            The start of each new wavelength's weights (int32), the old
            wavelength each weight draws from (int32) and the weights
            (float64),
            or 3 Nones if there's no rebinning to do.
    """
    # Nothing to rebin? Then tell the extension so
    if weights is None:
        return None, None, None

    return (
        weights.indptr.astype(np.int32, copy=False),
        weights.indices.astype(np.int32, copy=False),
        weights.data,
    )


def _combine_spectral_cubes(cubes, label, model_cache):
    """Combine multiple spectral cubes into a single spectral cube.

    Args:
        cubes: Dictionary of existing spectral cubes.
        label: The label of the combined spectral cube to create.
        model_cache: The model parameter cache to use for lookup.

    Returns:
        SpectralCube: The combined spectral cube.

    Raises:
        MissingModel: If label not found in model_cache.
        MissingIFU: If any required component cubes are missing.
    """
    # Validate label exists in model_cache
    if label not in model_cache:
        raise exceptions.MissingModel(
            f"Label '{label}' not found in model cache."
        )

    # Validate that the model cache entry contains combine keys
    if "combine" not in model_cache[label]:
        raise exceptions.MissingModel(
            f"Label '{label}' in model cache missing 'combine' key."
        )

    # Find the cubes we need to combine from the provided model cache
    combine_keys = model_cache[label]["combine"]

    # Validate all combine_keys exist in cubes
    missing_keys = [key for key in combine_keys if key not in cubes]

    # Stop early if any dependency cubes are unavailable
    if missing_keys:
        raise exceptions.MissingIFU(
            f"Cannot combine data cubes for '{label}': missing cubes for "
            f"{', '.join(missing_keys)}"
        )

    # Get all the cubes to add
    combine_cubes = [cubes[key] for key in combine_keys]

    # Combine the cubes
    combined_cube = deepcopy(combine_cubes[0])
    for cube in combine_cubes[1:]:
        combined_cube += cube

    return combined_cube


@timed("_generate_ifu_particle_hist")
def _generate_ifu_particle_hist(
    ifu,
    sed,
    quantity,
    cent_coords,
    nthreads,
):
    """Generate a histogram IFU for a particle emitter.

    Args:
        ifu (SpectralCube):
            The SpectralCube object to populate with the ifu.
        sed (Sed):
            The Sed containing the spectra to sort into the IFU. For a
            particle emitter this should be a spectrum per particle, i.e.
            a 2D array of spectra with shape (Nparticles, Nlam).
        quantity (str):
            The quantity to use for the spectra. This can be any valid
            spectra quantity on an Sed object, e.g. 'lnu', 'fnu', 'luminosity',
            'flux', etc.
        cent_coords (unyt_array of float):
            The centered coordinates of the particles.
        nthreads (int):
            The number of threads to use when smoothing the image.

    Returns:
        SpectralCube: The histogram image.
    """
    with timer("_generate_ifu_particle_hist.setup"):
        # Get the spectra we will be sorting into the spectral cube, the
        # weights rebinning them onto the IFU wavelengths (if they aren't on
        # them already) and the units of the cube
        spectra, rebin, ifu.units = _get_ifu_rebinning(sed, ifu, quantity)

        # Store the quantity
        ifu.quantity = quantity

        # Ensure the spectra is 2D with a spectra per particle

        # Reject non-particle spectral layouts before calling the backend
        if spectra.ndim != 2:
            raise exceptions.InconsistentArguments(
                "Spectra must be a 2D array for an IFU image"
                f" (got {spectra.ndim})."
            )

        # Reject coordinate arrays that do not match the spectra count
        if spectra.shape[0] != cent_coords.shape[0]:
            raise exceptions.InconsistentArguments(
                "Spectra and coordinates must be the same size"
                f" for an IFU image (got {spectra.shape[0]} and "
                f"{cent_coords.shape[0]})."
            )

        # Ensure the coordinates are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point

        # Reject coordinates in incompatible spatial units
        if not unit_is_compatible(cent_coords, ifu.resolution.units):
            raise exceptions.InconsistentArguments(
                "Coordinates must be compatible with the IFU resolution units"
                f" (got {cent_coords.units} and {ifu.resolution.units})."
            )

        # Get the spatial units we'll work with
        spatial_units = ifu.resolution.units

        # Get some IFU properties we'll need
        fov = ifu.fov.to_value(spatial_units)
        res = ifu.resolution.to_value(spatial_units)

        # Convert coordinates and smoothing lengths to the correct units and
        # strip them off
        _coords = cent_coords.to(spatial_units).ndview

        # Ensure coordinates have been centred
        _validate_centered_coordinates(cent_coords, warn_only=True)

        # Prepare the inputs, we need to make sure we are passing C contiguous
        # arrays.
        _coords[:, 0] += fov[0] / 2
        _coords[:, 1] += fov[1] / 2
        smls = np.zeros(cent_coords.shape[0], dtype=_coords.dtype)

        # A particle with no smoothing length lands wholly in one pixel, so
        # the kernel is never looked at and a flat stand in will do (no need
        # to compute a real one every time)
        # TODO: We should do away with this and write a histogram backend
        kernel = np.ones(2)

    # Generate the histogram IFU from the prepared particle inputs
    ifu.arr = make_spectral_cube(
        np.ascontiguousarray(spectra),
        smls,
        np.ascontiguousarray(_coords),
        kernel,
        res,
        ifu.npix[0],
        ifu.npix[1],
        cent_coords.shape[0],
        1,
        kernel.size,
        sed.nlam,
        nthreads,
        *_get_rebinning_arrays(rebin),
        ifu.lam.size,
    )

    return ifu


@timed("_generate_ifu_particle_smoothed")
def _generate_ifu_particle_smoothed(
    ifu,
    sed,
    quantity,
    cent_coords,
    smoothing_lengths,
    kernel,
    kernel_threshold,
    nthreads,
    centre=None,
    coord_scale=None,
    sml_scale=None,
):
    """Generate a smoothed IFU for a particle emitter.

    The coordinates and smoothing lengths are never copied here, the backend
    converts, centres and shifts them as it reads them.

    Args:
        ifu (SpectralCube):
            The SpectralCube object to populate with the ifu.
        sed (Sed):
            The Sed containing the spectra to sort into the IFU. For a
            particle emitter this should be a spectrum per particle, i.e.
            a 2D array of spectra with shape (Nparticles, Nlam).
        quantity (str):
            The quantity to use for the spectra. This can be any valid
            spectra quantity on an Sed object, e.g. 'lnu', 'fnu', 'luminosity',
            'flux', etc.
        cent_coords (unyt_array of float):
            The centered coordinates of the particles.
        smoothing_lengths (unyt_array of float):
            The smoothing lengths of the particles. These will be
            converted to the image resolution units.
        kernel (np.ndarray or kernel_functions.Kernel):
            The kernel lookup table, or a ``Kernel`` instance to extract it
            from.
        kernel_threshold (float):
            The threshold for the kernel. Particles with a kernel value
            below this threshold are included in the image.
        nthreads (int):
            The number of threads to use when smoothing the image.
        centre (np.ndarray of float):
            The centre to subtract from the coordinates, in the units of
            the coordinates. If not provided the coordinates must already
            be centred.
        coord_scale (unyt_quantity):
            What 1 of the coordinates' units is on the cube, for coordinates
            whose units aren't compatible with the IFU resolution's (e.g.
            Cartesian coordinates on an angular cube). If not provided the
            units of the coordinates must be compatible.
        sml_scale (unyt_quantity):
            The same for the smoothing lengths.

    Returns:
        SpectralCube: The smoothed IFU.
    """
    # The kernels always end at the support radius (see kernel_gamma)
    if kernel_threshold != 1:
        raise exceptions.InconsistentArguments(
            "Kernel truncation isn't supported, kernel_threshold must be 1 "
            f"(got {kernel_threshold}). The kernel size comes from the "
            "particles' kernel_gamma."
        )

    with timer("_generate_ifu_particle_smoothed.setup"):
        # Get the spectra we will be sorting into the spectral cube, the
        # weights rebinning them onto the IFU wavelengths (if they aren't on
        # them already) and the units of the cube
        spectra, rebin, ifu.units = _get_ifu_rebinning(sed, ifu, quantity)

        # Store the quantity
        ifu.quantity = quantity
        # TODO: Rethink IFU path to avoid contiguous conversion.
        # Consider an IFU-specific backend that consumes native layout.
        spectra = np.ascontiguousarray(spectra)

        # Ensure the spectra is 2D with a spectra per particle

        # Reject non-particle spectral layouts before calling the backend
        if spectra.ndim != 2:
            raise exceptions.InconsistentArguments(
                f"Spectra must be a 2D array for an IFU (got {spectra.ndim})."
            )

        # Reject coordinate arrays that do not match the spectra count
        if spectra.shape[0] != cent_coords.shape[0]:
            raise exceptions.InconsistentArguments(
                "Spectra and coordinates must be the same size"
                f" for an IFU (got {spectra.shape[0]} and "
                f"{cent_coords.shape[0]})."
            )

        # Ensure the coordinates are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point

        # Reject coordinates in incompatible spatial units
        if coord_scale is None and not unit_is_compatible(
            cent_coords, ifu.resolution.units
        ):
            raise exceptions.InconsistentArguments(
                "Coordinates must be compatible with the IFU resolution units"
                f" (got {cent_coords.units} and {ifu.resolution.units})."
            )

        # Ensure the smoothing lengths are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point

        # Reject smoothing lengths in incompatible spatial units
        if sml_scale is None and not unit_is_compatible(
            smoothing_lengths, ifu.resolution.units
        ):
            raise exceptions.InconsistentArguments(
                "Smoothing lengths must be compatible with the IFU resolution "
                f"units (got {smoothing_lengths.units} and "
                f"{ifu.resolution.units})."
            )

        # Get the spatial units we'll work with
        spatial_units = ifu.resolution.units

        # Get some IFU properties we'll need
        fov = ifu.fov.to_value(spatial_units)
        res = ifu.resolution.to_value(spatial_units)

        # Get the factors converting the coordinates and smoothing lengths
        # into the cube's units
        coord_scale = _get_backend_scale(
            cent_coords, coord_scale, spatial_units
        )
        sml_scale = _get_backend_scale(
            smoothing_lengths, sml_scale, spatial_units
        )

        # Get the offsets shifting the coordinates by half the FOV to lie in
        # the range [0, FOV], centring them first if they aren't already
        offset = fov / 2
        if centre is not None:
            offset = offset - np.asarray(centre)[:2] * coord_scale

        # The backend applies all of that as it reads the particles, and
        # tells us the extent of the coordinates while it is at it
        _coords, _smoothing_lengths = _get_backend_geometry(
            cent_coords, smoothing_lengths
        )
        bounds = np.empty(6)

    # Convert the public kernel input into the lookup array used by the
    # smoothing backend.
    kernel_arr = _standardize_sph_kernel(kernel)

    # Generate the smoothed IFU from the prepared particle inputs
    ifu.arr = make_spectral_cube(
        spectra,
        _smoothing_lengths,
        _coords,
        kernel_arr,
        res,
        ifu.npix[0],
        ifu.npix[1],
        cent_coords.shape[0],
        kernel_threshold,
        kernel_arr.size,
        sed.nlam,
        nthreads,
        *_get_rebinning_arrays(rebin),
        ifu.lam.size,
        coord_scale,
        sml_scale,
        offset[0],
        offset[1],
        bounds,
    )

    # Ensure coordinates have been centred
    _validate_coordinate_extent(bounds, cent_coords, centre)

    return ifu


@timed("_generate_ifu_parametric_smoothed")
def _generate_ifu_parametric_smoothed(
    ifu,
    sed,
    quantity,
    morphology,
    nthreads,
):
    """Generate a smoothed IFU for a parametric emitter.

    This is the parametric parallel of _generate_ifu_particle_smoothed, with
    the profile of each population standing in for the coordinates and
    smoothing lengths of each particle.

    Args:
        ifu (SpectralCube):
            The SpectralCube object to populate with the ifu.
        sed (Sed):
            The Sed containing the spectra to sort into the IFU. For a
            parametric emitter this should be a spectrum per population,
            i.e. a 2D array of spectra with shape (Npop, Nlam), or a single
            integrated spectrum for a single population.
        quantity (str):
            The quantity to use for the spectra. This can be any valid
            spectra quantity on an Sed object, e.g. 'lnu', 'fnu', 'luminosity',
            'flux', etc.
        morphology (MorphologyBase):
            The morphology of the populations. These will be converted to
            the image resolution units.
        nthreads (int):
            The number of threads to use when smoothing the image.

    Returns:
        SpectralCube: The smoothed IFU.
    """
    with timer("_generate_ifu_parametric_smoothed.setup"):
        # Avoid cyclic imports
        from synthesizer.parametric.morphology import PopulationMorphology

        # Get the spectra we will be sorting into the spectral cube, the
        # weights rebinning them onto the IFU wavelengths (if they aren't on
        # them already) and the units of the cube
        spectra, rebin, ifu.units = _get_ifu_rebinning(sed, ifu, quantity)

        # Store the quantity
        ifu.quantity = quantity

        # Get the profile of each population in the image's units
        profiles = _get_image_profiles(morphology, ifu.resolution)
        npop = profiles.shape[0]

        # Ensure the spectra is 2D with a spectra per population (spectra of
        # populations sharing a single profile just sum, but a population
        # morphology must have a spectra per population)
        if (
            spectra.ndim == 2
            and npop == 1
            and not isinstance(morphology, PopulationMorphology)
        ):
            spectra = spectra.sum(axis=0)
        spectra = spectra.reshape(-1, sed.nlam)

        # There are few populations, so rebin their spectra onto the IFU
        # wavelengths here and now
        if rebin is not None:
            spectra = (rebin @ spectra.T).T
        spectra = np.ascontiguousarray(spectra)

        # Reject spectra that do not match the morphology's populations
        if spectra.shape[0] != npop:
            raise exceptions.InconsistentArguments(
                "Spectra and morphology must describe the same number of "
                f"populations for an IFU (got {spectra.shape[0]} and "
                f"{npop}). Did you forget to use a per_population model?"
            )

    # Generate the smoothed IFU from the prepared population inputs
    ifu.arr = _make_parametric_images(
        profiles,
        spectra,
        ifu.resolution,
        ifu.npix,
        nthreads,
    )

    return ifu


@timed("_generate_ifu_generic")
def _generate_ifu_generic(
    instrument,
    fov,
    lam,
    img_type,
    quantity,
    per_particle,
    kernel,
    kernel_threshold,
    nthreads,
    label,
    emitter,
    cosmo,
):
    """Generate a spectral cube.

    This function can be used to avoid repeating IFU generation code in
    wrappers elsewhere in the code. It'll produce a SpectralCube based
    on the input Sed.

    Particle based imaging can either be hist or smoothed, while parametric
    imaging can only be smoothed.

    Args:
        instrument (Instrument):
            The instrument to create the images for.
        fov (unyt_quantity/tuple, unyt_quantity):
            The width of the image.
        lam (unyt_array):
            The wavelength array of the spectra.
        img_type (str):
            The type of image to create. Options are "hist" or "smoothed".
        quantity (str):
            The quantity to use for the spectra. This can be any valid
            spectra quantity on an Sed object, e.g. 'lnu', 'fnu', 'luminosity',
            'flux', etc.
        per_particle (bool):
            Whether to create an image per particle or not.
        kernel (str):
            The array describing the kernel. This is dervied from the
            kernel_functions module. (Only applicable to particle imaging)
        kernel_threshold (float):
            The threshold for the kernel. Particles with a kernel value
            below this threshold are included in the image. (Only
            applicable to particle imaging)
        nthreads (int):
            The number of threads to use when smoothing the image. This
            only applies to particle imaging.
        label (str):
            The saved spectrum label to use.
        emitter (Stars/BlackHoles/BlackHole):
            The emitter object to create the images for.
        cosmo (astropy.cosmology.Cosmology):
            A cosmology object defining the cosmology to use for the IFU.
            This is only relevant for angular IFUs where a conversion to
            projected angular coordinates is needed.

    Returns:
        SpectralCube: The generated spectral data cube.
    """
    # Avoid cyclic imports
    from synthesizer.imaging import SpectralCube
    from synthesizer.particle import Particles

    # Resolve the saved spectrum from the emitter using the requested label
    try:
        sed = (
            emitter.particle_spectra[label]
            if per_particle
            else emitter.spectra[label]
        )
    except KeyError:
        # Fail explicitly when the required saved spectrum is unavailable
        raise exceptions.MissingSpectraType(
            f"Can't make a SpectralCube for {label} without an spectra. "
            "Did you not save the spectra or produce the photometry?"
        )

    # For particle emitters, standardize units to ensure resolution, fov,
    # and emitter data are all in the same system (both angular or both
    # Cartesian). Parametric emitters handle their own geometry via
    # their morphology and don't need this standardization.
    # NOTE: This does NOT modify the emitter's underlying data

    # Standardize particle geometry inputs before selecting a cube backend
    # (the smoothed backend converts the particles itself so there we only
    # need the conversion factors, not converted copies)
    centre = coord_scale = sml_scale = None
    if (
        isinstance(emitter, Particles)
        and img_type == "smoothed"
        and getattr(emitter, "name", None) != "Black Holes"
    ):
        resolution, fov, coord_scale, sml_scale = _get_imaging_unit_scales(
            resolution=instrument.resolution,
            fov=fov,
            emitter=emitter,
            cosmo=cosmo,
        )
        coords = emitter.coordinates
        smls = emitter.smoothing_lengths
        centre = emitter.centre.ndview
    elif isinstance(emitter, Particles):
        needs_smoothing_lengths = img_type == "smoothed"
        resolution, fov, coords, smls = _standardize_imaging_units(
            resolution=instrument.resolution,
            fov=fov,
            emitter=emitter,
            cosmo=cosmo,
            include_smoothing_lengths=needs_smoothing_lengths,
        )

        # Validate that smoothing lengths exist for smoothed particle imaging

        # Stop early if the smoothed path lacks smoothing lengths
        if img_type == "smoothed" and smls is None:
            raise exceptions.InconsistentArguments(
                "Smoothed particle imaging requires smoothing_lengths. "
                "The emitter must have a smoothing_lengths attribute."
            )
    else:
        # Parametric emitters: keep original resolution/fov, skip coord
        # standardization
        resolution = instrument.resolution
        fov = fov
        coords = smls = None

    # SpectralCube expects one wavelength array carrying angstrom units. Keep
    # existing units when the caller already supplied a unitful grid and only
    # attach angstrom when the wavelength array is still unitless.
    if hasattr(lam, "units"):
        lam = lam.to(angstrom)
    else:
        lam = lam * angstrom

    # Create the output cube container using the standardized geometry
    ifu = SpectralCube(
        resolution=resolution,
        lam=lam,
        fov=fov,
    )

    # Make the IFU handling the different types of generation
    # NOTE: Black holes are always a histogram, safer to just hack this here
    # since a user can set the "global" method as smoothed for a galaxy
    # with both stars and black holes.
    if (img_type == "hist" and isinstance(emitter, Particles)) or (
        getattr(emitter, "name", None) == "Black Holes"
    ):
        # Route histogram cubes through the shared particle-IFU backend
        return _generate_ifu_particle_hist(
            ifu,
            sed=sed,
            quantity=quantity,
            cent_coords=coords,
            nthreads=nthreads,
        )

    elif img_type == "hist":
        # Reject histogram requests for parametric cube generation
        raise exceptions.InconsistentArguments(
            "Parametric IFU can only be made using the smoothed img type."
        )

    elif img_type == "smoothed" and isinstance(emitter, Particles):
        # Route smoothed particle cubes through the shared IFU backend
        return _generate_ifu_particle_smoothed(
            ifu,
            sed=sed,
            quantity=quantity,
            cent_coords=coords,
            smoothing_lengths=smls,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            centre=centre,
            coord_scale=coord_scale,
            sml_scale=sml_scale,
        )

    elif img_type == "smoothed":
        # Route smoothed parametric cubes through the shared IFU backend
        return _generate_ifu_parametric_smoothed(
            ifu,
            sed=sed,
            quantity=quantity,
            morphology=emitter.morphology,
            nthreads=nthreads,
        )
    else:
        # Reject any unsupported cube-generation mode explicitly
        raise exceptions.UnknownImageType(
            f"Unknown img_type {img_type} for a {type(emitter)} emitter. "
            " (Options are 'hist' (only for particle based emitters)"
            " or 'smoothed')"
        )

    return ifu


def _prepare_component_data_cube_labels(
    labels: list[str],
    model_cache: dict,
    remove_missing: bool = False,
) -> tuple[list[str], list[str]]:
    """Split component data-cube labels into combined and generated labels.

    Args:
        labels (list of str):
            The requested data-cube labels.
        model_cache (dict):
            The model parameter cache from the component emitter.
        remove_missing (bool):
            Whether to remove labels missing from the model cache entirely.

    Returns:
        tuple of list of str:
            - combine_labels: Labels that can be combined from others.
            - generate_labels: Labels that must be generated directly.
    """
    # Reuse the image-label dependency logic for cube label routing
    return _prepare_component_image_labels(
        labels,
        model_cache,
        remove_missing=remove_missing,
    )


def _prepare_galaxy_data_cube_labels(
    labels: list[str],
    model_cache: dict,
) -> tuple[list[str], dict[str, list[str]]]:
    """Prepare galaxy-level data-cube generation by routing to components.

    Args:
        labels (list of str):
            The requested data-cube labels.
        model_cache (dict):
            The combined model parameter cache from all components and galaxy.

    Returns:
        tuple:
            - galaxy_combine_labels (list of str): Labels for galaxy-level
              combinations.
            - component_labels_by_emitter (dict): Dict mapping emitter type
              to list of labels that emitter needs to handle.
    """
    # Reuse the galaxy image-routing logic because cube label expansion is
    # structurally identical
    return _prepare_galaxy_image_labels(labels, model_cache)
