"""A submodule containing generator functions for producing images.

Synthesizer supports generating both histogram and smoothed images depending on
the inputs. Particle based emitters can be histogram or smoothed, while
parametric emitters can only be smoothed. These functions abstract away the
complications of these different methods.

These can be accessed either by calling the low level Image and ImageCollection
classes directly, or by using the higher level functions on galaxies and
their components (get_images_luminoisty/get_images_flux).

The functions in this module are not intended to be called directly by the
user.
"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from unyt import kpc, unyt_array, unyt_quantity
from unyt.exceptions import UnitConversionError

from synthesizer import exceptions
from synthesizer.conversions import (
    angular_to_spatial_at_z,
    spatial_to_angular_at_z,
)
from synthesizer.imaging.extensions.image import make_img
from synthesizer.imaging.extensions.parametric_image import (
    make_parametric_images,
)
from synthesizer.synth_warnings import warn
from synthesizer.units import convert_in_place, unit_is_compatible
from synthesizer.utils.operation_timers import timed, timer
from synthesizer.utils.util_funcs import get_attr_unit_conversion

_CENTERING_TOLERANCE = 1e-6

# The relative tolerance each pixel of a parametric image is integrated to
# (pixels at a cusp or straddling an annulus edge are instead integrated in
# a fixed number of shells, good to a few times this)
# (see synthesizer.imaging.extensions.parametric_image)
IMAGE_TOLERANCE = 1e-4

# The outer radius the imaging extension treats as unbounded (it can't use
# infinities, see parametric_image.cpp)
_UNBOUNDED = 1e300

# The profiles the imaging extension knows (see parametric_image.cpp)
_SERSIC, _GAUSSIAN, _POINT = range(3)

# The indices of the parameters in an imaging extension profile row (see
# parametric_image.cpp)
(
    _TYPE,
    _X0,
    _Y0,
    _COS,
    _SIN,
    _Q,
    _SCALE,
    _INDEX,
    _BN,
    _RLO,
    _RHI,
    _CUSP,
    _IMGNORM,
    _NPARAMS,
) = range(14)


def _has_population_morphology(emitter):
    """Does a parametric emitter give each population its own morphology?

    An emitter holding a single population (e.g. one annulus taken from an
    Annuli) is imaged like any other single morphology.

    Args:
        emitter (Component):
            The emitter.

    Returns:
        bool:
            Whether the emitter holds several populations and its morphology
            describes each of them.
    """
    from synthesizer.parametric.morphology import PopulationMorphology

    return (
        isinstance(getattr(emitter, "morphology", None), PopulationMorphology)
        and getattr(emitter, "npop", 1) > 1
    )


def _new_image_row(
    profile_type,
    x0,
    y0,
    angle=0.0,
    axis_ratio=1.0,
    scale=0.0,
    index=0.0,
    b_n=0.0,
    cusp=False,
):
    """Make an imaging extension profile row.

    Args:
        profile_type (int): _SERSIC, _GAUSSIAN or _POINT.
        x0 (float): The x coordinate of the centre.
        y0 (float): The y coordinate of the centre.
        angle (float): The angle of the major axis (radians).
        axis_ratio (float): The minor to major axis ratio.
        scale (float): The effective radius (Sersic) or the standard
            deviation along the major axis (Gaussian).
        index (float): The Sersic index.
        b_n (float): The Sersic b_n.
        cusp (bool): Whether the centre is integrated in shells.

    Returns:
        np.ndarray: The row, covering the whole profile (no annulus).
    """
    # Lay the parameters out as the extension expects them
    row = np.zeros(_NPARAMS)
    row[_TYPE] = profile_type
    row[_X0], row[_Y0] = x0, y0
    row[_COS], row[_SIN] = np.cos(angle), np.sin(angle)
    row[_Q] = axis_ratio
    row[_SCALE] = scale
    row[_INDEX], row[_BN] = index, b_n
    row[_RHI] = _UNBOUNDED
    row[_CUSP] = float(cusp)
    return row


def _restrict_image_row(row, inner, outer, image_norm=False):
    """Restrict an imaging extension profile row to an annulus.

    Args:
        row (np.ndarray): The profile row (see _new_image_row).
        inner (float): The inner (elliptical) radius of the annulus.
        outer (float): The outer (elliptical) radius of the annulus (an
            infinite radius is unbounded).
        image_norm (bool): Whether the annulus is normalised by its light
            within the image (so all of its signal ends up in the image)
            rather than by all of its light.

    Returns:
        np.ndarray: A copy of the row covering only the annulus.
    """
    # The extension can't use infinities, so an unbounded annulus is capped
    row = row.copy()
    row[_RLO], row[_RHI] = inner, min(outer, _UNBOUNDED)
    row[_IMGNORM] = float(image_norm)
    return row


def _get_image_rows(morphology, resolution):
    """Get the imaging extension's profile parameters of a morphology.

    Args:
        morphology (MorphologyBase):
            The morphology (a single profile, Annuli or PerPopulation).
        resolution (unyt_quantity):
            The resolution of the grid (whose units the parameters are in).

    Returns:
        list of np.ndarray or None:
            The parameters of each population, or None if the extension
            can't image the morphology (e.g. a custom profile).

    Raises:
        InconsistentUnits:
            If the morphology can't be converted to the units of the
            resolution.
    """
    # Avoid cyclic imports
    from synthesizer.parametric.morphology import Annuli, PerPopulation

    # A morphology per population is the rows of each of them in turn
    if isinstance(morphology, PerPopulation):
        rows = []
        for morph in morphology.morphologies:
            morph_rows = _get_image_rows(morph, resolution)
            if morph_rows is None:
                return None
            rows.extend(morph_rows)
        return rows

    # Annuli are their profile's row repeated with the edges of each annulus
    if isinstance(morphology, Annuli):
        profile_rows = _get_image_rows(morphology.profile, resolution)
        if profile_rows is None or len(profile_rows) != 1:
            return None

        # Convert the edges between physical and angular with the profile's
        # cosmology and redshift if the image needs the other
        radii = morphology.radii
        if radii.units.dimensions != resolution.units.dimensions:
            cosmo = getattr(morphology.profile, "cosmo", None)
            redshift = getattr(morphology.profile, "redshift", None)
            if cosmo is None or redshift is None:
                raise exceptions.InconsistentUnits(
                    f"The annulus radii ({radii.units}) are incompatible "
                    f"with the resolution ({resolution.units}) and the "
                    "profile has no cosmology and redshift to convert them."
                )
            if unit_is_compatible(radii, kpc):
                radii = spatial_to_angular_at_z(radii, cosmo, redshift)
            else:
                radii = angular_to_spatial_at_z(radii, cosmo, redshift)

        # Get the edges in the units of the image
        radii = radii.ndview * get_attr_unit_conversion(
            radii.units, resolution.units
        )

        # Restrict the profile to each annulus in turn
        return [
            _restrict_image_row(profile_rows[0], lo, hi)
            for lo, hi in zip(radii[:-1], radii[1:])
        ]

    # Anything else is a single profile, which the extension can only image
    # if it knows it (and a child hasn't changed it)
    get_params = getattr(morphology, "_get_image_params", None)
    if get_params is None or not morphology._keeps_profile(
        "_get_image_params"
    ):
        return None

    # Get the profile's parameters in the units of the image
    try:
        return [get_params(resolution)]
    except UnitConversionError as error:
        raise exceptions.InconsistentUnits(
            f"The {morphology.__class__.__name__} morphology can't be "
            f"imaged at a resolution in {resolution.units}: {error}"
        ) from error


def _get_image_profiles(morphology, resolution):
    """Get the profile of each population for the parametric imaging extension.

    Args:
        morphology (MorphologyBase):
            The morphology (a single profile, Annuli or PerPopulation).
        resolution (unyt_quantity):
            The resolution of the image (whose units the profiles are in).

    Returns:
        np.ndarray:
            The profile parameters of each population, (npop, NPARAMS).

    Raises:
        UnimplementedFunctionality:
            If the extension doesn't know one of the profiles.
        InconsistentUnits:
            If the morphology can't be converted to the units of the
            resolution.
    """
    # We can only image the profiles the extension knows
    rows = _get_image_rows(morphology, resolution)
    if rows is None:
        raise exceptions.UnimplementedFunctionality(
            "The parametric imaging extension doesn't know the profile of "
            f"a {morphology.__class__.__name__} morphology (or of one of "
            "the morphologies it holds), so we can't make an image of it. "
            "Sersic2D, Gaussian2D and PointSource are implemented (on their "
            "own, split into Annuli or combined in a PerPopulation), any "
            "other profile needs adding to "
            "synthesizer/imaging/extensions/parametric_image.cpp."
        )
    return np.ascontiguousarray(rows, dtype=np.float64)


def _make_parametric_images(rows, signals, resolution, npix, nthreads=1):
    """Make the images of populations with the parametric imaging extension.

    Each pixel is integrated to a relative tolerance of IMAGE_TOLERANCE.

    Args:
        rows (list of np.ndarray):
            The profile parameters of each population (see
            _get_image_rows), in the units of the resolution.
        signals (np.ndarray):
            The signal of each population, with shape (npop, ...).
        resolution (unyt_quantity):
            The resolution of the grid.
        npix (tuple, int):
            The number of pixels in each dimension.
        nthreads (int):
            The number of threads to use.

    Returns:
        np.ndarray:
            The images, with shape (npix[0], npix[1], ...).

    Raises:
        InconsistentArguments:
            If there isn't a signal for each population.
    """
    # The extension works in single or double precision
    signals = np.asarray(signals)
    if signals.dtype not in (np.float32, np.float64):
        signals = signals.astype(np.float64)

    # We need a signal for each population the morphology describes
    if len(signals) != len(rows):
        raise exceptions.InconsistentArguments(
            f"The morphology describes {len(rows)} populations but got "
            f"signals for {len(signals)}."
        )

    # Populations sharing a profile (e.g. many populations with one
    # Sersic2D) only need integrating once, so sum their signals
    rows = np.ascontiguousarray(rows, dtype=np.float64)
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    if len(unique) < len(rows):
        # Sum each profile's signals with a sparse (profile, population)
        # matrix, much faster than np.add.at and without a dense matrix
        npop = len(rows)
        members = sparse.csr_matrix(
            (
                np.ones(npop, dtype=signals.dtype),
                (inverse.ravel(), np.arange(npop)),
            ),
            shape=(len(unique), npop),
        )
        summed = members @ signals.reshape(npop, -1)
        rows = unique
        signals = summed.reshape((len(unique),) + signals.shape[1:])

    # The signal axes follow the image's
    shape = (int(npix[0]), int(npix[1])) + signals.shape[1:]
    signals = signals.reshape(len(rows), -1)

    # With more signals than profiles (e.g. a data cube) it is much faster
    # to image each profile once and then multiply by the signals, so swap
    # the signals for a diagonal flagging the profiles with something to
    # emit (the extension warns about any of those with no light to image)
    spectra = None
    if signals.shape[1] > len(rows):
        spectra = signals
        signals = np.diag(signals.any(axis=1).astype(signals.dtype))

    # Make every image at once
    imgs = make_parametric_images(
        np.ascontiguousarray(signals),
        rows,
        float(resolution.ndview),
        int(npix[0]),
        int(npix[1]),
        len(rows),
        IMAGE_TOLERANCE,
        signals.shape[1],
        nthreads,
    )

    # Give each profile's image its signals (matmul is slow for a single
    # profile, where a broadcast product does the same job)
    if spectra is not None and len(rows) == 1:
        imgs = imgs.reshape(-1, 1) * spectra
    elif spectra is not None:
        imgs = imgs.reshape(-1, len(rows)) @ spectra

    return imgs.reshape(shape)


def _standardize_sph_kernel(kernel):
    """Return an SPH kernel lookup array for smoothing backends.

    Args:
        kernel (np.ndarray or kernel_functions.Kernel):
            Either a raw kernel lookup array or a ``Kernel`` instance.

    Returns:
        np.ndarray:
            The contiguous lookup array expected by the C extension.
    """
    # Accept Kernel objects at public call sites and extract the lookup table
    # only when we actually need to call the backend.
    if hasattr(kernel, "get_kernel"):
        kernel = kernel.get_kernel()

    # The kernel lookup table is generated internally so we build it at
    # float64 explicitly (it is tiny and the backend interpolates in double).
    return np.ascontiguousarray(kernel, dtype=np.float64)


def _validate_centered_coordinates(cent_coords, *, warn_only=False):
    """Ensure coordinates are centred on zero along each axis.

    Args:
        cent_coords (unyt_array, float):
            The centred coordinates to validate.
        warn_only (bool):
            If True, only issue a warning if the coordinates are not centred.
            If False, raise an exception.

    Raises:
        InconsistentArguments:
            If the coordinates are not centred and warn_only is False.
    """
    # Nothing to do for empty coordinates
    if cent_coords.size == 0:
        return

    # Determine the tolerance for centering based on the span of the
    # coordinates to allow for relative precision in the centering check.
    # (the extremes are found one axis at a time on the bare array, which is
    # far quicker than reducing along the particles for lots of particles)
    axes = np.asarray(cent_coords).reshape(cent_coords.shape[0], -1).T
    coord_min = np.array([axis.min() for axis in axes])
    coord_max = np.array([axis.max() for axis in axes])
    span = np.max(np.abs(coord_max - coord_min))
    tolerance = (
        span * _CENTERING_TOLERANCE if span != 0 else _CENTERING_TOLERANCE
    )

    # Coordinates should straddle zero (or sit very near zero) in every axis
    spans_zero = np.all(
        (coord_min <= tolerance) & (coord_max >= -tolerance)
    ) or np.all(np.isclose(axes, 0, atol=tolerance, rtol=0.0))
    centred = spans_zero
    if centred:
        return

    # Not centred, either warn or raise
    units = getattr(cent_coords, "units", "")
    msg = (
        "Coordinates must be centered for imaging"
        f" (got min={coord_min} {units} and max={coord_max} {units})."
    )
    if warn_only:
        warn(msg)
    else:
        raise exceptions.InconsistentArguments(msg)


def _validate_coordinate_extent(bounds, coords, centre, *, warn_only=False):
    """Ensure coordinates are centred using the extent the backend found.

    The smoothed backends find the minimum and maximum of the coordinates
    while they read them, so the check needs no pass over the particles.

    Args:
        bounds (np.ndarray of float):
            The minimum then the maximum of the coordinates along each axis
            (6 values).
        coords (unyt_array of float):
            The coordinates the extent is of.
        centre (np.ndarray of float):
            The centre the backend subtracted from the coordinates (None if
            they were already centred).
        warn_only (bool):
            If True, only issue a warning if the coordinates are not centred.
            If False, raise an exception.

    Raises:
        InconsistentArguments:
            If the coordinates are not centred and warn_only is False.
    """
    # Nothing to do without any particles
    if coords.shape[0] == 0:
        return

    # Centre the extent if the backend centred the coordinates
    extent = bounds.reshape(2, 3)
    if centre is not None:
        extent = extent - np.asarray(centre)

    # The centring check only needs the extremes along each axis, which is
    # exactly what we have
    _validate_centered_coordinates(
        unyt_array(extent, coords.units), warn_only=warn_only
    )


def _standardize_imaging_units(
    resolution,
    fov,
    emitter,
    cosmo=None,
    include_smoothing_lengths=False,
):
    """Standardize all imaging inputs to the same unit system.

    This function ensures that resolution, fov, and emitter coordinates
    are all in the same unit system (either all angular or all Cartesian).
    If they are in different systems, it converts them to a common system
    using the provided cosmology and the emitter's redshift.

    The target system is determined by the resolution units:
    - If resolution is angular, everything will be converted to angular
    - If resolution is Cartesian, everything will be converted to Cartesian

    This should be called at the start of any imaging operation to ensure
    consistent units throughout.

    IMPORTANT: This function does NOT modify the emitter's underlying data.
    It returns new coordinate arrays.

    Args:
        resolution (unyt_quantity):
            The size of a pixel. Can be in angular (e.g., arcsec) or
            Cartesian (e.g., kpc) units.
        fov (unyt_quantity/tuple of unyt_quantity):
            The width of the image. Can be in angular or Cartesian units.
            If a single value is given it will be used for both axes.
        emitter (Stars/BlackHoles/BlackHole):
            The emitter object containing the coordinates (and optionally
            smoothing lengths) to standardize.
        cosmo (astropy.cosmology.Cosmology, optional):
            The cosmology object used for unit conversions. Required if
            any inputs are in different unit systems.
        include_smoothing_lengths (bool):
            If True, also standardize and return smoothing lengths from
            the emitter. Default is False.

    Returns:
        tuple:
            - standardized_resolution (unyt_quantity)
            - standardized_fov (unyt_array)
            - standardized_coordinates (unyt_array)
            - standardized_smoothing_lengths (unyt_array or None)
              Only returned if include_smoothing_lengths=True, otherwise None

    Raises:
        InconsistentArguments:
            If inputs are in different unit systems but cosmo or
            emitter.redshift are not available.

    Examples:
        >>> # All Cartesian - no conversion needed
        >>> res, fov, coords, smls = _standardize_imaging_units(
        ...     0.1 * kpc,
        ...     10 * kpc,
        ...     emitter,
        ...     include_smoothing_lengths=True,
        ... )
        >>> # Mixed units - conversion needed
        >>> res, fov, coords, smls = _standardize_imaging_units(
        ...     0.1 * arcsecond,
        ...     10 * kpc,
        ...     emitter,
        ...     cosmo=cosmo,
        ...     include_smoothing_lengths=True,
        ... )
    """
    from unyt import arcsecond, kpc

    # Validate resolution is a unyt object
    if not isinstance(resolution, (unyt_quantity, unyt_array)):
        raise exceptions.InconsistentArguments(
            "Resolution must be a unyt_quantity or unyt_array. "
            f"Got {type(resolution).__name__}."
        )

    # Validate fov is a unyt object
    if not isinstance(fov, (unyt_quantity, unyt_array)):
        raise exceptions.InconsistentArguments(
            "Field of view (fov) must be a unyt_quantity or unyt_array. "
            f"Got {type(fov).__name__}."
        )

    # Ensure fov has an entry for each axis if it doesn't already
    if isinstance(fov, unyt_quantity):
        fov = unyt_array((fov.value, fov.value), fov.units)
    elif fov.size == 1:
        fov = unyt_array((fov.value, fov.value), fov.units)

    # Validate emitter has required attributes (getting the centred
    # coordinates once, centring them makes a copy every time we ask)
    emitter_coords = getattr(emitter, "centered_coordinates", None)
    if emitter_coords is None:
        raise exceptions.InconsistentArguments(
            "Emitter must have 'centered_coordinates' attribute. "
            f"Got {type(emitter).__name__} which does not have this attribute."
        )

    if include_smoothing_lengths and not hasattr(emitter, "smoothing_lengths"):
        raise exceptions.InconsistentArguments(
            "Emitter must have 'smoothing_lengths' attribute when "
            "include_smoothing_lengths=True. "
            f"Got {type(emitter).__name__} which does not have this attribute."
        )

    # Get the redshift from the emitter
    redshift = getattr(emitter, "redshift", None)

    # Determine the target unit system based on resolution
    resolution_is_angular = unit_is_compatible(resolution, arcsecond)
    resolution_is_cartesian = unit_is_compatible(resolution, kpc)

    if not resolution_is_angular and not resolution_is_cartesian:
        raise exceptions.InconsistentArguments(
            "Resolution must be in either angular (e.g., arcsec) or "
            f"Cartesian (e.g., kpc) units. Got {resolution.units}."
        )

    # Get the smoothing lengths if we need them (we already have the
    # centred coordinates from above)
    emitter_smls = (
        emitter.smoothing_lengths if include_smoothing_lengths else None
    )

    # Validate that coordinates are unyt arrays
    if not isinstance(emitter_coords, unyt_array):
        raise exceptions.InconsistentArguments(
            "Emitter centered_coordinates must be a unyt_array. "
            f"Got {type(emitter_coords).__name__}."
        )

    # Validate smoothing lengths if requested
    if emitter_smls is not None and not isinstance(emitter_smls, unyt_array):
        raise exceptions.InconsistentArguments(
            "Emitter smoothing_lengths must be a unyt_array. "
            f"Got {type(emitter_smls).__name__}."
        )

    # Check if conversion is needed
    coords_compatible = unit_is_compatible(resolution, emitter_coords.units)
    fov_compatible = unit_is_compatible(resolution, fov.units)
    smls_compatible = emitter_smls is None or unit_is_compatible(
        resolution, emitter_smls.units
    )

    # If everything is already compatible, return copies to avoid
    # accidentally modifying the emitter
    if coords_compatible and fov_compatible and smls_compatible:
        standardized_coords = emitter_coords.copy()
        standardized_fov = fov.copy()
        standardized_smls = (
            emitter_smls.copy() if emitter_smls is not None else None
        )
        return (
            resolution,
            standardized_fov,
            standardized_coords,
            standardized_smls,
        )

    # Need to convert - check we have the required cosmology and redshift
    if cosmo is None or redshift is None:
        raise exceptions.InconsistentArguments(
            "Cannot convert between angular and Cartesian units without "
            "both a cosmology and the emitter's redshift. "
            f"Got resolution={resolution.units}, "
            f"emitter coords={emitter_coords.units}, "
            f"fov={fov.units}, cosmo={cosmo}, redshift={redshift}."
        )

    # Convert everything to the target system (based on resolution)
    if resolution_is_angular:
        # Convert to angular units
        if not coords_compatible:
            standardized_coords = spatial_to_angular_at_z(
                emitter_coords, cosmo, redshift
            )
        else:
            standardized_coords = emitter_coords.copy()

        if not fov_compatible:
            standardized_fov = spatial_to_angular_at_z(fov, cosmo, redshift)
        else:
            standardized_fov = fov.copy()

        if emitter_smls is not None and not smls_compatible:
            standardized_smls = spatial_to_angular_at_z(
                emitter_smls, cosmo, redshift
            )
        elif emitter_smls is not None:
            standardized_smls = emitter_smls.copy()
        else:
            standardized_smls = None

    else:  # resolution_is_cartesian
        # Convert to Cartesian units
        if not coords_compatible:
            standardized_coords = angular_to_spatial_at_z(
                emitter_coords, cosmo, redshift
            )
        else:
            standardized_coords = emitter_coords.copy()

        if not fov_compatible:
            standardized_fov = angular_to_spatial_at_z(fov, cosmo, redshift)
        else:
            standardized_fov = fov.copy()

        if emitter_smls is not None and not smls_compatible:
            standardized_smls = angular_to_spatial_at_z(
                emitter_smls, cosmo, redshift
            )
        elif emitter_smls is not None:
            standardized_smls = emitter_smls.copy()
        else:
            standardized_smls = None

    return resolution, standardized_fov, standardized_coords, standardized_smls


def _get_imaging_unit_scales(resolution, fov, emitter, cosmo=None):
    """Get the factors putting an emitter's particles in the image's units.

    This is _standardize_imaging_units for the smoothed backends, which
    convert the particles themselves as they read them. So rather than
    converted copies of the coordinates and smoothing lengths we only need
    the factors that would convert them.

    Args:
        resolution (unyt_quantity):
            The size of a pixel (angular or Cartesian).
        fov (unyt_quantity/tuple of unyt_quantity):
            The width of the image (angular or Cartesian).
        emitter (Stars/BlackHoles):
            The emitter whose coordinates and smoothing lengths will be
            imaged.
        cosmo (astropy.cosmology.Cosmology, optional):
            The cosmology, needed when converting between angular and
            Cartesian units.

    Returns:
        tuple:
            - standardized_resolution (unyt_quantity)
            - standardized_fov (unyt_array)
            - coord_scale (unyt_quantity): What 1 of the emitter's
              coordinate units is on the image (in units compatible with
              the resolution's).
            - sml_scale (unyt_quantity): The same for the smoothing lengths.

    Raises:
        InconsistentArguments:
            If the emitter has no centre or smoothing lengths, or the units
            can't be converted (see _standardize_imaging_units).
    """
    # We can't centre the particles without a centre
    if emitter.centre is None:
        raise exceptions.InconsistentArguments(
            "Can't centre coordinates without a centre."
        )

    # And we can't smooth them without smoothing lengths
    if getattr(emitter, "smoothing_lengths", None) is None:
        raise exceptions.InconsistentArguments(
            "Smoothed particle imaging requires smoothing_lengths. "
            "The emitter must have a smoothing_lengths attribute."
        )

    # Standardise a single stand-in particle with a coordinate and smoothing
    # length of 1, what comes back is what 1 of the emitter's units is in
    # the image's
    # NOTE: this only works while every conversion is a simple scaling. If
    # _standardize_imaging_units ever does anything else to the coordinates
    # (a proper projection, say) this needs rethinking.
    stand_in = SimpleNamespace(
        centered_coordinates=unyt_array(
            np.ones((1, 3)), emitter.coordinates.units
        ),
        smoothing_lengths=unyt_array(
            np.ones(1), emitter.smoothing_lengths.units
        ),
        redshift=getattr(emitter, "redshift", None),
    )
    resolution, fov, coords, smls = _standardize_imaging_units(
        resolution=resolution,
        fov=fov,
        emitter=stand_in,
        cosmo=cosmo,
        include_smoothing_lengths=True,
    )

    return resolution, fov, coords[0, 0], smls[0]


def _get_particle_imaging_geometry(resolution, fov, emitter, cosmo, img_type):
    """Get a particle emitter's geometry ready for an image or cube.

    The resolution, fov and the emitter's geometry are put in the same unit
    system (see _standardize_imaging_units). For the histogram backends (and
    black holes, which are always a histogram) that means converted, centred
    copies of the coordinates. The smoothed backends convert and centre the
    particles themselves as they read them, so they get the emitter's own
    arrays along with the centre and the factors to do it with.

    Args:
        resolution (unyt_quantity):
            The size of a pixel (angular or Cartesian).
        fov (unyt_quantity/tuple of unyt_quantity):
            The width of the image (angular or Cartesian).
        emitter (Stars/BlackHoles):
            The emitter to image.
        cosmo (astropy.cosmology.Cosmology):
            The cosmology, needed when converting between angular and
            Cartesian units.
        img_type (str):
            The type of image to make, "hist" or "smoothed".

    Returns:
        tuple:
            - standardized_resolution (unyt_quantity)
            - standardized_fov (unyt_array)
            - coords (unyt_array): The coordinates to hand the backend.
            - smls (unyt_array): The smoothing lengths to hand the backend
              (None for a histogram).
            - centre (np.ndarray): The centre the smoothed backend should
              subtract from the coordinates (None if they are centred).
            - coord_scale (unyt_quantity): What 1 of the coordinates' units
              is on the image (None if they are converted).
            - sml_scale (unyt_quantity): The same for the smoothing lengths.

    Raises:
        InconsistentArguments:
            If a smoothed image is asked for without smoothing lengths, or
            the units can't be converted (see _standardize_imaging_units).
    """
    # Smoothed? Then we only need the conversion factors, not converted
    # copies (black holes are always a histogram whatever was asked for)
    if img_type == "smoothed" and getattr(emitter, "name", None) != (
        "Black Holes"
    ):
        resolution, fov, coord_scale, sml_scale = _get_imaging_unit_scales(
            resolution=resolution,
            fov=fov,
            emitter=emitter,
            cosmo=cosmo,
        )
        return (
            resolution,
            fov,
            emitter.coordinates,
            emitter.smoothing_lengths,
            emitter.centre.ndview,
            coord_scale,
            sml_scale,
        )

    # Otherwise, get converted and centred copies
    resolution, fov, coords, smls = _standardize_imaging_units(
        resolution=resolution,
        fov=fov,
        emitter=emitter,
        cosmo=cosmo,
        include_smoothing_lengths=img_type == "smoothed",
    )

    # Validate that smoothing lengths exist for smoothed particle imaging
    if img_type == "smoothed" and smls is None:
        raise exceptions.InconsistentArguments(
            "Smoothed particle imaging requires smoothing_lengths. "
            "The emitter must have a smoothing_lengths attribute."
        )

    return resolution, fov, coords, smls, None, None, None


def _get_backend_scale(arr, scale, spatial_units):
    """Get the factor converting an array into the image's spatial units.

    Args:
        arr (unyt_array of float):
            The coordinates or smoothing lengths to convert.
        scale (unyt_quantity):
            What 1 of the array's units is on the image (see
            _get_imaging_unit_scales), or None if the array's units are
            already compatible with the image's.
        spatial_units (unyt.Unit):
            The spatial units of the image.

    Returns:
        float: The factor the backend multiplies the array by.
    """
    # Already compatible? Then it's just a unit conversion
    if scale is None:
        return get_attr_unit_conversion(arr.units, spatial_units)

    return float(scale.ndview) * get_attr_unit_conversion(
        scale.units, spatial_units
    )


def _get_backend_geometry(coords, smoothing_lengths):
    """Get the bare particle geometry arrays for the smoothed backends.

    No copies are made unless the backend can't read the arrays as they are.

    Args:
        coords (unyt_array of float):
            The coordinates of the particles.
        smoothing_lengths (unyt_array of float):
            The smoothing lengths of the particles.

    Returns:
        tuple:
            - coords (np.ndarray): The contiguous coordinates.
            - smoothing_lengths (np.ndarray): The contiguous smoothing
              lengths.
    """
    # Strip off the units
    coords = coords.ndview
    smoothing_lengths = smoothing_lengths.ndview

    # The backend only reads floats
    if coords.dtype.kind != "f":
        coords = coords.astype(np.float64)
    if smoothing_lengths.dtype.kind != "f":
        smoothing_lengths = smoothing_lengths.astype(np.float64)

    return np.ascontiguousarray(coords), np.ascontiguousarray(
        smoothing_lengths
    )


@timed("_generate_image_particle_hist")
def _generate_image_particle_hist(
    img,
    signal,
    coordinates,
    normalisation=None,
):
    """Generate a histogram image for a particle emitter.

    Args:
        img (Image):
            The image to create.
        signal (unyt_array, float):
            The signal of each particle to be sorted into pixels.
        coordinates (unyt_array, float):
            The coordinates of the particles.
        normalisation (unyt_quantity, float):
            The normalisation to apply to the image.

    Returns:
        Image: The histogram image.
    """
    with timer("_generate_image_particle_hist.setup"):
        # Ensure the signal is a 1D array and is a compatible size with the
        # coordinates
        if signal.ndim != 1:
            raise exceptions.InconsistentArguments(
                "Signal must be a 1D array for a histogram image"
                f" (got {signal.ndim})."
            )
        if signal.size != coordinates.shape[0]:
            raise exceptions.InconsistentArguments(
                "Signal and coordinates must be the same size"
                f" for a histogram image (got {signal.size} and "
                f"{coordinates.shape[0]})."
            )

        # Ensure the coordinates are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point
        if not unit_is_compatible(coordinates, img.resolution.units):
            raise exceptions.InconsistentArguments(
                "Coordinates must be compatible with the image resolution "
                f"units (got {coordinates.units} and {img.resolution.units})."
            )

        # Ensure coordinates have been centred
        _validate_centered_coordinates(coordinates, warn_only=True)

        # Strip off and store the units on the signal if they are present
        if isinstance(signal, (unyt_quantity, unyt_array)):
            img.units = signal.units
            signal = signal.value

        # Return an empty image if there are no particles
        if signal.size == 0:
            img.arr = np.zeros(img.npix, dtype=signal.dtype)
            return img.arr * img.units if img.units is not None else img.arr

        # Unpack the image properties and ensure we agree on the units
        spatial_units = img.resolution.units
        fov = img.fov.to_value(spatial_units)

        # Convert coordinates and smoothing lengths to the correct units and
        # strip them off
        coordinates = convert_in_place(coordinates, spatial_units).ndview

    with timer("_generate_image_particle_hist.generate"):
        # Include normalisation in the original signal if we have one
        # (we'll divide by it later)
        if normalisation is not None:
            # Make sure we are working on a copy of the signal so as not to
            # modify the original
            signal = signal.copy()
            signal *= normalisation.value

        img.arr = np.histogram2d(
            coordinates[:, 0],
            coordinates[:, 1],
            bins=(
                np.linspace(-fov[0] / 2, fov[0] / 2, img.npix[0] + 1),
                np.linspace(-fov[1] / 2, fov[1] / 2, img.npix[1] + 1),
            ),
            weights=signal,
        )[0]

        # The histogram computes in float64; cast the (small) image back so
        # it inherits the signal dtype.
        sig_dtype = getattr(signal, "dtype", None)
        if sig_dtype is not None and img.arr.dtype != sig_dtype:
            img.arr = img.arr.astype(sig_dtype)

    # Normalise the image by the normalisation if applicable
    if normalisation is not None:
        with timer("_generate_image_particle_hist.normalise"):
            norm_img = np.histogram2d(
                coordinates[:, 0],
                coordinates[:, 1],
                bins=(
                    np.linspace(-fov[0] / 2, fov[0] / 2, img.npix[0] + 1),
                    np.linspace(-fov[1] / 2, fov[1] / 2, img.npix[1] + 1),
                ),
                weights=normalisation.value,
            )[0]

            img.arr /= norm_img

    return img


def _generate_images_particle_hist(
    imgs,
    coordinates,
    signals,
    normalisations=None,
):
    """Generate histogram images for a particle emitter.

    This is a wrapper around _generate_image_particle_hist to allow for
    multiple signals to be passed in at once to generate an ImageCollection.

    Args:
        imgs (ImageCollection):
            The image collection to create the images for.
        coordinates (unyt_array, float):
            The coordinates of the particles.
        signals (dict):
            The signals to use for the images. The resulting Images will be
            labelled with the keys of this dict.
        normalisations (dict):
            The normalisations to use for the images. The keys must match the
            keys in signals. If not provided, normalisation is set to None.

    Returns:
        ImageCollection: An image collection containing the histogram images.
    """
    # Avoid cyclic imports
    from synthesizer.imaging import Image

    # Loop over the signals and create the images
    for key, signal in signals.items():
        # Create an Image object for this filter
        img = Image(imgs.resolution, imgs.fov)

        # Get the image for this filter
        imgs[key] = _generate_image_particle_hist(
            img,
            signal,
            coordinates=coordinates,
            normalisation=normalisations[key]
            if normalisations is not None and key in normalisations
            else None,
        )

    return imgs


@timed("_generate_image_particle_smoothed")
def _generate_image_particle_smoothed(
    img,
    signal,
    cent_coords,
    smoothing_lengths,
    kernel,
    kernel_threshold,
    nthreads,
    normalisation=None,
):
    """Generate smoothed images for a particle emitter.

    Args:
        img (Image):
            The image object to populate with the image.
        signal (unyt_array of float):
            The signal of each particle to be sorted into pixels.
        cent_coords (unyt_array of float):
            The centred coordinates of the particles. These will be converted
            to the image resolution units. These will be shifted to fall in the
            range [0, FOV].
        smoothing_lengths (unyt_array of float):
            The smoothing lengths of the particles. These will be converted to
            the image resolution units.
        kernel (np.ndarray or kernel_functions.Kernel):
            The kernel lookup table, or a ``Kernel`` instance to extract it
            from.
        kernel_threshold (float):
            The threshold for the kernel. Particles with a kernel value
            below this threshold are included in the image.
        nthreads (int):
            The number of threads to use when smoothing the image. This
            only applies to particle imaging.
        normalisation (unyt_quantity of float):
            The optional normalisation to apply to the image.

    Returns:
        Image: The smoothed image.
    """
    with timer("_generate_image_particle_smoothed.setup"):
        # Avoid cyclic imports
        from synthesizer.imaging import Image

        # Ensure the signal is a 1D array and is a compatible size with the
        # coordinates and smoothing lengths
        if signal.ndim != 1:
            raise exceptions.InconsistentArguments(
                "Signal must be a 1D array for a smoothed image"
                f" (got {signal.ndim})."
            )
        if signal.size != cent_coords.shape[0]:
            raise exceptions.InconsistentArguments(
                "Signal and coordinates must be the same size"
                f" for a smoothed image (got {signal.size} and "
                f"{cent_coords.shape[0]})."
            )
        if signal.size != smoothing_lengths.shape[0]:
            raise exceptions.InconsistentArguments(
                "Signal and smoothing lengths must be the same size"
                f" for a smoothed image (got {signal.size} and "
                f"{smoothing_lengths.shape[0]})."
            )
        if cent_coords.shape[0] != smoothing_lengths.shape[0]:
            raise exceptions.InconsistentArguments(
                "Coordinates and smoothing lengths must be the same size"
                f" for a smoothed image (got {cent_coords.shape[0]} and "
                f"{smoothing_lengths.shape[0]})."
            )

        # Ensure the coordinates are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point
        if not unit_is_compatible(cent_coords, img.resolution.units):
            raise exceptions.InconsistentArguments(
                "Coordinates must be compatible with the image resolution "
                f"units (got {cent_coords.units} and {img.resolution.units})."
            )

        # Ensure the smoothing lengths are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point
        if not unit_is_compatible(smoothing_lengths, img.resolution.units):
            raise exceptions.InconsistentArguments(
                "Smoothing lengths must be compatible with the image "
                f"resolution units (got {smoothing_lengths.units} and "
                f"{img.resolution.units})."
            )

        # Ensure coordinates have been centred
        _validate_centered_coordinates(cent_coords)

        # Get the spatial units we'll work with
        spatial_units = img.resolution.units

        # Unpack the image properties we need
        fov = img.fov.to_value(spatial_units)
        res = img.resolution.to_value(spatial_units)

        # Shift the centred coordinates by half the FOV
        # (this is to ensure the image is centered on the emitter)
        _coords = cent_coords.to(spatial_units).ndview
        _coords[:, 0] += fov[0] / 2.0
        _coords[:, 1] += fov[1] / 2.0
        _smoothing_lengths = convert_in_place(
            smoothing_lengths, spatial_units
        ).ndview

        # Apply normalisation to original signal if needed
        if normalisation is not None:
            # Make sure we are working on a copy of the signal so as not to
            # modify the original
            signal = signal.copy()
            signal *= normalisation.value

    # Convert the public kernel input into the lookup array used by the
    # smoothing backend.
    # The kernels always end at the support radius (see kernel_gamma)
    if kernel_threshold != 1:
        raise exceptions.InconsistentArguments(
            "Kernel truncation isn't supported, kernel_threshold must be 1 "
            f"(got {kernel_threshold}). The kernel size comes from the "
            "particles' kernel_gamma."
        )

    kernel_arr = _standardize_sph_kernel(kernel)

    # Get the (npix_x, npix_y, Nimg) array of images
    imgs_arr = make_img(
        np.ascontiguousarray(signal),
        np.ascontiguousarray(_smoothing_lengths),
        np.ascontiguousarray(_coords),
        kernel_arr,
        res,
        img.npix[0],
        img.npix[1],
        cent_coords.shape[0],
        kernel_threshold,
        kernel_arr.size,
        1,
        nthreads,
    )

    # Store the image array into the image object
    img.arr = imgs_arr[:, :, 0]
    img.units = (
        signal.units
        if isinstance(signal, (unyt_quantity, unyt_array))
        else None
    )

    # Apply the normalisation if needed
    if normalisation is not None:
        with timer("_generate_image_particle_smoothed.normalise"):
            norm_img = Image(resolution=img.resolution, fov=img.fov)
            norm_img = _generate_image_particle_smoothed(
                norm_img,
                signal=normalisation,
                cent_coords=cent_coords,
                smoothing_lengths=smoothing_lengths,
                kernel=kernel,
                kernel_threshold=kernel_threshold,
                nthreads=nthreads,
            )

            # Normalise the image by the normalisation property
            img.arr /= norm_img.arr

    return img


@timed("_generate_images_particle_smoothed")
def _generate_images_particle_smoothed(
    imgs,
    signals,
    cent_coords,
    smoothing_lengths,
    labels,
    kernel,
    kernel_threshold,
    nthreads,
    normalisations=None,
    centre=None,
    coord_scale=None,
    sml_scale=None,
):
    """Generate smoothed images for a particle emitter.

    The coordinates and smoothing lengths are never copied here, the backend
    converts, centres and shifts them as it reads them.

    Args:
        imgs (ImageCollection):
            The image collection to populate with the images.
        signals (unyt_array of float):
            The signals of each particle to be sorted into pixels. This should
            be (Nimg, Nparticles) in shape.
        cent_coords (unyt_array of float):
            The centred coordinates of the particles (or the uncentred
            coordinates if centre is given). These will be
            converted to the image resolution units. These will be shifted
            to fall in the range [0, FOV].
        smoothing_lengths (unyt_array of float):
            The smoothing lengths of the particles. These will be converted
            to the image resolution units.
        labels (list):
            The labels of the signals to use for the images. This must have a
            length equal to the number of images in the collection.
        kernel (np.ndarray or kernel_functions.Kernel):
            The kernel lookup table, or a ``Kernel`` instance to extract it
            from.
        kernel_threshold (float):
            The threshold for the kernel. Particles with a kernel value
            below this threshold are included in the image.
        nthreads (int):
            The number of threads to use when smoothing the image. This
            only applies to particle imaging.
        normalisations (dict):
            The normalisations to use for the images. The keys must match the
            labels of the signals. If not provided, normalisation is set to
            None.
        centre (np.ndarray of float):
            The centre to subtract from the coordinates, in the units of
            the coordinates. If not provided the coordinates must already
            be centred.
        coord_scale (unyt_quantity):
            What 1 of the coordinates' units is on the image, for coordinates
            whose units aren't compatible with the image resolution's (e.g.
            Cartesian coordinates on an angular image). If not provided the
            units of the coordinates must be compatible.
        sml_scale (unyt_quantity):
            The same for the smoothing lengths.

    Returns:
        ImageCollection: An image collection containing the smoothed images.
    """
    with timer("_generate_images_particle_smoothed.setup"):
        # Avoid cyclic imports
        from synthesizer.imaging import Image

        # Ensure the signals are 2D arrays and are compatible sizes with the
        # coordinates and smoothing lengths and the number of images
        if signals.ndim != 2:
            raise exceptions.InconsistentArguments(
                "Signals must be a 2D array for a smoothed image"
                f" (got {signals.ndim})."
            )
        if signals.shape[1] != cent_coords.shape[0]:
            raise exceptions.InconsistentArguments(
                "Signals and coordinates must be the same size"
                f" for a smoothed image (got {signals.shape[1]} and "
                f"{cent_coords.shape[0]})."
            )
        if signals.shape[1] != smoothing_lengths.shape[0]:
            raise exceptions.InconsistentArguments(
                "Signals and smoothing lengths must be the same size"
                f" for a smoothed image (got {signals.shape[1]} and "
                f"{smoothing_lengths.shape[0]})."
            )
        if cent_coords.shape[0] != smoothing_lengths.shape[0]:
            raise exceptions.InconsistentArguments(
                "Coordinates and smoothing lengths must be the same size"
                f" for a smoothed image (got {cent_coords.shape[0]} and "
                f"{smoothing_lengths.shape[0]})."
            )
        if signals.shape[0] != len(labels):
            raise exceptions.InconsistentArguments(
                "Signals should have an entry for each signal "
                f"label (got {signals.shape[0]} and {len(labels)})."
            )

        # Ensure the coordinates are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point
        if coord_scale is None and not unit_is_compatible(
            cent_coords, imgs.resolution.units
        ):
            raise exceptions.InconsistentArguments(
                "Coordinates must be compatible with the image resolution "
                f"units (got {cent_coords.units} and {imgs.resolution.units})."
            )

        # Ensure the smoothing lengths are compatible with the fov/resolution
        # Note that the resolution and fov are already guaranteed to be
        # compatible with each other at this point
        if sml_scale is None and not unit_is_compatible(
            smoothing_lengths, imgs.resolution.units
        ):
            raise exceptions.InconsistentArguments(
                "Smoothing lengths must be compatible with the image "
                f"resolution units (got {smoothing_lengths.units} and "
                f"{imgs.resolution.units})."
            )

        # The normalisation images are made from already centred coordinates
        # in compatible units
        if normalisations is not None and not (
            centre is None and coord_scale is None and sml_scale is None
        ):
            raise exceptions.InconsistentArguments(
                "Normalised images need centred coordinates in units "
                "compatible with the image resolution, centre, coord_scale "
                "and sml_scale can't be used with normalisations."
            )

        # Get the spatial units we'll work with
        spatial_units = imgs.resolution.units

        # Unpack the image properties we need
        fov = imgs.fov.to_value(spatial_units)
        res = imgs.resolution.to_value(spatial_units)

        # Get the factors converting the coordinates and smoothing lengths
        # into the image's units
        coord_scale = _get_backend_scale(
            cent_coords, coord_scale, spatial_units
        )
        sml_scale = _get_backend_scale(
            smoothing_lengths, sml_scale, spatial_units
        )

        # Get the offsets shifting the coordinates by half the FOV (this is
        # to ensure the image is centered on the emitter), centring them
        # first if they aren't already
        offset = fov / 2.0
        if centre is not None:
            offset = offset - np.asarray(centre)[:2] * coord_scale

        # The backend applies all of that as it reads the particles, and
        # tells us the extent of the coordinates while it is at it
        _coords, _smoothing_lengths = _get_backend_geometry(
            cent_coords, smoothing_lengths
        )
        bounds = np.empty(6)

        # Apply normalisation to original signal if needed
        if normalisations is not None:
            # Make sure we are working on a copy of the signals so as not to
            # modify the original
            signals = signals.copy()

            # Apply the normalisation to the corresponding signal
            for ind, key in enumerate(labels):
                signals[ind, :] *= normalisations[key].value

        # In the C++ extension we want to be dealing with (Npart, Nimg)
        # signals to make the most of cache locality, so we transpose them.
        signals = signals.T

    # Convert the public kernel input into the lookup array used by the
    # smoothing backend.
    # The kernels always end at the support radius (see kernel_gamma)
    if kernel_threshold != 1:
        raise exceptions.InconsistentArguments(
            "Kernel truncation isn't supported, kernel_threshold must be 1 "
            f"(got {kernel_threshold}). The kernel size comes from the "
            "particles' kernel_gamma."
        )

    kernel_arr = _standardize_sph_kernel(kernel)

    # Get the (Nimg, npix_x, npix_y) array of images
    imgs_arr = make_img(
        np.ascontiguousarray(signals),
        _smoothing_lengths,
        _coords,
        kernel_arr,
        res,
        imgs.npix[0],
        imgs.npix[1],
        cent_coords.shape[0],
        kernel_threshold,
        kernel_arr.size,
        signals.shape[1],
        nthreads,
        coord_scale,
        sml_scale,
        offset[0],
        offset[1],
        bounds,
    )

    # Ensure coordinates have been centred
    _validate_coordinate_extent(bounds, cent_coords, centre, warn_only=True)

    # Apply units if needs be
    if isinstance(signals, (unyt_quantity, unyt_array)):
        with timer("_generate_images_particle_smoothed.apply_units"):
            imgs_arr = unyt_array(
                imgs_arr,
                units=signals.units,
            )

    # Store the image arrays on the image collection (this will
    # automatically convert them to Image objects)
    with timer("_generate_images_particle_smoothed.unpack"):
        for ind, key in enumerate(labels):
            imgs[key] = imgs_arr[:, :, ind]

    # Apply normalisation if needed
    if normalisations is not None:
        with timer("_generate_images_particle_smoothed.normalise"):
            for ind, key in enumerate(labels):
                norm_img = Image(resolution=imgs.resolution, fov=imgs.fov)
                norm_img = _generate_image_particle_smoothed(
                    norm_img,
                    signal=normalisations[key],
                    cent_coords=cent_coords,
                    smoothing_lengths=smoothing_lengths,
                    kernel=kernel,
                    kernel_threshold=kernel_threshold,
                    nthreads=nthreads,
                )

                # Normalise the image by the normalisation property
                imgs[key].arr /= norm_img.arr

    return imgs


@timed("_generate_image_parametric_smoothed")
def _generate_image_parametric_smoothed(
    img,
    signal,
    morphology,
    nthreads,
    normalisation=None,
):
    """Generate a smoothed image for a parametric emitter.

    This is the parametric parallel of _generate_image_particle_smoothed,
    with the profile of each population standing in for the coordinates and
    smoothing lengths of each particle.

    Args:
        img (Image):
            The image object to populate with the image.
        signal (unyt_array of float):
            The signal of each population to be sorted into pixels (a single
            value for a single population).
        morphology (MorphologyBase):
            The morphology of the populations. These will be converted to
            the image resolution units.
        nthreads (int):
            The number of threads to use when smoothing the image.
        normalisation (unyt_quantity of float):
            The optional normalisation to apply to the image.

    Returns:
        Image: The smoothed image.
    """
    with timer("_generate_image_parametric_smoothed.setup"):
        # Get the profile of each population in the image's units
        profiles = _get_image_profiles(morphology, img.resolution)
        npop = profiles.shape[0]

        # Ensure the signal is a 1D array with an entry for each population
        signal = signal.reshape(-1)
        if signal.size != npop:
            raise exceptions.InconsistentArguments(
                "Signal and morphology must describe the same number of "
                f"populations for a smoothed image (got {signal.size} "
                f"and {npop})."
            )

        # Get the signals to image, with the normalisation (and the signal
        # weighted by it) imaged in the same call if we have one
        units = (
            signal.units
            if isinstance(signal, (unyt_quantity, unyt_array))
            else None
        )
        values = np.asarray(getattr(signal, "ndview", signal))
        if normalisation is not None:
            # (a single normalisation applies to every population)
            norm = np.broadcast_to(
                np.asarray(getattr(normalisation, "ndview", normalisation)),
                values.shape,
            )
            # (scaled by its largest value, which cancels in the ratio, so
            # the product can't overflow single precision)
            scale = np.max(np.abs(norm))
            if scale > 0:
                norm = norm / scale
            # (at the signal's floating point precision, as a copy so the
            # original is untouched)
            weighted = values.astype(np.result_type(values.dtype, np.float32))
            weighted *= norm
            values = np.stack((weighted, norm.astype(weighted.dtype)), axis=1)

    # Get the (npix_x, npix_y) image(s) (the helper handles the dtype)
    arr = _make_parametric_images(
        profiles,
        values,
        img.resolution,
        img.npix,
        nthreads,
    )

    # Normalise the image by the normalisation property if needed
    if normalisation is not None:
        with timer("_generate_image_parametric_smoothed.normalise"):
            arr = arr[..., 0] / arr[..., 1]
    img.arr = arr
    img.units = units

    return img


@timed("_generate_images_parametric_smoothed")
def _generate_images_parametric_smoothed(
    imgs,
    signals,
    morphology,
    labels,
    nthreads,
    normalisations=None,
):
    """Generate smoothed images for a parametric emitter.

    This is the parametric parallel of _generate_images_particle_smoothed,
    with the profile of each population standing in for the coordinates and
    smoothing lengths of each particle.

    Args:
        imgs (ImageCollection):
            The image collection to populate with the images.
        signals (unyt_array of float):
            The signals to be sorted into pixels, with shape (Nimg, Npop),
            or (Nimg,) for a single population.
        morphology (MorphologyBase):
            The morphology of the populations. These will be converted to
            the image resolution units.
        labels (list of str):
            The labels of the signals. The resulting Images will be
            labelled with these.
        nthreads (int):
            The number of threads to use when smoothing the image.
        normalisations (dict):
            The normalisations to use for the images. The keys must match the
            labels of the signals. If not provided, normalisation is set to
            None.

    Returns:
        ImageCollection: An image collection containing the smoothed images.
    """
    with timer("_generate_images_parametric_smoothed.setup"):
        # Get the profile of each population in the image's units
        profiles = _get_image_profiles(morphology, imgs.resolution)
        npop = profiles.shape[0]

        # Ensure we have a signal for each label and each population
        if signals.shape[0] != len(labels):
            raise exceptions.InconsistentArguments(
                "Signals should have an entry for each signal "
                f"label (got {signals.shape[0]} and {len(labels)})."
            )
        signals = signals.reshape(len(labels), -1)
        if signals.shape[1] != npop:
            raise exceptions.InconsistentArguments(
                "Signals and morphology must describe the same number of "
                f"populations for a smoothed image (got {signals.shape[1]} "
                f"and {npop})."
            )

        # Strip off the units of the signals for later
        units = (
            signals.units
            if isinstance(signals, (unyt_quantity, unyt_array))
            else None
        )
        signals = np.asarray(signals)

        # Apply normalisation to original signal if needed. Each label's
        # normalisation is imaged alongside the signals so the populations
        # are only integrated over the pixels once
        nimg = len(labels)
        if normalisations is not None:
            norms = np.empty(signals.shape)
            for ind, key in enumerate(labels):
                norms[ind, :] = normalisations[key].ndview
            signals = np.concatenate([signals * norms, norms])

        # In the C++ extension we want to be dealing with (Npop, Nimg)
        # signals to make the most of cache locality, so we transpose them.
        signals = signals.T

    # Get the (npix_x, npix_y, Nimg) array of images (the helper handles the
    # signal dtype)
    imgs_arr = _make_parametric_images(
        profiles,
        signals,
        imgs.resolution,
        imgs.npix,
        nthreads,
    )

    # Normalise each image by its normalisation property's image
    if normalisations is not None:
        with timer("_generate_images_parametric_smoothed.normalise"):
            imgs_arr = imgs_arr[:, :, :nimg] / imgs_arr[:, :, nimg:]

    # Apply units if needs be
    if units is not None:
        with timer("_generate_images_parametric_smoothed.apply_units"):
            imgs_arr = unyt_array(
                imgs_arr,
                units=units,
            )

    # Store the image arrays on the image collection (this will
    # automatically convert them to Image objects)
    with timer("_generate_images_parametric_smoothed.unpack"):
        for ind, key in enumerate(labels):
            imgs[key] = imgs_arr[:, :, ind]

    return imgs


@timed("_generate_parametric_image_collections")
def _generate_parametric_image_collections(
    photometries,
    resolution,
    fov,
    morphology,
    nthreads,
):
    """Generate the image collections of several parametric models at once.

    Every model's photometry is imaged in a single call so the populations'
    profiles are only integrated over the pixels once, however many models
    and filters there are.

    Args:
        photometries (dict):
            The PhotometryCollection of each model, keyed by model label.
        resolution (unyt_quantity):
            The resolution of the images.
        fov (unyt_quantity/tuple, unyt_quantity):
            The width of the images.
        morphology (MorphologyBase):
            The morphology of the populations.
        nthreads (int):
            The number of threads to use when smoothing the images.

    Returns:
        dict:
            The ImageCollection of each model, keyed by model label.
    """
    # Avoid cyclic imports
    from synthesizer.imaging import ImageCollection

    # Stack every model's filters into one set of signals, in the first
    # model's units (photometry can be converted in place, so the models
    # needn't share units)
    keys = [
        (label, code)
        for label, phot in photometries.items()
        for code in phot.filter_codes
    ]
    units = next(iter(photometries.values())).photometry.units
    signals = np.concatenate(
        [
            (
                phot.photometry.ndview
                if phot.photometry.units == units
                else phot.photometry.ndview
                * get_attr_unit_conversion(phot.photometry.units, units)
            ).reshape(len(phot.filter_codes), -1)
            for phot in photometries.values()
        ]
    )

    # Make every image at once
    imgs = ImageCollection(resolution=resolution, fov=fov)
    imgs = _generate_images_parametric_smoothed(
        imgs=imgs,
        signals=unyt_array(signals, units, bypass_validation=True),
        morphology=morphology,
        labels=[str(ind) for ind in range(len(keys))],
        nthreads=nthreads,
    )

    # Split the images back into each model's collection
    out = {
        label: ImageCollection(resolution=resolution, fov=fov)
        for label in photometries
    }
    for ind, (label, code) in enumerate(keys):
        out[label][code] = imgs[str(ind)]
    return out


@timed("_generate_image_collection_generic")
def _generate_image_collection_generic(
    instrument,
    photometry,
    fov,
    img_type,
    kernel,
    kernel_threshold,
    nthreads,
    emitter,
    cosmo,
):
    """Generate an image collection for a generic emitter.

    This function can be used to avoid repeating image generation code in
    wrappers elsewhere in the code. It'll produce an image collection based
    on the input photometry.

    Particle based imaging can either be hist or smoothed, while parametric
    imaging can only be smoothed.

    Args:
        instrument (Instrument):
            The instrument to create the images for.
        photometry (PhotometryCollection):
            The photometry to use for the images. This should be a a collection
            of 2D arrays of photometry with shape (Nfilters, Nparticles).
        fov (unyt_quantity/tuple, unyt_quantity):
            The width of the image.
        img_type (str):
            The type of image to create. Options are "hist" or "smoothed".
        kernel (str):
            The array describing the kernel. This is derived from the
            kernel_functions module. (Only applicable to particle imaging)
        kernel_threshold (float):
            The threshold for the kernel. Particles with a kernel value
            below this threshold are included in the image. (Only
            applicable to particle imaging)
        nthreads (int):
            The number of threads to use when smoothing the image. This
            only applies to particle imaging.
        emitter (Stars/BlackHoles/BlackHole):
            The emitter object to create the images for.
        cosmo (astropy.cosmology.Cosmology):
            A cosmology object defining the cosmology to use for the images.
            This is only relevant for angular images where a conversion to
            projected angular coordinates is needed.

    Returns:
        ImageCollection
            An image collection object containing the images.
    """
    # Avoid cyclic imports
    from synthesizer.imaging import ImageCollection
    from synthesizer.particle import Particles

    # For particle emitters, standardize units to ensure resolution, fov,
    # and emitter data are all in the same system (both angular or both
    # Cartesian). Parametric emitters handle their own geometry via
    # their morphology and don't need this standardization.
    # NOTE: This does NOT modify the emitter's underlying data
    # (the smoothed backend converts the particles itself so there we only
    # need the conversion factors, not converted copies)
    centre = coord_scale = sml_scale = None
    if isinstance(emitter, Particles):
        (
            resolution,
            fov,
            coords,
            smls,
            centre,
            coord_scale,
            sml_scale,
        ) = _get_particle_imaging_geometry(
            instrument.resolution, fov, emitter, cosmo, img_type
        )
    else:
        # Parametric emitters: keep original resolution/fov, skip coord
        # standardization
        resolution = instrument.resolution
        fov = fov
        coords = smls = None

    # Create the image collection
    imgs = ImageCollection(
        resolution=resolution,
        fov=fov,
    )

    # Make the image handling the different types of image creation
    # NOTE: Black holes are always a histogram, safer to just hack this here
    # since a user can set the "global" method as smoothed for a galaxy
    # with both stars and black holes.
    if (img_type == "hist" and isinstance(emitter, Particles)) or (
        getattr(emitter, "name", None) == "Black Holes"
    ):
        # Use the standardized coordinates (already in correct units)
        return _generate_images_particle_hist(
            imgs,
            coordinates=coords,
            signals=photometry,
        )

    elif img_type == "hist":
        raise exceptions.InconsistentArguments(
            "Parametric images can only be made using the smoothed image type."
        )

    elif img_type == "smoothed" and isinstance(emitter, Particles):
        # Use the standardized coordinates and smoothing lengths
        # (already in correct units)
        return _generate_images_particle_smoothed(
            imgs=imgs,
            signals=photometry.photometry,
            cent_coords=coords,
            smoothing_lengths=smls,
            labels=photometry.filter_codes,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            centre=centre,
            coord_scale=coord_scale,
            sml_scale=sml_scale,
        )

    elif img_type == "smoothed":
        # FYI, the parametric imaging handles the angular vs cartesian
        # image properties internally so we don't need to worry about it here
        return _generate_images_parametric_smoothed(
            imgs=imgs,
            signals=photometry.photometry,
            morphology=emitter.morphology,
            labels=photometry.filter_codes,
            nthreads=nthreads,
        )

    else:
        raise exceptions.UnknownImageType(
            f"Unknown img_type {img_type} for a {type(emitter)} emitter. "
            " (Options are 'hist' (only for particle based emitters)"
            " or 'smoothed')"
        )

    return imgs


def _generate_line_map_collection_generic(
    instrument,
    lines,
    fov,
    img_type,
    kernel,
    kernel_threshold,
    nthreads,
    emitter,
    cosmo,
    quantity="luminosity",
):
    """Generate a line map collection for a generic emitter.

    This mirrors :func:`_generate_image_collection_generic`, but rather than
    projecting a `PhotometryCollection` (one signal per filter) it projects a
    `LineCollection` (one signal per requested emission line), producing one
    `Image` (line map) per line id.

    Particle based mapping can either be hist or smoothed, while parametric
    mapping can only be smoothed.

    Args:
        instrument (Instrument):
            The instrument to create the maps for.
        lines (LineCollection):
            The lines to use for the maps.
        fov (unyt_quantity/tuple, unyt_quantity):
            The width of the map.
        img_type (str):
            The type of map to create. Options are "hist" or "smoothed".
        kernel (str):
            The array describing the kernel. This is derived from the
            kernel_functions module. (Only applicable to particle mapping)
        kernel_threshold (float):
            The threshold for the kernel. Particles with a kernel value
            below this threshold are included in the map. (Only
            applicable to particle mapping)
        nthreads (int):
            The number of threads to use when smoothing the map. This
            only applies to particle mapping.
        emitter (Stars/BlackHoles/BlackHole):
            The emitter object to create the maps for.
        cosmo (astropy.cosmology.Cosmology):
            A cosmology object defining the cosmology to use for the maps.
            This is only relevant for angular maps where a conversion to
            projected angular coordinates is needed.
        quantity (str):
            Either "luminosity" or "flux", selecting which LineCollection
            attribute is mapped.

    Returns:
        ImageCollection
            An image collection containing one line map (Image) per line id.
    """
    # Avoid cyclic imports
    from synthesizer.imaging import ImageCollection
    from synthesizer.particle import Particles

    # Pull out the signal array (and its per-line labels) we are mapping
    if quantity not in ("luminosity", "flux"):
        raise exceptions.InconsistentArguments(
            f"Unknown quantity {quantity} for line maps. Options are "
            "'luminosity' or 'flux'."
        )
    signal = getattr(lines, quantity)
    if signal is None:
        raise exceptions.MissingAttribute(
            f"LineCollection has no {quantity} data. Did you forget to call "
            "get_flux?"
            if quantity == "flux"
            else f"LineCollection has no {quantity} data."
        )
    line_ids = [str(line_id) for line_id in lines.line_ids]

    # For particle emitters, standardize units to ensure resolution, fov,
    # and emitter data are all in the same system (both angular or both
    # Cartesian). Parametric emitters handle their own geometry via
    # their morphology and don't need this standardization.
    # (the smoothed backend converts the particles itself so there we only
    # need the conversion factors, not converted copies)
    centre = coord_scale = sml_scale = None
    if isinstance(emitter, Particles):
        (
            resolution,
            fov,
            coords,
            smls,
            centre,
            coord_scale,
            sml_scale,
        ) = _get_particle_imaging_geometry(
            instrument.resolution, fov, emitter, cosmo, img_type
        )
    else:
        resolution = instrument.resolution
        fov = fov
        coords = smls = None

    # Create the image collection
    imgs = ImageCollection(
        resolution=resolution,
        fov=fov,
    )

    # Make the image handling the different types of image creation
    # NOTE: Black holes are always a histogram, safer to just hack this here
    # since a user can set the "global" method as smoothed for a galaxy
    # with both stars and black holes.
    if (img_type == "hist" and isinstance(emitter, Particles)) or (
        getattr(emitter, "name", None) == "Black Holes"
    ):
        signal_dict = {
            line_id: signal[..., i] for i, line_id in enumerate(line_ids)
        }
        return _generate_images_particle_hist(
            imgs,
            coordinates=coords,
            signals=signal_dict,
        )

    elif img_type == "hist":
        raise exceptions.InconsistentArguments(
            "Parametric images can only be made using the smoothed image type."
        )

    elif img_type == "smoothed" and isinstance(emitter, Particles):
        # The C++ backend expects the signal axis first, (Nlines, Nparticles),
        # whereas LineCollection stores it with the line axis last.
        return _generate_images_particle_smoothed(
            imgs=imgs,
            signals=signal.T,
            cent_coords=coords,
            smoothing_lengths=smls,
            labels=line_ids,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            centre=centre,
            coord_scale=coord_scale,
            sml_scale=sml_scale,
        )

    elif img_type == "smoothed":
        # The C++ backend expects the signal axis first, (Nlines, Npop),
        # whereas LineCollection stores it with the line axis last.
        return _generate_images_parametric_smoothed(
            imgs=imgs,
            signals=signal.T,
            morphology=emitter.morphology,
            labels=line_ids,
            nthreads=nthreads,
        )

    else:
        raise exceptions.UnknownImageType(
            f"Unknown img_type {img_type} for a {type(emitter)} emitter. "
            " (Options are 'hist' (only for particle based emitters)"
            " or 'smoothed')"
        )

    return imgs


def _combine_image_collections(images, label, model_cache):
    """Combine multiple image collections into a single image collection.

    Args:
        images: Dictionary of existing images.
        label: The label of the combined image to create.
        model_cache: The model parameter cache to use for lookup.

    Returns:
        ImageCollection: The combined images.

    Raises:
        MissingModel: If label not found in model_cache.
        MissingImage: If any required component images are missing.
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

    # Find the images we need to combine from the provided model cache
    combine_keys = model_cache[label]["combine"]

    # Validate all combine_keys exist in images
    missing_keys = [key for key in combine_keys if key not in images]
    if missing_keys:
        raise exceptions.MissingImage(
            f"Cannot combine images for '{label}': missing images for "
            f"{', '.join(missing_keys)}"
        )

    # Get all the images to add
    combine_imgs = [images[key] for key in combine_keys]

    # Combine the images
    combined_img = deepcopy(combine_imgs[0])
    for img in combine_imgs[1:]:
        combined_img += img

    return combined_img


def _prepare_component_image_labels(
    labels: list[str],
    model_cache: dict,
    remove_missing: bool = False,
) -> tuple[list[str], list[str]]:
    """Split component image labels into combined and generated labels.

    This function checks if any of the requested labels can be combined
    from other labels already in the request, avoiding unnecessary generation.

    Args:
        labels (list of str):
            The requested image labels (already fully expanded).
        model_cache (dict):
            The model parameter cache from the component emitter.
        remove_missing (bool):
            Whether to remove labels missing from the model cache entirely.

    Returns:
        tuple of list of str:
            - combine_labels: Labels that can be combined from others.
            - generate_labels: Labels that must be generated directly.
    """
    combine_labels_set = set()
    generate_labels = []
    labels_set = set(labels)

    # Check each label to see if it can be combined from others already in
    # the list
    for label in labels:
        # Skip if not in cache
        if label not in model_cache:
            if not remove_missing:
                generate_labels.append(label)
            continue

        # Check if this label has combine keys
        combine_keys = model_cache[label].get("combine", [])

        # If all combine keys are already in our list, we can combine instead
        # of generate
        if combine_keys and all(key in labels_set for key in combine_keys):
            combine_labels_set.add(label)
        else:
            # Either no combine keys, or not all dependencies are in the list
            generate_labels.append(label)

    # Sort combine_labels in dependency order (dependencies first)
    combine_labels = []
    added = set()

    def add_in_order(label):
        """Add label after its dependencies."""
        if label in added or label not in model_cache:
            return
        # Add dependencies first
        combine_keys = model_cache[label].get("combine", [])
        for key in combine_keys:
            if key in combine_labels_set:
                add_in_order(key)
        # Then add this label
        if label not in added:
            combine_labels.append(label)
            added.add(label)

    # Add all combine labels in order to ensure dependencies are met before
    # we try to combine them
    for label in combine_labels_set:
        add_in_order(label)

    return combine_labels, generate_labels


def _prepare_galaxy_image_labels(
    labels: list[str],
    model_cache: dict,
) -> tuple[list[str], dict[str, list[str]]]:
    """Prepare galaxy-level image generation by routing to components.

    This function takes the requested labels and recursively expands
    galaxy-level combination models, routing component-level labels to
    the appropriate emitters. Component labels are recursively expanded
    until we get to the actual labels each component needs to handle.

    Args:
        labels (list of str):
            The requested image labels.
        model_cache (dict):
            The combined model parameter cache from all components and galaxy.

    Returns:
        tuple:
            - galaxy_combine_labels (list of str): Labels for galaxy-level
              combinations.
            - component_labels_by_emitter (dict): Dict mapping emitter type
              to list of labels that emitter needs to handle.
    """
    # Track galaxy-level combinations and all labels needed
    galaxy_combine_labels = []
    all_component_labels = set()
    visited = set()

    # Recursively expand galaxy-level models
    def expand_galaxy_label(label):
        """Recursively expand a label with cycle protection."""
        # Skip if already visited (cycle protection)
        if label in visited:
            return

        # Skip if not in cache
        if label not in model_cache:
            return

        # Mark as visited to prevent cycles
        visited.add(label)

        # Get the emitter for this model
        emitter = model_cache[label].get("emitter", None)

        # If this is a galaxy-level model, expand it
        if emitter == "galaxy":
            # Check if it's a combination model
            combine_keys = model_cache[label].get("combine", [])
            if combine_keys:
                # Recursively expand the combination keys first so that
                # dependencies are combined before their parents
                for key in combine_keys:
                    expand_galaxy_label(key)
                # Then add this label if not already present
                if label not in galaxy_combine_labels:
                    galaxy_combine_labels.append(label)
        else:
            # This is a component-level label
            if label not in all_component_labels:
                all_component_labels.add(label)

    # Expand all requested labels
    for label in labels:
        expand_galaxy_label(label)

    # Now route component labels to the appropriate emitters
    component_labels_by_emitter = {}
    for label in all_component_labels:
        if label in model_cache:
            emitter = model_cache[label].get("emitter", None)
            if emitter is not None:
                if emitter not in component_labels_by_emitter:
                    component_labels_by_emitter[emitter] = []
                component_labels_by_emitter[emitter].append(label)

    return galaxy_combine_labels, component_labels_by_emitter
