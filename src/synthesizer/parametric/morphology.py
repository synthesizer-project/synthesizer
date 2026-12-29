"""A submodule for defining parametric morphologies for use in making images.

This module provides a base class for defining parametric morphologies, and
specific classes for the Sersic profile and point sources. The base class
provides a common interface for defining morphologies, and the specific classes
provide the functionality for the Sersic profile and point sources.

Example usage::

    # Import the module
    from synthesizer import morphology

    # Define a Sersic profile
    sersic = morphology.Sersic(r_eff=10.0, sersic_index=4, ellipticity=0.5)

    # Define a point source
    point_source = morphology.PointSource(offset=[0.0, 0.0])
"""

from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import scipy.special
from unyt import kpc, mas, unyt_array
from unyt.dimensions import angle, length

from synthesizer import exceptions
from synthesizer.imaging.image_generators import (
    _GAUSSIAN,
    _POINT,
    _SERSIC,
    _get_image_rows,
    _make_parametric_images,
    _new_image_row,
    _restrict_image_row,
)
from synthesizer.synth_warnings import deprecation, warn
from synthesizer.units import accepts, unit_is_compatible
from synthesizer.utils import TableFormatter
from synthesizer.utils.util_funcs import get_attr_unit_conversion

# The number of samples per pixel along each axis used to integrate a profile
# over each pixel (rather than sampling it at the pixel centre)
DEFAULT_SUPERSAMPLE = 5


def _in_units(value, units):
    """Get the values of a quantity in a set of units.

    Args:
        value (unyt_array/unyt_quantity):
            The quantity.
        units (unyt.Unit):
            The units to get the values in.

    Returns:
        np.ndarray:
            The values in the units (always a new array, so the caller is
            free to work on it in place).

    Raises:
        UnitConversionError:
            If the quantity can't be converted to the units.
    """
    return value.ndview * get_attr_unit_conversion(value.units, units)


class MorphologyBase(ABC):
    """A base class holding common methods for parametric morphologies.

    Attributes:
        r_eff_kpc (float): The effective radius in kpc.
        r_eff_mas (float): The effective radius in milliarcseconds.
        sersic_index (float): The Sersic index.
        ellipticity (float): The ellipticity.
        theta (float): The rotation angle.
        cosmo (astropy.cosmology): The cosmology object.
        redshift (float): The redshift.
        grid (astropy.modeling.models.Sersic2D): The Sersic2D model in
            kpc.
        model_mas (astropy.modeling.models.Sersic2D): The Sersic2D model in
    """

    def plot_density_grid(self, resolution, npix):
        """Make a quick density plot.

        Args:
            resolution (float):
                The resolution (in the same units provded to the child class).
            npix (int):
                The number of pixels.
        """
        bins = resolution * (np.arange(npix) - (npix - 1) / 2)

        xx, yy = np.meshgrid(bins, bins, indexing="ij")

        img = self.compute_density_grid(xx, yy)[0]

        plt.figure()
        plt.imshow(
            np.log10(img).T,
            origin="lower",
            interpolation="nearest",
            vmin=-1,
            vmax=2,
        )
        plt.show()

    @abstractmethod
    def compute_density_grid(self, *args):
        """Compute the density grid from coordinate grids.

        This is a place holder method to be overwritten by child classes.
        """
        pass

    def _keeps_profile(self, name):
        """Check the profile is the one one of our methods was written for.

        A child overriding compute_density_grid changes the profile itself,
        so anything it inherits describing the parent's profile (its imaging
        extension parameters or its total) no longer applies.

        Args:
            name (str):
                The name of the method describing the profile.

        Returns:
            bool:
                Whether compute_density_grid comes from the class defining
                the method.
        """
        # Find the class the method comes from and see whether the profile
        # still comes from there too
        cls = type(self)
        owner = next(c for c in cls.__mro__ if name in vars(c))
        return cls.compute_density_grid is owner.compute_density_grid

    @staticmethod
    def _get_coordinate_grids(resolution, npix, offset=(0.0, 0.0)):
        """Get the coordinates of each pixel centre.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            offset (tuple of float):
                An offset from each pixel centre in units of the pixel size
                (used to sample within each pixel).

        Returns:
            tuple of unyt_array:
                The x and y coordinate of each pixel centre, each with
                shape (npix[0], npix[1]).
        """
        # Define 1D bin centres of each pixel, spaced by the resolution and
        # symmetric about the origin
        xbin_centres = resolution.value * (
            np.arange(npix[0]) - (npix[0] - 1) / 2 + offset[0]
        )
        ybin_centres = resolution.value * (
            np.arange(npix[1]) - (npix[1] - 1) / 2 + offset[1]
        )

        # Convert the 1D grid into 2D grids coordinate grids (with x along the
        # first axis, as in an image)
        xx, yy = np.meshgrid(xbin_centres, ybin_centres, indexing="ij")
        return (
            unyt_array(xx, resolution.units, bypass_validation=True),
            unyt_array(yy, resolution.units, bypass_validation=True),
        )

    @staticmethod
    def _get_subpixel_offsets(supersample):
        """Get the offsets of the samples within a pixel.

        Args:
            supersample (int):
                The number of samples along each axis.

        Returns:
            list of tuple:
                The (x, y) offset of each sample in units of the pixel size.
        """
        # Spread the samples evenly across the pixel
        steps = (np.arange(supersample) + 0.5) / supersample - 0.5
        return [(dx, dy) for dx in steps for dy in steps]

    def get_total(self, units):
        """Get the integral of the profile over the whole plane.

        Children with a closed form total override this, otherwise images
        are normalised to the light inside the field of view.

        Args:
            units (unyt.Unit):
                The units the coordinates (and the area) are in.

        Returns:
            float or None:
                The total, or None if unknown.
        """
        return None

    @accepts(resolution=(kpc, mas))
    def get_density_grid(
        self, resolution, npix, supersample=None, nthreads=1, **kwargs
    ):
        """Get the fraction of the light falling in each pixel.

        The profile is integrated over each pixel and normalised by its total
        over the whole plane, so light outside the field of view is lost
        rather than pushed back into it. The profiles the parametric imaging
        extension knows (Sersic2D, Gaussian2D and PointSource) are
        integrated there to a relative tolerance of IMAGE_TOLERANCE (see
        synthesizer.imaging.image_generators), or a few times that for
        pixels at a cusp or straddling an annulus edge (see
        synthesizer.imaging.extensions.parametric_image). Pixels holding
        a negligible share of the light (less than about 1e-10 of it) aren't
        held to this tolerance. Any other profile
        is sampled on a supersample x supersample grid within each pixel,
        and normalised by its total if it has one, otherwise to the light
        inside the field of view.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            supersample (int):
                The number of samples per pixel along each axis for profiles
                the imaging extension doesn't know (defaults to
                DEFAULT_SUPERSAMPLE).
            nthreads (int):
                The number of threads to use.
            **kwargs:
                Additional keyword arguments to pass to the
                compute_density_grid method.

        Returns:
            np.ndarray:
                The fraction of the light in each pixel.
        """
        # Fall back on the default sampling
        if supersample is None:
            supersample = DEFAULT_SUPERSAMPLE

        # The profiles the imaging extension knows are integrated there (a
        # population morphology needs a signal per population, see
        # get_weighted_density_grid)
        if not kwargs and not isinstance(self, PopulationMorphology):
            rows = _get_image_rows(self, resolution)
            if rows is not None:
                return _make_parametric_images(
                    rows, np.ones((1, 1)), resolution, npix, nthreads
                )[..., 0]

        # Average the profile over samples within each pixel
        density_grid = 0.0
        offsets = self._get_subpixel_offsets(supersample)
        for offset in offsets:
            xx, yy = self._get_coordinate_grids(resolution, npix, offset)
            grid, _ = self.compute_density_grid(xx, yy, **kwargs)
            density_grid = density_grid + np.asarray(grid)
        density_grid = density_grid / len(offsets)

        # Normalise by the total over the plane if we know it (a child
        # changing the profile doesn't have its parent's total)
        total = (
            self.get_total(resolution.units)
            if not kwargs and self._keeps_profile("get_total")
            else None
        )
        if total is None:
            # Nothing in the field of view leaves the grid empty
            total_in_fov = np.sum(density_grid)
            if total_in_fov <= 0:
                warn(
                    f"The {self.__class__.__name__} morphology has no light "
                    "in the image at this resolution, its emission will be "
                    "missing from it."
                )
                return density_grid
            return density_grid / total_in_fov
        return density_grid * float(resolution.ndview) ** 2 / total

    def get_weighted_density_grid(self, resolution, npix, signals, nthreads=1):
        """Get the density grid times the signal of the population.

        A single morphology describes a single population, see
        PopulationMorphology for morphologies describing several.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            signals (np.ndarray):
                The signal of the population, with shape (1, ...). Any
                trailing axes (e.g. wavelength) are kept in the result.
            nthreads (int):
                The number of threads to use.

        Returns:
            np.ndarray:
                The weighted density grid with shape (npix[0], npix[1], ...).

        Raises:
            InconsistentArguments:
                If there are signals for more than one population.
        """
        # We only describe a single population
        signals = np.asarray(signals)
        if len(signals) != 1:
            raise exceptions.InconsistentArguments(
                f"{self.__class__.__name__} describes a single population "
                f"but got signals for {len(signals)}."
            )

        # Spread the signal over the density grid
        density = self.get_density_grid(resolution, npix, nthreads=nthreads)
        return (
            density.reshape(density.shape + (1,) * (signals.ndim - 1))
            * signals[0]
        )

    def __str__(self):
        """Return a summary of the morphology.

        Returns:
            str: A string representation of the morphology.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table(self.__class__.__name__)


class PointSource(MorphologyBase):
    """A class holding a PointSource profile.

    This is a morphology where a single cell of the density grid is populated.

    Attributes:
        cosmo (astropy.cosmology):
            The cosmology object.
        redshift (float):
            The redshift.
        offset_kpc (float):
            The offset of the point source relative to the centre of the
            image in kpc.
    """

    @accepts(offset=(kpc, mas))
    def __init__(
        self,
        offset=np.array([0.0, 0.0]) * kpc,
        cosmo=None,
        redshift=None,
    ):
        """Initialise the morphology.

        If a cosmology and redshift are provided, the offset will be
        converted to both kpc and milliarcseconds (mas) for use in the
        compute_density_grid method. If only one is provided then the
        inputs to compute_density_grid must match the units of the

        Args:
            offset (unyt_array/float):
                The [x,y] offset in angular or physical units from the centre
                of the image. The default (0,0) places the source in the centre
                of the image.
            cosmo (astropy.cosmology.Cosmology):
                The cosmology object. Only required for conversions that make
                both kpc and mas models available.
            redshift (float):
                The redshift of the source. Only required for conversions that
                make both kpc and mas models available.

        """
        # Store offset in kpc or mas
        self.offset_kpc = None
        self.offset_mas = None
        if offset.units.dimensions == length:
            self.offset_kpc = offset
        elif offset.units.dimensions == angle:
            self.offset_mas = offset

        # Associate the cosmology and redshift to this object
        self.cosmo = cosmo
        self.redshift = redshift

        # If cosmology and redshift have been provided we can calculate both
        # models
        if cosmo is not None and redshift is not None:
            # Compute conversion
            kpc_proper_per_mas = (
                self.cosmo.kpc_proper_per_arcmin(redshift).to("kpc/mas").value
                * kpc
                / mas
            )

            # Calculate one offset from the other depending on what
            # we've been given.
            if self.offset_kpc is not None:
                self.offset_mas = self.offset_kpc / kpc_proper_per_mas
            else:
                self.offset_kpc = self.offset_mas * kpc_proper_per_mas

    def _get_image_params(self, resolution):
        """Get the imaging extension's parameters of the point source.

        Args:
            resolution (unyt_quantity): The resolution of the grid.

        Returns:
            np.ndarray: The profile parameters (see _get_image_rows).

        Raises:
            InconsistentArguments:
                If the point source has no offset in the kind of units
                (length or angle) the resolution is in.
        """
        # Get the offset in the kind of units the image is in
        units = resolution.units
        offset = (
            self.offset_kpc if units.dimensions == length else self.offset_mas
        )
        if offset is None:
            raise exceptions.InconsistentArguments(
                f"A {units} offset must be provided to the PointSource "
                f"morphology for a {units} grid."
            )
        offset = _in_units(offset, units)
        return _new_image_row(_POINT, offset[0], offset[1])

    @accepts(xx=(kpc, mas), yy=(kpc, mas))
    def compute_density_grid(self, xx, yy):
        """Compute the density grid.

        This acts as a wrapper to astropy functionality (defined above) which
        only work in units of kpc or milliarcseconds (mas)

        Args:
            xx: array-like (unyt_array of float):
                x values on a 2D grid.
            yy: array-like (unyt_array of float):
                y values on a 2D grid.

        Returns:
            tuple:
                np.ndarray:
                    The density grid produced
                float:
                    The normalisation factor for the density grid.
        """
        # Create empty density grid
        image = np.zeros(xx.shape)

        # Get the units of the coordinate grids
        units = xx.units
        if not unit_is_compatible(yy, units):
            raise exceptions.InconsistentUnits(
                f" xx and yy in incompatible units: {xx.units} and {yy.units}"
            )

        if units == kpc and self.offset_kpc is not None:
            # find the pixel corresponding to the supplied offset
            i = np.argmin(np.fabs(xx[:, 0] - self.offset_kpc[0]))
            j = np.argmin(np.fabs(yy[0] - self.offset_kpc[1]))
            # set the pixel value to 1.0
            image[i, j] = 1.0
            return image, 1.0
        elif units == kpc and self.offset_kpc is None:
            raise exceptions.InconsistentArguments(
                "A kpc offset must be provided to the PointSource "
                "morphology if the coordinate grids are in kpc units."
            )

        elif units == mas and self.offset_mas is not None:
            # find the pixel corresponding to the supplied offset
            i = np.argmin(np.fabs(xx[:, 0] - self.offset_mas[0]))
            j = np.argmin(np.fabs(yy[0] - self.offset_mas[1]))
            # set the pixel value to 1.0
            image[i, j] = 1.0
            return image, 1.0
        elif units == mas and self.offset_mas is None:
            raise exceptions.InconsistentArguments(
                "A mas offset must be provided to the PointSource "
                "morphology if the coordinate grids are in mas units."
            )

        else:
            raise exceptions.InconsistentArguments(
                "Only kpc and milliarcsecond (mas) units are supported "
                "for morphologies."
            )


class Gaussian2D(MorphologyBase):
    """A class holding a 2-dimensional Gaussian distribution.

    This is a morphology where a 2-dimensional Gaussian density grid is
    populated based on provided x and y values.

    Attributes:
        x_mean: (float):
            The mean of the Gaussian along the x-axis.
        y_mean: (float):
            The mean of the Gaussian along the y-axis.
        stddev_x: (float):
            The standard deviation along the x-axis.
        stddev_y: (float):
            The standard deviation along the y-axis.
        rho: (float):
            The population correlation coefficient between x and y.
    """

    @accepts(
        x_mean=(kpc, mas),
        y_mean=(kpc, mas),
        stddev_x=(kpc, mas),
        stddev_y=(kpc, mas),
    )
    def __init__(self, x_mean, y_mean, stddev_x, stddev_y, rho=0):
        """Initialise the morphology.

        Args:
            x_mean (unyt_quantity of float): The mean of the Gaussian along
                the x-axis.
            y_mean (unyt_quantity of float): The mean of the Gaussian along
                the y-axis.
            stddev_x (unyt_quantity of float): The standard deviation along
                the x-axis.
            stddev_y (unyt_quantity of float): The standard deviation along
                the y-axis.
            rho: (float):
                The population correlation coefficient between x and y.
        """
        self.x_mean = x_mean
        self.y_mean = y_mean
        self.stddev_x = stddev_x
        self.stddev_y = stddev_y
        self.rho = rho

    @accepts(x=(kpc, mas), y=(kpc, mas))
    def compute_density_grid(self, x, y):
        """Compute density grid.

        Args:
            x (unyt_array of float):
                x values on a 2D grid.
            y (unyt_array of float):
                y values on a 2D grid.

        Returns:
            np.ndarray:
                A 2D array representing the Gaussian density values at each
                (x, y) point.
            float:
                The normalisation factor for the Gaussian density grid.

        Raises:
            ValueError:
                If either x or y is None.
        """
        # Define covariance matrix
        cov_mat = unyt_array(
            [
                [self.stddev_x**2, (self.rho * self.stddev_x * self.stddev_y)],
                [(self.rho * self.stddev_x * self.stddev_y), self.stddev_y**2],
            ],
            self.stddev_x.units,
        )

        # Ensure x and y are in compatiable units with x_mean and y_mean
        if not unit_is_compatible(x, self.x_mean.units):
            raise exceptions.InconsistentUnits(
                f"x units ({x.units}) must be compatible with "
                f"x_mean units ({self.x_mean.units})"
            )
        if not unit_is_compatible(y, self.y_mean.units):
            raise exceptions.InconsistentUnits(
                f"y units ({y.units}) must be compatible with "
                f"y_mean units ({self.y_mean.units})"
            )

        # Invert covariant matrix
        inv_cov = np.linalg.inv(cov_mat)

        # Determinant of covariance matrix
        det_cov = np.linalg.det(cov_mat)

        # Get the relative position of each pixel in the grid
        dx = x - self.x_mean
        dy = y - self.y_mean

        # Stack position deviation along third axis
        stack = np.dstack((dx, dy))

        # Define coefficient of Gaussian
        coeff = 1 / (2 * np.pi * (np.sqrt(det_cov)))

        # Define exponent of Gaussian (need to remove units to avoid incorrect
        # error!)
        exp = np.einsum(
            "...k, kl, ...l->...",
            stack.value,
            inv_cov.value,
            stack.value,
        )

        # Calc Gaussian vals
        g_2d_mat = coeff * np.exp(-0.5 * exp)

        return g_2d_mat.value, np.sum(g_2d_mat.value)

    def _get_covariance(self):
        """Get the covariance matrix (in the units of stddev_x).

        Returns:
            np.ndarray:
                The 2x2 covariance matrix.
        """
        # Get both widths in the same units
        sx = float(self.stddev_x.ndview)
        sy = float(_in_units(self.stddev_y, self.stddev_x.units))
        return np.array(
            [[sx**2, self.rho * sx * sy], [self.rho * sx * sy, sy**2]]
        )

    def get_total(self, units):
        """Get the integral of the profile over the whole plane.

        The profile is a normalised probability density (per unit area in
        the units of stddev_x).

        Args:
            units (unyt.Unit):
                The units the coordinates (and the area) are in.

        Returns:
            float:
                The total.
        """
        return get_attr_unit_conversion(self.stddev_x.units, units) ** 2

    def get_radius(self, x, y):
        """Get the (elliptical) radius of each point.

        Like Sersic2D this is the semi-major axis of the ellipse of constant
        density through the point, so contours of the profile are contours
        of the radius.

        Args:
            x (unyt_array): x values on a 2D grid.
            y (unyt_array): y values on a 2D grid.

        Returns:
            unyt_array: The radius of each point.
        """
        # Get the offset of each point from the centre (in the units of
        # stddev_x)
        units = self.stddev_x.units
        dx = _in_units(x, units)
        dx -= _in_units(self.x_mean, units)
        dy = _in_units(y, units)
        dy -= _in_units(self.y_mean, units)

        # Get the (squared) number of sigma each point is from the centre
        cov = self._get_covariance()
        inv_cov = np.linalg.inv(cov)
        radius = (
            inv_cov[0, 0] * dx**2
            + 2 * inv_cov[0, 1] * dx * dy
            + inv_cov[1, 1] * dy**2
        )

        # Scale to the semi-major axis of the contour through each point
        np.sqrt(radius, out=radius)
        radius *= np.sqrt(np.max(np.linalg.eigvalsh(cov)))
        return unyt_array(radius, units)

    def _get_image_params(self, resolution):
        """Get the imaging extension's parameters of the profile.

        Args:
            resolution (unyt_quantity): The resolution of the grid.

        Returns:
            np.ndarray: The profile parameters (see _get_image_rows).
        """
        # Get the principal axes of the contours (the major axis is last)
        units = resolution.units
        eigvals, eigvecs = np.linalg.eigh(self._get_covariance())
        major = eigvecs[:, 1]

        # Describe the ellipse in the units of the image
        # (a profile narrower than a pixel is integrated in shells near its
        # centre)
        scale = get_attr_unit_conversion(self.stddev_x.units, units)
        return _new_image_row(
            _GAUSSIAN,
            _in_units(self.x_mean, units),
            _in_units(self.y_mean, units),
            np.arctan2(major[1], major[0]),
            np.sqrt(eigvals[0] / eigvals[1]),
            scale=np.sqrt(eigvals[1]) * scale,
            cusp=np.sqrt(eigvals[0]) * scale < float(resolution.ndview),
        )

    def get_enclosed_fraction(self, radius):
        """Get the fraction of the light within an (elliptical) radius.

        Args:
            radius (unyt_array): The radii (see get_radius).

        Returns:
            np.ndarray: The fraction of the total within each radius.
        """
        # Get the radii in units of the major axis' sigma
        sigma_major = np.sqrt(
            np.max(np.linalg.eigvalsh(self._get_covariance()))
        )
        r = _in_units(radius, self.stddev_x.units)
        r /= sigma_major
        return 1.0 - np.exp(-0.5 * r**2)


class Gaussian2DAnnuli(Gaussian2D):
    """A subclass of Gaussian2D that supports masking of concentric annuli.

    Attributes:
        x_mean: (float): The mean of the Gaussian along the x-axis.
        y_mean: (float): The mean of the Gaussian along the y-axis.
        stddev_x: (float): The standard deviation along the x-axis.
        stddev_y: (float): The standard deviation along the y-axis.
        rho: (float): The population correlation coefficient between x and y.
        radii (list of float): The radii defining the annuli.
        annulus (int): Index of the annulus to be used when imaging.
    """

    @accepts(
        x_mean=(kpc, mas),
        y_mean=(kpc, mas),
        stddev_x=(kpc, mas),
        stddev_y=(kpc, mas),
        radii=(kpc, mas),
    )
    def __init__(
        self,
        x_mean,
        y_mean,
        stddev_x,
        stddev_y,
        radii,
        rho=0,
        annulus=None,
    ):
        """Initialise the Gaussian morphology with optional annulus masking.

        Args:
            x_mean (unyt_quantity of float): The mean of the Gaussian along
                the x-axis.
            y_mean (unyt_quantity of float): The mean of the Gaussian along
                the y-axis.
            stddev_x (unyt_quantity of float): The standard deviation along
                the x-axis.
            stddev_y (unyt_quantity of float): The standard deviation along
                the y-axis.
            radii (unyt_array of float): The radii defining the annuli.
            rho (float): The correlation coefficient between x and y.
            annulus (int): The index of the annulus this morphology
                describes, used when imaging.
        """
        deprecation(
            "Gaussian2DAnnuli is deprecated, give a Stars one population "
            "per annulus and use Annuli(Gaussian2D(...), radii) instead."
        )

        # Initialise the parent class
        Gaussian2D.__init__(self, x_mean, y_mean, stddev_x, stddev_y, rho)

        # Ensure x_mean and y_mean are in compatible units with radii
        if not unit_is_compatible(radii, self.x_mean.units):
            raise exceptions.InconsistentUnits(
                f"radii units ({radii.units}) must be compatible with "
                f"x_mean units ({self.x_mean.units})"
            )
        if not unit_is_compatible(radii, self.y_mean.units):
            raise exceptions.InconsistentUnits(
                f"radii units ({radii.units}) must be compatible with "
                f"y_mean units ({self.y_mean.units})"
            )

        # Attach the radii for annuli
        self.radii = radii

        # Add an infinite outer radius for the last annulus unless the user
        # has already defined the last radius as infinity
        if np.isfinite(self.radii[-1]):
            self.radii = np.append(self.radii, np.inf * radii.units)

        # How many annuli are there? (each is bounded by consecutive radii)
        self.n_annuli = len(self.radii) - 1

        # The annulus this morphology describes, used when no annulus is
        # passed to get_density_grid (e.g. when imaging)
        self.annulus = annulus

    @accepts(resolution=(kpc, mas))
    def get_density_grid(self, resolution, npix, nthreads=1, annulus=None):
        """Get the fraction of the annulus' light falling in each pixel.

        The annulus is integrated over each pixel by the parametric imaging
        extension and normalised over its own pixels, so all of its light
        ends up in the image.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            nthreads (int):
                The number of threads to use.
            annulus (int):
                Index of the annulus to be used. Defaults to the annulus
                given at instantiation.

        Returns:
            np.ndarray:
                The fraction of the annulus' light in each pixel.
        """
        # Image the annulus on its own with a signal of one
        rows = [self._get_image_params(resolution, annulus)]
        return _make_parametric_images(
            rows, np.ones((1, 1)), resolution, npix, nthreads
        )[..., 0]

    def _get_image_params(self, resolution, annulus=None):
        """Get the imaging extension's parameters for an annulus.

        Args:
            resolution (unyt_quantity): The resolution of the image.
            annulus (int): Index of the annulus to be used. Defaults to the
                annulus given at instantiation.

        Returns:
            np.ndarray: The profile parameters (see _get_image_rows).

        Raises:
            InconsistentArguments:
                If there is no (valid) annulus index.
        """
        # Fall back on the annulus given at instantiation
        if annulus is None:
            annulus = self.annulus
        if annulus is None:
            raise exceptions.InconsistentArguments(
                "No annulus index given. Pass annulus when instantiating the "
                "morphology or when getting the density grid."
            )

        # Ensure the annulus index is valid
        if annulus < 0 or annulus >= self.n_annuli:
            raise exceptions.InconsistentArguments(
                f"Invalid annulus index: {annulus}. "
                f"Must be between 0 and {self.n_annuli - 1}."
            )

        # Restrict the whole profile to the annulus (these annuli are
        # normalised over their own pixels, see get_total)
        edges = _in_units(self.radii[annulus : annulus + 2], resolution.units)
        return _restrict_image_row(
            super()._get_image_params(resolution),
            edges[0],
            edges[1],
            image_norm=True,
        )

    def get_total(self, units):
        """Annuli are normalised over their own pixels.

        Args:
            units (unyt.Unit): Unused.

        Returns:
            None
        """
        return None

    @accepts(x=(kpc, mas), y=(kpc, mas))
    def compute_density_grid(self, x, y, annulus=None):
        """Compute the Gaussian density grid with optional annulus masking.

        Args:
            x (array-like): x values on a 2D grid.
            y (array-like): y values on a 2D grid.
            annulus (int): Index of the annulus to be used. Defaults to
                the annulus given at instantiation.

        Returns:
            np.ndarray: The masked Gaussian density grid.
            float: The normalisation factor for the density grid.
        """
        # Fall back on the annulus given at instantiation
        if annulus is None:
            annulus = self.annulus
        if annulus is None:
            raise exceptions.InconsistentArguments(
                "No annulus index given. Pass annulus when instantiating the "
                "morphology or when getting the density grid."
            )

        # Ensure the annulus index is valid
        if annulus < 0 or annulus >= self.n_annuli:
            raise exceptions.InconsistentArguments(
                f"Invalid annulus index: {annulus}. "
                f"Must be between 0 and {self.n_annuli - 1}."
            )

        # Get the whole density grid first
        density_grid, _ = super().compute_density_grid(x, y)

        # Compute elliptical radius from (x, y)
        radius = self.get_radius(x, y)

        # Get the inner and outer radii for the annulus
        inner_radius = self.radii[annulus]
        outer_radius = self.radii[annulus + 1]

        # Create a mask for the annulus
        mask = (radius >= inner_radius) & (radius < outer_radius)
        density_grid = np.where(mask, density_grid, 0)

        # Normalise over the annulus itself since an annulus population only
        # holds the mass within that annulus
        norm = np.sum(density_grid)
        if norm == 0:
            norm = 1.0

        return density_grid, norm


class Sersic2D(MorphologyBase):
    """A class holding a 2D Sersic profile.

    Attributes:
        r_eff_kpc (float): The effective radius in kpc.
        r_eff_mas (float): The effective radius in milliarcseconds.
        sersic_index (float): The Sersic index.
        ellipticity (float): The ellipticity.
        theta (float): The rotation angle.
        cosmo (astropy.cosmology): The cosmology object.
        redshift (float): The redshift.
        grid : The 2D Sersic model in kpc.
        model_mas : The 2D Sersic model in milliarcseconds.
    """

    @accepts(
        r_eff=(kpc, mas),
        x_0=(kpc, mas),
        y_0=(kpc, mas),
    )
    def __init__(
        self,
        r_eff,
        amplitude=1,
        sersic_index=1,
        x_0=0 * kpc,
        y_0=0 * kpc,
        theta=0,
        ellipticity=0,
        cosmo=None,
        redshift=None,
    ):
        """Initialise the morphology.

        If a cosmology and redshift are provided, the effective radius
        will be converted to both kpc and milliarcseconds (mas) for use in the
        compute_density_grid method. If only one is provided then the
        inputs to compute_density_grid must match the units of the
        effective radius.

        Args:
            r_eff (unyt_array of float):
                Effective radius. This is converted as required.
            amplitude (float):
                Surface brightness at r_eff.
            sersic_index (float):
                Sersic index.
            x_0 (unyt_quantity of float):
                x offset from the centre of the image.
            y_0 (unyt_quantity of float):
                y offset from the centre of the image.
            ellipticity (float):
                Ellipticity.
            theta (float):
                Theta, the rotation angle.
            cosmo (astro.cosmology.Cosmology):
                Cosmology object for conversions between kpc and mas.
                Only required if both kpc and mas models are needed.
            redshift (float):
                Redshift.

        """
        self.r_eff_mas = None
        self.r_eff_kpc = None

        # Check units of r_eff and convert if necessary.
        if r_eff.units.dimensions == length:
            self.r_eff_kpc = r_eff
        elif r_eff.units.dimensions == angle:
            self.r_eff_mas = r_eff
        self.r_eff = r_eff

        # Ensure r_eff and x_0, y_0 are in compatible units
        if not unit_is_compatible(x_0, self.r_eff.units):
            raise exceptions.InconsistentUnits(
                f"x_0 units ({x_0.units}) must be compatible with "
                f"r_eff units ({self.r_eff.units})"
            )
        if not unit_is_compatible(y_0, self.r_eff.units):
            raise exceptions.InconsistentUnits(
                f"y_0 units ({y_0.units}) must be compatible with "
                f"r_eff units ({self.r_eff.units})"
            )

        # Set the other parameters
        self.amplitude = amplitude
        self.sersic_index = sersic_index
        self.x_0 = x_0
        self.y_0 = y_0
        self.theta = theta
        self.ellipticity = ellipticity

        # Associate the cosmology and redshift to this object
        self.cosmo = cosmo
        self.redshift = redshift

        # Check inputs
        self._check_args()

        # If cosmology and redshift have been provided we can calculate both
        # models
        if cosmo is not None and redshift is not None:
            # Compute conversion
            kpc_proper_per_mas = (
                self.cosmo.kpc_proper_per_arcmin(redshift).to("kpc/mas").value
                * kpc
                / mas
            )

            # Calculate one effective radius from the other depending on what
            # we've been given.
            if self.r_eff_kpc is not None:
                self.r_eff_mas = self.r_eff_kpc / kpc_proper_per_mas
            else:
                self.r_eff_kpc = self.r_eff_mas * kpc_proper_per_mas

    def _check_args(self):
        """Test the inputs to ensure they are a valid combination."""
        # Ensure at least one effective radius has been passed
        if self.r_eff_kpc is None and self.r_eff_mas is None:
            raise exceptions.InconsistentArguments(
                "An effective radius must be defined in either kpc (r_eff_kpc)"
                " or milliarcseconds (mas)"
            )

        # Ensure cosmo has been provided if redshift has been passed
        if self.redshift is not None and self.cosmo is None:
            raise exceptions.InconsistentArguments(
                "Astropy.cosmology object is missing, cannot perform "
                "comoslogical calculations."
            )

    @accepts(x=(kpc, mas), y=(kpc, mas))
    def compute_density_grid(self, x, y):
        """Compute the density grid.

        Args:
            x: array-like (float):
                x values on a 2D grid.
            y: array-like (float):
                y values on a 2D grid.

        Returns:
            np.ndarray:
                The density grid produced from either
                the kpc or mas Sersic profile.
            float:
                The normalisation factor for the density grid.
        """
        # Ensure x and y are in compatible units with x_0 and y_0
        if not unit_is_compatible(x, self.x_0.units):
            raise exceptions.InconsistentUnits(
                f"x units ({x.units}) must be compatible with "
                f"x_0 units ({self.x_0.units})"
            )
        if not unit_is_compatible(y, self.y_0.units):
            raise exceptions.InconsistentUnits(
                f"y units ({y.units}) must be compatible with "
                f"y_0 units ({self.y_0.units})"
            )

        # Compute the (elliptical) radius of each point
        radius = self.get_radius(x, y)

        # Define coefficient of Sersic profile from Sersic index
        b_n = scipy.special.gammaincinv(2 * self.sersic_index, 0.5)

        # Compute and return the Sersic profile based on the radius
        if radius.units == kpc and self.r_eff_kpc is not None:
            # Correct Sersic law: I(R) = I_e exp[-b_n * ((R/R_e)^(1/n) - 1)]
            grid = self.amplitude * np.exp(
                -b_n
                * (
                    (radius / self.r_eff_kpc) ** (1.0 / self.sersic_index)
                    - 1.0
                )
            )
        elif radius.units == mas and self.r_eff_mas is not None:
            grid = self.amplitude * np.exp(
                -b_n
                * (
                    (radius / self.r_eff_mas) ** (1.0 / self.sersic_index)
                    - 1.0
                )
            )
        elif radius.units == kpc and self.r_eff_kpc is None:
            raise exceptions.InconsistentArguments(
                "A kpc effective radius must be provided to the Sersic2D "
                "morphology if the coordinate grids are in kpc units."
            )
        elif radius.units == mas and self.r_eff_mas is None:
            raise exceptions.InconsistentArguments(
                "A mas effective radius must be provided to the Sersic2D "
                "morphology if the coordinate grids are in mas units."
            )
        else:
            # Accepts means we will never get here, but just in case
            raise exceptions.InconsistentArguments(
                f"Unrecognised units for radius: {radius.units}."
            )

        return grid, np.sum(grid)

    def get_radius(self, x, y):
        """Get the (elliptical) radius of each point.

        Args:
            x (unyt_array): x values on a 2D grid.
            y (unyt_array): y values on a 2D grid.

        Returns:
            unyt_array: The radius of each point.
        """
        # Compute coordinate offset from x, y axes
        a = (x - self.x_0) * np.cos(self.theta) + (y - self.y_0) * np.sin(
            self.theta
        )
        b = -(x - self.x_0) * np.sin(self.theta) + (y - self.y_0) * np.cos(
            self.theta
        )

        # Compute radius from adjusted x, y coordinates
        return np.sqrt(a**2 + (b / (1 - self.ellipticity)) ** 2)

    def _get_r_eff(self, units):
        """Get the effective radius in a set of units.

        Args:
            units (unyt.Unit): Length or angle units.

        Returns:
            float: The effective radius.

        Raises:
            InconsistentArguments:
                If the profile has no effective radius in that kind of
                units.
        """
        # Get the effective radius in the kind of units asked for
        r_eff = (
            self.r_eff_kpc if units.dimensions == length else self.r_eff_mas
        )
        if r_eff is None:
            raise exceptions.InconsistentArguments(
                f"A {units} effective radius must be provided to the "
                f"Sersic2D morphology for {units} coordinates."
            )
        return float(_in_units(r_eff, units))

    def get_total(self, units):
        """Get the integral of the profile over the whole plane.

        Args:
            units (unyt.Unit):
                The units the coordinates (and the area) are in.

        Returns:
            float:
                The total.
        """
        # The integral of the Sersic law over the plane (e.g. Graham &
        # Driver 2005), squashed by the axis ratio
        n = self.sersic_index
        b_n = scipy.special.gammaincinv(2 * n, 0.5)
        return (
            self.amplitude
            * 2
            * np.pi
            * n
            * (1 - self.ellipticity)
            * np.exp(b_n)
            * b_n ** (-2 * n)
            * scipy.special.gamma(2 * n)
            * self._get_r_eff(units) ** 2
        )

    def _get_image_params(self, resolution):
        """Get the imaging extension's parameters of the profile.

        Args:
            resolution (unyt_quantity): The resolution of the grid.

        Returns:
            np.ndarray: The profile parameters (see _get_image_rows).
        """
        # Describe the ellipse in the units of the image. The centre of a
        # Sersic profile is a cusp (or, for n < 1, a peak much sharper than
        # a Gaussian), so it is integrated in shells
        units = resolution.units
        return _new_image_row(
            _SERSIC,
            _in_units(self.x_0, units),
            _in_units(self.y_0, units),
            self.theta,
            1 - self.ellipticity,
            scale=self._get_r_eff(units),
            index=self.sersic_index,
            b_n=scipy.special.gammaincinv(2 * self.sersic_index, 0.5),
            cusp=True,
        )

    def get_enclosed_fraction(self, radius):
        """Get the fraction of the light within an (elliptical) radius.

        Args:
            radius (unyt_array): The radii (see get_radius).

        Returns:
            np.ndarray: The fraction of the total within each radius.
        """
        # Get the radii in units of the effective radius
        n = self.sersic_index
        b_n = scipy.special.gammaincinv(2 * n, 0.5)
        r = radius.ndview / self._get_r_eff(radius.units)
        return scipy.special.gammainc(2 * n, b_n * r ** (1.0 / n))


class Sersic2DAnnuli(Sersic2D):
    """A subclass of Sersic2D that supports masking of concentric annuli.

    Attributes:
        r_eff_kpc (float): The effective radius in kpc.
        r_eff_mas (float): The effective radius in milliarcseconds.
        sersic_index (float): The Sersic index.
        ellipticity (float): The ellipticity.
        theta (float): The rotation angle.
        cosmo (astropy.cosmology): The cosmology object.
        redshift (float): The redshift.
        grid : The 2D Sersic model in kpc.
        model_mas : The 2D Sersic model in milliarcseconds.
        radii (list of float): The radii defining the annuli.
        annulus (int): Index of the annulus to be used when imaging.
    """

    @accepts(
        r_eff=(kpc, mas),
        radii=(kpc, mas),
        x_0=(kpc, mas),
        y_0=(kpc, mas),
    )
    def __init__(
        self,
        r_eff,
        radii,
        amplitude=1,
        sersic_index=1,
        x_0=0 * kpc,
        y_0=0 * kpc,
        theta=0,
        ellipticity=0,
        cosmo=None,
        redshift=None,
        annulus=None,
    ):
        """Initialise the morphology with optional annulus masking.

        Args:
            r_eff (unyt_array of float): Effective radius.
            radii (unyt_array of float): The radii defining the annuli.
            amplitude (float): Surface brightness at r_eff.
            sersic_index (float): Sersic index.
            x_0 (unyt_quantity of float): x centre of the Sersic profile.
            y_0 (unyt_quantity of float): y centre of the Sersic profile.
            theta (float): Inclination angle.
            ellipticity (float): Ellipticity.
            cosmo (astropy.cosmology.Cosmology): astropy cosmology object.
            redshift (float): Redshift.
            annulus (int): The index of the annulus this morphology
                describes, used when imaging.
        """
        deprecation(
            "Sersic2DAnnuli is deprecated, give a Stars one population "
            "per annulus and use Annuli(Sersic2D(...), radii) instead."
        )

        Sersic2D.__init__(
            self,
            r_eff,
            amplitude,
            sersic_index,
            x_0,
            y_0,
            theta,
            ellipticity,
            cosmo,
            redshift,
        )

        # Attach the radii for annuli
        self.radii = radii

        # Add an infinite outer radius for the last annulus unless the user
        # has already defined the last radius as infinity
        if np.isfinite(self.radii[-1]):
            self.radii = np.append(self.radii, np.inf * radii.units)

        # How many annuli are there? (each is bounded by consecutive radii)
        self.n_annuli = len(self.radii) - 1

        # The annulus this morphology describes, used when no annulus is
        # passed to get_density_grid (e.g. when imaging)
        self.annulus = annulus

    @accepts(resolution=(kpc, mas))
    def get_density_grid(self, resolution, npix, nthreads=1, annulus=None):
        """Get the fraction of the annulus' light falling in each pixel.

        The annulus is integrated over each pixel by the parametric imaging
        extension and normalised over its own pixels, so all of its light
        ends up in the image.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            nthreads (int):
                The number of threads to use.
            annulus (int):
                Index of the annulus to be used. Defaults to the annulus
                given at instantiation.

        Returns:
            np.ndarray:
                The fraction of the annulus' light in each pixel.
        """
        # Image the annulus on its own with a signal of one
        rows = [self._get_image_params(resolution, annulus)]
        return _make_parametric_images(
            rows, np.ones((1, 1)), resolution, npix, nthreads
        )[..., 0]

    def _get_image_params(self, resolution, annulus=None):
        """Get the imaging extension's parameters for an annulus.

        Args:
            resolution (unyt_quantity): The resolution of the image.
            annulus (int): Index of the annulus to be used. Defaults to the
                annulus given at instantiation.

        Returns:
            np.ndarray: The profile parameters (see _get_image_rows).

        Raises:
            InconsistentArguments:
                If there is no (valid) annulus index.
        """
        # Fall back on the annulus given at instantiation
        if annulus is None:
            annulus = self.annulus
        if annulus is None:
            raise exceptions.InconsistentArguments(
                "No annulus index given. Pass annulus when instantiating the "
                "morphology or when getting the density grid."
            )

        # Ensure the annulus index is valid
        if annulus < 0 or annulus >= self.n_annuli:
            raise exceptions.InconsistentArguments(
                f"Invalid annulus index: {annulus}. "
                f"Must be between 0 and {self.n_annuli - 1}."
            )

        # Restrict the whole profile to the annulus (these annuli are
        # normalised over their own pixels, see get_total)
        edges = _in_units(self.radii[annulus : annulus + 2], resolution.units)
        return _restrict_image_row(
            super()._get_image_params(resolution),
            edges[0],
            edges[1],
            image_norm=True,
        )

    def get_total(self, units):
        """Annuli are normalised over their own pixels.

        Args:
            units (unyt.Unit): Unused.

        Returns:
            None
        """
        return None

    @accepts(x=(kpc, mas), y=(kpc, mas))
    def compute_density_grid(self, x, y, annulus=None):
        """Compute the density grid with optional annulus masking.

        Args:
            x (array-like): x values on a 2D grid.
            y (array-like): y values on a 2D grid.
            annulus (int): Index of the annulus to be used. Defaults to
                the annulus given at instantiation.

        Returns:
            np.ndarray: The computed density grid, optionally masked by annuli.
            float: The normalisation factor for the density grid.
        """
        # Fall back on the annulus given at instantiation
        if annulus is None:
            annulus = self.annulus
        if annulus is None:
            raise exceptions.InconsistentArguments(
                "No annulus index given. Pass annulus when instantiating the "
                "morphology or when getting the density grid."
            )

        # Ensure the annulus index is valid
        if annulus < 0 or annulus >= self.n_annuli:
            raise exceptions.InconsistentArguments(
                f"Invalid annulus index: {annulus}. "
                f"Must be between 0 and {self.n_annuli - 1}."
            )

        # Get the density grid for the whole profile
        density_grid, _ = super().compute_density_grid(x, y)

        # Compute the radius of each grid cell in the full profile.
        a = (x - self.x_0) * np.cos(self.theta) + (y - self.y_0) * np.sin(
            self.theta
        )
        b = -(x - self.x_0) * np.sin(self.theta) + (y - self.y_0) * np.cos(
            self.theta
        )
        radius = np.sqrt(a**2 + (b / (1 - self.ellipticity)) ** 2)

        # Define the inner and outer radius of the annulus
        inner_radius = self.radii[annulus]
        outer_radius = self.radii[annulus + 1]

        # Apply annulus mask
        mask = (radius >= inner_radius) & (radius < outer_radius)
        density_grid = np.where(mask, density_grid, 0)

        # Normalise over the annulus itself since an annulus population only
        # holds the mass within that annulus
        norm = np.sum(density_grid)
        if norm == 0:
            norm = 1.0

        return density_grid, norm


class PopulationMorphology(MorphologyBase):
    """A base class for morphologies describing several populations at once.

    A multi population parametric Stars can give each population its own
    spatial distribution. An image is then the sum over populations of each
    population's (normalised) density grid weighted by its signal (e.g. its
    luminosity in a filter, or its spectrum for a data cube).

    Attributes:
        npop (int): The number of populations described.
    """

    def compute_density_grid(self, *args, **kwargs):
        """Population morphologies need a signal for each population.

        Args:
            *args: Unused.
            **kwargs: Unused.

        Raises:
            InconsistentArguments:
                Always, use get_weighted_density_grid instead.
        """
        raise exceptions.InconsistentArguments(
            f"{self.__class__.__name__} describes {self.npop} populations, "
            "so it needs a signal per population. Use "
            "get_weighted_density_grid instead."
        )

    def _check_signals(self, signals):
        """Check there is a signal for each population.

        Args:
            signals (np.ndarray):
                The signal of each population, with shape (npop, ...).

        Returns:
            np.ndarray:
                The signals as an array.

        Raises:
            InconsistentArguments:
                If there isn't a signal for each population.
        """
        # We need a signal for each population the morphology describes
        signals = np.asarray(signals)
        if len(signals) != self.npop:
            raise exceptions.InconsistentArguments(
                f"{self.__class__.__name__} describes {self.npop} "
                f"populations but got signals for {len(signals)}."
            )
        return signals

    def _check_index(self, index):
        """Check a population index, wrapping negative indices.

        Args:
            index (int):
                The population's index (negative indices count from the
                end).

        Returns:
            int:
                The (non-negative) index.

        Raises:
            InconsistentArguments:
                If there is no such population.
        """
        # Count negative indices from the end like a list would
        wrapped = index + self.npop if index < 0 else index

        # Make sure the population exists
        if not 0 <= wrapped < self.npop:
            raise exceptions.InconsistentArguments(
                f"Population {index} doesn't exist ({self.npop} populations)."
            )
        return wrapped

    def get_density_grid(self, resolution, npix, nthreads=1):
        """Get the fraction of the light falling in each pixel.

        Only a morphology describing a single population (e.g. one annulus
        taken from an Annuli) has a density grid of its own.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            nthreads (int):
                The number of threads to use.

        Returns:
            np.ndarray:
                The fraction of the light in each pixel.

        Raises:
            InconsistentArguments:
                If the morphology describes more than one population.
        """
        # With several populations we need to know how much each emits
        if self.npop != 1:
            raise exceptions.InconsistentArguments(
                f"{self.__class__.__name__} describes {self.npop} "
                "populations, so it needs a signal per population. Use "
                "get_weighted_density_grid instead."
            )

        # A single population is just its own (normalised) density grid
        return self.get_weighted_density_grid(
            resolution, npix, np.ones(1), nthreads=nthreads
        )

    @abstractmethod
    def get_weighted_density_grid(self, resolution, npix, signals, nthreads=1):
        """Get the sum of each population's density grid times its signal.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            signals (np.ndarray):
                The signal of each population, with shape (npop, ...). Any
                trailing axes (e.g. wavelength) are kept in the result.
            nthreads (int):
                The number of threads to use.

        Returns:
            np.ndarray:
                The weighted density grid with shape (npix[0], npix[1], ...).
        """
        pass


class PerPopulation(PopulationMorphology):
    """A separate morphology for each population (or group of populations).

    This is what a Stars combined from populations with different
    morphologies (e.g. a bulge and a disk) uses. Each entry is either a
    single morphology for one population or a population morphology (e.g.
    Annuli) covering as many populations as it describes.

    Attributes:
        morphologies (list of MorphologyBase): The morphology of each
            population (or group of populations).
        npop (int): The number of populations.
    """

    def __init__(self, morphologies):
        """Initialise the morphology.

        Args:
            morphologies (list of MorphologyBase):
                The morphology of each population (or group of populations),
                in population order. Nested PerPopulation morphologies are
                flattened.
        """
        # Collect the morphologies, flattening any nested ones
        self.morphologies = []
        for morphology in morphologies:
            if isinstance(morphology, PerPopulation):
                self.morphologies.extend(morphology.morphologies)
            else:
                self.morphologies.append(morphology)

        # Count the populations each one describes
        self._counts = [
            morph.npop if isinstance(morph, PopulationMorphology) else 1
            for morph in self.morphologies
        ]
        self.npop = int(np.sum(self._counts))

    def get_population_morphology(self, index):
        """Get the morphology of a single population.

        Args:
            index (int):
                The population's index.

        Returns:
            MorphologyBase:
                The population's morphology.

        Raises:
            InconsistentArguments:
                If there is no such population.
        """
        # Make sure the population exists
        index = self._check_index(index)

        # Walk the morphologies until we reach the one holding the population
        start = 0
        for morphology, count in zip(self.morphologies, self._counts):
            if index < start + count:
                if isinstance(morphology, PopulationMorphology):
                    return morphology.get_population_morphology(index - start)
                return morphology
            start += count

    def get_weighted_density_grid(self, resolution, npix, signals, nthreads=1):
        """Get the sum of each population's density grid times its signal.

        When the imaging extension knows every population's profile all the
        populations are imaged in a single call.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            signals (np.ndarray):
                The signal of each population, with shape (npop, ...).
            nthreads (int):
                The number of threads to use.

        Returns:
            np.ndarray:
                The weighted density grid with shape (npix[0], npix[1], ...).
        """
        # Image every population at once if the extension knows them all
        signals = self._check_signals(signals)
        rows = _get_image_rows(self, resolution)
        if rows is not None:
            return _make_parametric_images(
                rows, signals, resolution, npix, nthreads
            )

        # Otherwise add up each morphology's populations in turn
        out = None
        start = 0
        for morphology, count in zip(self.morphologies, self._counts):
            group = signals[start : start + count]
            start += count
            contribution = morphology.get_weighted_density_grid(
                resolution, npix, group, nthreads=nthreads
            )
            out = contribution if out is None else out + contribution
        return out


class Annuli(PopulationMorphology):
    """A profile split into annuli, one population per annulus.

    Each annulus holds only the light of the profile within it (an annulus
    population holds only the mass within that annulus), so each is
    normalised by the profile's light within the annulus. Pixels straddling
    an annulus edge are split between the annuli exactly.

    Attributes:
        profile (MorphologyBase): The underlying profile (e.g. Sersic2D),
            which must provide get_radius.
        radii (unyt_array): The edges of the annuli (one more than the number
            of annuli, the last may be infinite).
        npop (int): The number of annuli (populations).
    """

    @accepts(radii=(kpc, mas))
    def __init__(self, profile, radii):
        """Initialise the morphology.

        Args:
            profile (MorphologyBase):
                The underlying profile, which must provide get_radius (e.g.
                Sersic2D or Gaussian2D).
            radii (unyt_array):
                The edges of the annuli, increasing, with one more edge than
                there are annuli. The last may be infinite.

        Raises:
            InconsistentArguments:
                If the profile has no radius to split by, or the radii
                aren't at least two increasing edges.
        """
        # We can only split a profile with a radius
        if not hasattr(profile, "get_radius"):
            raise exceptions.InconsistentArguments(
                f"{profile.__class__.__name__} doesn't define a radius, so "
                "it can't be split into annuli."
            )

        # And need the edges of at least one annulus
        if radii.size < 2 or np.any(np.diff(radii.ndview) <= 0):
            raise exceptions.InconsistentArguments(
                "radii must be at least two increasing annulus edges."
            )

        # Attach the profile and its annuli
        self.profile = profile
        self.radii = radii
        self.npop = radii.size - 1

    def get_population_morphology(self, index):
        """Get the morphology of a single annulus.

        Args:
            index (int):
                The annulus' index.

        Returns:
            Annuli:
                The single annulus.

        Raises:
            InconsistentArguments:
                If there is no such annulus.
        """
        # Make sure the annulus exists
        index = self._check_index(index)

        return Annuli(self.profile, self.radii[index : index + 2])

    def get_weighted_density_grid(
        self,
        resolution,
        npix,
        signals,
        nthreads=1,
        supersample=None,
    ):
        """Get the sum of each annulus' density grid times its signal.

        For profiles the imaging extension knows, every annulus is imaged in
        a single call, with each pixel integrated (and split exactly between
        the annuli it straddles) and each annulus normalised by the
        profile's light within it, so light outside the field of view is
        lost. Any other profile is sampled within each pixel and each
        annulus normalised over its own pixels.

        Args:
            resolution (unyt_quantity):
                The resolution of the grid.
            npix (tuple, int):
                The number of pixels in each dimension.
            signals (np.ndarray):
                The signal of each annulus, with shape (npop, ...).
            nthreads (int):
                The number of threads to use.
            supersample (int):
                The number of samples per pixel along each axis for profiles
                the imaging extension doesn't know (defaults to
                DEFAULT_SUPERSAMPLE).

        Returns:
            np.ndarray:
                The weighted density grid with shape (npix[0], npix[1], ...).
        """
        # Fall back on the default sampling
        if supersample is None:
            supersample = DEFAULT_SUPERSAMPLE
        signals = self._check_signals(signals)
        npixels = npix[0] * npix[1]

        # Image every annulus at once if the extension knows the profile
        rows = _get_image_rows(self, resolution)
        if rows is not None:
            return _make_parametric_images(
                rows, signals, resolution, npix, nthreads
            )

        # Integrate the profile over the part of each pixel in each annulus
        weights = np.zeros(npixels * self.npop)
        offsets = self._get_subpixel_offsets(supersample)
        pixel = np.arange(npixels)
        for offset in offsets:
            xx, yy = self._get_coordinate_grids(resolution, npix, offset)
            profile, _ = self.profile.compute_density_grid(xx, yy)
            profile = np.asarray(profile).ravel()

            # Find the annulus each sample falls in
            radius = _in_units(
                self.profile.get_radius(xx, yy), self.radii.units
            ).ravel()
            label = (
                np.searchsorted(self.radii.ndview, radius, side="right") - 1
            )

            # Add the samples inside an annulus to their pixel's share of it
            inside = (label >= 0) & (label < self.npop)
            weights += np.bincount(
                pixel[inside] * self.npop + label[inside],
                weights=profile[inside],
                minlength=weights.size,
            )
        weights = weights.reshape(npixels, self.npop) / len(offsets)

        # Normalise each annulus over its own pixels
        return self._sum_annuli(weights, signals, npix)

    def _sum_annuli(self, weights, signals, npix):
        """Sum each annulus' normalised light times its signal.

        Args:
            weights (np.ndarray):
                The light of each annulus in each pixel, (npixels, npop).
            signals (np.ndarray):
                The signal of each annulus, with shape (npop, ...).
            npix (tuple, int):
                The number of pixels in each dimension.

        Returns:
            np.ndarray:
                The weighted density grid with shape (npix[0], npix[1], ...).
        """
        # Annuli emitting something but covering no samples are lost
        norm = np.sum(weights, axis=0)
        lost = (norm <= 0) & np.any(
            signals != 0, axis=tuple(range(1, signals.ndim))
        )
        if np.any(lost):
            warn(
                f"{np.sum(lost)} annuli don't overlap the image, their "
                "emission will be missing from it."
            )

        # Normalise each annulus' signal by its light in the image
        scale = signals / np.where(norm > 0, norm, 1.0).reshape(
            (self.npop,) + (1,) * (signals.ndim - 1)
        )
        scale[norm <= 0] = 0.0

        # Sum each annulus' signal over the pixels it covers
        scale = scale.reshape(self.npop, -1)
        out = weights @ scale
        return out.reshape((npix[0], npix[1]) + signals.shape[1:])
