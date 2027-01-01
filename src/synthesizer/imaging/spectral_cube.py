"""Definitions for the SpectralCube class.

This file contains the definitions for the SpectralCube class. This class
is used to generate and store spectral data cubes. This can be done in two
ways: by sorting particle spectra into the data cube or by smoothing
particles/a morphology over the data cube.

This file is part of the synthesizer package and is distributed under the
terms of the MIT license. See the LICENSE.md file for details.

Example usage::

    # Create a data cube
    cube = SpectralCube(
        resolution=0.1,
        lam=np.arange(1000, 2000, 1),
        fov=1,
    )

    # Generate a hist data cube
    cube.generate_data_cube_hist(
        sed=sed,
        coordinates=coordinates,
    )

    # Generate a smoothed data cube
    cube.generate_data_cube_smoothed(
        sed=sed,
        coordinates=coordinates,
        smoothing_lengths=smoothing_lengths,
        kernel=kernel,
        kernel_threshold=kernel_threshold,
        quantity="lnu",
    )
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize
from scipy.ndimage import zoom
from unyt import angstrom, unyt_array

from synthesizer import exceptions
from synthesizer.imaging.base_imaging import ImagingBase
from synthesizer.imaging.data_cube_generators import (
    _generate_ifu_parametric_smoothed,
    _generate_ifu_particle_hist,
    _generate_ifu_particle_smoothed,
)
from synthesizer.synth_warnings import warn
from synthesizer.units import Quantity, accepts
from synthesizer.utils import TableFormatter
from synthesizer.utils.operation_timers import timed


class SpectralCube(ImagingBase):
    """The Spectral data cube object.

    This object is used to generate and store spectral data cube. This can be
    done in two ways: by sorting particle spectra into the data cube or by
    smoothing particles/a morphology over the data cube.

    Attributes:
        lam (unyt_array, float):
            The wavelengths of the data cube.
        resolution (unyt_quantity, float):
            The spatial resolution of the data cube.
        fov (unyt_array, float/tuple):
            The field of view of the data cube. If a single value is given,
            the FOV is assumed to be square.
        npix (unyt_array, int/tuple):
            The number of pixels in the data cube. If a single value is given,
            the number of pixels is assumed to be square.
        arr (array_like, float):
            A 3D array containing the data cube. (npix[0], npix[1], lam.size)
        units (unyt_quantity, float):
            The units of the data cube.
        sed (Sed):
            The Sed used to generate the data cube.
        quantity (str):
            The Sed attribute/quantity to sort into the data cube, i.e.
            "lnu", "llam", "luminosity", "fnu", "flam" or "flux".
    """

    # Define quantities
    lam = Quantity("wavelength")

    @accepts(lam=angstrom)
    @timed("SpectralCube.__init__")
    def __init__(
        self,
        resolution,
        fov,
        lam,
    ):
        """Intialise the SpectralCube.

        Either fov or npix must be given. If both are given, fov is used.

        Args:
            resolution (unyt_quantity, float):
                The spatial resolution of the data cube.
            fov (unyt_array, float/tuple):
                The field of view of the data cube. If a single value is
                given, the FOV is assumed to be square.
            lam (unyt_array, float):
                The wavelengths of the data cube.

        """
        # Instantiate the base class holding the geometry
        ImagingBase.__init__(self, resolution, fov)

        # Store the wavelengths
        self.lam = lam

        # Attribute to hold the IFU array. This is populated later and
        # allocated in the C extensions or when needed.
        self.arr = None

        # Define an attribute to hold the units
        self.units = None

        # Placeholders to store a pointer to the sed and quantity
        self.sed = None
        self.quantity = None

    def cast(self, dtype):
        """Cast the data cube array to a new floating-point dtype in place.

        Args:
            dtype (np.dtype/type):
                The dtype to cast to.

        Returns:
            SpectralCube:
                This cube (to allow chaining).
        """
        dtype = np.dtype(dtype)
        if self.arr is not None and self.arr.dtype != dtype:
            self.arr = self.arr.astype(dtype)
        return self

    @property
    def data_cube(self):
        """Return the data cube.

        This is a property to allow the data cube to be accessed as an
        attribute.

        Returns:
            array_like (float):
                A 3D array containing the data cube. (npix[0], npix[1],
                lam.size)
        """
        # Not applicable when the IFU hasn't been generated yet
        if self.arr is None:
            raise exceptions.MissingIFU(
                "The IFU array hasn't been generated yet. Please call "
                "generate_data_cube_hist or generate_data_cube_smoothed "
                "first."
            )

        # Wrap the array rather than multiplying by the units, which would
        # copy the whole cube
        return unyt_array(self.arr, self.units)

    @property
    def ifu(self):
        """Return the IFU array.

        An alias for the data cube.

        This is a property to allow the IFU array to be accessed as an
        attribute.

        Returns:
            array_like (float):
                A 3D array containing the IFU array. (npix[0], npix[1],
                lam.size)
        """
        # Not applicable when the IFU hasn't been generated yet
        if self.arr is None:
            raise exceptions.MissingIFU(
                "The IFU array hasn't been generated yet. Please call "
                "generate_data_cube_hist or generate_data_cube_smoothed "
                "first."
            )
        return self.arr * self.units

    @property
    def cube(self):
        """Return the data cube.

        An alias for the data_cube property.

        Returns:
            array_like (float):
                A 3D array containing the data cube. (npix[0], npix[1],
                lam.size)
        """
        return self.data_cube

    @property
    def shape(self):
        """Return the shape of the data cube.

        Returns:
            tuple (int):
                The shape of the data cube. (npix[0], npix[1], lam.size)
        """
        # Not applicable when the IFU hasn't been generated yet
        if self.arr is None:
            return ()
        return self.arr.shape

    def resample(self, factor):
        """Resample the spatial dimensions of a cube by factor.

        If factor, or 1/factor for downsampling, is an integer, use
        flux-conserving integer resampling: downsampling is performed by
        summing pixel blocks, and supersampling is performed by uniformly
        splitting each pixel into subpixels. This preserves the total flux.
        Otherwise (for non-integer factors, or a pixel count which is not
        divisible by 1/factor) use a spline interpolation and rescale the
        result by the ratio of the old and new pixel areas. The pixel values
        are fluxes per pixel, so this conserves the total flux of a uniform
        image exactly, but only approximately otherwise.

        NOTE: the spline samples the image rather than integrating over the
        new pixels, so when downsampling this way structure smaller than the
        new pixels (e.g. a point source) can lose most of its flux.

        Args:
            factor (float):
                The factor by which to resample the cube, >1 increases
                resolution, <1 decreases resolution.
        """
        # Spatially resample the cube.
        if self.arr is None:
            raise exceptions.MissingIFU(
                "The cube array hasn't been generated yet. Please run "
                "generate_data_cube_hist() or generate_data_cube_smoothed() "
                "before resampling."
            )
        elif factor == 1:
            warn(
                "Resampling is unnecessary for resampling factor = 1. "
                "Ignoring resample request."
            )
            return
        elif factor > 0 and np.isfinite(factor):
            # Resample the resolution, this will also update the npix and fov
            # (if necessary)
            int_factor = int(round(factor))
            inv_factor = int(round(1.0 / factor))

            if np.isclose(factor, int_factor):
                # Replace each pixel with an int_factor x int_factor
                # block whose subpixels each contain 1 / int_factor**2
                # of the original pixel value, preserving total flux.
                self.arr = (
                    np.repeat(
                        np.repeat(self.arr, int_factor, axis=0),
                        int_factor,
                        axis=1,
                    )
                    / int_factor**2
                )

            elif np.isclose(1.0 / factor, inv_factor):
                ny, nx, nlam = self.arr.shape

                if ny % inv_factor != 0 or nx % inv_factor != 0:
                    # Spatial shape is not divisible by downsampling factor,
                    # so use spline interpolation
                    self.arr = zoom(self.arr, (factor, factor, 1), order=3)

                    # The spline gives us values per old pixel, so scale
                    # them by the change in pixel area to conserve flux
                    self.arr *= (ny * nx) / (
                        self.arr.shape[0] * self.arr.shape[1]
                    )

                else:
                    # Group spatial pixels into non-overlapping
                    # inv_factor x inv_factor blocks and sum each block into
                    # one pixel, preserving total flux.
                    self.arr = self.arr.reshape(
                        ny // inv_factor,
                        inv_factor,
                        nx // inv_factor,
                        inv_factor,
                        nlam,
                    ).sum(axis=(1, 3))

            else:
                # Resample via spline interpolation
                ny, nx, nlam = self.arr.shape
                self.arr = zoom(self.arr, (factor, factor, 1), order=3)

                # The spline gives us values per old pixel, so scale them
                # by the change in pixel area to conserve flux
                self.arr *= (ny * nx) / (self.arr.shape[0] * self.arr.shape[1])
            new_shape = self.arr.shape
        else:
            raise ValueError(f"Factor {factor} is not positive finite.")

        # Update pixel metadata
        self._resample_resolution(factor)

        # Handle the edge case where the conversion between resolutions has
        # messed with the FOV.
        if self.npix[0] != new_shape[0] or self.npix[1] != new_shape[1]:
            self.set_npix(new_shape[:2])

    def downsample(self, factor):
        """Downsample the spatial dimensions of the cube by a factor.

        Useful when returning from a temporarily supersampled cube.

        Args:
            factor (float):
                The factor by which to resample the spatial dimensions.
                Values smaller than 1 reduce the image resolution.

        Raises:
            ValueError: If ``factor`` is greater than 1.
        """
        # Keep the directional convenience API explicit so callers do not use
        # the downsampling helper to accidentally supersample cubes.
        if factor > 1:
            raise ValueError("Using downsample method to supersample!")

        # Delegate the actual cube resampling to the canonical helper.
        self.resample(factor)

    def __str__(self):
        """Return a string representation of the SpectralCube object.

        Returns:
            table (str)
                A string representation of the SpectralCube object.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("SpectralCube")

    def __add__(self, other):
        """Add two SpectralCubes together.

        This is done by adding the IFU arrays together but SpectralCubes can
        only be added if they have the same units, resolution, FOV, and
        wavelengths.

        Args:
            other (SpectralCube):
                The other spectral cube to add to this one.

        Returns:
            SpectralCube:
                The new spectral cube.
        """
        # Ensure there are data cubes to add
        if self.arr is None or other.arr is None:
            raise exceptions.InconsistentArguments(
                "Both spectral cubes must have been populated before they can "
                "be added together."
            )

        # Check the units are the same
        if self.units != other.units:
            raise exceptions.InconsistentArguments(
                "To add two spectral cubes together they must have the same "
                "units."
            )

        # Check the resolution is the same
        if self.resolution != other.resolution:
            raise exceptions.InconsistentArguments(
                "To add two spectral cubes together they must have the same "
                "resolution."
            )

        # Check the FOV is the same
        if np.any(self.fov != other.fov):
            raise exceptions.InconsistentArguments(
                "To add two spectral cubes together they must have the same "
                "FOV."
            )

        # Create the new spectral cube
        new_cube = SpectralCube(
            resolution=self.resolution,
            lam=self.lam,
            fov=self.fov,
        )

        # Add the data cube arrays together
        new_cube.arr = self.arr + other.arr

        # Carry over the units (we've already checked they are the same)
        new_cube.units = self.units

        # Add the attached seds
        new_cube.sed = self.sed + other.sed

        # Set the quantity
        new_cube.quantity = self.quantity

        return new_cube

    def generate_data_cube_hist(
        self,
        sed,
        coordinates=None,
        quantity="lnu",
        nthreads=1,
    ):
        """Calculate a spectral data cube with no smoothing.

        This is only applicable to particle based spectral cubes.

        Args:
            sed (Sed):
                The Sed object containing the spectra to be sorted into the
                data cube.
            coordinates (unyt_array, float):
                The coordinates of the particles.
            quantity (str):
                The Sed attribute/quantity to sort into the data cube, i.e.
                "lnu", "llam", "luminosity", "fnu", "flam" or "flux".
            nthreads (int):
                The number of threads to use for the C extensions.

        Returns:
            array_like (float):
                A 3D array containing particle spectra sorted into the data
                cube. (npix[0], npix[1], lam.size)
        """
        return _generate_ifu_particle_hist(
            ifu=self,
            sed=sed,
            quantity=quantity,
            cent_coords=coordinates,
            nthreads=nthreads,
        )

    def get_data_cube_hist(
        self,
        sed,
        coordinates=None,
        quantity="lnu",
        nthreads=1,
    ):
        """Compatibility wrapper for ``generate_data_cube_hist``."""
        warnings.warn(
            "get_data_cube_hist is deprecated; use "
            "generate_data_cube_hist instead.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        # Delegate to the renamed low-level histogram cube entry point.
        return self.generate_data_cube_hist(
            sed=sed,
            coordinates=coordinates,
            quantity=quantity,
            nthreads=nthreads,
        )

    def generate_data_cube_smoothed(
        self,
        sed,
        coordinates=None,
        smoothing_lengths=None,
        kernel=None,
        kernel_threshold=1,
        morphology=None,
        quantity="lnu",
        nthreads=1,
    ):
        """Calculate a spectral data cube with smoothing.

        In the particle case this smooths each particle's signal over the SPH
        kernel defined by their smoothing length. This uses C extensions to
        calculate the image for each particle efficiently.

        In the parametric case the spectrum of each population is spread over
        its morphology. This uses C extensions to integrate each population's
        profile over each pixel efficiently.

        Args:
            sed (Sed):
                The Sed object containing the spectra to be sorted into the
                data cube.
            coordinates (unyt_array, float):
                The coordinates of the particles. (particle case only)
            smoothing_lengths (unyt_array, float):
                The smoothing lengths of the particles. (particle case only)
            kernel (np.ndarray or kernel_functions.Kernel):
                The kernel lookup table, or a ``Kernel`` instance to extract
                the lookup table from. (particle case only)
            kernel_threshold (float):
                The threshold for the kernel. (particle case only)
            morphology (MorphologyBase):
                The morphology of the populations. (parametric case only)
            quantity (str):
                The Sed attribute/quantity to sort into the data cube, i.e.
                "lnu", "llam", "luminosity", "fnu", "flam" or "flux".
            nthreads (int):
                The number of threads to use for the C extensions.

        Returns:
            array_like (float):
                A 3D array containing particle spectra sorted into the data
                cube. (npix[0], npix[1], lam.size)

        Raises:
            InconsistentArguments
                If conflicting particle and parametric arguments are passed
                or any arguments are missing an error is raised.
        """
        if morphology is not None and any(
            value is not None
            for value in (
                coordinates,
                smoothing_lengths,
                kernel,
            )
        ):
            raise exceptions.InconsistentArguments(
                "Cannot pass a morphology together with particle cube inputs "
                "(coordinates, smoothing_lengths, kernel, kernel_threshold)."
            )

        # Call the correct generation function (particle or parametric)
        if morphology is not None and sed is not None:
            return _generate_ifu_parametric_smoothed(
                ifu=self,
                sed=sed,
                quantity=quantity,
                morphology=morphology,
                nthreads=nthreads,
            )
        elif (
            coordinates is not None
            and smoothing_lengths is not None
            and kernel is not None
            and kernel_threshold is not None
            and sed is not None
        ):
            return _generate_ifu_particle_smoothed(
                ifu=self,
                sed=sed,
                quantity=quantity,
                cent_coords=coordinates,
                smoothing_lengths=smoothing_lengths,
                kernel=kernel,
                kernel_threshold=kernel_threshold,
                nthreads=nthreads,
            )

        else:
            raise exceptions.InconsistentArguments(
                "Didn't find a valid set of arguments to generate images. "
                "Please provide either a morphology and an Sed for "
                f"parametric imaging (found morphology={type(morphology)} "
                f"sed={type(sed)}) or coordinates, smoothing "
                f"lengths, kernel, and kernel_threshold for particle imaging "
                f"(found coordinates={type(coordinates)}, "
                f"smoothing_lengths={type(smoothing_lengths)}, "
                f"kernel={type(kernel)}, "
                f"kernel_threshold={type(kernel_threshold)}, "
                f"sed={type(sed)})"
            )

    def get_data_cube_smoothed(
        self,
        sed,
        coordinates=None,
        smoothing_lengths=None,
        kernel=None,
        kernel_threshold=1,
        morphology=None,
        quantity="lnu",
        nthreads=1,
    ):
        """Compatibility wrapper for ``generate_data_cube_smoothed``."""
        warnings.warn(
            "get_data_cube_smoothed is deprecated; use "
            "generate_data_cube_smoothed instead.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        # Delegate to the renamed low-level spectral-cube entry point.
        return self.generate_data_cube_smoothed(
            sed=sed,
            coordinates=coordinates,
            smoothing_lengths=smoothing_lengths,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            morphology=morphology,
            quantity=quantity,
            nthreads=nthreads,
        )

    def apply_noise_array(self):
        """Apply noise to the data cube.

        This is not yet implemented. Feel free to implement and raise a
        pull request.
        """
        raise exceptions.UnimplementedFunctionality(
            "Not yet implemented! Feel free to implement and raise a "
            "pull request. Guidance for contributing can be found at "
            "https://github.com/synthesizer-project/synthesizer/blob/main/"
            "docs/CONTRIBUTING.md"
        )

    def apply_noise_from_std(self):
        """Apply noise to the data cube.

        This is not yet implemented. Feel free to implement and raise a
        pull request.
        """
        raise exceptions.UnimplementedFunctionality(
            "Not yet implemented! Feel free to implement and raise a "
            "pull request. Guidance for contributing can be found at "
            "https://github.com/synthesizer-project/synthesizer/blob/main/"
            "docs/CONTRIBUTING.md"
        )

    def apply_noise_from_snr(self):
        """Apply noise to the data cube.

        This is not yet implemented. Feel free to implement and raise a
        pull request.
        """
        raise exceptions.UnimplementedFunctionality(
            "Not yet implemented! Feel free to implement and raise a "
            "pull request. Guidance for contributing can be found at "
            "https://github.com/synthesizer-project/synthesizer/blob/main/"
            "docs/CONTRIBUTING.md"
        )

    def animate_data_cube(
        self,
        show=False,
        save_path=None,
        fps=30,
        vmin=None,
        vmax=None,
    ):
        """Create an animation of the spectral cube.

        Each frame of the animation is a wavelength bin.

        Args:
            show (bool):
                Should the animation be shown?
            save_path (str, optional):
                Path to save the animation. If not specified, the
                animation is not saved.
            fps (int, optional):
                the number of frames per second in the output animation.
                Default is 30 frames per second.
            vmin (float):
                The minimum of the normalisation.
            vmax (float):
                The maximum of the normalisation.

        Returns:
            matplotlib.animation.FuncAnimation: The animation object.
        """
        # Integrate the input Sed
        sed = self.sed.sum()

        # Create the figure and axes
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0},
            figsize=(6, 8),
        )

        # Get the normalisation
        if vmin is None:
            vmin = 0
        if vmax is None:
            # Use non-zero values for percentile calculation to handle
            # sparse spectral cubes (e.g., single particle cubes)
            non_zero = self.arr[self.arr > 0]
            if len(non_zero) > 0:
                vmax = np.percentile(non_zero, 99.9)
            else:
                vmax = np.max(self.arr)

        # Define the norm
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

        # Create a placeholder image
        img = ax1.imshow(
            self.arr[:, :, 0],
            origin="lower",
            animated=True,
            norm=norm,
        )
        ax1.axis("off")

        # Second subplot for the spectra
        spectra = getattr(sed, self.quantity)
        if self.quantity in ("lnu", "llam", "luminosity"):
            ax2.semilogy(self.lam, spectra)
        else:
            ax2.semilogy(sed.obslam, spectra)
        (line,) = ax2.plot(
            [self.lam[0], self.lam[0]],
            ax2.get_ylim(),
            color="red",
        )

        # Get units for labels
        x_units = str(self.lam.units)
        y_units = str(spectra.units)
        x_units = x_units.replace("/", r"\ / \ ").replace("*", " ")
        y_units = y_units.replace("/", r"\ / \ ").replace("*", " ")

        # Label the spectra
        ax2.set_xlabel(r"$\lambda/[\mathrm{" + x_units + r"}]$")

        # Label the y axis handling all possibilities
        if self.quantity == "lnu":
            ax2.set_ylabel(r"$L_{\nu}/[\mathrm{" + y_units + r"}]$")
        elif self.quantity == "llam":
            ax2.set_ylabel(r"$L_{\lambda}/[\mathrm{" + y_units + r"}]$")
        elif self.quantity == "luminosity":
            ax2.set_ylabel(r"$L/[\mathrm{" + y_units + r"}]$")
        elif self.quantity == "fnu":
            ax2.set_ylabel(r"$F_{\nu}/[\mathrm{" + y_units + r"}]$")
        elif self.quantity == "flam":
            ax2.set_ylabel(r"$F_{\lambda}/[\mathrm{" + y_units + r"}]$")
        else:
            ax2.set_ylabel(r"$F/[\mathrm{" + y_units + r"}]$")

        def update(i):
            # Update the image for the ith frame
            img.set_data(self.arr[:, :, i])
            line.set_xdata([self.lam[i], self.lam[i]])
            return [img, line]

        # Calculate interval in milliseconds based on fps
        interval = 1000 / fps

        # Create the animation
        anim = FuncAnimation(
            fig, update, frames=self.lam.size, interval=interval, blit=False
        )

        # Save if a path is provided
        if save_path is not None:
            anim.save(save_path, writer="imagemagick")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return anim
