"""A submodule containing the Extractor class.

An Extractor dictates the process of extracting emissions (spectra and lines)
from a grid for a given emitter (Component). It provides the framework
for extracting emitter attributes corresponding to grid axes and running
the extraction code to compute the emission from the grid. This functionality
enables extraction from complete arbitrary grids and emitters, as long as
the emitter contains the necessary attributes.

The main interface is the `generate_lnu` and `generate_line` methods, which
extract the spectra and line luminosities respectively. Any new Extractor
must define these methods, which will be called by the emission model
to extract the emissions.
"""

import hashlib
import os
from abc import ABC, abstractmethod

import numpy as np
from unyt import Hz, Unit, c, erg, s, unyt_array, unyt_quantity

from synthesizer import exceptions
from synthesizer.emission_models.utils import (
    get_fixed_param_name,
    get_linear_axis_value,
    get_param,
)
from synthesizer.emissions import LineCollection, Sed
from synthesizer.extensions.doppler_particle_spectra import (
    compute_part_seds_with_vel_shift,
)
from synthesizer.extensions.integrated_spectra import compute_integrated_sed
from synthesizer.extensions.parametric_spectra import (
    compute_integrated_parametric_sed,
    compute_population_seds,
)
from synthesizer.extensions.particle_spectra import (
    compute_particle_seds,
)
from synthesizer.synth_warnings import warn
from synthesizer.units import convert_in_place, get_quantity_unit
from synthesizer.utils import depluralize, pluralize
from synthesizer.utils.operation_timers import timed, timer
from synthesizer.utils.precision import (
    resolve_out_dtype,
    verify_out_precision,
    weighted_sum_fits,
)
from synthesizer.utils.util_funcs import get_attr_unit_conversion

# The most parametric grid weights an emitter stores of each kind
_MAX_STORED_WEIGHTS = 16


class Extractor(ABC):
    """An abstract base class defining the framework for extraction.

    This class provides common methods and attributes for the extraction of
    emissions (sed and lines) from a grid for a given emitter. It also
    templates out what methods are needed by any child classes.

    In short, this class provides the machinery to extract emitter
    attributes corresponding to grid axes and run the extraction code to
    compute the emission from the grid. This functionality enables extraction
    from complete arbitrary grids and emitters, as long as the emitter contains
    the necessary attributes.

    Attributes:
        _emitter_attributes (tuple):
            The attributes to extract from the emitter.
        _grid_axes (tuple):
            The grid axes corresponding to the emitter attributes.
        _axes_units (tuple):
            The units for each grid axis.
        _weight_var (str):
            The weight variable to extract from the emitter and use to weight
            the emission grid. Note, this is set during grid generation and
            is stored on each grid object explictly from the grid file itself.
        _grid_dims (np.array)
            The grid dimensions, the shape of the spectra grid.
        _grid_naxes (int):
            The number of grid axes, i.e. the shape of the grid excluding the
            wavelength axis.
        _grid_nlam (int):
            The number of spectra grid wavelength elements.
        _log_emitter_attr (tuple):
            Whether to log the emitter data.
        _grid (Grid):
            The grid from which to extract the emission.
        _spectra_grid (unyt_array):
            The grid of spectra.
        _line_lum_grid (unyt_array):
            The grid of line luminosities.
        _line_cont_grid (unyt_array):
            The grid of line continua.
        _line_lams (unyt_array):
            The line wavelengths.
    """

    @timed("Extractor.__init__")
    def __init__(self, grid, extract):
        """Initialize the Extractor object.

        Args:
            grid (Grid):
                The grid object from which to extract the emission.
            extract (str):
                The emission type to extract from the grid.

        """
        # Get the attribute names we will have to extract from the emitter
        self._emitter_attributes = grid._extract_axes

        # Attach the grid axes to the Extractor object (note that these
        # are already logged where this is required)
        self._grid_axes = tuple(
            grid._extract_axes_values[axis]
            for axis in self._emitter_attributes
        )

        # Attach the units for each axis so we can convert the emitter data
        # if needs be
        self._axes_units = tuple(grid._axes_units[axis] for axis in grid.axes)

        # Attach the weight variable we'll extract from the emitter
        self._weight_var = grid._weight_var

        # The name used for the weights in extension error messages
        self._weight_label = (
            "automatic unit weights"
            if self._weight_var in [None, "None"]
            else str(self._weight_var)
        )

        # Store the emission we extract, used to look up its grid bounds
        self._extract = extract

        # Attach the spectra and line grids to the Extractor object
        if extract in grid.available_spectra_emissions:
            self._spectra_grid = grid.spectra[extract]
        if grid.lines_available:
            self._line_lum_grid = grid.line_lums[extract]
            self._line_cont_grid = grid.line_conts[extract]
            self._line_lams = grid.line_lams
        else:
            self._line_lum_grid = None
            self._line_cont_grid = None
            self._line_lams = None

        # Attach the grid dimensions that we will need
        self._grid_dims = np.array(grid.shape, dtype=np.int32)
        self._grid_naxes = grid.naxes
        if extract in grid.available_spectra_emissions:
            self._grid_nlam = grid.nlam

        # Record whether we need to log the emitter data
        self._log_emitter_attr = tuple(
            axis[:5] == "log10" for axis in grid._extract_axes
        )

        # Finally, attach a pointer to the grid object
        self._grid = grid

    def _spectra_extraction_fits_dtype(self, dtype, emitter, model, **kwargs):
        """Check whether this spectra extraction fits the output dtype.

        Every extracted value (per-particle or integrated) is a sum of grid
        values times the emitter's weights, with grid assignment fractions
        summing to at most one per particle. It is therefore bounded by the
        largest absolute grid value times the total weight, and if that bound
        fits in dtype the outputs cannot overflow (see weighted_sum_fits), so
        they needn't be scanned for inf.

        Args:
            dtype (np.dtype):
                The output dtype.
            emitter (Stars/BlackHoles/Gas):
                The emitter the emission is extracted for.
            model (EmissionModel):
                The emission model defining the extraction.
            **kwargs (dict):
                The extraction's other arguments (unused).

        Returns:
            bool:
                True if the extracted spectra cannot overflow dtype.
        """
        return weighted_sum_fits(
            dtype,
            self._grid._max_grid_values["spectra"][self._extract],
            self._get_emitter_weights(emitter, model),
        )

    def _line_extraction_fits_dtype(self, dtype, emitter, model, **kwargs):
        """Check whether this line extraction fits the output dtype.

        As for _spectra_extraction_fits_dtype, using the larger of the line
        luminosity and continuum grids' largest absolute values.

        Args:
            dtype (np.dtype):
                The output dtype.
            emitter (Stars/BlackHoles/Gas):
                The emitter the emission is extracted for.
            model (EmissionModel):
                The emission model defining the extraction.
            **kwargs (dict):
                The extraction's other arguments (unused).

        Returns:
            bool:
                True if the extracted line luminosities and continua cannot
                overflow dtype.
        """
        return weighted_sum_fits(
            dtype,
            max(
                self._grid._max_grid_values["line_lum"][self._extract],
                self._grid._max_grid_values["line_cont"][self._extract],
            ),
            self._get_emitter_weights(emitter, model),
        )

    @abstractmethod
    def generate_lnu(self, *args, **kwargs):
        """Extract the spectra from the grid for the emitter."""
        pass

    @abstractmethod
    def generate_line(self, *args, **kwargs):
        """Extract the line luminosities from the grid for the emitter."""
        pass

    def _can_cache_grid_weights(self, model, mask):
        """Check whether the emitter's stored grid weights can be used.

        The grid weights only depend on the emitter and the grid unless a
        mask is applied or the model fixes one of the attributes (or the
        weight variable) the grid is weighted by, in which case they are
        specific to this extraction and must be neither reused nor stored.

        Args:
            model (EmissionModel):
                The emission model object.
            mask (np.ndarray of bool):
                The mask applied to the emitter, or None.

        Returns:
            bool:
                True if the stored grid weights can be reused and stored.
        """
        # Masked weights are always specific to the extraction
        if mask is not None:
            return False

        # Check whether the model fixes any of the attributes or the weight
        # variable under any name get_param would resolve them by (with or
        # without a log10 prefix, singular or plural)
        fixed = getattr(model, "fixed_parameters", {})
        return not any(
            alias in fixed
            for name in (*self._emitter_attributes, str(self._weight_var))
            for base in (name, name.replace("log10", ""))
            for alias in (base, depluralize(base), pluralize(base))
        )

    @abstractmethod
    def get_emitter_attrs(self, emitter, model, do_grid_check):
        """Get the attributes from the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object.
            model (EmissionModel):
                The emission model object.
            do_grid_check (bool):
                Whether to check how much of the emitter lies outside the
                grid.

        Returns:
            tuple
                The extracted attributes and the weight variable. A
                parametric extractor also returns the bin axis matching each
                grid axis and each grid axis' unit conversion factor (see
                ParametricExtractorBase.get_emitter_attrs).
        """
        pass

    @abstractmethod
    def _get_emitter_weights(self, emitter, model, dtype=np.float64):
        """Get the weights the grid is weighted by for the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object.
            model (EmissionModel):
                The emission model object.
            dtype (np.dtype):
                The dtype of any weights made by the extractor.

        Returns:
            np.ndarray/float:
                The weights, without units.
        """
        pass


class ParticleExtractorBase(Extractor):
    """An abstract base class for extracting the emission of particles.

    This class provides the machinery to extract each particle's attributes
    corresponding to the grid axes and the weights the grid is weighted by.
    Any particle Extractor must inherit from this class.
    """

    @timed("ParticleExtractorBase.get_emitter_attrs")
    def get_emitter_attrs(self, emitter, model, do_grid_check):
        """Get the attributes from the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object.
            model (EmissionModel):
                The emission model object.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.

        Returns:
            tuple
                The extracted attributes and the weight variable.
        """
        # Set up a list to store the extracted attributes
        extracted = []

        # Loop over the attributes we need to extract
        for axis, units, log in zip(
            self._emitter_attributes,
            self._axes_units,
            self._log_emitter_attr,
        ):
            # Get the attribute from the emitter
            value = get_param(axis, model, None, emitter, preserve_units=True)

            # Convert the units if necessary
            if isinstance(value, (unyt_array, unyt_quantity)):
                if log or units == "dimensionless":
                    value = np.ascontiguousarray(value.ndview)
                # Grid axis units are stored as strings, and a Unit never
                # compares equal to a str, so coerce before comparing or every
                # attribute looks mismatched and gets copied.
                elif value.units == Unit(units):
                    # Already in the grid's units, so read the emitter's buffer
                    # directly. The kernels only read it and need it
                    # contiguous, which it already is unless the emitter holds
                    # a strided view.
                    value = np.ascontiguousarray(value.ndview)
                else:
                    # Convert in place: this value is the emitter's stored
                    # array, which records the conversion in its units.
                    value = np.ascontiguousarray(
                        convert_in_place(value, units).ndview
                    )

            # We know that the extracted values must be arrays, this can not be
            # the case when we only have 1 value (i.e. a single particle, or
            # singular valued parametric property) so here we make sure that
            # we have a 1D array for everything we are returning
            value = np.atleast_1d(value)

            # Append the extracted value to the list
            extracted.append(value)

        # Single values (e.g. scalar defaults like ionisation_parameter_blr
        # or fixed model parameters) are broadcast to every particle. Give
        # them the precision of the per-particle attributes so they don't
        # break the extension's shared-dtype requirement.
        per_particle = [v for v in extracted if v.size > 1]
        if per_particle and len(per_particle) < len(extracted):
            dtype = np.result_type(*per_particle)
            extracted = [
                v.astype(dtype, copy=False) if v.size == 1 else v
                for v in extracted
            ]

        # Check if the attributes are outside the grid axes if necessary
        if do_grid_check:
            self.check_emitter_attrs(emitter, extracted)

        # Also extract the weight variable, at the same precision as the
        # extracted attributes if we have to make unit weights (the extension
        # requires the weights and attributes to share a dtype)
        weight = self._get_emitter_weights(
            emitter, model, dtype=np.result_type(*extracted)
        )

        return tuple(extracted), weight

    def _get_emitter_weights(self, emitter, model, dtype=np.float64):
        """Get the weights the grid is weighted by for the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object.
            model (EmissionModel):
                The emission model object.
            dtype (np.dtype):
                The dtype of the unit weights made when the grid has no
                weight variable.

        Returns:
            np.ndarray/float:
                The weights, without units.
        """
        if self._weight_var in [None, "None"]:
            # If no weight variable is provided, use a weight of 1.0
            if hasattr(emitter, "nparticles"):
                weight = np.ones(emitter.nparticles, dtype=dtype)
            else:
                weight = 1.0
        else:
            weight = get_param(self._weight_var, model, None, emitter)

        # Remove the units from the weight if necessary
        if isinstance(weight, (unyt_array, unyt_quantity)):
            weight = weight.ndview

        return weight

    @timed("ParticleExtractorBase.check_emitter_attrs")
    def check_emitter_attrs(self, emitter, extracted_attrs):
        """Compute the fraction of emitter attributes outside the grid axes.

        This is by default not run but can be invoked via the do_grid_check
        argument in the generate_lnu and generate_line methods.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter from which the attributes were extracted.
            extracted_attrs (tuple):
                The extracted attributes from the emitter.
        """
        # Loop over the extracted attributes and check if they are outside the
        # grid axes, we'll do this by updating a mask for each attribute (a
        # particle is only inside if it is inside along every axis, and
        # single values are broadcast to every particle)
        inside = np.ones(np.broadcast(*extracted_attrs).shape, dtype=bool)
        for i, (attr, axis) in enumerate(
            zip(extracted_attrs, self._grid_axes),
        ):
            inside &= (attr >= axis.min()) & (attr <= axis.max())

        # Compute the fraction of attributes outside the grid axes
        frac_outside = 1 - np.sum(inside) / len(inside)

        # Warn the user if the fraction is greater than 0.0
        if frac_outside > 0.0:
            warn(
                f"Found a {emitter.__class__.__name__} with "
                f"{frac_outside * 100:.2f}% of the attributes outside"
                " the grid axes.",
            )


class IntegratedParticleExtractor(ParticleExtractorBase):
    """A class to extract the integrated emission from a particle.

    This Extractor will produce integrated emission from particle based
    components.

    If no mask is being used it will attempt to reuse any stored grid weights
    to reduce the computation time.
    """

    @timed("IntegratedParticleExtractor.generate_lnu")
    @verify_out_precision(
        skip_inf_scan_if=Extractor._spectra_extraction_fits_dtype
    )
    def generate_lnu(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the spectra from the grid for the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of bool):
                A mask to apply to the particles.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                The method to assign particles to the grid. Either
                "cic" (Cloud-in-Cell) or "ngp" (Nearest Grid Point).
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.

        Returns:
            Sed: The integrated spectra.
        """
        out_dtype = resolve_out_dtype(out_dtype)
        with timer("IntegratedParticleExtractor.generate_lnu.setup"):
            # Check we actually have to do the calculation
            if emitter.nparticles == 0:
                warn("Found emitter with no particles, returning empty Sed")
                return Sed(
                    model.lam,
                    np.zeros(self._grid_nlam, dtype=out_dtype) * erg / s / Hz,
                )
            elif mask is not None and np.sum(mask) == 0:
                warn(
                    "A mask has filtered out all particles, returning "
                    "empty Sed",
                )
                return Sed(
                    model.lam,
                    np.zeros(self._grid_nlam, dtype=out_dtype) * erg / s / Hz,
                )

            # Get the attributes from the emitter
            extracted, weight = self.get_emitter_attrs(
                emitter,
                model,
                do_grid_check,
            )

            # If nthreads is -1 then use all available threads
            if nthreads == -1:
                nthreads = os.cpu_count()

            # Get the grid_weights if they exist and can be reused
            if self._can_cache_grid_weights(model, mask):
                grid_weights = emitter._grid_weights.get(
                    grid_assignment_method.lower(),
                    {},
                ).get(self._grid.grid_name, None)
            else:
                grid_weights = None

        # Compute the integrated lnu array (this is attached to an Sed
        # object elsewhere)
        emitter_attr_names = (*self._emitter_attributes, self._weight_label)
        spec, grid_weights = compute_integrated_sed(
            self._spectra_grid,
            self._grid_axes,
            extracted,
            weight,
            self._grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid_nlam,
            grid_assignment_method.lower(),
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # If the grid weights can be reused then lets store them in case
        # we can make use of them later
        if (
            self._can_cache_grid_weights(model, mask)
            and self._grid.grid_name
            not in emitter._grid_weights[grid_assignment_method.lower()]
        ):
            emitter._grid_weights[grid_assignment_method.lower()][
                self._grid.grid_name
            ] = grid_weights

        return Sed(
            model.lam,
            unyt_array(spec, erg / s / Hz, bypass_validation=True),
        )

    @timed("IntegratedParticleExtractor.generate_line")
    @verify_out_precision(
        skip_inf_scan_if=Extractor._line_extraction_fits_dtype
    )
    def generate_line(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the line luminosities from the grid for the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of bool):
                A mask to apply to the particles.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                The method to assign particles to the grid. Either
                "cic" (Cloud-in-Cell) or "ngp" (Nearest Grid Point).
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.
        """
        out_dtype = resolve_out_dtype(out_dtype)
        with timer("IntegratedParticleExtractor.generate_line.setup"):
            # Check we actually have to do the calculation
            if emitter.nparticles == 0:
                warn("Found emitter with no particles, returning empty Line")
                return LineCollection(
                    line_ids=self._grid.line_ids,
                    lam=self._line_lams,
                    lum=np.zeros(self._grid.nlines, dtype=out_dtype) * erg / s,
                    cont=np.zeros(self._grid.nlines, dtype=out_dtype)
                    * erg
                    / s
                    / Hz,
                )
            elif mask is not None and np.sum(mask) == 0:
                warn(
                    "A mask has filtered out all particles, returning "
                    "empty Line",
                )
                return LineCollection(
                    line_ids=self._grid.line_ids,
                    lam=self._line_lams,
                    lum=np.zeros(self._grid.nlines, dtype=out_dtype) * erg / s,
                    cont=np.zeros(self._grid.nlines, dtype=out_dtype)
                    * erg
                    / s
                    / Hz,
                )

            # Get the attributes from the emitter
            extracted, weight = self.get_emitter_attrs(
                emitter,
                model,
                do_grid_check,
            )

            # If nthreads is -1 then use all available threads
            if nthreads == -1:
                nthreads = os.cpu_count()

            # Get the grid_weights if they exist and can be reused
            if self._can_cache_grid_weights(model, mask):
                grid_weights = emitter._grid_weights.get(
                    grid_assignment_method.lower(),
                    {},
                ).get(self._grid.grid_name, None)
            else:
                grid_weights = None

            # We need to modify the grid dims to account for the difference in
            # the final axis between the spectra and line grids.
            grid_dims = np.array(self._grid_dims)
            grid_dims[-1] = self._grid.nlines

        # Compute the integrated line lum array
        emitter_attr_names = (*self._emitter_attributes, self._weight_label)
        lum, grid_weights = compute_integrated_sed(
            self._line_lum_grid,
            self._grid_axes,
            extracted,
            weight,
            grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid.nlines,
            grid_assignment_method.lower(),
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # Compute the integrated continuum array
        cont, _ = compute_integrated_sed(
            self._line_cont_grid,
            self._grid_axes,
            extracted,
            weight,
            grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid.nlines,
            grid_assignment_method.lower(),
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # If the grid weights can be reused then lets store them in case
        # we can make use of them later
        if (
            self._can_cache_grid_weights(model, mask)
            and self._grid.grid_name
            not in emitter._grid_weights[grid_assignment_method.lower()]
        ):
            emitter._grid_weights[grid_assignment_method.lower()][
                self._grid.grid_name
            ] = grid_weights

        return LineCollection(
            line_ids=self._grid.line_ids,
            lam=self._line_lams,
            lum=lum * self._line_lum_grid.units,
            cont=cont * self._line_cont_grid.units,
        )


class DopplerShiftedParticleExtractor(ParticleExtractorBase):
    """A class to extract the Doppler shifted emission from a particle.

    This Extractor will produce a Doppler shifted spectra for each particle
    in a particle based component.

    This is not applicable for line emission which is treated without Doppler
    shifting. Doppler broadened lines can be extracted from spectra where the
    width of the lines is accounted for in the spectra grid.
    """

    @timed("DopplerShiftedParticleExtractor.generate_lnu")
    @verify_out_precision()
    def generate_lnu(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the per particle doppler shifted spectra from the grid.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of bool):
                A mask to apply to the particles.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                The method to assign particles to the grid. Either
                "cic" (Cloud-in-Cell) or "ngp" (Nearest Grid Point).
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.

        Returns:
            Sed
                The integrated spectra.
        """
        out_dtype = resolve_out_dtype(out_dtype)
        with timer("DopplerShiftedParticleExtractor.generate_lnu.setup"):
            # Check we actually have to do the calculation
            if emitter.nparticles == 0:
                warn("Found emitter with no particles, returning empty Sed")
                return (
                    Sed(
                        model.lam,
                        np.zeros(
                            (emitter.nparticles, self._grid_nlam),
                            dtype=out_dtype,
                        )
                        * erg
                        / s
                        / Hz,
                    ),
                    Sed(
                        model.lam,
                        np.zeros(self._grid_nlam, dtype=out_dtype)
                        * erg
                        / s
                        / Hz,
                    ),
                )
            elif mask is not None and np.sum(mask) == 0:
                warn(
                    "A mask has filtered out all particles, returning "
                    "empty Sed",
                )
                return (
                    Sed(
                        model.lam,
                        np.zeros(
                            (emitter.nparticles, self._grid_nlam),
                            dtype=out_dtype,
                        )
                        * erg
                        / s
                        / Hz,
                    ),
                    Sed(
                        model.lam,
                        np.zeros(self._grid_nlam, dtype=out_dtype)
                        * erg
                        / s
                        / Hz,
                    ),
                )

            # Get the attributes from the emitter
            extracted, weight = self.get_emitter_attrs(
                emitter,
                model,
                do_grid_check,
            )

            # Get the emitter velocities
            if emitter._velocities is None:
                raise exceptions.InconsistentArguments(
                    "velocity shifted spectra requested but no "
                    "star velocities provided.",
                )
            vel_units = get_quantity_unit(emitter, "velocities")

            # If nthreads is -1 then use all available threads
            if nthreads == -1:
                nthreads = os.cpu_count()

        # Compute the lnu array
        emitter_attr_names = (*self._emitter_attributes, self._weight_label)
        spec, integrated_spec = compute_part_seds_with_vel_shift(
            self._spectra_grid,
            self._grid._lam,
            self._grid_axes,
            extracted,
            weight,
            emitter._velocities,
            self._grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid_nlam,
            grid_assignment_method.lower(),
            nthreads,
            c.to(vel_units).ndview,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # Make the Sed objects themselves
        part_sed = Sed(
            model.lam,
            unyt_array(spec, erg / s / Hz, bypass_validation=True),
        )
        integrated_sed = Sed(
            model.lam,
            unyt_array(integrated_spec, erg / s / Hz, bypass_validation=True),
        )

        return part_sed, integrated_sed

    def generate_line(self, *args, **kwargs):
        """Doppler shifted line luminosities make no sense."""
        raise exceptions.UnimplementedFunctionality(
            "Doppler shifted emission lines aren't implemented since they "
            "have no width. To include the effects of velocity broadening"
            " on line emissions, extract them from the spectra.",
        )


class IntegratedDopplerShiftedParticleExtractor(ParticleExtractorBase):
    """A class to extract the Doppler shifted emission from a particle.

    This Extractor will produce the integrated Doppler shifted spectra for
    a particle based component.

    This is not applicable for line emission which is treated without Doppler
    shifting. Doppler broadened lines can be extracted from spectra where the
    width of the lines is accounted for in the spectra grid.
    """

    @timed("IntegratedDopplerShiftedParticleExtractor.generate_lnu")
    @verify_out_precision()
    def generate_lnu(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the integrated doppler shifted spectra from the grid.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of bool):
                A mask to apply to the particles.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                The method to assign particles to the grid. Either
                "cic" (Cloud-in-Cell) or "ngp" (Nearest Grid Point).
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.

        Returns:
            Sed
                The integrated spectra.
        """
        out_dtype = resolve_out_dtype(out_dtype)
        with timer(
            "IntegratedDopplerShiftedParticleExtractor.generate_lnu.setup",
        ):
            # Check we actually have to do the calculation
            if emitter.nparticles == 0:
                warn("Found emitter with no particles, returning empty Sed")
                return Sed(
                    model.lam,
                    np.zeros(self._grid_nlam, dtype=out_dtype) * erg / s / Hz,
                )
            elif mask is not None and np.sum(mask) == 0:
                warn(
                    "A mask has filtered out all particles, returning "
                    "empty Sed",
                )
                return Sed(
                    model.lam,
                    np.zeros(self._grid_nlam, dtype=out_dtype) * erg / s / Hz,
                )

            # Get the attributes from the emitter
            extracted, weight = self.get_emitter_attrs(
                emitter,
                model,
                do_grid_check,
            )

            # Get the emitter velocities
            if emitter._velocities is None:
                raise exceptions.InconsistentArguments(
                    "velocity shifted spectra requested but no "
                    "star velocities provided.",
                )
            vel_units = get_quantity_unit(emitter, "velocities")

            # If nthreads is -1 then use all available threads
            if nthreads == -1:
                nthreads = os.cpu_count()

        # Compute the lnu array
        emitter_attr_names = (*self._emitter_attributes, self._weight_label)
        _, integrated_spec = compute_part_seds_with_vel_shift(
            self._spectra_grid,
            self._grid._lam,
            self._grid_axes,
            extracted,
            weight,
            emitter._velocities,
            self._grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid_nlam,
            grid_assignment_method.lower(),
            nthreads,
            c.to(vel_units).ndview,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        return Sed(
            model.lam,
            unyt_array(integrated_spec, erg / s / Hz, bypass_validation=True),
        )

    def generate_line(self, *args, **kwargs):
        """Doppler shifted line luminosities make no sense."""
        raise exceptions.UnimplementedFunctionality(
            "Doppler shifted emission lines aren't implemented since they "
            "have no width. To include the effects of velocity broadening"
            " on line emissions, extract them from the spectra.",
        )


class ParticleExtractor(ParticleExtractorBase):
    """A class to extract the emission from a particle.

    This Extractor will produce a spectra for each particle in a particle
    based component.
    """

    @timed("ParticleExtractor.generate_lnu")
    @verify_out_precision(
        skip_inf_scan_if=Extractor._spectra_extraction_fits_dtype
    )
    def generate_lnu(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the per particle spectra from the grid.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of bool):
                A mask to apply to the particles.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                The method to assign particles to the grid. Either
                "cic" (Cloud-in-Cell) or "ngp" (Nearest Grid Point).
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.

        Returns:
            Sed
                The integrated spectra.
        """
        out_dtype = resolve_out_dtype(out_dtype)
        with timer("ParticleExtractor.generate_lnu.setup"):
            # Check we actually have to do the calculation
            if emitter.nparticles == 0:
                warn("Found emitter with no particles, returning empty Sed")
                return (
                    Sed(
                        model.lam,
                        np.zeros(
                            (emitter.nparticles, self._grid_nlam),
                            dtype=out_dtype,
                        )
                        * erg
                        / s
                        / Hz,
                    ),
                    Sed(
                        model.lam,
                        np.zeros(self._grid_nlam, dtype=out_dtype)
                        * erg
                        / s
                        / Hz,
                    ),
                )
            elif mask is not None and np.sum(mask) == 0:
                warn(
                    "A mask has filtered out all particles, returning "
                    "empty Sed",
                )
                return (
                    Sed(
                        model.lam,
                        np.zeros(
                            (emitter.nparticles, self._grid_nlam),
                            dtype=out_dtype,
                        )
                        * erg
                        / s
                        / Hz,
                    ),
                    Sed(
                        model.lam,
                        np.zeros(self._grid_nlam, dtype=out_dtype)
                        * erg
                        / s
                        / Hz,
                    ),
                )

            # Get the attributes from the emitter
            extracted, weight = self.get_emitter_attrs(
                emitter,
                model,
                do_grid_check,
            )

            # If nthreads is -1 then use all available threads
            if nthreads == -1:
                nthreads = os.cpu_count()

        # Get the grid_weights if they exist and can be reused. The
        # particle spectra extraction no longer reduces to the integrated
        # spectra; the integrated machinery is cheaper than reducing the full
        # per-particle spectra array.
        emitter_attr_names = (*self._emitter_attributes, self._weight_label)
        if self._can_cache_grid_weights(model, mask):
            grid_weights = emitter._grid_weights.get(
                grid_assignment_method.lower(),
                {},
            ).get(self._grid.grid_name, None)
        else:
            grid_weights = None

        # Compute the per-particle lnu array.
        spec = compute_particle_seds(
            self._spectra_grid,
            self._grid_axes,
            extracted,
            weight,
            self._grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid_nlam,
            grid_assignment_method.lower(),
            nthreads,
            mask,
            lam_mask,
            lam_mask is not None,
            out_dtype,
            emitter_attr_names,
        )

        # Compute the integrated lnu array using grid weights rather than a
        # memory-bandwidth dominated reduction over the per-particle spectra.
        integrated_spec, grid_weights = compute_integrated_sed(
            self._spectra_grid,
            self._grid_axes,
            extracted,
            weight,
            self._grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid_nlam,
            grid_assignment_method.lower(),
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # If the grid weights can be reused then lets store them in case
        # we can make use of them later.
        if (
            self._can_cache_grid_weights(model, mask)
            and self._grid.grid_name
            not in emitter._grid_weights[grid_assignment_method.lower()]
        ):
            emitter._grid_weights[grid_assignment_method.lower()][
                self._grid.grid_name
            ] = grid_weights

        # Make the Sed objects themselves
        part_lnu = unyt_array(spec, erg / s / Hz, bypass_validation=True)
        int_lnu = unyt_array(
            integrated_spec,
            erg / s / Hz,
            bypass_validation=True,
        )
        part_sed = Sed(model.lam, part_lnu)
        integrated_sed = Sed(model.lam, int_lnu)

        return part_sed, integrated_sed

    @timed("ParticleExtractor.generate_line")
    @verify_out_precision(
        skip_inf_scan_if=Extractor._line_extraction_fits_dtype
    )
    def generate_line(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the line luminosities from the grid for the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of bool):
                A mask to apply to the particles.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                The method to assign particles to the grid. Either
                "cic" (Cloud-in-Cell) or "ngp" (Nearest Grid Point).
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how many particles lie outside the grid. This
                is a sanity check that can be used to check the consistency
                of your particles with the grid. It is False by default
                because the check is extreme expensive.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned line arrays.
        """
        with timer("ParticleExtractor.generate_line.setup"):
            out_dtype = resolve_out_dtype(out_dtype)
            # Check we actually have to do the calculation
            if emitter.nparticles == 0:
                warn("Found emitter with no particles, returning empty Line")
                return (
                    LineCollection(
                        line_ids=self._grid.line_ids,
                        lam=self._line_lams,
                        lum=np.zeros(
                            (emitter.nparticles, self._grid.nlines),
                            dtype=out_dtype,
                        )
                        * erg
                        / s,
                        cont=np.zeros(
                            (emitter.nparticles, self._grid.nlines),
                            dtype=out_dtype,
                        )
                        * erg
                        / s
                        / Hz,
                    ),
                    LineCollection(
                        line_ids=self._grid.line_ids,
                        lam=self._line_lams,
                        lum=np.zeros(self._grid.nlines, dtype=out_dtype)
                        * erg
                        / s,
                        cont=np.zeros(self._grid.nlines, dtype=out_dtype)
                        * erg
                        / s
                        / Hz,
                    ),
                )

            elif mask is not None and np.sum(mask) == 0:
                warn(
                    "A mask has filtered out all particles, returning "
                    "empty Line",
                )
                return (
                    LineCollection(
                        line_ids=self._grid.line_ids,
                        lam=self._line_lams,
                        lum=np.zeros(
                            (emitter.nparticles, self._grid.nlines),
                            dtype=out_dtype,
                        )
                        * erg
                        / s,
                        cont=np.zeros(
                            (emitter.nparticles, self._grid.nlines),
                            dtype=out_dtype,
                        )
                        * erg
                        / s
                        / Hz,
                    ),
                    LineCollection(
                        line_ids=self._grid.line_ids,
                        lam=self._line_lams,
                        lum=np.zeros(self._grid.nlines, dtype=out_dtype)
                        * erg
                        / s,
                        cont=np.zeros(self._grid.nlines, dtype=out_dtype)
                        * erg
                        / s
                        / Hz,
                    ),
                )

            # Get the attributes from the emitter
            extracted, weight = self.get_emitter_attrs(
                emitter,
                model,
                do_grid_check,
            )

            # If nthreads is -1 then use all available threads
            if nthreads == -1:
                nthreads = os.cpu_count()

            # We need to modify the grid dims to account for the difference in
            # the final axis between the spectra and line grids.
            grid_dims = np.array(self._grid_dims)
            grid_dims[-1] = self._grid.nlines

        # Get the grid_weights if they exist and can be reused. The
        # integrated line spectra are computed through the integrated machinery
        # rather than by reducing the per-particle line arrays.
        emitter_attr_names = (*self._emitter_attributes, self._weight_label)
        if self._can_cache_grid_weights(model, mask):
            grid_weights = emitter._grid_weights.get(
                grid_assignment_method.lower(),
                {},
            ).get(self._grid.grid_name, None)
        else:
            grid_weights = None

        # Compute the per-particle line lum array.
        lum = compute_particle_seds(
            self._line_lum_grid,
            self._grid_axes,
            extracted,
            weight,
            grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid.nlines,
            grid_assignment_method.lower(),
            nthreads,
            mask,
            lam_mask,
            lam_mask is not None,
            out_dtype,
            emitter_attr_names,
        )

        # Compute the integrated line lum array.
        integrated_lum, grid_weights = compute_integrated_sed(
            self._line_lum_grid,
            self._grid_axes,
            extracted,
            weight,
            grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid.nlines,
            grid_assignment_method.lower(),
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # Compute the per-particle continuum array.
        cont = compute_particle_seds(
            self._line_cont_grid,
            self._grid_axes,
            extracted,
            weight,
            grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid.nlines,
            grid_assignment_method.lower(),
            nthreads,
            mask,
            lam_mask,
            lam_mask is not None,
            out_dtype,
            emitter_attr_names,
        )

        # Compute the integrated continuum array using the line luminosity grid
        # weights computed above.
        integrated_cont, _ = compute_integrated_sed(
            self._line_cont_grid,
            self._grid_axes,
            extracted,
            weight,
            grid_dims,
            self._grid_naxes,
            emitter.nparticles,
            self._grid.nlines,
            grid_assignment_method.lower(),
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            emitter_attr_names,
        )

        # If the grid weights can be reused then lets store them in case
        # we can make use of them later.
        if (
            self._can_cache_grid_weights(model, mask)
            and self._grid.grid_name
            not in emitter._grid_weights[grid_assignment_method.lower()]
        ):
            emitter._grid_weights[grid_assignment_method.lower()][
                self._grid.grid_name
            ] = grid_weights

        # Make the LineCollection objects themselves. The arrays come straight
        # back from the extensions with nothing else referencing them, so the
        # units go on as a view: `lum * erg / s` would copy a whole
        # (nparticle, nline) array, four times over, as the Sed path above
        # already avoids.
        with timer("ParticleExtractor.generate_line.build_collections"):
            part_line = LineCollection(
                line_ids=self._grid.line_ids,
                lam=self._line_lams,
                lum=unyt_array(
                    lum,
                    self._line_lum_grid.units,
                    bypass_validation=True,
                ),
                cont=unyt_array(
                    cont,
                    self._line_cont_grid.units,
                    bypass_validation=True,
                ),
            )
            integrated_line = LineCollection(
                line_ids=self._grid.line_ids,
                lam=self._line_lams,
                lum=unyt_array(
                    integrated_lum,
                    self._line_lum_grid.units,
                    bypass_validation=True,
                ),
                cont=unyt_array(
                    integrated_cont,
                    self._line_cont_grid.units,
                    bypass_validation=True,
                ),
            )

        return part_line, integrated_line


class ParametricExtractorBase(Extractor):
    """An abstract base class for extracting the emission of populations.

    A parametric population is a set of bins (e.g. in age and metallicity)
    each holding a mass, which are spread onto the grid with the bin in cell
    (BIC) approach (see synthesizer.extensions.parametric_spectra). This
    class provides the machinery to extract the bin edges corresponding to
    the grid axes and the bin masses the grid is weighted by. Any parametric
    Extractor must inherit from this class.
    """

    @timed("ParametricExtractorBase.get_emitter_attrs")
    def get_emitter_attrs(self, emitter, model, do_grid_check, mask=None):
        """Get the attributes from the emitter.

        The attributes are the bin edges along each grid axis. A grid axis
        the emitter isn't binned along, or one the model fixes, has all the
        mass at a single value, so every bin along it collapses onto that
        value. An axis the emitter isn't binned along can instead have one
        value per population, each population's mass is then put in a zero
        width bin at its value. The edges and masses keep the emitter's own
        units and axis order, so we also return the bin axis matching each
        grid axis and the factor converting each axis' edges into the
        grid's units. An axis the emitter is binned along that the grid
        doesn't have is summed over.

        Args:
            emitter (Stars):
                The parametric emitter object.
            model (EmissionModel):
                The emission model object.
            do_grid_check (bool):
                Whether to check how much of the mass lies outside the grid.
                This is a sanity check that can be used to check the
                consistency of your populations with the grid. It is False
                by default.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.

        Returns:
            tuple
                The extracted attributes, the weight variable, the bin axis
                matching each grid axis and the unit conversion factor for
                each grid axis.

        Raises:
            InconsistentArguments:
                If a grid axis the emitter isn't binned along doesn't have a
                single value or one value per population.
            UnimplementedFunctionality:
                If the mask narrows a bin axis the model fixes.
            MissingAttribute:
                If neither the model nor the emitter has a value for a grid
                axis the emitter isn't binned along.
        """
        # Get the bin axis behind each grid axis (without any log10 prefix)
        grid_bin_axes = [
            axis.replace("log10", "") for axis in self._emitter_attributes
        ]

        # Get the axes the emitter is binned along that the grid has, any
        # others are summed over in the weight variable
        kept_axes = [
            axis for axis in emitter.bin_axes if axis in grid_bin_axes
        ]

        # Extract the weight variable first, any grid axes the emitter isn't
        # binned along are its trailing axes (of length 1 until a value per
        # population is spread along one below)
        weight = self._get_emitter_weights(emitter, model)
        next_axis = len(kept_axes)

        # Set up lists to store the extracted attributes, the bin axis
        # matching each grid axis and its unit conversion factor
        extracted = []
        bin_axes = []
        unit_scales = []

        # Loop over the attributes we need to extract
        for axis, bin_axis, units, log in zip(
            self._emitter_attributes,
            grid_bin_axes,
            self._axes_units,
            self._log_emitter_attr,
        ):
            # If the emitter is binned along this axis (and the model doesn't
            # fix it) we can use its bin edges as they are
            if (
                bin_axis in emitter.bin_axes
                and get_fixed_param_name(axis, model) is None
            ):
                # Get the bin edges and the factor converting them into the
                # grid's units (edges without units need no conversion)
                value = emitter.get_bin_edges(bin_axis)
                unit_scales.append(
                    get_attr_unit_conversion(value.units, units)
                    if isinstance(value, unyt_array)
                    else 1.0
                )
                bin_axes.append(kept_axes.index(bin_axis))
                extracted.append(
                    emitter.get_bin_edges(bin_axis, values_only=True)
                )
                continue

            # A mask narrowing this axis selects on the emitter's own bins,
            # which are lost once they collapse onto the model's value (an
            # emptied range on any axis excludes the whole population, which
            # still works). The mask may hold a range per population, so
            # check them all
            if mask is not None and bin_axis in emitter.bin_axes:
                ranges = mask[..., emitter.bin_axes.index(bin_axis), :]
                lo, hi = ranges.reshape(-1, 2).T
                bound = np.finfo(np.float64).max
                included = ~np.any(mask[..., 0] > mask[..., 1], axis=-1)
                if np.any(np.ravel(included) & ((lo > -bound) | (hi < bound))):
                    raise exceptions.UnimplementedFunctionality(
                        f"Can't mask a {emitter.__class__.__name__} on "
                        f"{bin_axis} when the model fixes {axis}."
                    )

            # Otherwise, get the linear value in the grid's units from the
            # model or emitter
            value = get_linear_axis_value(axis, units, model, emitter)

            # An axis the emitter isn't binned along can have a value per
            # population. Each distinct value gets a zero width bin holding
            # the masses of the populations with that value. We flatten the
            # values first so a column of them works too
            value = np.ravel(value)
            if (
                value.size > 1
                and value.size == weight.shape[0]
                and bin_axis not in emitter.bin_axes
            ):
                points, index = np.unique(value, return_inverse=True)

                # TODO: the spread masses hold (2 * ndistinct - 1) bins along
                # this axis for every population, so memory grows with
                # npop * ndistinct; give the extension a value per
                # population (or extract each group of populations sharing
                # a value separately) if this ever matters
                spread = np.zeros(
                    weight.shape[: next_axis + 1]
                    + (2 * points.size - 1,)
                    + weight.shape[next_axis + 2 :],
                    dtype=weight.dtype,
                )

                # Put each population's masses in the bin of its value.
                # These are the even bins, the odd bins between the values
                # stay empty. We do this through views with this axis moved
                # next to the populations
                spread_view = np.moveaxis(spread, next_axis + 1, 1)
                weight_view = np.moveaxis(weight, next_axis + 1, 1)
                spread_view[np.arange(value.size), 2 * index] = weight_view[
                    :, 0
                ]
                weight = spread

                # Store the edges (linear and already in the grid's units)
                # and move on to the next axis
                extracted.append(
                    np.repeat(points, 2).astype(weight.dtype, copy=False)
                )
                bin_axes.append(next_axis)
                unit_scales.append(1.0)
                next_axis += 1
                continue

            # Otherwise we need a single value to put all the mass at
            if value.size != 1:
                raise exceptions.InconsistentArguments(
                    f"A {emitter.__class__.__name__} that isn't binned "
                    f"along {bin_axis} needs a single value for it (or one "
                    f"per population), got {value.size}. To distribute the "
                    f"mass along it give {bin_axis}_dist too."
                )

            # Get the input axis this grid axis takes, either the emitter's
            # bin axis or the next of the weight variable's trailing axes
            if bin_axis in emitter.bin_axes:
                bin_axes.append(kept_axes.index(bin_axis))
            else:
                bin_axes.append(next_axis)
                next_axis += 1

            # Collapse every bin along this axis onto the value (the edges
            # are linear and already in the grid's units)
            extracted.append(
                np.full(
                    weight.shape[bin_axes[-1] + 1] + 1,
                    value[0],
                    dtype=weight.dtype,
                )
            )
            unit_scales.append(1.0)

        # Check if the mass is outside the grid axes if necessary
        if do_grid_check:
            self.check_emitter_attrs(
                emitter, extracted, weight, bin_axes, unit_scales
            )

        return tuple(extracted), weight, tuple(bin_axes), tuple(unit_scales)

    def _get_emitter_weights(self, emitter, model, dtype=np.float64):
        """Get the weights the grid is weighted by for the emitter.

        These are the bin masses, with a trailing length 1 axis for each grid
        axis the emitter isn't binned along. This is a view, so nothing is
        copied, unless the emitter is binned along axes the grid doesn't
        have, which are summed over.

        Args:
            emitter (Stars):
                The parametric emitter object.
            model (EmissionModel):
                Unused, the weights are always the emitter's bin masses.
            dtype (np.dtype):
                Unused, the weights are always the emitter's bin masses.

        Returns:
            np.ndarray:
                The weights, without units.
        """
        # Sum over any axes the emitter is binned along that the grid doesn't
        # have
        masses = emitter.bin_masses
        dropped = self._get_dropped_axes(emitter)
        if len(dropped) > 0:
            masses = np.sum(masses, axis=tuple(i + 1 for i in dropped))

        # Add a length 1 axis for each grid axis the emitter isn't binned
        # along
        nextra = max(self._grid_naxes - (masses.ndim - 1), 0)
        return masses.reshape(masses.shape + (1,) * nextra)

    def _get_dropped_axes(self, emitter):
        """Get the axes the emitter is binned along that the grid lacks.

        Args:
            emitter (Stars):
                The parametric emitter object.

        Returns:
            list of int:
                The index (in the emitter's bin axes) of each axis the grid
                doesn't have.
        """
        # Get the bin axis behind each grid axis (without any log10 prefix)
        grid_bin_axes = [
            axis.replace("log10", "") for axis in self._emitter_attributes
        ]

        # Find the emitter's bin axes that aren't among them
        return [
            i
            for i, axis in enumerate(emitter.bin_axes)
            if axis not in grid_bin_axes
        ]

    def _get_weights_key(self, extracted, weight, bin_axes, unit_scales, mask):
        """Get the key an extraction's grid weights are stored under.

        The weights depend on the grid and on everything the emitter's bin
        masses are spread onto it with: the edges along each grid axis
        (including any value fixed by the model or taken from an attribute
        the emitter isn't binned along), the masses themselves (which hold
        which population sits at which value along an axis with a value per
        population) and any mask. Hashing these means stored weights are
        only ever reused for an identical extraction.

        Args:
            extracted (tuple of np.ndarray):
                The edges along each grid axis.
            weight (np.ndarray):
                The masses in each bin.
            bin_axes (tuple of int):
                The input axis matching each grid axis.
            unit_scales (tuple of float):
                The factor converting each grid axis' edges into its units.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.

        Returns:
            tuple:
                The grid name and the digest of the extraction's inputs.
        """
        # Hash each array with its shape (their buffers are read in place)
        digest = hashlib.blake2b(digest_size=8)
        for arr in (*extracted, weight, mask):
            if arr is None:
                continue
            digest.update(repr(arr.shape).encode())
            digest.update(np.ascontiguousarray(arr))

        # And how the edges map onto the grid
        digest.update(repr((bin_axes, unit_scales)).encode())

        return self._grid.grid_name, digest.digest()

    def _store_grid_weights(self, emitter, kind, key, weights):
        """Store an extraction's grid weights on the emitter for reuse.

        Args:
            emitter (Stars):
                The parametric emitter.
            kind (str):
                The kind of weights ("bic" or "bic_populations").
            key (tuple):
                The key from _get_weights_key.
            weights (np.ndarray):
                The grid weights.
        """
        # Store the weights
        cache = emitter._grid_weights.setdefault(kind, {})
        cache[key] = weights

        # ponytail: drops the oldest entry once full (every distinct mask
        # stores its own weights), make this least recently used if a
        # workload cycling through more masks than this ever matters
        if len(cache) > _MAX_STORED_WEIGHTS:
            del cache[next(iter(cache))]

    def _select_populations(self, emitter, weight, mask):
        """Apply the population level part of a mask to the weights.

        A mask with a range per population (see parametric.Stars.get_mask)
        excludes whole populations by emptying their ranges, while the
        populations it includes all share the same ranges. The extension
        takes a single set of ranges, so here we drop the excluded
        populations from the weights and return the shared ranges.

        The ranges follow the emitter's bin axes, so any along axes the grid
        doesn't have (which the weights were summed over) are removed.

        Args:
            emitter (Stars):
                The parametric emitter.
            weight (np.ndarray):
                The extracted weight variable (the bin masses), with one
                row per population.
            mask (np.ndarray of float):
                The allowed range along each bin axis, with shape
                (nbin_axes, 2) or (npop, nbin_axes, 2), or None.

        Returns:
            tuple
                The weights of the included populations, the (nbin_axes, 2)
                ranges they share (or None) and which populations were
                included (or None if they all were).

        Raises:
            InconsistentArguments:
                If the mask restricts an axis the grid doesn't have.
        """
        # Nothing to do without a mask
        if mask is None:
            return weight, mask, None

        # Find which populations the mask includes (before removing any
        # axes, an excluded population is flagged by an emptied range)
        include = emitter.get_population_mask(mask) if mask.ndim == 3 else None

        # Remove the ranges along any axes the grid doesn't have
        dropped = self._get_dropped_axes(emitter)
        if len(dropped) > 0:
            # Only the included populations' ranges need checking
            ranges = mask if include is None else mask[include]

            # NOTE: the masses are already summed over these axes, so a
            # range restricting one can't be applied. Clip the bins before
            # summing if this is ever needed
            for i in dropped:
                edges = emitter.get_bin_edges(
                    emitter.bin_axes[i], values_only=True
                )
                if np.any(ranges[..., i, 0] > edges[0]) or np.any(
                    ranges[..., i, 1] < edges[-1]
                ):
                    raise exceptions.InconsistentArguments(
                        f"Can't mask on {emitter.bin_axes[i]}, the grid "
                        f"({self._emitter_attributes}) has no such axis."
                    )
            mask = np.delete(mask, dropped, axis=-2)

        # Nothing more to do without a range per population
        if mask.ndim == 2:
            return weight, mask, None

        # If every population is excluded any of the (empty) ranges will
        # exclude everything
        if not include.any():
            return weight, mask[0], None

        # Every included population shares the same ranges
        ranges = mask[np.argmax(include)]
        if include.all():
            return weight, ranges, None

        # NOTE: copies the included populations' masses (only when a
        # mask excludes some of them), give the extension a range per
        # population if this ever matters
        return weight[include], ranges, include

    @timed("ParametricExtractorBase.check_emitter_attrs")
    def check_emitter_attrs(
        self,
        emitter,
        extracted_attrs,
        weight,
        bin_axes,
        unit_scales,
    ):
        """Compute the fraction of the emitter's mass outside the grid axes.

        This is by default not run but can be invoked via the do_grid_check
        argument in the generate_lnu and generate_line methods.

        Args:
            emitter (Stars):
                The emitter from which the attributes were extracted.
            extracted_attrs (tuple):
                The extracted bin edges along each grid axis.
            weight (np.ndarray):
                The extracted weight variable (the bin masses).
            bin_axes (tuple):
                The bin axis matching each grid axis.
            unit_scales (tuple):
                The factor converting each grid axis' edges into its units.
        """
        # Loop over the extracted edges and flag the bins reaching outside
        # the grid axes, we'll do this by updating a mask over the bins
        outside = np.zeros(weight.shape[1:], dtype=bool)
        for edges, axis, iaxis, scale, log in zip(
            extracted_attrs,
            self._grid_axes,
            bin_axes,
            unit_scales,
            self._log_emitter_attr,
        ):
            # Get the grid axis' range in the edges' (linear) units
            lo, hi = axis.min(), axis.max()
            if log:
                lo, hi = 10**lo, 10**hi
            lo, hi = lo / scale, hi / scale

            # Flag the bins along this axis reaching outside the range
            shape = [1] * outside.ndim
            shape[iaxis] = edges.size - 1
            outside |= ((edges[:-1] < lo) | (edges[1:] > hi)).reshape(shape)

        # Compute the fraction of the mass outside the grid axes
        total = np.sum(weight)
        frac_outside = np.sum(weight[:, outside]) / total if total > 0 else 0

        # Warn the user if the fraction is greater than 0.0
        if frac_outside > 0.0:
            warn(
                f"Found a {emitter.__class__.__name__} with "
                f"{frac_outside * 100:.2f}% of its mass outside the grid "
                "axes.",
            )


class IntegratedParametricExtractor(ParametricExtractorBase):
    """A class to extract the integrated parametric emission from a grid.

    This Extractor will produce integrated emission from parametric based
    components. A parametric population is a set of bins (e.g. in age and
    metallicity) each holding a mass, which are spread onto the grid with the
    bin in cell (BIC) approach before being combined with the grid spectra
    (see synthesizer.extensions.parametric_spectra).

    If no mask is being used it will reuse any stored grid weights to reduce
    the computation time.
    """

    @timed("IntegratedParametricExtractor.generate_lnu")
    @verify_out_precision()
    def generate_lnu(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the integrated spectra from a grid for a parametric emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                Unused, parametric populations are always spread onto the
                grid with the bin in cell approach.
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how much of the mass lies outside the grid.
                This is a sanity check that can be used to check the
                consistency of your populations with the grid. It is False
                by default.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.

        Returns:
            Sed: The integrated spectra.
        """
        # Resolve the requested output precision
        out_dtype = resolve_out_dtype(out_dtype)

        # Get the attributes and weights from the emitter
        extracted, weight, bin_axes, unit_scales = self.get_emitter_attrs(
            emitter, model, do_grid_check, mask
        )

        # Get the key the grid weights are stored under
        key = self._get_weights_key(
            extracted, weight, bin_axes, unit_scales, mask
        )

        # Drop any populations the mask excludes, leaving the ranges along
        # the bin axes for the extension to apply
        weight, mask, _ = self._select_populations(emitter, weight, mask)

        # If nthreads is -1 then use all available threads
        if nthreads == -1:
            nthreads = os.cpu_count()

        # Get the grid_weights if they exist (they already include any
        # mask)
        grid_weights = emitter._grid_weights.get("bic", {}).get(key, None)
        if grid_weights is not None:
            mask = None

        # Compute the integrated lnu array
        spec, grid_weights = compute_integrated_parametric_sed(
            self._spectra_grid,
            self._grid_axes,
            extracted,
            weight,
            self._log_emitter_attr,
            bin_axes,
            unit_scales,
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            self._emitter_attributes,
        )

        # Store the grid weights in case we can make use of them later
        self._store_grid_weights(emitter, "bic", key, grid_weights)

        return Sed(
            model.lam,
            unyt_array(spec, erg / s / Hz, bypass_validation=True),
        )

    @timed("IntegratedParametricExtractor.generate_line")
    @verify_out_precision()
    def generate_line(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the line luminosities from the grid for the emitter.

        Args:
            emitter (Stars/BlackHoles/Gas):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.
            lam_mask (np.ndarray of bool):
                A mask to apply to the lines.
            grid_assignment_method (str):
                Unused, parametric populations are always spread onto the
                grid with the bin in cell approach.
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how much of the mass lies outside the grid.
                This is a sanity check that can be used to check the
                consistency of your populations with the grid. It is False
                by default.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned line arrays.

        Returns:
            LineCollection: The integrated line luminosities and continua.
        """
        # Resolve the requested output precision
        out_dtype = resolve_out_dtype(out_dtype)

        # Get the attributes and weights from the emitter
        extracted, weight, bin_axes, unit_scales = self.get_emitter_attrs(
            emitter, model, do_grid_check, mask
        )

        # Get the key the grid weights are stored under
        key = self._get_weights_key(
            extracted, weight, bin_axes, unit_scales, mask
        )

        # Drop any populations the mask excludes, leaving the ranges along
        # the bin axes for the extension to apply
        weight, mask, _ = self._select_populations(emitter, weight, mask)

        # If nthreads is -1 then use all available threads
        if nthreads == -1:
            nthreads = os.cpu_count()

        # Get the grid_weights if they exist (they already include any
        # mask)
        grid_weights = emitter._grid_weights.get("bic", {}).get(key, None)
        if grid_weights is not None:
            mask = None

        # Compute the integrated line luminosities, then reuse the weights
        # for the continuum (they already include any mask)
        lum, grid_weights = compute_integrated_parametric_sed(
            self._line_lum_grid,
            self._grid_axes,
            extracted,
            weight,
            self._log_emitter_attr,
            bin_axes,
            unit_scales,
            nthreads,
            grid_weights,
            mask,
            lam_mask,
            out_dtype,
            self._emitter_attributes,
        )
        cont, _ = compute_integrated_parametric_sed(
            self._line_cont_grid,
            self._grid_axes,
            extracted,
            weight,
            self._log_emitter_attr,
            bin_axes,
            unit_scales,
            nthreads,
            grid_weights,
            None,
            lam_mask,
            out_dtype,
            self._emitter_attributes,
        )

        # Store the grid weights in case we can make use of them later
        self._store_grid_weights(emitter, "bic", key, grid_weights)

        return LineCollection(
            line_ids=self._grid.line_ids,
            lam=self._grid.line_lams,
            lum=lum * self._line_lum_grid.units,
            cont=cont * self._line_cont_grid.units,
        )


class PopulationExtractor(IntegratedParametricExtractor):
    """A class to extract the emission of each parametric population.

    This is the parametric sibling of the ParticleExtractor: it produces the
    emission of every population (stored as "per particle" emission, with one
    row per population) alongside the integrated emission. Per population
    parameters (e.g. a tau_v for each population) can then be applied to
    each population's emission by the transformers, exactly as per particle
    parameters are for particles.

    The emission of every population is computed at once, reading each grid
    spectrum once for all the populations (see
    synthesizer.extensions.parametric_spectra).
    """

    def _get_population_spectra(
        self,
        emitter,
        model,
        mask,
        grids,
        lam_mask,
        nthreads,
        do_grid_check,
        out_dtype,
    ):
        """Get the emission of each population from one or more grids.

        The per population grid weights are computed once and used for every
        grid (e.g. the line luminosities and continua). They are stored on
        the emitter (keyed by grid) and reused by later extractions, unless
        they are specific to this extraction (see _can_cache_grid_weights).

        Args:
            emitter (Stars):
                The parametric emitter.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.
            grids (tuple of np.ndarray):
                The grids to extract (spectra or line luminosities and
                continua), sharing the same axes.
            lam_mask (np.ndarray of bool):
                A mask to apply to the grids' last axis.
            nthreads (int):
                The number of threads to use.
            do_grid_check (bool):
                Whether to check how much of the mass lies outside the grid.
            out_dtype (np.dtype):
                Requested floating-point dtype for the result.

        Returns:
            list of np.ndarray:
                The (npop, nlam) emission of each population from each grid.
        """
        # Get the attributes and weights from the emitter
        extracted, weight, bin_axes, unit_scales = self.get_emitter_attrs(
            emitter, model, do_grid_check, mask
        )

        # Get the grid weights if they exist
        key = self._get_weights_key(
            extracted, weight, bin_axes, unit_scales, mask
        )
        pop_weights = emitter._grid_weights.get("bic_populations", {}).get(
            key, None
        )

        # Drop any populations the mask excludes, leaving the ranges along
        # the bin axes for the extension to apply (stored weights already
        # include them)
        weight, mask, include = self._select_populations(emitter, weight, mask)
        if pop_weights is not None:
            mask = None

        # Compute the emission of each population from each grid, reusing
        # the weights after the first (they already include any mask)
        specs = []
        for grid in grids:
            spec, pop_weights = compute_population_seds(
                grid,
                self._grid_axes,
                extracted,
                weight,
                self._log_emitter_attr,
                bin_axes,
                unit_scales,
                nthreads,
                pop_weights,
                mask,
                lam_mask,
                out_dtype,
                self._emitter_attributes,
            )
            specs.append(spec)
            mask = None

        # Store the grid weights in case we can make use of them later
        self._store_grid_weights(emitter, "bic_populations", key, pop_weights)

        # Excluded populations don't emit anything
        if include is not None:
            for ispec, spec in enumerate(specs):
                full_spec = np.zeros((include.size, spec.shape[1]), spec.dtype)
                full_spec[include] = spec
                specs[ispec] = full_spec

        return specs

    @timed("PopulationExtractor.generate_lnu")
    @verify_out_precision()
    def generate_lnu(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the spectra of each population and the integrated spectra.

        Args:
            emitter (Stars):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.
            lam_mask (np.ndarray of bool):
                A mask to apply to the spectra's wavelength axis.
            grid_assignment_method (str):
                Unused, parametric populations are always spread onto the
                grid with the bin in cell approach.
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how much of the mass lies outside the grid.
                This is a sanity check that can be used to check the
                consistency of your populations with the grid. It is False
                by default.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned spectra arrays.

        Returns:
            tuple:
                The Sed of each population and the integrated Sed.
        """
        # Resolve the requested output precision
        out_dtype = resolve_out_dtype(out_dtype)

        # If nthreads is -1 then use all available threads
        if nthreads == -1:
            nthreads = os.cpu_count()

        # A single population's emission is the integrated emission, which
        # is cheaper to compute than a one row dense product (copied so the
        # two Seds don't share a buffer, scaling both would double count)
        if emitter.npop == 1:
            integrated_sed = IntegratedParametricExtractor.generate_lnu(
                self,
                emitter,
                model,
                mask,
                lam_mask,
                grid_assignment_method,
                nthreads,
                do_grid_check,
                out_dtype=out_dtype,
            )
            return (
                Sed(model.lam, integrated_sed.lnu.reshape(1, -1).copy()),
                integrated_sed,
            )

        # Otherwise the integrated emission is the sum of the populations',
        # which is far cheaper than reading the grid again
        (spec,) = self._get_population_spectra(
            emitter,
            model,
            mask,
            (self._spectra_grid,),
            lam_mask,
            nthreads,
            do_grid_check,
            out_dtype,
        )
        return (
            Sed(
                model.lam,
                unyt_array(spec, erg / s / Hz, bypass_validation=True),
            ),
            Sed(
                model.lam,
                unyt_array(
                    spec.sum(axis=0), erg / s / Hz, bypass_validation=True
                ),
            ),
        )

    @timed("PopulationExtractor.generate_line")
    @verify_out_precision()
    def generate_line(
        self,
        emitter,
        model,
        mask,
        lam_mask,
        grid_assignment_method,
        nthreads,
        do_grid_check,
        out_dtype=None,
    ):
        """Extract the lines of each population and the integrated lines.

        Args:
            emitter (Stars):
                The emitter object from which to extract the emission.
            model (EmissionModel):
                The emission model defining the emission to extract.
            mask (np.ndarray of float):
                The allowed range along each bin axis (see
                parametric.Stars.get_mask), or None.
            lam_mask (np.ndarray of bool):
                A mask to apply to the lines.
            grid_assignment_method (str):
                Unused, parametric populations are always spread onto the
                grid with the bin in cell approach.
            nthreads (int):
                The number of threads to use in the extraction. If -1 then
                all available threads will be used.
            do_grid_check (bool):
                Whether to check how much of the mass lies outside the grid.
                This is a sanity check that can be used to check the
                consistency of your populations with the grid. It is False
                by default.
            out_dtype (np.dtype):
                Requested floating-point dtype for returned line arrays.

        Returns:
            tuple:
                The LineCollection of each population and the integrated
                LineCollection.
        """
        # Resolve the requested output precision
        out_dtype = resolve_out_dtype(out_dtype)

        # If nthreads is -1 then use all available threads
        if nthreads == -1:
            nthreads = os.cpu_count()

        # A single population's lines are the integrated lines (copied so
        # scaling one never touches the other)
        if emitter.npop == 1:
            integrated_lines = IntegratedParametricExtractor.generate_line(
                self,
                emitter,
                model,
                mask,
                lam_mask,
                grid_assignment_method,
                nthreads,
                do_grid_check,
                out_dtype=out_dtype,
            )
            return (
                LineCollection(
                    line_ids=self._grid.line_ids,
                    lam=self._grid.line_lams,
                    lum=integrated_lines.luminosity[None, :].copy(),
                    cont=integrated_lines.continuum[None, :].copy(),
                ),
                integrated_lines,
            )

        # Otherwise the integrated lines are the sum of the populations'
        lum, cont = self._get_population_spectra(
            emitter,
            model,
            mask,
            (self._line_lum_grid, self._line_cont_grid),
            lam_mask,
            nthreads,
            do_grid_check,
            out_dtype,
        )
        lum = lum * self._line_lum_grid.units
        cont = cont * self._line_cont_grid.units
        return (
            LineCollection(
                line_ids=self._grid.line_ids,
                lam=self._grid.line_lams,
                lum=lum,
                cont=cont,
            ),
            LineCollection(
                line_ids=self._grid.line_ids,
                lam=self._grid.line_lams,
                lum=lum.sum(axis=0),
                cont=cont.sum(axis=0),
            ),
        )
