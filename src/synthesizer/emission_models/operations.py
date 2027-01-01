"""A submodule containing the operations performed by an EmissionModel.

An emission models inherits each of there operation classes but will only
ever instantiate one. This is because operations are isolated to one per
model. The correct operation is instantiated in EmissionMode._init_operations.

These classes should not be used directly.
"""

import os

import numpy as np
from unyt import Hz, Lsun, erg, s, unyt_array

from synthesizer import exceptions
from synthesizer.emission_models.extractors.extractor import (
    DopplerShiftedParticleExtractor,
    IntegratedDopplerShiftedParticleExtractor,
    IntegratedParametricExtractor,
    IntegratedParticleExtractor,
    ParticleExtractor,
    PopulationExtractor,
)
from synthesizer.emission_models.generators.generator import Generator
from synthesizer.emission_models.utils import cache_model_params, get_param
from synthesizer.emissions import LineCollection, Sed
from synthesizer.extensions.reductions import (
    combine_spectra_2d,
    reduce_particle_spectra,
)
from synthesizer.grid import Template
from synthesizer.units import get_quantity_unit
from synthesizer.utils.operation_timers import timed, timer
from synthesizer.utils.precision import resolve_out_dtype
from synthesizer.utils.util_funcs import as_contiguous


def _get_contributors(model, emitter):
    """Find what contributes to the emission of a model.

    Args:
        model (EmissionModel/str):
            The model, or the label of an emission made by another model.
        emitter (Stars/BlackHoles/Gas/Galaxy):
            The emitter.

    Returns:
        np.ndarray/bool:
            The particles (or the age and metallicity bins of a parametric
            emitter) which contribute, or True if it could be any of them.
    """
    # We can't tell what went into an emission made by another model
    if isinstance(model, str):
        return True

    # Follow the model back to the extractions
    if model._is_transforming:
        return _get_contributors(model.apply_to, emitter)
    if model._is_combining:
        contributors = False
        for child in model.combine:
            contributors = contributors | _get_contributors(child, emitter)
        return contributors
    if not model._is_extracting or len(model.masks) == 0:
        return True

    mask = None
    for mask_dict in model.masks:
        mask = emitter.get_mask(
            **mask_dict, mask=mask, attr_override_obj=model
        )
    return mask


def check_integrated_mask(this_model, emitter, this_mask):
    """Check a mask selects everything in an integrated emission.

    The particles have already been summed in an integrated emission, so it
    can't be transformed for only some of them. The mask has no effect if it
    selects everything which contributes to the emission, e.g. because the
    emission was extracted with the same mask.

    Args:
        this_model (EmissionModel):
            The model defining the transformation.
        emitter (Stars/BlackHoles/Gas/Galaxy):
            The emitter.
        this_mask (np.ndarray):
            The mask of the model.

    Raises:
        InconsistentArguments:
            If the mask leaves out part of the emission.
    """
    if np.all(this_mask):
        return
    contributors = _get_contributors(this_model.apply_to, emitter)
    if np.any(contributors & ~np.asarray(this_mask)):
        raise exceptions.InconsistentArguments(
            f"The mask on '{this_model.label}' only selects part of "
            f"'{this_model._apply_to_label}', which has already been "
            "integrated. Use per_particle=True to transform some of the "
            "particles, or put the same mask on the model which extracts "
            "the emission."
        )


def check_population_params(this_model, emitter, operator):
    """Check an integrated model isn't given per population parameters.

    An integrated model can't apply a different value to each of a
    parametric emitter's populations, since their emission is summed when
    it is extracted.

    NOTE: A parameter with as many values as there are populations is taken
    to hold one value per population (as it is everywhere else), so a single
    property made of that many values must be split into individual
    parameters.

    Args:
        this_model (EmissionModel):
            The model applying the operator.
        emitter (Stars/BlackHoles):
            The emitter the model is acting on.
        operator (Generator/Transformer):
            The generator or transformer, whose required parameters are
            checked.

    Raises:
        InconsistentArguments:
            If an integrated model would apply a parameter with one value
            per population.
    """
    # Only an integrated model on several populations can go wrong
    if this_model.per_population or getattr(emitter, "npop", 1) <= 1:
        return

    # Get the parameters the operator will actually use. A generator
    # resolves its own (where a value set on it overrides the emitter's),
    # while a transformer's are looked up one by one (templates have none)
    if isinstance(operator, Generator):
        try:
            params = operator._extract_params(this_model, emitter)
        except exceptions.MissingAttribute:
            return  # the generator will report this itself
    else:
        params = {}
        for name in getattr(operator, "_required_params", ()):
            try:
                params[name] = get_param(
                    name, this_model, None, emitter, obj=operator
                )
            except exceptions.MissingAttribute:
                continue  # the operator will report this itself

    # Check every parameter
    for name, value in params.items():
        if np.size(value) == emitter.npop:
            raise exceptions.InconsistentArguments(
                f"{name} has one value per population on this "
                f"parametric {emitter.__class__.__name__}, which an "
                f"integrated model ({this_model.label}) can't apply. "
                "Use a model with per_population=True to get the "
                f"emission of each population with its own {name}."
            )


class Extraction:
    """A class to define the extraction of spectra from a grid.

    Attributes:
        grid (Grid):
            The grid to extract from.
        extract (str):
            The key for the spectra to extract.
    """

    def __init__(self, grid, extract, vel_shift):
        """Initialise the extraction model.

        Args:
            grid (Grid):
                The grid to extract from.
            extract (str):
                The key for the spectra to extract.
            vel_shift (bool):
                Should the emission take into account the velocity shift due
                to peculiar velocities? (Particle Only!)
        """
        # Attach the grid
        self._grid = grid

        # What base key will we be extracting?
        self._extract = extract

        # Ensure the grid has the right key
        if extract not in grid.spectra and extract not in grid.line_lums:
            raise exceptions.MissingSpectraType(
                f"The Grid does not contain the key '{extract}'."
                f"Available types for spectra:"
                f"{grid.available_spectra_emissions}"
                f"Available types for lines: "
                f"{grid.available_line_emissions}"
            )

        # Should the emission take into account the velocity shift due to
        # peculiar velocities? (Particle Only!)
        self._use_vel_shift = vel_shift

    @timed("Extraction._extract_spectra")
    def _extract_spectra(
        self,
        this_model,
        emitters,
        spectra,
        particle_spectra,
        verbose,
        nthreads,
        grid_assignment_method,
        out_dtype,
    ):
        """Extract spectra from the grid.

        Args:
            this_model (EmissionModel):
                The emission model defining the extraction.
            emitters (dict):
                The emitters to extract the spectra for.
            spectra (dict):
                The dictionary to store the extracted spectra in.
            particle_spectra (dict):
                The dictionary to store the extracted particle spectra in.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use when generating spectra.
            grid_assignment_method (str):
                The method to use when assigning particles to the grid.
                Options are 'cic' (cloud-in-cell) and 'ngp' (nearest
                grid point).
            out_dtype (np.dtype):
                Requested floating-point dtype for extracted spectra arrays.

        Returns:
            dict:
                The dictionary of extracted spectra.
        """
        # Avoid circular imports
        from synthesizer.parametric import BlackHole

        # Extract the label for this model
        label = this_model.label

        # Skip models for a different emitter
        if this_model.emitter not in emitters:
            return spectra, particle_spectra

        # Get the emitter
        emitter = emitters[this_model.emitter]

        # Do we have to define a property mask?
        with timer("Extraction._extract_spectra.get_mask"):
            this_mask = None
            for mask_dict in this_model.masks:
                this_mask = emitter.get_mask(
                    **mask_dict,
                    mask=this_mask,
                    attr_override_obj=this_model,
                )

        # Get the appropriate extractor
        with timer("Extraction._extract_spectra.get_extractor"):
            if this_model.per_particle and this_model.vel_shift:
                extractor = DopplerShiftedParticleExtractor(
                    this_model.grid,
                    this_model.extract,
                )
            elif this_model.per_population and (
                emitter.is_parametric and not isinstance(emitter, BlackHole)
            ):
                extractor = PopulationExtractor(
                    this_model.grid,
                    this_model.extract,
                )
            elif this_model.per_particle:
                extractor = ParticleExtractor(
                    this_model.grid,
                    this_model.extract,
                )
            elif this_model.vel_shift:
                extractor = IntegratedDopplerShiftedParticleExtractor(
                    this_model.grid,
                    this_model.extract,
                )
            elif emitter.is_parametric and not isinstance(emitter, BlackHole):
                extractor = IntegratedParametricExtractor(
                    this_model.grid,
                    this_model.extract,
                )
            else:
                extractor = IntegratedParticleExtractor(
                    this_model.grid,
                    this_model.extract,
                )

        # Get the spectra (note that result is a tuple containing the
        # particle spectra and the integrated spectra if per_particle
        # is True, otherwise it is just the integrated spectra)
        result = extractor.generate_lnu(
            emitter,
            this_model,
            mask=this_mask,
            lam_mask=this_model._lam_mask,
            grid_assignment_method=grid_assignment_method,
            nthreads=nthreads,
            out_dtype=out_dtype,
        )

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        # Store the spectra in the right place
        if this_model.per_particle:
            particle_spectra[label] = result[0]
            spectra[label] = result[1]
        else:
            spectra[label] = result

        return spectra, particle_spectra

    def _extract_lines(
        self,
        line_ids,
        this_model,
        emitters,
        lines,
        particle_lines,
        verbose,
        nthreads,
        grid_assignment_method,
        out_dtype,
    ):
        """Extract lines from the grid.

        Args:
            line_ids (list):
                The line ids to extract.
            this_model (EmissionModel):
                The emission model defining the extraction.
            emitters (dict):
                The emitters to extract the lines for.
            lines (dict):
                The dictionary to store the extracted lines in.
            particle_lines (dict):
                The dictionary to store the extracted particle lines in.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use when generating lines.
            grid_assignment_method (str):
                The method to use when assigning particles to the grid.
                Options are 'cic' (cloud-in-cell) and 'ngp' (nearest
                grid point).
            out_dtype (np.dtype):
                Requested floating-point dtype for returned line arrays.

        Returns:
            dict:
                The dictionary of extracted lines.
        """
        # Avoid circular imports
        from synthesizer.parametric import BlackHole

        # We need to be certain that any composite lines we have been
        # passed are split into their constituent parts
        passed_line_ids = line_ids
        line_ids = []

        # If line_ids is None, use all available lines from the grid
        if passed_line_ids is None:
            line_ids = list(this_model.grid.available_lines)
        else:
            for lid in passed_line_ids:
                for ljd in lid.split(","):
                    line_ids.append(ljd.strip())

        # Remove any duplicated lines, will give the user exactly what they
        # asked for, but there's not point doing extra work!
        line_ids = list(set(line_ids))

        # Extract the label for this model
        label = this_model.label

        # Skip models for a different emitter
        if this_model.emitter not in emitters:
            return lines, particle_lines

        # Check the attached grid has all the right lines in it
        missing_lines = set(line_ids) - set(this_model.grid.available_lines)
        if missing_lines:
            raise exceptions.MissingLines(
                f"The Grid does not contain the following lines: "
                f"{missing_lines}."
            )

        # Get the emitter
        emitter = emitters[this_model.emitter]

        # Do we have to define a property mask?
        this_mask = None
        for mask_dict in this_model.masks:
            this_mask = emitter.get_mask(
                **mask_dict,
                mask=this_mask,
                attr_override_obj=this_model,
            )

        # Get the appropriate extractor
        if this_model.per_particle and this_model.vel_shift:
            extractor = DopplerShiftedParticleExtractor(
                this_model.grid,
                this_model.extract,
            )
        elif this_model.per_population and (
            emitter.is_parametric and not isinstance(emitter, BlackHole)
        ):
            extractor = PopulationExtractor(
                this_model.grid,
                this_model.extract,
            )
        elif this_model.per_particle:
            extractor = ParticleExtractor(
                this_model.grid,
                this_model.extract,
            )
        elif this_model.vel_shift:
            extractor = IntegratedDopplerShiftedParticleExtractor(
                this_model.grid,
                this_model.extract,
            )
        elif emitter.is_parametric and not isinstance(emitter, BlackHole):
            extractor = IntegratedParametricExtractor(
                this_model.grid,
                this_model.extract,
            )
        else:
            extractor = IntegratedParticleExtractor(
                this_model.grid,
                this_model.extract,
            )

        # Get the lam_mask based on the line_ids that have been requested
        lam_mask = np.isin(extractor._grid.available_lines, line_ids)

        # Now combine the model's lam_mask with the requested lines
        # if it exists
        if this_model._lam_mask is not None:
            # Get the indices that would bin the lines into the
            # spectra grid wavelength array
            lam_grid = extractor._grid.lam
            raw_indices = np.digitize(
                extractor._line_lams,
                lam_grid,
                right=False,
            )

            # Remove any lines which are masked out in the lam_mask
            for i, raw in enumerate(raw_indices):
                # Outside the lam grid -> leave this line as-is (no
                # lam-based filtering)
                if raw == 0 or raw == lam_grid.size:
                    continue
                grid_ix = raw - 1  # map to 0-based left-bin index
                if not this_model._lam_mask[grid_ix]:
                    lam_mask[i] = False

        # Get the spectra (note that result is a tuple containing the
        # particle line and the integrated line if per_particle is True,
        # otherwise it is just the integrated line)
        result = extractor.generate_line(
            emitter,
            this_model,
            mask=this_mask,
            lam_mask=lam_mask,
            grid_assignment_method=grid_assignment_method,
            nthreads=nthreads,
            out_dtype=out_dtype,
        )

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        # Store the lines in the right place
        if this_model.per_particle:
            particle_lines[label] = result[0]
            lines[label] = result[1]
        else:
            lines[label] = result

        # Ok, we have our lines but this contains all lines currently
        # with any not asked for set to zero. We need to filter this
        # down to just the lines we want, in the order they were asked for.
        # Note that this will also handle composite lines
        if passed_line_ids is not None and list(passed_line_ids) != list(
            lines[label].line_ids
        ):
            lines[label] = lines[label][passed_line_ids]
            if this_model.per_particle:
                particle_lines[label] = particle_lines[label][passed_line_ids]

        return lines, particle_lines

    def _extract_summary(self):
        """Return a summary of an extraction model."""
        # Create a list to hold the summary
        summary = []

        # Populate the list with the summary information
        summary.append("Extraction model:")
        summary.append(f"  Grid: {self._grid.grid_name}")
        summary.append(f"  Extract key: {self._extract}")
        summary.append(f"  Use velocity shift: {self._use_vel_shift}")

        return summary

    def extract_to_hdf5(self, group):
        """Save the extraction model to an HDF5 group."""
        # Flag it's extraction
        group.attrs["type"] = "extraction"

        # Save the grid
        group.attrs["grid"] = self._grid.grid_name

        # Save the extract key
        group.attrs["extract"] = self._extract


class Generation:
    """A class to define the generation of spectra.

    This can be used either to generate spectra for dust emission with the
    intrinsic and attenuated spectra used to scale the emission or to simply
    get a spectra from a generator.

    Attributes:
        generator (EmissionModel):
            The emission generation model. This must define a get_spectra
            method.
    """

    def __init__(self, generator):
        """Initialise the generation model.

        Args:
            generator (EmissionModel):
                The emission generation model. This must define a get_spectra
                method.
        """
        # Attach the emission generation model
        self._generator = generator

    def _get_template_luminosity(self, this_model, emitter, this_mask):
        """Get the bolometric luminosity to scale a template by.

        Args:
            this_model (EmissionModel):
                The model using the template, which can fix the luminosity.
            emitter (Stars/BlackHoles/Galaxy):
                The emitter to generate the emission for.
            this_mask (np.ndarray):
                The mask to apply to the emitter, or None.

        Returns:
            unyt_array:
                The luminosity of each particle for a per particle model
                (zero if it's masked out), otherwise their total.

        Raises:
            InconsistentArguments:
                If there is neither a single luminosity nor one per particle.
        """
        luminosity = get_param(
            "bolometric_luminosity",
            this_model,
            None,
            emitter,
            preserve_units=True,
        )

        # A plain number is in the units the emitter would use
        if not isinstance(luminosity, unyt_array):
            luminosity = luminosity * get_quantity_unit(
                emitter, "bolometric_luminosity"
            )

        # A single value applies to every particle
        nparticles = getattr(emitter, "nparticles", 1)
        if luminosity.size not in (1, nparticles):
            raise exceptions.InconsistentArguments(
                f"bolometric_luminosity has {luminosity.size} values but the "
                f"{emitter.__class__.__name__} has {nparticles} particles."
            )
        values = np.broadcast_to(luminosity.to_value(Lsun), (nparticles,))

        # Masked out particles don't emit
        if this_mask is not None:
            values = np.where(this_mask, values, 0)

        if not this_model.per_particle:
            values = np.sum(values)
        return unyt_array(values, Lsun)

    @timed("Generation._generate_spectra")
    def _generate_spectra(
        self,
        this_model,
        emission_model,
        spectra,
        particle_spectra,
        lam,
        emitter,
        nthreads=1,
        out_dtype=None,
        this_mask=None,
    ):
        """Generate the spectra for a given model.

        Args:
            this_model (EmissionModel):
                The model to generate the spectra for.
            emission_model (EmissionModel):
                The root emission model.
            spectra (dict):
                The dictionary of spectra.
            particle_spectra (dict):
                The dictionary of particle
            lam (ndarray):
                The wavelength grid to generate the spectra on.
            emitter (dict):
                The emitter to generate the spectra for.
            nthreads (int):
                The number of threads available for particle integration.
            out_dtype (np.dtype):
                The dtype of the generated spectra, passed to the generator
                which produces its output at this precision. Defaults to the
                global default output dtype.
            this_mask (np.ndarray):
                The mask to apply to the emitter. Only used by templates.

        Returns:
            dict:
                The dictionary of spectra.

        Raises:
            InconsistentArguments:
                If an integrated model is given a parameter with one value
                per population.
        """
        # Unpack what we need for dust emission
        generator = this_model.generator
        per_particle = this_model.per_particle
        out_dtype = resolve_out_dtype(out_dtype)

        # If we have an empty emitter we can just return zeros (only applicable
        # when nparticles exists in the emitter)
        if getattr(emitter, "nparticles", 1) == 0:
            spectra[this_model.label] = Sed(
                lam,
                np.zeros(lam.size, dtype=out_dtype) * erg / s / Hz,
            )
            if per_particle:
                particle_spectra[this_model.label] = Sed(
                    lam,
                    np.zeros((emitter.nparticles, lam.size), dtype=out_dtype)
                    * erg
                    / s
                    / Hz,
                )
            cache_model_params(this_model, emitter)
            return spectra, particle_spectra

        # Special handling for templates
        if isinstance(generator, Template):
            # If we have a template we need to generate the spectra
            # for each model
            sed = generator.get_spectra(
                self._get_template_luminosity(this_model, emitter, this_mask),
                out_dtype=out_dtype,
            )
        else:
            # An integrated model can't apply a different value to each of
            # a parametric emitter's populations
            check_population_params(this_model, emitter, generator)

            # Generate the spectra
            sed = generator._generate_spectra(
                lam,
                emitter,
                this_model,
                particle_spectra if per_particle else spectra,
                out_dtype=out_dtype,
            )

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        # Store the spectra in the right place (integrating if we need to)
        if per_particle:
            particle_spectra[this_model.label] = sed
            spectra[this_model.label] = sed.sum(nthreads=nthreads)
        else:
            spectra[this_model.label] = sed

        return spectra, particle_spectra

    @timed("Generation._generate_lines")
    def _generate_lines(
        self,
        this_model,
        emission_model,
        lines,
        particle_lines,
        emitter,
        lams,
        line_ids,
        spectra,
        particle_spectra,
        nthreads=1,
        out_dtype=None,
        this_mask=None,
    ):
        """Generate the lines for a given model.

        This involves first generating the spectra and then extracting the
        emission at the line wavelengths.

        Args:
            this_model (EmissionModel):
                The model to generate the lines for.
            emission_model (EmissionModel):
                The root emission model.
            lines (dict):
                The dictionary of lines.
            particle_lines (dict):
                The dictionary of particle lines.
            emitter (Stars/BlackHoles/Galaxy):
                The emitter to generate the lines for.
            lams (unyt_array):
                The line wavelengths to generate the lines at.
            line_ids (list):
                The line ids to generate.
            spectra (dict):
                Dictionary of existing spectra from all emitters for scaling.
            particle_spectra (dict):
                Dictionary of existing particle spectra from all emitters for
                scaling.
            nthreads (int):
                The number of threads available for the particle reduction.
            out_dtype (np.dtype):
                The dtype of the generated lines, passed to the generator
                which produces its output at this precision. Defaults to the
                global default output dtype.
            this_mask (np.ndarray):
                The mask to apply to the emitter. Only used by templates.

        Returns:
            dict:
                The dictionary of lines.

        Raises:
            InconsistentArguments:
                If an integrated model is given a parameter with one value
                per population.
        """
        generator = this_model.generator
        per_particle = this_model.per_particle
        out_dtype = resolve_out_dtype(out_dtype)

        # If the emitter is empty we can just return zeros. This is only
        # applicable when nparticles exists in the emitter
        if getattr(emitter, "nparticles", 1) == 0:
            integrated = np.zeros(len(lams), dtype=out_dtype)
            lines[this_model.label] = LineCollection(
                line_ids=line_ids,
                lam=lams,
                lum=integrated * erg / s,
                cont=integrated * erg / s / Hz,
            )
            if per_particle:
                empty = np.zeros((0, len(lams)), dtype=out_dtype)
                particle_lines[this_model.label] = LineCollection(
                    line_ids=line_ids,
                    lam=lams,
                    lum=empty * erg / s,
                    cont=empty * erg / s / Hz,
                )
            cache_model_params(this_model, emitter)
            return lines, particle_lines

        # Special handling for templates
        if isinstance(generator, Template):
            # If we have a template we need to generate the spectra
            # for each model
            spectra = generator.get_spectra(
                self._get_template_luminosity(this_model, emitter, this_mask),
                out_dtype=out_dtype,
            )
            out_lines = LineCollection(
                line_ids=line_ids,
                lam=lams,
                lum=np.zeros((emitter.nparticles, len(lams)), dtype=out_dtype)
                * erg
                / s
                if per_particle
                else np.zeros(len(lams), dtype=out_dtype) * erg / s,
                cont=spectra.get_lnu_at_lam(lams),
            )
        else:
            # An integrated model can't apply a different value to each of
            # a parametric emitter's populations
            check_population_params(this_model, emitter, generator)

            # Generate the spectra
            out_lines = generator._generate_lines(
                line_ids,
                lams,
                emitter,
                this_model,
                particle_lines if per_particle else lines,
                particle_spectra if per_particle else spectra,
                out_dtype=out_dtype,
            )

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        # Store the lines in the right place (integrating if we need to)
        if per_particle:
            particle_lines[this_model.label] = out_lines
            lines[this_model.label] = out_lines.sum(nthreads=nthreads)
        else:
            lines[this_model.label] = out_lines

        return lines, particle_lines

    def _generate_summary(self):
        """Return a summary of a generation model."""
        # Create a list to hold the summary
        summary = []

        # Populate the list with the summary information
        summary.append("Generation model:")
        summary.append(f"  Emission generation model: {self._generator}")

        # Do we have intrinsic/attenuated/scaler models?
        if (
            hasattr(self._generator, "_intrinsic")
            and self._generator._intrinsic is not None
        ):
            summary.append(
                f"  Intrinsic energy balance model: "
                f"{self.generator._intrinsic.label}"
            )
        if (
            hasattr(self._generator, "_attenuated")
            and self._generator._attenuated is not None
        ):
            summary.append(
                f"  Attenuated energy balance model: "
                f"{self.generator._attenuated.label}"
            )
        if (
            hasattr(self._generator, "_scaler")
            and self._generator._scaler is not None
        ):
            summary.append(f"  Scaler model: {self.generator._scaler.label}")

        return summary

    def generate_to_hdf5(self, group):
        """Save the generation model to an HDF5 group."""
        # Flag it's generation
        group.attrs["type"] = "generation"

        # Save the generator
        group.attrs["generator"] = str(type(self._generator))

        # Save the energy balance models if they exist
        if (
            hasattr(self._generator, "_intrinsic")
            and self._generator._intrinsic is not None
        ):
            group.attrs["intrinsic_model"] = self.generator._intrinsic.label
        if (
            hasattr(self._generator, "_attenuated")
            and self._generator._attenuated is not None
        ):
            group.attrs["attenuated_model"] = self.generator._attenuated.label

        # And the same for the scaler
        if (
            hasattr(self._generator, "_scaler")
            and self._generator._scaler is not None
        ):
            group.attrs["scaler_model"] = self.generator._scaler.label


class Transformation:
    """A class to define the transformation of an emission.

    A transformation can include attenuation of the spectra by an extinction
    curve, or it can involve any scaling of the emission.

    A Transformer is needed to apply the transformation to the emission. This
    class must inherit from the Transformer base class (defined in
    emission_models/transformers/transformer.py) and must define the
    get_transformation method. This method should return an array the size
    of the input that can multiply the emission.

    Attributes:
        transformer (Transformer):
            The transformer to apply to the emission.
        apply_to (EmissionModel):
            The model to apply the transformer to.
    """

    def __init__(self, transformer, apply_to):
        """Initialise the dust attenuation model.

        Args:
            transformer (Transformer):
                The model defining the transformation.
            apply_to (EmissionModel):
                The model to apply the transformation to.
        """
        # Attach the transformer
        self._transformer = transformer

        # Attach the model to apply the transformer to
        self._apply_to = apply_to

    @property
    def _apply_to_label(self):
        """Return the label of the model to apply the transformation to."""
        return (
            self._apply_to
            if isinstance(self._apply_to, str)
            else self._apply_to.label
        )

    @timed("Transformation._transform_emission")
    def _transform_emission(
        self,
        this_model,
        emissions,
        particle_emissions,
        emitter,
        this_mask,
        lam,
        nthreads=1,
    ):
        """Transform an emission.

        This can act on either an Sed or a LineCollection using dependency
        injection, i.e. the appropriate transform will be applied based
        on what is passed into it.

        Args:
            this_model (EmissionModel):
                The model defining the transformation.
            emissions (dict):
                The dictionary of emissions (Sed/LineCollection).
            particle_emissions (dict):
                The dictionary of particle emissions (Sed/LineCollection).
            emitter (Stars/BlackHoles):
                The emitter to transform the spectra for.
            this_mask (dict):
                The mask to apply to the spectra.
            lam (unyt_array):
                The wavelength grid corresponding to the lam_mask elements.
            nthreads (int):
                The number of threads available for particle integration.

        Returns:
            dict:
                The dictionary of spectra.

        Raises:
            InconsistentArguments:
                If an integrated model is given a parameter with one value
                per population, or a mask which only selects some of the
                particles in the emission.
        """
        # Get the spectra to apply dust to
        if this_model.per_particle:
            apply_to = particle_emissions[this_model._apply_to_label]
        else:
            apply_to = emissions[this_model._apply_to_label]

        # If we have a LineColleciton and a lam_mask, we need to translate
        # the nlam lam_mask into an nlines lam_mask
        if (
            isinstance(apply_to, LineCollection)
            and this_model._lam_mask is not None
        ):
            # Get the line wavelengths
            line_lams = apply_to.lam

            # Get the indices that would bin the lines into the
            # spectra grid wavelength array
            raw_indices = np.digitize(
                line_lams,
                lam,
                right=False,
            )

            # Translate these indices into a mask
            lam_mask = np.zeros(apply_to.nlines, dtype=bool)
            for i, raw in enumerate(raw_indices):
                # Skip lines outside the grid: raw == 0 (below first edge)
                # or raw == nlam (at/above last edge)
                if raw == 0 or raw == lam.size:
                    continue
                grid_ix = raw - 1
                if this_model._lam_mask[grid_ix]:
                    lam_mask[i] = True

        else:
            # Otherwise we can just use the lam_mask as is
            lam_mask = this_model.lam_mask

        # An integrated model can't apply a different value to each of a
        # parametric emitter's populations
        check_population_params(this_model, emitter, self.transformer)

        # A parametric mask acts on the bins when the emission is extracted,
        # so a transformer only needs to know which populations it applies
        # to (one row of the emission per population).
        # NOTE: A transformer can't narrow the bins of emission that has
        # already been extracted, so any condition on the bin axes (e.g.
        # ages) is taken to already hold for the emission it is applied to,
        # as in the premade models where it matches the extraction's mask.
        if this_model.per_population and hasattr(
            emitter, "get_population_mask"
        ):
            this_mask = emitter.get_population_mask(this_mask)

        # An integrated emission can't be transformed for only some particles
        if not this_model.per_particle and this_mask is not None:
            if not np.any(this_mask):
                # There is nothing to transform. This has to be a copy since
                # the model may go on to scale it in place.
                emissions[this_model.label] = apply_to.scale(1.0)
                cache_model_params(this_model, emitter)
                return emissions, particle_emissions
            check_integrated_mask(this_model, emitter, this_mask)

        # Apply the transform to the emission
        emission = self.transformer._transform(
            apply_to,
            emitter,
            this_model,
            this_mask if this_model.per_particle else None,
            lam_mask,
            nthreads=nthreads,
        )

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        # Store the spectra in the right place (integrating if we need to)
        if this_model.per_particle:
            particle_emissions[this_model.label] = emission
            emissions[this_model.label] = emission.sum(nthreads=nthreads)
        else:
            emissions[this_model.label] = emission

        return emissions, particle_emissions

    def _transform_summary(self):
        """Return a summary of a transformation model."""
        # Create a list to hold the summary
        summary = []

        # Populate the list with the summary information
        summary.append("Transformer model:")
        summary.append(f"  Transformer: {type(self.transformer)}")
        summary.append(f"  Apply to: {self._apply_to_label}")

        return summary

    def transformation_to_hdf5(self, group):
        """Save the transformation model to an HDF5 group."""
        # Flag it's dust attenuation
        group.attrs["type"] = "transformation"

        # Save the dust curve
        group.attrs["transformer"] = str(type(self._transformer))

        # Save the model to apply the dust curve to
        group.attrs["apply_to"] = self._apply_to_label


class Combination:
    """A class to define the combination of spectra.

    Attributes:
        combine (list):
            A list of models to combine.
    """

    def __init__(self, combine):
        """Initialise the combination model.

        Args:
            combine (list):
                A list of models to combine.
        """
        # Attach the models to combine
        self._combine = list(combine) if combine is not None else combine

    @property
    def _combine_labels(self):
        """Return the labels of the models to combine."""
        return [
            model if isinstance(model, str) else model.label
            for model in self._combine
        ]

    @timed("Combination._combine_spectra")
    def _combine_spectra(
        self,
        emission_model,
        spectra,
        particle_spectra,
        this_model,
        emitter,
        nthreads=1,
    ):
        """Combine the extracted spectra.

        Args:
            emission_model (EmissionModel):
                The root emission model. This is used to get a consistent
                wavelength grid.
            spectra (dict):
                The dictionary of spectra.
            particle_spectra (dict):
                The dictionary of particle spectra.
            this_model (EmissionModel):
                The model defining the combination.
            emitter (Stars/BlackHoles/Galaxy):
                The emitter to generate the spectra for.
            nthreads (int):
                The number of threads available for particle integration.

        Returns:
            dict:
                The dictionary of spectra.
        """
        labels = this_model._combine_labels
        arrays = tuple(
            (
                particle_spectra[label]._lnu
                if this_model.per_particle
                else spectra[label]._lnu
            )
            for label in labels
        )

        if this_model.per_particle:
            if nthreads == -1:
                nthreads = os.cpu_count() or 1

            out_lnu = combine_spectra_2d(arrays, nthreads, labels)
            out_spec = Sed(
                emission_model.lam,
                lnu=unyt_array(out_lnu, erg / s / Hz, bypass_validation=True),
            )
            particle_spectra[this_model.label] = out_spec

            reduced_lnu = reduce_particle_spectra(
                out_lnu, nthreads, out_lnu.dtype
            )
            spectra[this_model.label] = Sed(
                emission_model.lam,
                lnu=unyt_array(
                    reduced_lnu, erg / s / Hz, bypass_validation=True
                ),
            )
        else:
            out_spec = Sed(
                emission_model.lam,
                lnu=unyt_array(
                    np.zeros_like(arrays[0]),
                    erg / s / Hz,
                    bypass_validation=True,
                ),
            )
            for arr in arrays:
                nan_mask = np.isnan(arr)
                out_spec._lnu[~nan_mask] += arr[~nan_mask]
            spectra[this_model.label] = out_spec

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        return spectra, particle_spectra

    @timed("Combination._combine_lines")
    def _combine_lines(
        self,
        emission_model,
        lines,
        particle_lines,
        this_model,
        emitter,
        nthreads=1,
    ):
        """Combine the extracted lines.

        Args:
            emission_model (EmissionModel):
                The root emission model. This is used to get a consistent
                wavelength grid.
            lines (dict):
                The dictionary of lines.
            particle_lines (dict):
                The dictionary of particle lines.
            this_model (EmissionModel):
                The model defining the combination.
            emitter (Stars/BlackHoles/Galaxy):
                The emitter to generate the spectra for.
            nthreads (int):
                The number of threads available for the combination and the
                particle reduction.

        Returns:
            dict:
                The dictionary of lines.
        """
        if this_model.per_particle:
            in_lines = particle_lines
        else:
            in_lines = lines

        template = in_lines[this_model._combine_labels[0]]

        # Combine raw arrays directly and construct one LineCollection at the
        # end to avoid repeated constructor and metadata work in hot loops.
        if this_model.per_particle:
            # Per-particle arrays go through the threaded kernel, which needs
            # contiguous buffers
            out_luminosity = combine_spectra_2d(
                tuple(
                    as_contiguous(in_lines[label]._luminosity)
                    for label in this_model._combine_labels
                ),
                nthreads,
            )
            out_continuum = combine_spectra_2d(
                tuple(
                    as_contiguous(in_lines[label]._continuum)
                    for label in this_model._combine_labels
                ),
                nthreads,
            )
        else:
            out_luminosity = np.zeros(
                template._luminosity.shape,
                dtype=template._luminosity.dtype,
            )
            out_continuum = np.zeros(
                template._continuum.shape,
                dtype=template._continuum.dtype,
            )
            for combine_label in this_model._combine_labels:
                combine_lines = in_lines[combine_label]
                out_luminosity += combine_lines._luminosity
                out_continuum += combine_lines._continuum

        out_lines = LineCollection(
            line_ids=template.line_ids,
            lam=template.lam,
            lum=unyt_array(
                out_luminosity,
                get_quantity_unit(template, "luminosity"),
                bypass_validation=True,
            ),
            cont=unyt_array(
                out_continuum,
                get_quantity_unit(template, "continuum"),
                bypass_validation=True,
            ),
        )

        # Cache the model on the emitter
        cache_model_params(this_model, emitter)

        # Store the lines in the right place (integrating if we need to)
        if this_model.per_particle:
            particle_lines[this_model.label] = out_lines
            lines[this_model.label] = out_lines.sum(nthreads=nthreads)
        else:
            lines[this_model.label] = out_lines

        return lines, particle_lines

    def _combine_summary(self):
        """Return a summary of a combination model."""
        # Create a list to hold the summary
        summary = []

        # Populate the list with the summary information
        summary.append("Combination model:")
        summary.append(
            f"  Combine models: {', '.join(list(self._combine_labels))}"
        )

        return summary

    def combine_to_hdf5(self, group):
        """Save the combination model to an HDF5 group."""
        # Flag it's combination
        group.attrs["type"] = "combination"

        # Save the models to combine
        group.attrs["combine"] = list(self._combine_labels)
