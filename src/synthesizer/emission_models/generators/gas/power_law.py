"""A submodule defining a power law gas emission generator.

The emission produced by this generator is a simple power law in frequency
whose normalisation scales linearly with the gas mass:

    L_nu(nu) = normalisation * M_gas * (nu / nu_ref) ** index

where ``normalisation`` is the luminosity density per unit gas mass at the
reference frequency ``nu_ref``. The mass used can be any mass-like attribute
of the emitter (``masses`` by default), so the same generator can be scaled
by, for example, HI or H2 masses when these are attached to the Gas
component.

Example usage::

    from unyt import GHz, Msun, erg, s, Hz

    from synthesizer.emission_models import GasEmissionModel
    from synthesizer.emission_models.generators.gas import (
        PowerLawGasEmission,
    )

    generator = PowerLawGasEmission(
        normalisation=1e20 * erg / s / Hz / Msun,
        index=-0.1,
        reference_frequency=1.4 * GHz,
    )
    model = GasEmissionModel(
        label="gas_power_law",
        generator=generator,
        grid=grid,  # or pass lam=... to PowerLawGasEmission instead
        per_particle=True,
    )

    gas.get_spectra(model)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from unyt import GHz, Hz, Msun, angstrom, c, erg, s, unyt_array, unyt_quantity

from synthesizer import exceptions
from synthesizer.emission_models.generators.generator import Generator
from synthesizer.emissions import LineCollection, Sed
from synthesizer.units import accepts
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import (
    resolve_out_dtype,
    verify_out_precision,
)

if TYPE_CHECKING:
    from synthesizer.components.component import Component
    from synthesizer.emission_models.base_model import EmissionModel

# The units the normalisation is stored in (luminosity density per unit mass)
_NORM_UNITS = erg / s / Hz / Msun


def _to_frequency(value, name):
    """Convert a frequency or wavelength quantity to a frequency in Hz.

    Args:
        value (unyt_quantity):
            A frequency or a wavelength.
        name (str):
            The name of the argument (for error messages).

    Returns:
        unyt_quantity:
            The frequency in Hz.
    """
    if value is None:
        return None
    if not isinstance(value, (unyt_quantity, unyt_array)):
        raise exceptions.MissingUnits(
            f"{name} must be given with units (a frequency or a wavelength)."
        )
    if value.units.dimensions == Hz.units.dimensions:
        return value.to(Hz)
    if value.units.dimensions == angstrom.units.dimensions:
        return (c / value).to(Hz)
    raise exceptions.InconsistentArguments(
        f"{name} must have units of frequency or length (got {value.units})."
    )


class PowerLawGasEmission(Generator):
    """Generate power law emission scaled linearly by gas mass.

    The luminosity density is

        L_nu(nu) = normalisation * M * (nu / reference_frequency) ** index

    where M is the gas mass (per particle for per-particle models, or the
    total mass of the emitter otherwise). Outside the optional
    [min_frequency, max_frequency] range the emission is zero.

    The mass is read from the emitter attribute named by mass_attribute
    (default "masses"), following the usual Synthesizer lookup order: an
    EmissionModel's fixed_parameters first, then the emitter. This means the
    mass can also be overridden on the model, e.g.
    ``fixed_parameters={"masses": 1e9 * Msun}``.

    If the EmissionModel has masks (e.g. ``model.add_mask("star_forming",
    "==", True)``) then masked-out particles contribute nothing.

    Attributes:
        normalisation (unyt_quantity):
            The luminosity density per unit mass at the reference frequency
            (erg/s/Hz/Msun).
        index (float):
            The power law index, alpha, in L_nu ∝ nu**alpha.
        reference_frequency (unyt_quantity):
            The frequency at which the normalisation is defined (Hz).
        mass_attribute (str):
            The name of the emitter attribute holding the masses to scale by.
        min_frequency (unyt_quantity):
            Frequency below which the emission is zero (None for no cut).
        max_frequency (unyt_quantity):
            Frequency above which the emission is zero (None for no cut).
    """

    def __init__(
        self,
        normalisation: unyt_quantity,
        index: float,
        reference_frequency: unyt_quantity = 1.4 * GHz,
        mass_attribute: str = "masses",
        min_frequency: Optional[unyt_quantity] = None,
        max_frequency: Optional[unyt_quantity] = None,
        lam: Optional[unyt_array] = None,
    ) -> None:
        """Initialise the power law gas emission generator.

        Args:
            normalisation (unyt_quantity):
                The luminosity density per unit mass at the reference
                frequency, e.g. ``1e20 * erg / s / Hz / Msun``.
            index (float):
                The power law index, alpha, in L_nu ∝ nu**alpha (e.g. -0.1
                for optically thin free-free, ~-0.7 for synchrotron).
            reference_frequency (unyt_quantity):
                The frequency (or wavelength) at which the normalisation is
                defined. Defaults to 1.4 GHz.
            mass_attribute (str):
                The name of the emitter attribute holding the masses to scale
                the emission by. Defaults to "masses".
            min_frequency (unyt_quantity, optional):
                Frequency below which the emission is zero. Wavelengths are
                converted with nu = c / lambda.
            max_frequency (unyt_quantity, optional):
                Frequency above which the emission is zero. Wavelengths are
                converted with nu = c / lambda.
            lam (unyt_array, optional):
                The wavelength array to generate spectra on. An EmissionModel
                using this generator picks this up as its wavelength array
                unless it is given a grid (whose wavelengths take priority).
                Needed when the model has no grid.
        """
        # Validate and store the normalisation
        if not isinstance(normalisation, (unyt_quantity, unyt_array)):
            raise exceptions.MissingUnits(
                "normalisation must be given with units of luminosity "
                "density per unit mass (e.g. erg/s/Hz/Msun)."
            )
        try:
            # Store as a plain float (in erg/s/Hz/Msun) so unyt doesn't
            # simplify the units (e.g. to erg/kg) when they are displayed
            self._normalisation = float(normalisation.to_value(_NORM_UNITS))
        except Exception as err:
            raise exceptions.InconsistentArguments(
                "normalisation must have units of luminosity density per "
                f"unit mass (e.g. erg/s/Hz/Msun), got {normalisation.units}."
            ) from err

        self.index = float(index)
        self.reference_frequency = _to_frequency(
            reference_frequency, "reference_frequency"
        )
        self.min_frequency = _to_frequency(min_frequency, "min_frequency")
        self.max_frequency = _to_frequency(max_frequency, "max_frequency")
        if (
            self.min_frequency is not None
            and self.max_frequency is not None
            and self.min_frequency >= self.max_frequency
        ):
            raise exceptions.InconsistentArguments(
                "min_frequency must be less than max_frequency."
            )

        # The mass attribute must not shadow one of our own attributes,
        # otherwise _extract_params would treat it as a fixed override
        if not isinstance(mass_attribute, str):
            raise exceptions.InconsistentArguments(
                "mass_attribute must be the name of an emitter attribute."
            )
        if mass_attribute in (
            "normalisation",
            "_normalisation",
            "index",
            "reference_frequency",
            "mass_attribute",
            "min_frequency",
            "max_frequency",
            "lam",
        ):
            raise exceptions.InconsistentArguments(
                f"mass_attribute cannot be '{mass_attribute}'."
            )
        self.mass_attribute = mass_attribute

        # The wavelength array (optional, a grid on the model takes priority)
        if lam is not None and not isinstance(lam, unyt_array):
            raise exceptions.MissingUnits("lam must be given with units.")
        self.lam = lam.to(angstrom) if lam is not None else None

        Generator.__init__(self, required_params=(mass_attribute,))

    @property
    def normalisation(self):
        """Return the luminosity density per unit mass at the reference.

        Returns:
            unyt_quantity:
                The normalisation in erg/s/Hz/Msun.
        """
        return unyt_quantity(self._normalisation, "erg/s/Hz/Msun")

    def __repr__(self):
        """Return a string representation of the generator."""
        return (
            "PowerLawGasEmission("
            f"normalisation={self.normalisation}, "
            f"index={self.index}, "
            f"reference_frequency={self.reference_frequency}, "
            f"mass_attribute='{self.mass_attribute}')"
        )

    @accepts(lams=angstrom)
    def get_shape(self, lams: unyt_array) -> np.ndarray:
        """Return the luminosity density per unit mass at each wavelength.

        Args:
            lams (unyt_array):
                The wavelengths at which to evaluate the power law.

        Returns:
            np.ndarray:
                L_nu / M in erg/s/Hz/Msun (no units attached), float64.
        """
        nu = (c / lams).to_value(Hz)
        nu_ref = self.reference_frequency.to_value(Hz)
        shape = self._normalisation * np.power(
            nu / nu_ref, self.index, dtype=np.float64
        )
        if self.min_frequency is not None:
            shape[nu < self.min_frequency.to_value(Hz)] = 0.0
        if self.max_frequency is not None:
            shape[nu > self.max_frequency.to_value(Hz)] = 0.0
        return shape

    def _get_masses(self, emitter, model):
        """Get the masses (in Msun, unitless) to scale the emission by.

        Returns an array of per-particle masses for per-particle models and
        the total (masked) mass otherwise.

        Args:
            emitter (Component):
                The emitter.
            model (EmissionModel):
                The emission model generating the emission.

        Returns:
            np.ndarray/float:
                The masses in Msun.
        """
        params = self._extract_params(model, emitter)
        masses = params[self.mass_attribute]

        # We need units to make sense of the scaling
        if not isinstance(masses, (unyt_quantity, unyt_array)):
            raise exceptions.MissingUnits(
                f"'{self.mass_attribute}' must have units of mass to scale "
                "the PowerLawGasEmission."
            )
        masses = np.asarray(masses.to_value(Msun), dtype=np.float64)

        # Apply any masks defined on the model (masked particles emit nothing)
        if (
            model is not None
            and len(getattr(model, "masks", [])) > 0
            and masses.ndim > 0
        ):
            mask = None
            for mask_dict in model.masks:
                mask = emitter.get_mask(
                    **mask_dict, mask=mask, attr_override_obj=model
                )
            masses = np.where(mask, masses, 0.0)

        # Per-particle models need one mass per particle
        if model is not None and model.per_particle:
            if masses.ndim == 0:
                masses = np.full(emitter.nparticles, masses)
            return masses

        # Otherwise we want the total mass
        return np.sum(masses)

    def _scale(self, shape, masses, out_dtype):
        """Scale the per unit mass shape by the masses at out_dtype.

        Args:
            shape (np.ndarray):
                The per unit mass emission (n,).
            masses (np.ndarray/float):
                The masses, either a scalar or (nparticles,).
            out_dtype (np.dtype):
                The output dtype.

        Returns:
            np.ndarray:
                The scaled emission, (n,) or (nparticles, n).
        """
        masses = np.asarray(masses, dtype=np.float64)
        if masses.ndim > 0:
            masses = masses[:, np.newaxis]
        out = np.empty(
            np.broadcast_shapes(shape.shape, masses.shape),
            dtype=resolve_out_dtype(out_dtype),
        )
        return np.multiply(shape, masses, out=out, casting="same_kind")

    @accepts(lams=angstrom)
    @timed("PowerLawGasEmission._generate_spectra")
    @verify_out_precision()
    def _generate_spectra(
        self,
        lams: unyt_array,
        emitter: Component,
        model: EmissionModel,
        emissions: dict,
        out_dtype=None,
    ) -> Sed:
        """Generate the power law spectra scaled by gas mass.

        Args:
            lams (unyt_array):
                The wavelength grid on which to generate the spectra.
            emitter (Gas):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all emissions generated so far (unused).
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            Sed:
                The generated spectra.
        """
        if lams is None:
            raise exceptions.MissingAttribute(
                "No wavelength array available for PowerLawGasEmission. "
                "Pass lam to the generator or a grid to the EmissionModel."
            )
        masses = self._get_masses(emitter, model)
        lnu = self._scale(self.get_shape(lams), masses, out_dtype)
        return Sed(lam=lams, lnu=lnu * erg / s / Hz)

    @accepts(line_lams=angstrom)
    @verify_out_precision()
    def _generate_lines(
        self,
        line_ids,
        line_lams,
        emitter,
        model,
        emissions,
        spectra,
        out_dtype=None,
    ) -> LineCollection:
        """Generate lines for the power law emission.

        A power law only contributes to the continuum under each line, the
        line luminosities themselves are zero.

        Args:
            line_ids (list):
                The IDs of the lines to generate.
            line_lams (unyt_array):
                The wavelengths of the lines.
            emitter (Gas):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all lines generated so far (unused).
            spectra (dict):
                Dictionary containing all spectra generated so far (unused).
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            LineCollection:
                The generated lines.
        """
        # Line wavelengths come from a grid-based model elsewhere in the
        # emission model tree (as for the dust emission generators)
        if line_lams is None:
            raise exceptions.MissingAttribute(
                "No line wavelengths available for PowerLawGasEmission. "
                "Gas lines can only be generated as part of an EmissionModel "
                "tree containing a grid-based model which defines the line "
                "wavelengths (e.g. combined with stellar line emission)."
            )
        masses = self._get_masses(emitter, model)
        cont = self._scale(self.get_shape(line_lams), masses, out_dtype)
        return LineCollection(
            line_ids,
            line_lams,
            np.zeros(cont.shape, dtype=cont.dtype) * erg / s,
            cont=cont * erg / s / Hz,
        )

    @accepts(lams=angstrom, mass=Msun)
    def get_spectra(
        self,
        lams: unyt_array,
        mass: unyt_quantity = 1.0 * Msun,
        out_dtype=None,
    ) -> Sed:
        """Generate the power law spectra for a given mass.

        This is a standalone convenience method which does not need an
        emitter or an EmissionModel.

        Args:
            lams (unyt_array):
                The wavelength grid on which to generate the spectra.
            mass (unyt_quantity/unyt_array):
                The mass (or array of masses) to scale by. Defaults to 1 Msun.
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            Sed:
                The generated spectra, (nlam,) for a scalar mass or
                (nmass, nlam) for an array of masses.
        """
        lnu = self._scale(self.get_shape(lams), mass.to_value(Msun), out_dtype)
        return Sed(lam=lams, lnu=lnu * erg / s / Hz)
