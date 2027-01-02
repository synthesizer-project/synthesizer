"""A submodule defining blackbody dust emission generators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from unyt import Hz, angstrom, c, erg, s, unyt_array, unyt_quantity

from synthesizer import exceptions
from synthesizer.emission_models.base_model import EmissionModel
from synthesizer.emission_models.generators.dust.dust_emission_base import (
    DustEmission,
    optically_thin_luminosity,
)
from synthesizer.emissions import LineCollection, Sed
from synthesizer.units import accepts
from synthesizer.utils import planck
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import verify_out_precision

if TYPE_CHECKING:
    from synthesizer.components.component import Component


class Blackbody(DustEmission):
    """A class to generate a blackbody emission spectrum.

    This can be used to generate standalone normalised blackbody spectra, or
    it can be used to generate scaled blackbody spectra by providing either
    a scaler EmissionModel or an intrinsic/attenuated EmissionModel pair to
    scale the blackbody spectrum accordingly. For more details see the base
    DustEmission parent class.

    Attributes:
        temperature (unyt_quantity):
            The temperature of the blackbody.

    temperature is optional. A value set on the generator is a fixed override
    that takes priority over any value on the emitter (only an
    EmissionModel's fixed_parameters take priority over it). If left as None
    it is read from the emitter, and a string names the attribute to read
    instead (e.g. temperature="dust_temperature").

    It can also hold one value per particle (an array, set on the
    generator or the emitter), giving each particle its own dust emission.
    Within an emission model this needs a per-particle model (see
    EmissionModel.set_per_particle), so that each particle's emission is
    scaled by the luminosity its own dust absorbs.
    """

    temperature: Optional[unyt_quantity]

    def __init__(
        self,
        temperature: Optional[unyt_quantity] = None,
        do_cmb_heating: bool = False,
        intrinsic: Optional[EmissionModel] = None,
        attenuated: Optional[EmissionModel] = None,
        scaler: Optional[EmissionModel] = None,
    ) -> None:
        """Initialise the blackbody base class.

        Args:
            temperature (unyt_quantity/unyt_array, optional):
                The temperature of the blackbody. If given, this overrides
                any temperature on the emitter. If None, it is read from the
                emitter. An array holds one value per particle (see the
                class docstring).
            do_cmb_heating (bool):
                Should we apply cmb heating?
            intrinsic (EmissionModel):
                The name of the intrinsic emission defining the unattenuated
                emission for energy balance.
            attenuated (EmissionModel):
                The name of the attenuated emission defining the attenuated
                emission for energy balance.
            scaler (EmissionModel):
                The name of the emission to use to scale the dust emission by.
        """
        self.temperature = temperature

        DustEmission.__init__(
            self,
            intrinsic,
            attenuated,
            scaler,
            do_cmb_heating,
            required_params=("temperature",),
        )

    def __repr__(self):
        """Return a string representation of the Blackbody object."""
        # Start with base class repr components
        parts = []
        if self.is_energy_balance:
            parts.append(
                f"intrinsic={self._intrinsic.label}, "
                f"attenuated={self._attenuated.label}"
            )
        elif self.is_scaled:
            parts.append(f"scaler={self._scaler.label}")

        # Add temperature
        parts.append(f"temperature={self.temperature}")

        # Add CMB heating if enabled
        if self.do_cmb_heating:
            parts.append("do_cmb_heating=True")

        return f"Blackbody({', '.join(parts)})"

    def _emission_per_luminosity(self, nu, redshift, temperature):
        """Get the emission per unit scaling luminosity.

        A temperature with one value per particle is a column of shape
        (nparticles, 1), giving one row of emission per particle.

        Args:
            nu (unyt_array):
                The frequencies at which to evaluate the emission.
            redshift (float):
                The redshift for any CMB heating.
            temperature (unyt_quantity/unyt_array):
                The temperature of the blackbody.

        Returns:
            unyt_array:
                The emission normalised to unit luminosity over all
                frequencies, times any CMB heating factor.
        """
        # Account for CMB heating
        cmb_factor, temperature = self.apply_cmb_heating(
            temperature=temperature,
            emissivity=0.0,  # A blackbody has an emissivity index of 0
            redshift=redshift,
        )

        # Compute the blackbody function normalised to unit luminosity over
        # all frequencies
        lnu = planck(nu, temperature)
        lnu *= cmb_factor / optically_thin_luminosity(temperature)

        return lnu

    @accepts(lams=angstrom)
    @timed("Blackbody._generate_spectra")
    @verify_out_precision()
    def _generate_spectra(
        self,
        lams: unyt_array,
        emitter: Component,
        model: EmissionModel,
        emissions: dict,
        redshift: float = 0,
        out_dtype=None,
    ) -> Sed:
        """Generate the dust emission spectra.

        Note that the temperature here will be extracted using this priority
        order:
            1. From the EmissionModels fixed parameters
            2. From the Blackbody object itself (if not None)
            3. From the emitter object

        This is handle internally using the Generator's _extract_params method.

        Args:
            lams (unyt_array):
                The wavelength grid on which to generate the spectra.
            emitter (Stars/Gas/BlackHole/Galaxy):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all emissions generated so far.
            redshift (float):
                The redshift at which to calculate the CMB heating. (Ignored
                if not applying CMB heating).
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            Sed:
                The generated dust emission SED.
        """
        # Get the required parameters
        params = self._extract_params(model, emitter)

        # Get the emission per unit luminosity (one row per particle if a
        # parameter holds one value per particle)
        nu = (c / lams).to(Hz)
        sed = Sed(
            lam=lams,
            lnu=self._get_normalised_emission(
                params, nu, redshift, emitter=emitter, model=model
            ),
        )

        # Scale it by the luminosity it reprocesses, at the output precision
        scaling = self.get_scaling(emitter, model, emissions)
        sed._lnu = self.get_scaled_emission(
            sed._lnu, scaling, emitter, model, out_dtype
        )

        return sed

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
        redshift=0,
        out_dtype=None,
    ) -> LineCollection:
        """Generate line emission spectra.

        Blackbody emission only contributes to line continuum. Line
        luminosities will always be zero.

        Args:
            line_ids (list):
                The IDs of the lines to generate.
            line_lams (unyt_array):
                The wavelength grid on which to generate the line spectra.
            emitter (Stars/Gas/BlackHole/Galaxy):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all emissions generated so far.
            spectra (dict):
                Dictionary containing all spectra generated so far
                (used for scaling).
            redshift (float):
                The redshift at which to calculate the CMB heating. (Ignored
                if not applying CMB heating).
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            LineCollection:
                The generated line collection.
        """
        # If we are missing this spectra then we cannot generate lines
        if model.label not in spectra:
            raise exceptions.MissingSpectraType(
                f"Cannot generate lines for {model.label} as spectra are "
                "missing. Please generate spectra first or remove the "
                "generation of lines."
            )

        # Get the required parameters
        params = self._extract_params(model, emitter)

        # Get the emission per unit luminosity at the line wavelengths (one
        # row per particle if a parameter holds one value per particle)
        nu = (c / line_lams).to(Hz)
        lnu = self._get_normalised_emission(
            params, nu, redshift, emitter=emitter, model=model
        )

        # Scale it by the luminosity it reprocesses, at the output precision
        scaling = self.get_scaling(emitter, model, spectra)
        lnu = self.get_scaled_emission(lnu, scaling, emitter, model, out_dtype)

        # OK, now we have used the Sed magic lets return the LineCollection
        # the outside world expects. Note that the line luminosities are
        # by definition zero for generated lines and the contribution only
        # goes to the continuum.

        lines = LineCollection(
            line_ids,
            line_lams,
            np.zeros(lnu.shape, dtype=lnu.dtype) * erg / s,
            cont=lnu * erg / s / Hz,
        )

        return lines

    @accepts(lams=angstrom)
    def get_spectra(self, lams: unyt_array, redshift: float = 0) -> Sed:
        """Generate dust emission spectra for given wavelength grid.

        This will return the scaling free spectra for a given wavelength grid.
        It will not consider any emitter or model, so the temperature must
        have been provided directly to the class (otherwise a
        MissingAttribute exception is raised).

        Args:
            lams (unyt_array):
                The wavelength grid on which to generate the spectra.
            redshift (float):
                The redshift at which to calculate the CMB heating.

        Returns:
            Sed:
                The generated dust emission SED.
        """
        return self._generate_spectra(lams, None, None, {}, redshift)
