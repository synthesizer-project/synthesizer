"""A submodule defining the radio power-law emission generator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from unyt import Hz, Msun, Unit, angstrom, c, erg, s, unyt_array, unyt_quantity, GHz

from synthesizer import exceptions
from synthesizer.emission_models.base_model import EmissionModel
from synthesizer.emission_models.generators.radio.radio_emission_base import (
    RadioEmission,
    _as_quantity,
)
from synthesizer.emissions import LineCollection, Sed
from synthesizer.units import Units, accepts
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import verify_out_precision

if TYPE_CHECKING:
    from synthesizer.components.component import Component


class PowerLaw(RadioEmission):
    """A class to generate a radio power-law emission spectrum.

    L_nu = M * normalisation * (nu / nu_0) ** index

    where M depends on the mass of the gas particle.

    Attributes:
        normalisation (unyt_quantity):
            The normalisation at nu_0 (units depend on the mode).
        index (float):
            The power-law index.
        nu_0 (unyt_quantity):
            The characteristic frequency.
    """

    normalisation: Optional[unyt_quantity]
    index: Optional[float]
    nu_0: Optional[unyt_quantity]

    def __init__(
        self,
        normalisation: Optional[unyt_quantity] = None,
        index: Optional[float] = -1.0,
        nu_0: Optional[unyt_quantity] = 1.4 * GHz,
        intrinsic: Optional[EmissionModel] = None,
        attenuated: Optional[EmissionModel] = None,
        scaler: Optional[EmissionModel] = None,
    ) -> None:
        """Initialise the radio power-law generator.

        Args:
            normalisation (float/unyt_quantity, optional):
                Mass mode: erg s^-1 Hz^-1 Msun^-1. Scaler / energy-balance
                modes: Hz^-1. Bare floats are assumed to be in these units.
            index (float, optional):
                The power-law index.
            nu_0 (float/unyt_quantity, optional):
                The characteristic frequency (bare floats assumed Hz). Default is 1.4 GHz.
            intrinsic (EmissionModel):
                The intrinsic emission defining the unattenuated emission
                for energy balance.
            attenuated (EmissionModel):
                The attenuated emission defining the attenuated emission
                for energy balance.
            scaler (EmissionModel):
                The emission whose bolometric luminosity scales the radio.
        """
        self.normalisation = normalisation
        self.index = index
        self.nu_0 = nu_0

        RadioEmission.__init__(
            self,
            intrinsic,
            attenuated,
            scaler,
            required_params=("normalisation", "index", "nu_0"),
        )

    def __repr__(self):
        """Return a string representation of the RadioPowerLaw object."""
        parts = []
        if self.is_energy_balance:
            parts.append(
                f"intrinsic={self._intrinsic.label}, "
                f"attenuated={self._attenuated.label}"
            )
        elif self.is_scaled:
            parts.append(f"scaler={self._scaler.label}")
        else:
            parts.append("mass_scaled")

        parts.append(f"normalisation={self.normalisation}")
        parts.append(f"index={self.index}")
        parts.append(f"nu_0={self.nu_0}")

        return f"RadioPowerLaw({', '.join(parts)})"

    def _normalised_lnu(self, lams: unyt_array, model, emitter) -> np.ndarray:
        """Return normalisation * (nu / nu_0) ** index on lams.

        This is the emission per unit scaling (per Msun in mass mode, per
        unit bolometric luminosity otherwise), as a plain array in the
        units get_scaled_emission expects.
        """
        # Priority: model fixed parameters, then this object, then emitter
        params = self._extract_params(model, emitter)

        nu = (c / lams).to(Hz)
        nu_0 = _as_quantity(params["nu_0"], Hz)
        index = float(params["index"])
        shape = (nu / nu_0).to("dimensionless").value ** index

        # Units of the normalisation depend on what we scale by, and are
        # chosen so that (normalisation * scaling.value) is in the default
        # luminosity / Hz units
        lum_hz = Unit(Units().luminosity) / Hz
        if self.is_mass_scaled:
            norm = _as_quantity(params["normalisation"], erg / s / Hz / Msun)
            norm = norm.to(lum_hz / Msun).value
        else:
            norm = _as_quantity(params["normalisation"], Hz**-1)
            norm = norm.to(Hz**-1).value

        return norm * shape

    @accepts(lams=angstrom)
    @timed("RadioPowerLaw._generate_spectra")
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
        """Generate the radio emission spectra.

        Note that normalisation, index and nu_0 will be extracted using
        this priority order:
            1. From the EmissionModels fixed parameters
            2. From the RadioPowerLaw object itself (if not None)
            3. From the emitter object

        This is handled internally using the Generator's _extract_params
        method.

        Args:
            lams (unyt_array):
                The wavelength grid on which to generate the spectra. This
                must reach radio wavelengths.
            emitter (Stars/Gas/BlackHole/Galaxy):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all emissions generated so far.
            redshift (float):
                Unused, kept for interface compatibility.
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            Sed:
                The generated radio SED.
        """
        # Emission per unit scaling
        normalised = self._normalised_lnu(lams, model, emitter)

        # Create an SED object for convenience
        sed = Sed(lam=lams, lnu=normalised * erg / s / Hz)

        # Get the scaling (gas mass or bolometric luminosity)
        scaling = self.get_scaling(emitter, model, emissions)

        # Scale the normalised emission, at the output precision
        sed._lnu = self.get_scaled_emission(
            normalised,
            scaling,
            emitter,
            model,
            out_dtype,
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
        """Generate the radio continuum at the line wavelengths.

        Radio power-law emission produces no lines, so this returns a
        LineCollection with zero line luminosity and only the continuum.

        Args:
            line_ids (list):
                The IDs of the lines to generate.
            line_lams (unyt_array):
                The wavelengths of the lines.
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
                Unused, kept for interface compatibility.
            out_dtype (np.dtype):
                The output precision.

        Returns:
            LineCollection:
                The generated line collection.
        """
        if model.label not in spectra:
            raise exceptions.MissingSpectraType(
                f"Cannot generate lines for {model.label} as spectra are "
                "missing. Please generate spectra first or remove the "
                "generation of lines."
            )

        normalised = self._normalised_lnu(line_lams, model, emitter)
        scaling = self.get_scaling(emitter, model, spectra)
        lnu = self.get_scaled_emission(
            normalised,
            scaling,
            emitter,
            model,
            out_dtype,
        )

        return LineCollection(
            line_ids,
            line_lams,
            lum=np.zeros(lnu.shape, dtype=lnu.dtype) * erg / s,
            cont=lnu * erg / s / Hz,
        )

    @accepts(lams=angstrom)
    def get_spectra(self, lams: unyt_array, redshift: float = 0) -> Sed:
        """Generate radio spectra for a given wavelength grid.

        This returns the scaling-free spectrum, i.e. the emission per Msun
        (mass mode) or per unit bolometric luminosity (other modes). It does
        not consider any emitter or model, so normalisation, index and nu_0
        must have been given directly to the class.

        Args:
            lams (unyt_array):
                The wavelength grid on which to generate the spectra.
            redshift (float):
                Unused, kept for interface compatibility.

        Returns:
            Sed:
                The generated radio SED.
        """
        return self._generate_spectra(lams, None, None, {}, redshift)
