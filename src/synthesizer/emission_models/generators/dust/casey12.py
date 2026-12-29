"""A submodule defining Casey12 dust emission generators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from scipy.special import gamma
from unyt import (
    Hz,
    K,
    angstrom,
    c,
    erg,
    h,
    kb,
    s,
    um,
    unyt_array,
    unyt_quantity,
)

from synthesizer import exceptions
from synthesizer.emission_models.base_model import EmissionModel
from synthesizer.emission_models.generators.dust.dust_emission_base import (
    DustEmission,
    integrate_over_all_frequencies,
)
from synthesizer.emissions import LineCollection, Sed
from synthesizer.synth_warnings import warn
from synthesizer.units import Units, accepts
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import verify_out_precision

if TYPE_CHECKING:
    from synthesizer.components.component import Component


class Casey12(DustEmission):
    """A class to generate dust emission spectra using the Casey (2012) model.

    This follows the model from Casey (2012) which combines a mid-infrared
    power law with a far-infrared greybody component.
    https://ui.adsabs.harvard.edu/abs/2012MNRAS.425.3094C/abstract

    This can be used to generate standalone normalised Casey12 spectra, or
    it can be used to generate scaled Casey12 spectra by providing either
    a scaler EmissionModel or an intrinsic/attenuated EmissionModel pair to
    scale the Casey12 spectrum accordingly. For more details see the base
    DustEmission parent class.

    The mid-infrared power law is a functional form for the shape of the
    warm dust emission in the mid-infrared (above roughly 5-8 um). Casey
    (2012) finds slopes of roughly alpha = 1.5-2.5 in their fits and
    recommends alpha = 2.0, though other works find values outside this
    range. The power law has no short-wavelength cut-off, so a shallower
    slope puts an unphysical fraction of the dust luminosity into the
    near-infrared and optical (alpha <= 1 gives infinite luminosity). A
    warning is raised for alpha < 1.5.

    Attributes:
        temperature (unyt_quantity):
            The temperature of the dust.
        emissivity (float):
            The emissivity of the dust (dimensionless).
        alpha (float):
            The power-law slope (dimensionless) [good value = 2.0].
        n_bb (float):
            Normalisation of the blackbody component [default 1.0].
        lam_0 (unyt_quantity):
            Wavelength where the dust optical depth is unity.

    temperature, emissivity and alpha are optional. A value set on the
    generator is a fixed override that takes priority over any value on the
    emitter (only an EmissionModel's fixed_parameters take priority over it).
    If left as None they are read from the emitter, and a string names the
    attribute to read instead (e.g. temperature="dust_temperature"). The
    power-law turnover wavelength (lam_c) and normalisation (n_pl) depend
    on these parameters, so they are derived when emission is generated and
    never stored.

    Each can also hold one value per particle (an array, set on the
    generator or the emitter), giving each particle its own dust emission.
    Within an emission model this needs a per-particle model (see
    EmissionModel.set_per_particle), so that each particle's emission is
    scaled by the luminosity its own dust absorbs.
    """

    temperature: Optional[unyt_quantity]
    emissivity: Optional[float]
    alpha: Optional[float]
    n_bb: float
    lam_0: unyt_quantity

    @accepts(temperature=K, lam_0=um)
    def __init__(
        self,
        temperature: Optional[unyt_quantity] = None,
        emissivity: Optional[float] = None,
        alpha: Optional[float] = None,
        n_bb: float = 1.0,
        lam_0: unyt_quantity = 200.0 * um,
        do_cmb_heating: bool = False,
        intrinsic: Optional[EmissionModel] = None,
        attenuated: Optional[EmissionModel] = None,
        scaler: Optional[EmissionModel] = None,
    ) -> None:
        """Initialise the Casey12 dust emission model.

        Args:
            temperature (unyt_quantity/unyt_array, optional):
                The temperature of the dust. If given, this overrides any
                temperature on the emitter. If None, it is read from the
                emitter. An array holds one value per particle (see the
                class docstring).
            emissivity (float, optional):
                The emissivity (dimensionless) [good value = 2.0]. If given,
                this overrides any emissivity on the emitter. If None, it is
                read from the emitter. An array holds one value per particle.
            alpha (float, optional):
                The power-law slope (dimensionless) [good value = 2.0]. If
                given, this overrides any alpha on the emitter. If None, it
                is read from the emitter. An array holds one value per
                particle.
            n_bb (float):
                Normalisation of the blackbody component [default 1.0].
            lam_0 (unyt_quantity):
                Wavelength where the dust optical depth is unity.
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
        self.emissivity = emissivity
        self.alpha = alpha
        self.n_bb = n_bb
        self.lam_0 = lam_0

        DustEmission.__init__(
            self,
            intrinsic,
            attenuated,
            scaler,
            do_cmb_heating,
            required_params=("temperature", "emissivity", "alpha"),
        )

    def _power_law_params(
        self,
        temperature: unyt_quantity,
        emissivity: float,
        alpha: float,
    ) -> tuple[unyt_quantity, unyt_quantity]:
        """Compute the power-law turnover wavelength and normalisation.

        Both depend on the temperature, emissivity and mid-infrared slope,
        which may come from the emitter and be modified by CMB heating, so
        they are computed on demand and never stored on the instance.

        Args:
            temperature (unyt_quantity):
                The dust temperature.
            emissivity (float):
                The dust emissivity.
            alpha (float):
                The mid-infrared power-law slope.

        Returns:
            tuple:
                The power-law turnover wavelength (lam_c) and the power-law
                normalisation (n_pl).
        """
        # Shallow slopes are below the range typically found in fits and
        # put too much luminosity at short wavelengths
        if np.any(np.asarray(alpha) < 1.5):
            warn(
                f"Casey12 alpha={alpha} is below the range typically found "
                "in fits (~1.5-2.5). The mid-infrared power law has no "
                "short-wavelength cut-off, so a shallow slope puts an "
                "unphysical fraction of the dust luminosity into the "
                "near-infrared and optical."
            )

        # Calculate the power law turnover wavelength
        b1 = 26.68
        b2 = 6.246
        b3 = 0.0001905
        b4 = 0.00007243
        lum = (
            (b1 + b2 * alpha) ** -2
            + (b3 + b4 * alpha) * temperature.to("K").value
        ) ** -1

        lam_c = (3.0 / 4.0) * lum * um

        # Calculate normalisation of the power-law term
        # See Casey+2012, Table 1 for the expression
        # Missing factors of lam_c and c in some places
        # (unyt can't raise to an array of powers, e.g. one emissivity per
        # particle, so the ratio is a plain value)
        x_0 = (self.lam_0 / lam_c).to_value("dimensionless")
        n_pl = (
            self.n_bb
            * (1 - np.exp(-(x_0**emissivity)))
            * (c / lam_c) ** 3
            / (np.exp(h * c / (lam_c * kb * temperature)) - 1)
        )

        return lam_c, n_pl

    def __repr__(self):
        """Return a string representation of the Casey12 object."""
        # Start with base class repr components
        base_parts = []
        if self.is_energy_balance:
            base_parts.append(
                f"intrinsic={self._intrinsic.label}, "
                f"attenuated={self._attenuated.label}"
            )
        elif self.is_scaled:
            base_parts.append(f"scaler={self._scaler.label}")

        # Add Casey12 specific parameters
        parts = [
            f"temperature={self.temperature}",
            f"emissivity={self.emissivity}",
            f"alpha={self.alpha}",
            f"n_bb={self.n_bb}",
            f"lam_0={self.lam_0}",
        ]

        # Add base parts if present
        if base_parts:
            parts = base_parts + parts

        # Add CMB heating if enabled
        if self.do_cmb_heating:
            parts.append("do_cmb_heating=True")

        return f"Casey12({', '.join(parts)})"

    @accepts(nu=Hz)
    def _lnu(
        self,
        nu: unyt_array,
        temperature: unyt_quantity,
        emissivity: float,
        alpha: float,
    ) -> unyt_array:
        """Generate unnormalised spectrum for given frequency (nu) grid.

        All model parameters are passed in explicitly (they have already been
        resolved from the model, generator and emitter by the caller). The
        power-law turnover wavelength and normalisation are derived from them
        here and never stored, so the generator holds no per-call state.

        Args:
            nu (unyt_array):
                The frequencies at which to calculate the spectral luminosity
                density.
            temperature (unyt_quantity):
                The temperature to use for the Casey12 model.
            emissivity (float):
                The emissivity to use.
            alpha (float):
                The mid-infrared power-law slope to use.

        Returns:
            lnu (unyt_array):
                The unnormalised spectral luminosity density.
        """
        # Derive the power-law turnover wavelength and normalisation
        lam_c, n_pl = self._power_law_params(temperature, emissivity, alpha)

        # Convert to wavelength
        lam = c / nu

        # Define a function to calculate the power-law component.
        def _power_law(lam: unyt_array) -> unyt_array:
            """Calculate the power-law component.

            Args:
                lam (unyt_array):
                    The wavelengths at which to calculate lnu.
            """
            return (
                (
                    n_pl
                    * (lam / lam_c).to_value("dimensionless") ** alpha
                    * np.exp(-((lam / lam_c) ** 2))
                ).value
                * erg
                / s
                / Hz
            )

        return _power_law(lam) + self._blackbody(lam, temperature, emissivity)

    def _blackbody(
        self,
        lam: unyt_array,
        temperature: unyt_quantity,
        emissivity: float,
    ) -> unyt_array:
        """Calculate the blackbody component.

        Args:
            lam (unyt_array):
                The wavelengths at which to calculate lnu.
            temperature (unyt_quantity):
                The temperature to use for the Casey12 model.
            emissivity (float):
                The emissivity to use.
        """
        # (unyt can't raise to an array of powers, e.g. one emissivity per
        # particle, so the ratio is a plain value)
        x_0 = (self.lam_0 / lam).to_value("dimensionless")
        return (
            (
                self.n_bb
                * (1 - np.exp(-(x_0**emissivity)))
                * (c / lam) ** 3
                / (np.exp((h * c) / (lam * kb * temperature)) - 1.0)
            ).value
            * erg
            / s
            / Hz
        )

    def _bolometric_luminosity(
        self,
        temperature: unyt_quantity,
        emissivity: float,
        alpha: float,
    ) -> float:
        """Return the integral of the unnormalised spectrum over all nu.

        The power-law component integrates analytically to
        n_pl (c / lam_c) Gamma((alpha - 1) / 2) / 2, which is only finite for
        alpha > 1 because the power law has no blue cut-off. The blackbody
        component has no closed form so is integrated numerically over all
        frequencies.

        Args:
            temperature (unyt_quantity):
                The temperature to use for the Casey12 model.
            emissivity (float):
                The emissivity to use.
            alpha (float):
                The mid-infrared power-law slope to use.

        Returns:
            float:
                The bolometric luminosity in the luminosity unit of
                Sed.bolometric_luminosity.
        """
        if np.any(np.asarray(alpha) <= 1):
            raise exceptions.InconsistentArguments(
                "Casey12 requires alpha > 1, otherwise the mid-infrared "
                f"power law has infinite luminosity (got alpha={alpha})."
            )

        lam_c, n_pl = self._power_law_params(temperature, emissivity, alpha)
        power_law = (
            (
                n_pl.value
                * (c / lam_c).to(Hz).value
                * 0.5
                * gamma((alpha - 1) / 2)
                * erg
                / s
            )
            .to(Units().luminosity)
            .value
        )
        blackbody = integrate_over_all_frequencies(
            lambda nu: self._blackbody(c / nu, temperature, emissivity),
            temperature,
        )
        return power_law + blackbody

    def _emission_per_luminosity(
        self, nu, redshift, temperature, emissivity, alpha
    ):
        """Get the emission per unit scaling luminosity.

        Parameters with one value per particle are columns of shape
        (nparticles, 1), giving one row of emission per particle.

        Args:
            nu (unyt_array):
                The frequencies at which to evaluate the emission.
            redshift (float):
                The redshift for any CMB heating.
            temperature (unyt_quantity/unyt_array):
                The dust temperature.
            emissivity (float/np.ndarray):
                The emissivity.
            alpha (float/np.ndarray):
                The power law slope of the mid-IR emission.

        Returns:
            unyt_array:
                The emission normalised to unit luminosity over all
                frequencies, times any CMB heating factor.
        """
        # Account for CMB heating
        cmb_factor, temperature = self.apply_cmb_heating(
            temperature=temperature,
            emissivity=emissivity,
            redshift=redshift,
        )

        # Compute the Casey12 function normalised to unit luminosity over all
        # frequencies
        lnu = self._lnu(nu, temperature, emissivity, alpha)
        lnu *= cmb_factor / self._bolometric_luminosity(
            temperature, emissivity, alpha
        )

        return lnu

    @accepts(lams=angstrom)
    @timed("Casey12._generate_spectra")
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

        Note that the temperature, emissivity and alpha here will be
        extracted using this priority order:
            1. From the EmissionModels fixed parameters
            2. From the Casey12 object itself (if not None)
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

        Casey12 emission does not produce line emission, so this
        method will simply return an empty Sed object.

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

        # Return as LineCollection with continuum only
        lines = LineCollection(
            line_ids,
            line_lams,
            lum=np.zeros(lnu.shape, dtype=lnu.dtype) * erg / s,
            cont=lnu * erg / s / Hz,
        )

        return lines

    @accepts(lams=angstrom)
    def get_spectra(self, lams: unyt_array, redshift: float = 0) -> Sed:
        """Generate dust emission spectra for given wavelength grid.

        This will return the scaling free spectra for a given wavelength grid.
        It will not consider any emitter or model, so the temperature,
        emissivity and alpha must have been provided directly to the class
        (otherwise a MissingAttribute exception is raised).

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
