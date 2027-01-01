"""A submodule containing base classes for dust emission generators.

This includes generic base classes for energy-balance and scaled dust emission
emissions, as well as a utility function for calculating CMB heating effects.

These base classes are not intended to be used directly, but rather to be
inherited by specific dust emission models that implement the wrapper methods
that generate the actual dust emission spectra and then scale them
appropriately.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Union

import numpy as np
from scipy.special import gamma, zeta
from unyt import Hz, K, c, erg, h, kb, pc, s, unyt_quantity

from synthesizer import exceptions
from synthesizer.emission_models.base_model import EmissionModel
from synthesizer.emission_models.generators.generator import Generator
from synthesizer.emission_models.utils import (
    check_per_particle_params,
    get_emission_label,
    get_param,
    get_per_particle_params,
)
from synthesizer.units import Units, accepts
from synthesizer.utils.integrate import trapezoid
from synthesizer.utils.precision import get_float_dtype, resolve_out_dtype

if TYPE_CHECKING:
    from synthesizer.components.component import Component


@accepts(temperature=K)
def get_cmb_heating_factor(
    temperature: unyt_quantity,
    emissivity: float,
    redshift: float,
) -> tuple[float, unyt_quantity]:
    """Return the factor by which the CMB boosts the infrared luminosity.

    This will also update the temperature of the dust at redshift z.

    (See implementation in da Cunha+2013)

    The temperature and emissivity can be arrays (e.g. one value per
    particle) which broadcast against each other.

    Args:
        temperature (unyt_array):
            The temperature of the dust.
        emissivity (float):
            The emissivity index in the FIR (no unit)
        redshift (float):
            The redshift of the galaxy
    """
    # Work with the temperatures in K, since unyt can't raise a quantity to
    # an array of powers (one emissivity per particle)
    _T_dust = temperature.ndview
    _T_cmb_0 = 2.73
    _T_cmb_redshift = _T_cmb_0 * (1 + redshift)
    _exp_factor = 4.0 + emissivity

    # Updated temperature accounting for CMB heating
    _temperature = (
        _T_dust**_exp_factor
        + _T_cmb_redshift**_exp_factor
        - _T_cmb_0**_exp_factor
    ) ** (1 / _exp_factor)

    # Factor by which the CMB boosts the infrared luminosity
    cmb_factor: float = (_temperature / _T_dust) ** _exp_factor

    return cmb_factor, _temperature * K


@accepts(temperature=K)
def optically_thin_luminosity(
    temperature: unyt_quantity,
    emissivity: float = 0.0,
) -> float:
    """Return the integral of nu**emissivity * planck(nu, T) over all nu.

    This is the bolometric luminosity of an optically thin greybody (or a
    blackbody when emissivity is 0), with nu in Hz as in the greybody, so
    dust spectra can be normalised without integrating over the (possibly
    truncated) wavelength grid they are evaluated on. The integral is

        8 pi h (10 pc)^2 / c^2 (k T / h)^(4 + beta)
            Gamma(4 + beta) zeta(4 + beta).

    Args:
        temperature (unyt_quantity):
            The dust temperature.
        emissivity (float):
            The emissivity (beta).

    Returns:
        float:
            The bolometric luminosity in the luminosity unit of
            Sed.bolometric_luminosity.
    """
    # Gamma and zeta only give a finite integral for 4 + beta > 1
    if np.any(np.asarray(emissivity) <= -3):
        raise exceptions.InconsistentArguments(
            "The optically thin luminosity requires emissivity > -3, "
            "otherwise the integral over all frequencies is infinite "
            f"(got emissivity={emissivity})."
        )

    power = 4.0 + emissivity

    # NOTE: planck returns lnu for an assumed luminosity distance of 10 pc,
    # so the same (10 pc)^2 must appear here for the normalisation to match
    prefactor = (8 * np.pi * h * (10 * pc) ** 2 / c**2).to("erg * s**3")
    # NOTE: (k T / h)^(4 + beta) overflows float32 at typical dust
    # temperatures, so compute it at float64 and only cast the luminosity
    # back to the temperature's precision
    nu_t = np.asarray((kb * temperature / h).to(Hz).value, dtype=np.float64)
    lum = prefactor.value * nu_t**power * gamma(power) * zeta(power)
    return (
        (lum * erg / s)
        .to(Units().luminosity)
        .value.astype(get_float_dtype(temperature.dtype), copy=False)
    )


@accepts(temperature=K)
def integrate_over_all_frequencies(lnu_func, temperature: unyt_quantity):
    """Integrate a thermal dust spectrum over all frequencies.

    This is used where the integral has no closed form. The spectrum is
    integrated on a fixed grid in x = h nu / k T from 1e-6 to 100, which
    holds all of the emission of a thermal spectrum at this temperature, so
    the result does not depend on the grid the spectrum is evaluated on.

    Parameters with one value per particle are columns of shape
    (nparticles, 1), so the spectra are evaluated on an (nparticles, 4096)
    grid and integrated along its last axis.

    Args:
        lnu_func (callable):
            A function returning lnu (erg/s/Hz) for frequencies nu.
        temperature (unyt_quantity):
            The dust temperature.

    Returns:
        float/np.ndarray:
            The bolometric luminosity in the luminosity unit of
            Sed.bolometric_luminosity, with shape (nparticles, 1) if a
            parameter holds one value per particle.
    """
    nu = np.logspace(-6, 2, 4096) * (kb * temperature / h).to(Hz)
    lnu = lnu_func(nu).to(erg / s / Hz).ndview
    lum = trapezoid(lnu * nu.ndview, np.log(nu.ndview), axis=-1)

    # One value per particle comes back as a column, like the parameters
    if np.ndim(lum) > 0:
        lum = lum[:, np.newaxis]
    return (lum * erg / s).to(Units().luminosity).value


class DustEmission(Generator):
    """Dust emission base class.

    This is a base class for dust emission models and defines common
    methods and attributes.

    Dust emission comes in two main flavours: energy-balance and scaled
    dust emission. The former of these requires an intrinsic and attenuated
    emission to derive the energy absorbed by dust, while the latter
    requires a scaler emission to scale the dust emission by. These can also
    be used in isolation without defining the intrinsic, attenuated or scaler
    emissions, in which case normalised emissions are returned.
    """

    @accepts(temperature=K)
    def __init__(
        self,
        intrinsic: EmissionModel = None,
        attenuated: EmissionModel = None,
        scaler: EmissionModel = None,
        do_cmb_heating: bool = False,
        required_params: tuple[str, ...] = (),
    ) -> None:
        """Initialise the base class for dust emission models.

        Args:
            intrinsic (EmissionModel):
                The name of the intrinsic emission defining the unattenuated
                emission for energy balance.
            attenuated (EmissionModel):
                The name of the attenuated emission defining the attenuated
                emission for energy balance.
            scaler (EmissionModel):
                The name of the emission to use to scale the dust emission by.
            do_cmb_heating (bool):
                Are we applying CMB heating?
            required_params (tuple[str, ...]):
                Any extra required parameters needed by child classes.
        """
        # Construct the required emissions tuple
        required_emissions = ()
        if scaler is not None:
            required_emissions = (scaler,)
        if intrinsic is not None and attenuated is not None:
            required_emissions = (intrinsic, attenuated)

        # Call the parent init
        Generator.__init__(
            self,
            required_params=required_params,
            required_emissions=required_emissions,
        )

        # Define flags for the type of dust emission
        self.is_energy_balance = (
            intrinsic is not None and attenuated is not None
        )
        self.is_scaled = scaler is not None

        # Attach friendly pointers to the various scalers
        self._intrinsic = intrinsic
        self._attenuated = attenuated
        self._scaler = scaler

        # Ensure only one type of dust emission is being used
        if self.is_energy_balance and self.is_scaled:
            raise exceptions.InconsistentArguments(
                "Cannot use both energy-balance and scaled dust "
                "emission simultaneously state either intrinsic and "
                "attenuated models or a scaler model."
            )

        # Are we doing CMB heating?
        self.do_cmb_heating = do_cmb_heating

    def __repr__(self):
        """Return a string representation of the DustEmission object."""
        parts = [self.__class__.__name__]

        # Add type information
        if self.is_energy_balance:
            parts.append(
                f"intrinsic={self._intrinsic.label}, "
                f"attenuated={self._attenuated.label}"
            )
        elif self.is_scaled:
            parts.append(f"scaler={self._scaler.label}")

        # Add CMB heating flag if enabled
        if self.do_cmb_heating:
            parts.append("do_cmb_heating=True")

        return f"{parts[0]}({', '.join(parts[1:])})"

    def set_energy_balance(self, intrinsic, attenuated) -> None:
        """Set the dust emission to be energy-balance.

        Args:
            intrinsic (EmissionModel):
                The name of the intrinsic emission defining the unattenuated
                emission for energy balance.
            attenuated (EmissionModel):
                The name of the attenuated emission defining the attenuated
                emission for energy balance.
        """
        self.is_energy_balance = True
        self.is_scaled = False
        self._required_emissions = (intrinsic, attenuated)
        self._intrinsic = intrinsic
        self._attenuated = attenuated
        self._scaler = None

    def set_scaler(self, scaler) -> None:
        """Set the dust emission to be scaled.

        Args:
            scaler (EmissionModel):
                The name of the emission to use to scale the dust emission by.
        """
        self.is_energy_balance = False
        self.is_scaled = True
        self._required_emissions = (scaler,)
        self._intrinsic = None
        self._attenuated = None
        self._scaler = scaler

    def _get_energy_balance_luminosity(
        self,
        emissions: dict,
    ) -> unyt_quantity:
        """Calculate the energy absorbed by dust.

        Args:
            emissions (dict):
                Dictionary containing all emissions generated so far.

        Returns:
            unyt_quantity:
                The bolometric luminosity absorbed by dust.
        """
        # Extract the required emissions (this will raise if any of them
        # are missing)
        required = self._extract_emissions(emissions)

        # For ease, unpack the intrinsic and attenuated emissions
        intrinsic = required[get_emission_label(self._intrinsic)]
        attenuated = required[get_emission_label(self._attenuated)]

        # Calculate the bolometric luminosity absorbed by dust
        ldust = (
            intrinsic.bolometric_luminosity - attenuated.bolometric_luminosity
        )

        return ldust

    def _get_scaling_luminosity(
        self,
        emissions: dict,
    ) -> unyt_quantity:
        """Extract the bolometric luminosity to scale the dust emission by.

        Args:
            emissions (dict):
                Dictionary containing all emissions generated so far.

        Returns:
            unyt_quantity:
                The bolometric luminosity to scale the dust emission by.
        """
        # Extract the required emissions (this will raise if the scaler is
        # missing)
        required = self._extract_emissions(emissions)

        # For ease, unpack the scaler emission
        scaler = required[get_emission_label(self._scaler)]

        # Get the bolometric luminosity to scale by
        lscale = scaler.bolometric_luminosity

        return lscale

    def get_scaling(
        self,
        emitter: Union[Component],
        model: EmissionModel,
        emissions: dict,
    ) -> unyt_quantity:
        """Get the bolometric luminosity to scale the dust emission by.

        Args:
            emitter (Stars/Gas/BlackHole):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all emissions generated so far.

        Returns:
            unyt_quantity:
                The bolometric luminosity to scale the dust emission by.
        """
        # Get the right scaling luminosity
        if self.is_energy_balance:
            return self._get_energy_balance_luminosity(
                emissions=emissions,
            )
        elif self.is_scaled:
            return self._get_scaling_luminosity(
                emissions=emissions,
            )
        else:
            return 1.0

    def _emission_per_luminosity(self, nu, redshift, **params):
        """Get the emission per unit scaling luminosity.

        Implemented by each dust emission generator: the emission normalised
        to unit luminosity over all frequencies, times any CMB heating
        factor. Parameters holding one value per particle are columns of
        shape (nparticles, 1), so the result broadcasts to one row per
        particle.

        Args:
            nu (unyt_array):
                The frequencies at which to evaluate the emission.
            redshift (float):
                The redshift for any CMB heating.
            **params (dict):
                The generator's parameters.

        Returns:
            unyt_array:
                The emission (erg/s/Hz) per unit scaling luminosity (in the
                luminosity unit of Sed.bolometric_luminosity).
        """
        raise NotImplementedError(
            "_emission_per_luminosity must be implemented by dust emission "
            "generators."
        )

    def _get_normalised_emission(
        self, params, nu, redshift, emitter=None, model=None
    ):
        """Get the emission per unit scaling luminosity.

        A parameter holding one value per particle gives one row of emission
        per particle. Within an emission model each row is then scaled by
        its particle's own luminosity, so the model must be per particle,
        with one value per particle of the emitter.

        Args:
            params (dict):
                The generator's parameters (see _extract_params).
            nu (unyt_array):
                The frequencies at which to evaluate the emission.
            redshift (float):
                The redshift for any CMB heating. Within an emission model
                this is taken from the model or emitter unless it's given.
            emitter (Stars/Gas/BlackHole):
                The object emitting the emission (None outside a model).
            model (EmissionModel):
                The emission model generating the emission (None when
                generating without a model).

        Returns:
            unyt_array:
                The emission per unit scaling luminosity, with shape
                (nparticles, nu.size) if any parameter holds one value per
                particle and (nu.size,) otherwise.

        Raises:
            InconsistentArguments:
                If a parameter holds one value per particle but the model
                isn't per particle, or doesn't hold one value per particle, or
                if there is no redshift for the CMB heating.
        """
        # CMB heating depends on the redshift of whatever is emitting
        if model is not None and self.do_cmb_heating and not redshift:
            try:
                redshift = get_param("redshift", model, None, emitter)
            except exceptions.MissingAttribute as e:
                raise exceptions.InconsistentArguments(
                    "CMB heating (do_cmb_heating=True) needs a redshift, but "
                    f"the {emitter.__class__.__name__} doesn't have one."
                ) from e

        # There can be a redshift for each particle, like any other parameter
        params = {**params, "redshift": redshift}

        if model is None:
            per_particle = get_per_particle_params(params)
        elif model.per_particle:
            # A parametric emitter has a row per population rather than
            # per particle
            per_particle = check_per_particle_params(
                params,
                getattr(emitter, "npop", None) or emitter.nparticles,
                "the emitter",
            )
        else:
            per_particle = check_per_particle_params(
                params, None, f"the emission model '{model.label}'"
            )

        # Pass values per particle as columns, so the (elementwise) maths
        # broadcasts them against the frequencies
        return self._emission_per_luminosity(
            nu,
            **{
                key: np.reshape(value, (-1, 1))
                if key in per_particle
                else value
                for key, value in params.items()
            },
        )

    def get_scaled_emission(
        self,
        normalised,
        scaling,
        emitter,
        model,
        out_dtype=None,
    ):
        """Get the normalised emission scaled by the scaling luminosity.

        The normalised emission (per unit luminosity, on the wavelength or
        line grid) is multiplied by the scaling from get_scaling, one per
        particle for per-particle models. The product is written straight
        into an array at the output precision.

        Args:
            normalised (np.ndarray):
                The emission per unit scaling luminosity.
            scaling (float/unyt_quantity/unyt_array):
                The scaling luminosity (from get_scaling).
            emitter (Stars/Gas/BlackHole):
                The object emitting the emission.
            model (EmissionModel):
                The emission model generating the emission.
            out_dtype (np.dtype):
                The output precision. Defaults to the global default output
                dtype.

        Returns:
            np.ndarray:
                The scaled emission, (nparticles, n) for per-particle models
                and (n,) otherwise.
        """
        scaling = np.asarray(getattr(scaling, "ndview", scaling))
        if model is not None and model.per_particle:
            if scaling.ndim == 0:
                scaling = np.full(
                    getattr(emitter, "npop", None) or emitter.nparticles,
                    scaling,
                )
            scaling = scaling[:, np.newaxis]
        normalised = np.asarray(normalised)
        out = np.empty(
            np.broadcast_shapes(normalised.shape, scaling.shape),
            dtype=resolve_out_dtype(out_dtype),
        )
        return np.multiply(normalised, scaling, out=out, casting="same_kind")

    def apply_cmb_heating(self, temperature, emissivity, redshift) -> Tuple:
        """Compute the cmb heating factor and modify the temperature.

        Nothing is stored on the generator, since one generator can be shared
        by several models and emitters. Use the returned values to get the
        effective temperature and heating factor for a particular call.

        Args:
            temperature (unyt_quantity):
                The dust temperature without CMB heating.
            emissivity (float):
                The emissivity of the dust.
            redshift (float):
                The redshift at which to evaluate the CMB heating.

        Returns:
            tuple:
                The CMB heating factor and the effective dust temperature.
        """
        # Return immediately if we aren't applying cmb heating
        if not self.do_cmb_heating:
            return 1.0, temperature

        # Otherwise, do the calculation
        cmb_factor, _temperature = get_cmb_heating_factor(
            temperature,
            emissivity,
            redshift,
        )

        return cmb_factor, _temperature
