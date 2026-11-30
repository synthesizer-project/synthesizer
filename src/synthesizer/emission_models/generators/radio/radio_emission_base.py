"""A submodule containing the base class for radio emission generators.

This mirrors dust_emission_base: it holds the machinery for choosing what
the radio emission is scaled by, and none of the radio physics. A concrete
generator (see power_law.py) inherits from this class and implements the
wrapper methods that generate the spectra and then scale them.
"""

from __future__ import annotations

from unyt import Msun, unyt_array, unyt_quantity

from synthesizer import exceptions
from synthesizer.emission_models.base_model import EmissionModel
from synthesizer.emission_models.generators.dust.dust_emission_base import (
    DustEmission,
)
from synthesizer.emission_models.utils import get_params


def _as_quantity(value, units):
    """Attach units to a bare number, or convert a unyt object to units."""
    if hasattr(value, "units"):
        return value.to(units)
    return unyt_quantity(value, units)


class RadioEmission(DustEmission):
    """Radio emission base class.

    This is a base class for radio emission models and defines the common
    scaling methods and attributes. It is not intended to be used directly.
    """

    def __init__(
        self,
        intrinsic: EmissionModel = None,
        attenuated: EmissionModel = None,
        scaler: EmissionModel = None,
        required_params: tuple[str, ...] = (),
    ) -> None:
        """Initialise the base class for radio emission models.

        Args:
            intrinsic (EmissionModel):
                The intrinsic emission defining the unattenuated emission
                for energy balance.
            attenuated (EmissionModel):
                The attenuated emission defining the attenuated emission
                for energy balance.
            scaler (EmissionModel):
                The emission whose bolometric luminosity scales the radio.
            required_params (tuple[str, ...]):
                Any extra required parameters needed by child classes.
        """
        # No CMB heating for radio
        DustEmission.__init__(
            self,
            intrinsic,
            attenuated,
            scaler,
            False,
            required_params=required_params,
        )

    @property
    def is_mass_scaled(self) -> bool:
        """Whether the emission is scaled by gas mass (no scaler given)."""
        return not (self.is_energy_balance or self.is_scaled)

    def get_scaling(
        self,
        emitter,
        model: EmissionModel,
        emissions: dict,
    ):
        """Get the quantity to scale the radio emission by.

        Args:
            emitter (Stars/Gas/BlackHole/Galaxy):
                The object emitting the emission. None for a standalone
                (unscaled) spectrum, which returns 1.0.
            model (EmissionModel):
                The emission model generating the emission.
            emissions (dict):
                Dictionary containing all emissions generated so far.

        Returns:
            unyt_quantity/unyt_array/float:
                Mass mode: the gas mass in Msun (one per particle for
                per-particle models, otherwise the total). Otherwise the
                bolometric luminosity from DustEmission.get_scaling.
        """
        # Standalone: nothing to scale by
        if emitter is None:
            return 1.0

        # Luminosity-based modes are handled by DustEmission
        if not self.is_mass_scaled:
            return DustEmission.get_scaling(self, emitter, model, emissions)

        # Mass mode: look for masses on the model, then the emitter
        masses = get_params(
            ["masses"], model, None, emitter, preserve_units=True
        ).get("masses")
        if masses is None:
            raise exceptions.MissingAttribute(
                "'masses' can't be found on the EmissionModel or emitter "
                f"(required by {self.__class__.__name__})"
            )

        masses = (
            masses.to(Msun)
            if hasattr(masses, "units")
            else unyt_array(masses, Msun)
        )
        if model is None or not model.per_particle:
            masses = masses.sum()

        return masses
