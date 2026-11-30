import numpy as np
from unyt import Mpc, Msun, Hz

from synthesizer.particle import Gas
from synthesizer.emission_models.base_model import EmissionModel
from synthesizer.emission_models.generators.radio.radio_emission_base import (
    RadioEmission,
)

gas = Gas(
    masses=np.ones(1000) * 10**6 * Msun,
    metallicities=np.random.rand(1000) * 0.02,
)

class Simple(RadioEmission):
    """Radio power law scaled by gas mass.

    L_nu = M_gas * norm * (nu / nu_0) ** index
    """

    def __init__(
        self,
        normalisation,
        scaler: EmissionModel,
        index: float = -1.0,
        nu_0=100.0 * Hz,
    ) -> None:
        """Initialise the scaled radio generator.

        Args:
            normalisation (float/unyt_quantity):
                L_nu(nu_0) / L_bol(scaler), in Hz^-1.
            scaler (EmissionModel):
                The emission whose bolometric luminosity scales the radio.
            index (float):
                The power-law index.
            nu_0 (float/unyt_quantity):
                The characteristic frequency.
        """
        RadioEmission.__init__(
            self, normalisation, index, nu_0, scaler=scaler
        )
