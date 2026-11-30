from synthesizer.emission_models.agn import AGN_MODELS
from synthesizer.emission_models.agn.models import (
    AGNIntrinsicEmission,
    BLREmission,
    BLRIncidentEmission,
    BLRTransmittedEmission,
    DiscEmission,
    DiscEscapedEmission,
    DiscIncidentEmission,
    DiscTransmittedEmission,
    NLREmission,
    NLRIncidentEmission,
    NLRTransmittedEmission,
    TorusEmission,
)
from synthesizer.emission_models.agn.unified_agn import UnifiedAGN
from synthesizer.emission_models.base_model import (
    BlackHoleEmissionModel,
    EmissionModel,
    GalaxyEmissionModel,
    GasEmissionModel,
    StellarEmissionModel,
)
from synthesizer.emission_models.generators.gas import PowerLawGasEmission
from synthesizer.emission_models.generators.dust import (
    Blackbody,
    Casey12,
    DraineLi07,
    Greybody,
)
from synthesizer.emission_models.models import (
    AttenuatedEmission,
    DustEmission,
    TemplateEmission,
)
from synthesizer.emission_models.parameters import (
    ParameterDistribution,
    ParameterFunction,
    ParameterList,
    ParameterLogNormalDist,
    ParameterLogUniformDist,
    ParameterNormalDist,
    ParameterUniformDist,
)
from synthesizer.emission_models.stellar import STELLAR_MODELS
from synthesizer.emission_models.stellar.models import (
    EmergentEmission,
    IncidentEmission,
    IntrinsicEmission,
    NebularContinuumEmission,
    NebularEmission,
    NebularLineEmission,
    ReprocessedEmission,
    TotalEmission,
    TransmittedEmission,
)
from synthesizer.emission_models.stellar.multi_pacman_model import (
    BimodalMultiPacmanEmission,
    MultiPacmanEmission,
)
from synthesizer.emission_models.stellar.pacman_model import (
    BimodalPacmanEmission,
    CharlotFall2000,
    PacmanEmission,
    ScreenEmission,
)

from synthesizer.emission_models.stellar.los_model import LOSStellarEmission  # isort: skip

# List of premade common models
COMMON_MODELS = [
    "AttenuatedEmission",
    "DustEmission",
    "TemplateEmission",
]

# List of dust emission generators
DUST_GENERATORS = [
    "Blackbody",
    "Casey12",
    "DraineLi07",
    "Greybody",
]

# List of gas emission generators
GAS_GENERATORS = [
    "PowerLawGasEmission",
]

# List of premade models
PREMADE_MODELS = [
    *COMMON_MODELS,
]
PREMADE_MODELS.extend(STELLAR_MODELS)
PREMADE_MODELS.extend(AGN_MODELS)
