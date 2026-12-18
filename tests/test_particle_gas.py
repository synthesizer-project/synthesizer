"""Tests for the particle Gas component."""

import numpy as np
from unyt import K, cm

from synthesizer.components.gas import GasComponent
from synthesizer.emission_models import GasEmissionModel
from synthesizer.emission_models.utils import get_param


def test_gas_is_gas_component(particle_gas_A):
    """Test the gas is a gas emitter with no escaping emission."""
    assert isinstance(particle_gas_A, GasComponent)
    assert particle_gas_A._emitter_type == "gas"
    assert particle_gas_A.fesc == 0.0
    assert np.allclose(
        particle_gas_A.log10metallicities,
        np.log10(particle_gas_A.metallicities),
    )


def test_gas_emission_model_emitter(test_template):
    """Test a GasEmissionModel acts on the gas emitter."""
    model = GasEmissionModel("gas", generator=test_template)
    assert model.emitter == "gas"


def test_arbitrary_emission_attributes(particle_gas_A):
    """Test arbitrary attributes are resolved like grid axes would be."""
    particle_gas_A.temperatures = np.array([1e4, 1e5, 1e6]) * K
    particle_gas_A.hydrogen_densities = np.array([0.1, 1.0, 10.0]) / cm**3

    for attr in ("temperatures", "hydrogen_density", "log10temperature"):
        value = get_param(attr, None, None, particle_gas_A)
        assert np.size(value) == particle_gas_A.nparticles
