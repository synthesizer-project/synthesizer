"""Tests for generator parameters given as aliases.

A string set on a generator names the attribute to read the parameter from
on the model or emitter, as it already does for transformers.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from unyt import K, Msun, Myr

from synthesizer import exceptions
from synthesizer.emission_models import PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.emission_models.generators.dust.blackbody import Blackbody
from synthesizer.emission_models.generators.dust.casey12 import Casey12
from synthesizer.emission_models.generators.dust.greybody import Greybody
from synthesizer.particle import Stars


@pytest.mark.parametrize(
    "make_generator",
    [
        lambda temperature: Greybody(temperature=temperature, emissivity=1.6),
        lambda temperature: Blackbody(temperature=temperature),
        lambda temperature: Casey12(
            temperature=temperature, emissivity=1.6, alpha=2.0
        ),
    ],
    ids=["greybody", "blackbody", "casey12"],
)
def test_alias(test_grid, make_generator):
    """A temperature given as a string is read off the emitter.

    Args:
        test_grid (Grid):
            The test grid fixture.
        make_generator (callable):
            Makes the dust emission generator with a temperature.
    """
    stars = Stars(
        np.array([1.0, 2.0]) * 1e6 * Msun,
        np.array([3.0, 20.0]) * Myr,
        np.array([0.002, 0.008]),
        tau_v=0.5,
        dust_temperature=35 * K,
    )

    def model(temperature):
        return PacmanEmission(
            test_grid,
            dust_curve=Calzetti2000(),
            dust_emission=make_generator(temperature),
        )

    np.testing.assert_allclose(
        stars.get_spectra(model("dust_temperature")).lnu,
        stars.get_spectra(model(35 * K)).lnu,
        rtol=1e-14,
    )


def test_shared_aliases():
    """Parameters can share an alias, or alias another parameter."""
    generator = Casey12(temperature=40 * K, emissivity="beta", alpha="beta")
    params = generator._extract_params(None, SimpleNamespace(beta=2.0))
    assert params["emissivity"] == 2.0 and params["alpha"] == 2.0

    generator = Casey12(temperature=40 * K, alpha="emissivity")
    params = generator._extract_params(None, SimpleNamespace(emissivity=1.8))
    assert params["emissivity"] == 1.8 and params["alpha"] == 1.8


def test_missing_alias():
    """An alias naming an attribute the emitter doesn't have raises."""
    generator = Greybody(temperature="dust_temperature", emissivity=1.5)
    with pytest.raises(exceptions.MissingAttribute):
        generator._extract_params(None, SimpleNamespace())


def test_casey12_units():
    """Casey12 still checks a fixed temperature's units."""
    assert Casey12(temperature="dust_temperature").temperature == (
        "dust_temperature"
    )
    with pytest.raises(exceptions.MissingUnits):
        Casey12(temperature=40, emissivity=1.5, alpha=2.0)
