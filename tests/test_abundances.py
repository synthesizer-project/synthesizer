"""Tests for the abundances module."""

import numpy as np
import pytest

from synthesizer import exceptions
from synthesizer.abundances import (
    Abundances,
    abundance_scalings,
    depletion_models,
    reference_abundance_patterns,
)


class TestGalacticConcordanceScaling:
    """Tests for the Nicholls et al. (2017) abundance scalings."""

    @pytest.mark.parametrize(
        "metallicity, expected",
        [(0.0085, -4.973), (0.03, -3.929), (0.05, -3.707)],
    )
    def test_iron_break_points(self, metallicity, expected):
        """Test iron follows the breaks at -0.5 and 0.25 on the O scale.

        Args:
            metallicity (float):
                The metallicity to evaluate the scaling at.
            expected (float):
                The expected log10(Fe/H) from Nicholls et al. (2017).
        """
        # Get the iron abundance from the scaling
        scaling = abundance_scalings.GalacticConcordance()
        iron = scaling.iron(metallicity)

        # Check we recover the published relation
        np.testing.assert_allclose(iron, expected, atol=1e-3)

    def test_high_metallicity_is_finite(self):
        """Test the full scaling gives a finite result at high metallicity."""
        # Scale everything at a high metallicity
        abund = Abundances(0.05, abundances="GalacticConcordance")

        # Check that we recovered the metallicity we asked for
        np.testing.assert_allclose(abund.metallicity, 0.05, rtol=1e-6)


class TestElementRatios:
    """Tests for setting abundances with element ratios."""

    @pytest.mark.parametrize(
        "abundances",
        [{"O": -3.5, "N/O": -1.0}, {"N/O": -1.0, "O": -3.5}],
    )
    def test_ratio_to_fixed_element(self, abundances):
        """Test a ratio to a fixed element is honoured in either order.

        Args:
            abundances (dict):
                The abundances to pass to Abundances.
        """
        # Fix oxygen and set nitrogen relative to it
        abund = Abundances(0.01, abundances=abundances)

        # Check that both the fixed value and the ratio survived
        np.testing.assert_allclose(abund.total["O"], -3.5)
        np.testing.assert_allclose(abund.total["N"] - abund.total["O"], -1.0)

    @pytest.mark.parametrize("key", ["N/H", "nitrogen_to_hydrogen"])
    def test_ratio_to_hydrogen(self, key):
        """Test a ratio relative to hydrogen sets the abundance directly.

        Args:
            key (str):
                The key defining the ratio.
        """
        # Set nitrogen relative to hydrogen
        abund = Abundances(0.01, abundances={key: -4.5})

        # Check that we got exactly what we asked for
        np.testing.assert_allclose(abund.total["N"], -4.5)


class TestFixedAbundances:
    """Tests for setting fixed abundances of individual elements."""

    def test_fixed_elements_exceeding_metallicity(self):
        """Test we get an error when fixed elements exceed the metallicity."""
        # Ask for more nitrogen than the metallicity allows
        with pytest.raises(exceptions.InconsistentArguments):
            Abundances(1e-3, abundances={"N": -3.0})

    def test_integer_abundance(self):
        """Test an integer abundance isn't silently ignored."""
        # Fix nitrogen with an integer
        abund = Abundances(0.01, abundances={"N": -4})

        # Check that the value was used
        np.testing.assert_allclose(abund.total["N"], -4.0)


class TestDepletionScale:
    """Tests for the scale of the fixed depletion patterns."""

    @pytest.mark.parametrize(
        "model",
        [depletion_models.CloudyClassic, depletion_models.Gutkin2016],
    )
    def test_scale_acts_on_dust_fraction(self, model):
        """Test the scale reduces the dust and leaves hydrogen alone.

        Args:
            model (type):
                The depletion model class to test.
        """
        # Get the dust-to-metal ratio for a range of scales
        ratios = [
            Abundances(
                0.01,
                depletion_model=model,
                depletion_scale=scale,
            ).dust_to_metal_ratio
            for scale in (0.0, 0.5, 1.0)
        ]

        # Check that no scale means no dust and more scale means more dust
        np.testing.assert_allclose(ratios[0], 0.0, atol=1e-12)
        assert ratios[0] < ratios[1] < ratios[2]

        # Check that hydrogen is never depleted
        abund = Abundances(0.01, depletion_model=model, depletion_scale=0.5)
        np.testing.assert_allclose(abund.gas["H"], 0.0)

        # Check that a scale of 1 gives the tabulated pattern
        assert model(scale=1.0).depletion == model.depletion_


class TestReferenceAbundances:
    """Tests of the reference abundances against their papers."""

    def test_galactic_concordance_helium(self):
        """Test helium matches Nicholls et al. (2017) Table 2."""
        # Check both places the pattern is stored
        pattern = reference_abundance_patterns.GalacticConcordance()
        scaling = abundance_scalings.GalacticConcordance()
        assert pattern.abundance["He"] == -1.01
        assert scaling.reference_abundance["He"] == -1.01

    def test_gutkin2016_fluorine(self):
        """Test fluorine matches Gutkin et al. (2016) Table 1."""
        # Check the tabulated value
        pattern = reference_abundance_patterns.Gutkin2016()
        assert pattern.abundance["F"] == -7.47


@pytest.mark.parametrize(
    "ratios",
    (
        {"N/O": -1.0, "O/H": -3.5},
        {"O/H": -3.5, "N/O": -1.0},
    ),
)
def test_ratio_to_a_ratio_to_hydrogen_ignores_order(ratios):
    """A ratio to an element set relative to hydrogen holds in any order.

    Args:
        ratios (dict): The abundance ratios to set.
    """
    # Oxygen is fixed relative to hydrogen and nitrogen relative to oxygen
    abund = Abundances(metallicity=0.01, abundances=ratios)

    # Both ratios must be recovered whichever came first
    assert np.isclose(abund.total["O"], -3.5)
    assert np.isclose(abund.total["N"] - abund.total["O"], -1.0)


@pytest.mark.parametrize(
    "ratios",
    (
        {"C/N": 0.0, "N/O": -1.0, "O/H": -3.5},
        {"O/H": -3.5, "N/O": -1.0, "C/N": 0.0},
        {"carbon_to_nitrogen": 0.0, "N/O": -1.0, "O/H": -3.5},
    ),
)
def test_chained_ratios_ignore_order(ratios):
    """A chain of ratios is recovered whatever order they are given in.

    Args:
        ratios (dict): The abundance ratios to set.
    """
    # Carbon hangs off nitrogen, which hangs off oxygen, which is fixed
    # relative to hydrogen
    abund = Abundances(metallicity=0.01, abundances=ratios)

    # Every link in the chain must hold
    assert np.isclose(abund.total["O"], -3.5)
    assert np.isclose(abund.total["N"] - abund.total["O"], -1.0)
    assert np.isclose(abund.total["C"] - abund.total["N"], 0.0)


def test_circular_ratios_raise():
    """Ratios defined in terms of each other are rejected."""
    # Carbon and nitrogen are each set relative to the other, so neither
    # can be resolved
    with pytest.raises(exceptions.InconsistentArguments):
        Abundances(metallicity=0.01, abundances={"C/N": 0.0, "N/C": 0.0})


def test_numpy_integer_abundance_is_used():
    """A NumPy integer abundance is treated like any other number."""
    # Previously this was ignored (and an integer can't be raised to a
    # negative power)
    abund = Abundances(metallicity=0.01, abundances={"N": np.int64(-4)})
    assert np.isclose(abund.total["N"], -4.0)


def test_fully_fixed_metals_are_accepted():
    """Fixing every metal leaves nothing to scale and is not an error."""
    # Fix every metal to the values of an existing pattern
    original = Abundances(metallicity=0.01)
    fixed = {e: original.total[e] for e in original.metals}

    # With nothing left to scale we should just get the pattern back
    restored = Abundances(metallicity=0.01, abundances=fixed)
    for e in original.metals:
        assert np.isclose(restored.total[e], original.total[e])
