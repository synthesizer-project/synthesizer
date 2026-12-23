"""Tests for stacking many Stars as populations of one Stars.

Tests cover Stars.get_grid_weights and Stars.from_grid_weights: stacked
galaxies, each with its own SFH, metallicity distribution and emitter
parameters, emit per population as they do alone.
"""

import numpy as np
import pytest
from unyt import Msun, Myr, yr

from synthesizer import exceptions
from synthesizer.emission_models import PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.parametric import SFH, Stars, ZDist

LINE_IDS = ["H 1 6562.80A", "H 1 4861.32A", "O 3 5006.84A"]


def _galaxies(grid, params):
    """Make one Stars per galaxy, each with a different SFH and ZDist.

    Args:
        grid (Grid):
            The grid whose axes to use.
        params (dict):
            One value per galaxy of each emitter parameter.

    Returns:
        list of Stars:
            The galaxies.
    """
    sfhs = (
        SFH.Constant(max_age=50 * Myr),
        SFH.DelayedExponential(tau=1e9 * yr, max_age=4e9 * yr),
        SFH.Gaussian(peak_age=5e8 * yr, sigma=1e8 * yr),
        SFH.LogNormal(tau=0.4, peak_age=300 * Myr, max_age=2000 * Myr),
        SFH.Exponential(tau=2e8 * yr, max_age=1e9 * yr),
    )
    zdists = (
        ZDist.Normal(0.01, 0.005),
        ZDist.DeltaConstant(metallicity=0.0042),
        ZDist.DeltaConstant(log10metallicity=-2.73),
        ZDist.Normal(0.003, 0.001),
        ZDist.DeltaConstant(metallicity=0.012),
    )
    return [
        Stars(
            grid.log10ages,
            grid.metallicities,
            sf_hist=sfh,
            metal_dist=zdist,
            initial_mass=1e9 * Msun,
            **{key: value[i] for key, value in params.items()},
        )
        for i, (sfh, zdist) in enumerate(zip(sfhs, zdists))
    ]


def _stack(grid, galaxies, params):
    """Stack galaxies as the populations of one Stars.

    Args:
        grid (Grid):
            The grid to stack on.
        galaxies (list of Stars):
            The galaxies.
        params (dict):
            One value per galaxy of each emitter parameter.

    Returns:
        Stars:
            The galaxies as populations.
    """
    weights = np.stack([gal.get_grid_weights(grid) for gal in galaxies])
    return Stars.from_grid_weights(grid, weights, **params)


def _compare(grid, make_model, params, lines=True):
    """Check per population emission against each galaxy on its own.

    Args:
        grid (Grid):
            The grid to use.
        make_model (callable):
            Makes the emission model.
        params (dict):
            One value per galaxy of each emitter parameter.
        lines (bool):
            Whether to compare the lines too.
    """
    galaxies = _galaxies(grid, params)
    stacked = _stack(grid, galaxies, params)

    model = make_model()
    model.set_per_population(True)
    stacked.get_spectra(model)
    expected = np.array(
        [gal.get_spectra(make_model()).lnu.ndview for gal in galaxies]
    )
    np.testing.assert_allclose(
        stacked.population_spectra[model.label].lnu.ndview,
        expected,
        rtol=1e-12,
        atol=0,
    )

    if lines:
        model = make_model()
        model.set_per_population(True)
        stacked.get_lines(LINE_IDS, model)
        got = stacked.population_lines[model.label]
        for i, gal in enumerate(galaxies):
            alone = gal.get_lines(LINE_IDS, make_model())
            np.testing.assert_allclose(
                got.luminosity.ndview[i], alone.luminosity.ndview, rtol=1e-12
            )
            np.testing.assert_allclose(
                got.continuum.ndview[i], alone.continuum.ndview, rtol=1e-12
            )


class TestGridWeights:
    """Tests for Stars.get_grid_weights and Stars.from_grid_weights."""

    def test_weights_hold_the_mass(self, test_grid):
        """The weights are on the grid's axes and hold all the mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        for gal in _galaxies(test_grid, {}):
            weights = gal.get_grid_weights(test_grid)
            assert weights.shape == (
                test_grid.log10ages.size,
                test_grid.metallicities.size,
            )
            np.testing.assert_allclose(weights.sum(), 1e9, rtol=1e-12)

    def test_single_population_round_trip(self, test_grid):
        """A Stars made from its own grid weights has the same emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        gal = _galaxies(test_grid, {"tau_v": [0.4] * 5})[1]
        copy = Stars.from_grid_weights(
            test_grid, gal.get_grid_weights(test_grid), tau_v=0.4
        )
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        np.testing.assert_allclose(
            copy.get_spectra(model).lnu,
            gal.get_spectra(model).lnu,
            rtol=1e-12,
        )

    def test_stacked_emission(self, test_grid):
        """Stacked galaxies emit as they do alone, with their own params.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        params = {
            "tau_v": np.array([0.1, 0.5, 1.2, 0.8, 0.0]),
            "fesc": np.array([0.0, 0.2, 0.4, 0.1, 0.3]),
            "fesc_ly_alpha": np.array([0.1, 0.9, 0.5, 0.0, 1.0]),
        }
        _compare(
            test_grid,
            lambda: PacmanEmission(test_grid, dust_curve=Calzetti2000()),
            params,
        )

    def test_names(self, test_grid):
        """Populations can be named.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})[:2]
        stacked = Stars.from_grid_weights(
            test_grid,
            np.stack([gal.get_grid_weights(test_grid) for gal in galaxies]),
            names=["a", "b"],
        )
        assert stacked.population_names == ["a", "b"]

    def test_bad_weights(self, test_grid):
        """Weights not matching the grid's axes raise.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments, match="shape"):
            Stars.from_grid_weights(test_grid, np.ones((3, 4)))
