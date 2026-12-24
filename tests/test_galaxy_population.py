"""Tests for GalaxyPopulation.

Tests cover getting the emission of many parametric galaxies, each with its
own SFH, metallicity distribution and emitter parameters, at once: each
galaxy's emission must be what it is on its own.
"""

import numpy as np
import pytest
from unyt import Msun, Myr, yr

from synthesizer import exceptions
from synthesizer.emission_models import BimodalPacmanEmission, PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.parametric import SFH, GalaxyPopulation, Stars, ZDist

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


def _compare(grid, make_model, params, lines=True):
    """Check each galaxy's emission against the galaxy on its own.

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
    population = GalaxyPopulation(grid, galaxies, **params)

    # (Lines from dust emission need the spectra first, so use one model)
    model = make_model()
    model.set_per_population(True)
    spectra = population.get_spectra(model)
    if lines:
        got = population.get_lines(LINE_IDS, model)
    for i, gal in enumerate(galaxies):
        np.testing.assert_allclose(
            spectra.lnu.ndview[i],
            gal.get_spectra(make_model()).lnu.ndview,
            rtol=1e-12,
            atol=0,
        )
        if lines:
            alone = gal.get_lines(LINE_IDS, make_model())
            np.testing.assert_allclose(
                got.luminosity.ndview[i], alone.luminosity.ndview, rtol=1e-12
            )
            np.testing.assert_allclose(
                got.continuum.ndview[i], alone.continuum.ndview, rtol=1e-12
            )


class TestGalaxyPopulation:
    """Tests for GalaxyPopulation."""

    def test_weights_hold_the_mass(self, test_grid):
        """The weights are on the grid's axes and hold all the mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        population = GalaxyPopulation(test_grid, _galaxies(test_grid, {}))
        assert population.ngalaxies == 5
        assert population.weights.shape == (
            5,
            test_grid.log10ages.size,
            test_grid.metallicities.size,
        )
        np.testing.assert_allclose(
            population.weights.sum(axis=(1, 2)), 1e9, rtol=1e-12
        )

    def test_one_galaxy(self, test_grid):
        """A population of one galaxy has the galaxy's emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        gal = _galaxies(test_grid, {"tau_v": [0.4] * 5})[1]
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        expected = gal.get_spectra(model).lnu
        model.set_per_population(True)
        population = GalaxyPopulation(test_grid, [gal], tau_v=0.4)
        np.testing.assert_allclose(
            population.get_spectra(model).lnu[0], expected, rtol=1e-12
        )

    def test_emission(self, test_grid):
        """Each galaxy gets its own emission, with its own parameters.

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

    def test_stars_unchanged(self, test_grid):
        """The galaxies' own Stars get no emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})
        model = PacmanEmission(test_grid)
        model.set_per_population(True)
        GalaxyPopulation(test_grid, galaxies, tau_v=0.5).get_spectra(model)
        assert all(len(gal.spectra) == 0 for gal in galaxies)

    def test_model_checks(self, test_grid):
        """Models that wouldn't give each galaxy's emission exactly raise.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        population = GalaxyPopulation(test_grid, _galaxies(test_grid, {}))
        with pytest.raises(
            exceptions.InconsistentArguments, match="per population"
        ):
            population.get_spectra(PacmanEmission(test_grid))

        model = BimodalPacmanEmission(test_grid, dust_curve_ism=Calzetti2000())
        model.set_per_population(True)
        with pytest.raises(exceptions.InconsistentArguments, match="masked"):
            population.get_spectra(model)
