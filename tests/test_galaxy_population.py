"""Tests for GalaxyPopulation.

Tests cover getting the emission of many parametric galaxies, each with its
own SFH, metallicity distribution and emitter parameters, at once: each
galaxy's emission must be what it is on its own.
"""

import numpy as np
import pytest
from unyt import Msun, Myr, yr

from synthesizer import exceptions
from synthesizer.emission_models import (
    BimodalPacmanEmission,
    EmissionModel,
    PacmanEmission,
)
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.parametric import (
    SFH,
    Galaxy,
    GalaxyPopulation,
    Stars,
    ZDist,
)

LINE_IDS = ["H 1 6562.80A", "H 1 4861.32A", "O 3 5006.84A"]


def _galaxies(grid, params):
    """Make galaxies, each with a different SFH and ZDist.

    Args:
        grid (Grid):
            The grid whose axes to use.
        params (dict):
            One value per galaxy of each emitter parameter.

    Returns:
        list of Galaxy:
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
        Galaxy(
            Stars(
                grid.log10ages,
                grid.metallicities,
                sf_hist=sfh,
                metal_dist=zdist,
                initial_mass=1e9 * Msun,
                **{key: value[i] for key, value in params.items()},
            )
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
    population = GalaxyPopulation(galaxies)

    # (Lines from dust emission need the spectra first, so use one model)
    model = make_model()
    model.set_per_population(True)
    spectra = population.get_spectra(model)
    if lines:
        got = population.get_lines(LINE_IDS, model)
    for i, gal in enumerate(galaxies):
        np.testing.assert_allclose(
            spectra.lnu.ndview[i],
            gal.stars.get_spectra(make_model()).lnu.ndview,
            rtol=1e-12,
            atol=0,
        )
        if lines:
            alone = gal.stars.get_lines(LINE_IDS, make_model())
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
        population = GalaxyPopulation(_galaxies(test_grid, {}))
        assert population.ngalaxies == 5
        _, masses = population._stars._get_extraction_bins(test_grid)
        weights = masses[:, ::2, ::2]
        assert weights.shape == (
            5,
            test_grid.log10ages.size,
            test_grid.metallicities.size,
        )
        np.testing.assert_allclose(weights.sum(axis=(1, 2)), 1e9, rtol=1e-12)
        assert masses.sum() == weights.sum()

    def test_one_galaxy(self, test_grid):
        """A population of one galaxy has the galaxy's emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        gal = _galaxies(test_grid, {"tau_v": [0.4] * 5})[1]
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        expected = gal.stars.get_spectra(model).lnu
        model.set_per_population(True)
        population = GalaxyPopulation([gal])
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

    def test_emission_layout(self, test_grid):
        """The emission is where a Galaxy has it, with a row per galaxy.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {"tau_v": [0.1, 0.5, 1.2, 0.8, 0.0]})
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        for gal in galaxies:
            gal.get_spectra(model)
            gal.get_lines(LINE_IDS, model)
        model.set_per_population(True)
        population = GalaxyPopulation(galaxies)
        spectra = population.get_spectra(model)
        lines = population.get_lines(LINE_IDS, model)

        # What is returned is also stored
        assert population.stars.spectra[model.label] is spectra
        assert population.stars.lines[model.label] is lines

        # Every label has each galaxy's emission
        first = galaxies[0].stars
        assert set(population.stars.spectra) == set(first.spectra)
        assert set(population.stars.lines) == set(first.lines)
        for i, gal in enumerate(galaxies):
            for label, sed in gal.stars.spectra.items():
                np.testing.assert_allclose(
                    population.stars.spectra[label].lnu.ndview[i],
                    sed.lnu.ndview,
                    rtol=1e-12,
                )
            for label, line in gal.stars.lines.items():
                np.testing.assert_allclose(
                    population.stars.lines[label].luminosity.ndview[i],
                    line.luminosity.ndview,
                    rtol=1e-12,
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
        GalaxyPopulation(galaxies, tau_v=0.5).get_spectra(model)
        assert all(len(gal.stars.spectra) == 0 for gal in galaxies)
        assert not any(hasattr(gal.stars, "tau_v") for gal in galaxies)

    def test_model_checks(self, test_grid):
        """Models that wouldn't give each galaxy's emission exactly raise.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        population = GalaxyPopulation(_galaxies(test_grid, {}))
        with pytest.raises(
            exceptions.InconsistentArguments, match="per population"
        ):
            population.get_spectra(PacmanEmission(test_grid))

        model = BimodalPacmanEmission(test_grid, dust_curve_ism=Calzetti2000())
        model.set_per_population(True)
        with pytest.raises(exceptions.InconsistentArguments, match="masked"):
            population.get_spectra(model)

        model = PacmanEmission(test_grid)
        model.set_emitter("blackhole", set_all=True)
        model.set_per_population(True)
        with pytest.raises(exceptions.InconsistentArguments, match="stellar"):
            population.get_spectra(model)


class TestGrids:
    """Tests for getting the grids from the emission model."""

    @staticmethod
    def _reduced(grid):
        """Get the grid over part of its ages and metallicities.

        It keeps the grid's name, so also checks that isn't all the weights
        are looked up by.

        Args:
            grid (Grid):
                The grid.

        Returns:
            Grid:
                The reduced grid.
        """
        return grid.reduce_axis(0.004, 0.03, "metallicities").reduce_axis(
            grid.log10ages[5], grid.log10ages[-5], "log10ages"
        )

    def test_one_model_with_two_grids(self, test_grid):
        """A model extracting from two grids gets each one's weights.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        reduced = self._reduced(test_grid)

        def make_model():
            """Combine the emission from the two grids."""
            return EmissionModel(
                label="total",
                combine=[
                    EmissionModel(
                        label=label,
                        grid=grid,
                        extract="incident",
                        emitter="stellar",
                    )
                    for label, grid in (("full", test_grid), ("part", reduced))
                ],
                emitter="stellar",
            )

        _compare(test_grid, make_model, {}, lines=False)

        # The grids must give different emission for this to test anything
        gal = _galaxies(test_grid, {})[1]
        gal.stars.get_spectra(make_model())
        assert not np.allclose(
            gal.stars.spectra["full"].lnu, gal.stars.spectra["part"].lnu
        )

    def test_weights_are_kept(self, test_grid, monkeypatch):
        """Weights are computed once for each grid, whatever the model.

        Args:
            test_grid (Grid):
                The test grid fixture.
            monkeypatch (pytest.MonkeyPatch):
                The monkeypatch fixture.
        """
        # Count how many times the weights are computed
        galaxies = _galaxies(test_grid, {"tau_v": [0.3] * 5})
        population = GalaxyPopulation(galaxies)
        computed = []
        compute = population._stars._compute_grid_bins
        monkeypatch.setattr(
            population._stars,
            "_compute_grid_bins",
            lambda grid: computed.append(grid) or compute(grid),
        )

        # Go back and forth between models on two grids
        reduced = self._reduced(test_grid)
        for grid in (test_grid, reduced, test_grid, reduced):
            model = PacmanEmission(grid, dust_curve=Calzetti2000())
            model.set_per_population(True)
            spectra = population.get_spectra(model)
            population.get_lines(LINE_IDS, model)
            for i, gal in enumerate(galaxies):
                alone = gal.stars.get_spectra(
                    PacmanEmission(grid, dust_curve=Calzetti2000())
                )
                np.testing.assert_allclose(
                    spectra.lnu.ndview[i], alone.lnu.ndview, rtol=1e-12
                )
        assert computed == [test_grid, reduced]

    def test_later_changes_to_galaxies(self, test_grid):
        """Changing a galaxy doesn't change the population.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})
        population = GalaxyPopulation(galaxies)
        stars = galaxies[0].stars
        stars._set_bins(stars._bin_edges, stars._bin_masses * 2)
        _, masses = population._stars._get_extraction_bins(test_grid)
        np.testing.assert_allclose(masses.sum(axis=(1, 2)), 1e9, rtol=1e-12)


class TestGalaxies:
    """Tests for unpacking the galaxies and their parameters."""

    def test_parameters_set_later(self, test_grid):
        """Parameters attached to a Stars after it was made are used.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})
        tau_v = np.linspace(0.1, 1, 5)
        for gal, tau in zip(galaxies, tau_v):
            gal.stars.tau_v = tau
        population = GalaxyPopulation(galaxies)
        np.testing.assert_array_equal(population._stars.tau_v, tau_v)

    def test_units(self, test_grid):
        """Parameters are combined in the first galaxy's units.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(
            test_grid,
            {"width": [1 * Myr, 2e6 * yr, 3 * Myr, 4 * Myr, 5 * Myr]},
        )
        width = GalaxyPopulation(galaxies)._stars.width
        assert width.units == Myr
        np.testing.assert_allclose(width.value, [1, 2, 3, 4, 5])

    def test_params_take_priority(self, test_grid):
        """Parameters given to the population replace the galaxies'.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {"tau_v": [0.3] * 5})
        assert GalaxyPopulation(galaxies)._stars.tau_v == 0.3
        assert GalaxyPopulation(galaxies, tau_v=0.7)._stars.tau_v == 0.7

    def test_missing_parameter(self, test_grid):
        """A parameter only some galaxies have raises unless replaced.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})
        galaxies[2].stars.tau_v = 0.3
        with pytest.raises(exceptions.InconsistentArguments, match="tau_v"):
            GalaxyPopulation(galaxies)
        assert GalaxyPopulation(galaxies, tau_v=0.5)._stars.tau_v == 0.5

    def test_galaxies_with_populations(self, test_grid):
        """A galaxy's own populations are summed.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        first, second, *_ = _galaxies(test_grid, {"tau_v": [0.3] * 5})
        both = Galaxy(first.stars + second.stars)
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        expected = both.stars.get_spectra(model).lnu
        model.set_per_population(True)
        spectra = GalaxyPopulation([first, both]).get_spectra(model)
        np.testing.assert_allclose(spectra.lnu[1], expected, rtol=1e-12)

        # But they can't have their own parameters
        both.stars.tau_v = np.array([0.1, 0.2])
        with pytest.raises(
            exceptions.InconsistentArguments, match="populations"
        ):
            GalaxyPopulation([first, both])

    def test_invalid_galaxies(self, test_grid):
        """Anything but parametric galaxies with stars raises.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = _galaxies(test_grid, {})[0].stars
        for galaxies in ([], [stars], [Galaxy()]):
            with pytest.raises(exceptions.InconsistentArguments):
                GalaxyPopulation(galaxies)
