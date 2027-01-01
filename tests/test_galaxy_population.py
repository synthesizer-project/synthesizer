"""Tests for GalaxyPopulation.

Tests cover getting the emission of many parametric galaxies, each with its
own SFH, metallicity distribution and emitter parameters, at once: each
galaxy's emission must be what it is on its own.
"""

import numpy as np
import pytest
from unyt import K, Msun, Myr, deg, km, yr
from unyt import s as second

from synthesizer import exceptions
from synthesizer.emission_models import (
    AttenuatedEmission,
    BimodalPacmanEmission,
    DustEmission,
    EmissionModel,
    PacmanEmission,
    UnifiedAGN,
)
from synthesizer.emission_models.attenuation import Calzetti2000, PowerLaw
from synthesizer.emission_models.generators.dust import Greybody
from synthesizer.emission_models.parameters import ParameterFunction
from synthesizer.grid import Grid
from synthesizer.parametric import (
    SFH,
    BlackHole,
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
        _, masses = population._emitters["stellar"]._get_extraction_bins(
            test_grid
        )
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
        with pytest.raises(
            exceptions.InconsistentArguments, match="blackhole"
        ):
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
        compute = population._emitters["stellar"]._compute_grid_bins
        monkeypatch.setattr(
            population._emitters["stellar"],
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
        _, masses = population._emitters["stellar"]._get_extraction_bins(
            test_grid
        )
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
        np.testing.assert_array_equal(
            population._emitters["stellar"].tau_v, tau_v
        )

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
        width = GalaxyPopulation(galaxies)._emitters["stellar"].width
        assert width.units == Myr
        np.testing.assert_allclose(width.value, [1, 2, 3, 4, 5])

    def test_params_take_priority(self, test_grid):
        """Parameters given to the population replace the galaxies'.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {"tau_v": [0.3] * 5})
        assert GalaxyPopulation(galaxies)._emitters["stellar"].tau_v == 0.3
        assert (
            GalaxyPopulation(galaxies, tau_v=0.7)._emitters["stellar"].tau_v
            == 0.7
        )

    def test_parameter_from_mass(self, test_grid):
        """A parameter worked out from the mass uses each galaxy's own.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})
        for i, gal in enumerate(galaxies):
            stars = gal.stars
            stars._set_bins(stars._bin_edges, stars._bin_masses * (i + 1))
            stars.initial_mass = np.sum(stars.bin_masses) * Msun
        _check_against_alone(
            GalaxyPopulation(galaxies),
            lambda: PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                tau_v=ParameterFunction(
                    lambda initial_mass: initial_mass / 5e9,
                    "tau_v",
                    ["initial_mass"],
                ),
            ),
        )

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
        assert (
            GalaxyPopulation(galaxies, tau_v=0.5)._emitters["stellar"].tau_v
            == 0.5
        )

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


@pytest.fixture(scope="module")
def agn_grids():
    """Get the grids of the narrow and broad line regions."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


def _black_holes(**kwargs):
    """Make five black holes, each with different properties.

    Args:
        **kwargs (dict):
            One value per black hole of any other parameter.

    Returns:
        list of BlackHole:
            The black holes.
    """
    params = {
        "mass": np.array([1e7, 3e7, 1e8, 4e8, 9e8]) * Msun,
        "accretion_rate_eddington": [0.05, 0.4, 0.1, 0.2, 0.3],
        # (The last two are obscured by their torus)
        "inclination": np.array([10, 40, 60, 75, 88]) * deg,
        "theta_torus": np.array([10, 20, 15, 30, 10]) * deg,
        "metallicity": [0.005, 0.01, 0.02, 0.008, 0.015],
        "covering_fraction_blr": [0.1, 0.05, 0.2, 0.15, 0.1],
        "covering_fraction_nlr": [0.1, 0.3, 0.2, 0.05, 0.1],
        "velocity_dispersion_blr": np.array([1, 2, 3, 2, 1])
        * 1000
        * km
        / second,
        **kwargs,
    }
    return [
        BlackHole(**{key: value[i] for key, value in params.items()})
        for i in range(5)
    ]


def _active_galaxies(grid):
    """Make galaxies with stars, a black hole and their own parameters.

    Args:
        grid (Grid):
            The stellar grid.

    Returns:
        list of Galaxy:
            The galaxies.
    """
    stars = _galaxies(grid, {"tau_v": [0.1, 0.5, 1.2, 0.8, 0.0]})
    return [
        Galaxy(stars=gal.stars, black_holes=bh, tau_v=tau_v, redshift=z)
        for gal, bh, tau_v, z in zip(
            stars, _black_holes(), [0.2, 0.0, 0.7, 1.5, 0.4], range(1, 6)
        )
    ]


def _agn_model(agn_grids, **kwargs):
    """Make an AGN emission model.

    Args:
        agn_grids (tuple of Grid):
            The narrow and broad line region grids.
        **kwargs (dict):
            Any other arguments for the UnifiedAGN.

    Returns:
        UnifiedAGN:
            The model.
    """
    return UnifiedAGN(
        *agn_grids,
        torus_emission_model=Greybody(1000 * K, 1.5),
        **kwargs,
    )


def _total_model(grid, agn_grids):
    """Make a model with every kind of galaxy level emission.

    The stars and black hole are combined, attenuated by the galaxy's own
    optical depth, and the energy absorbed is emitted by dust.

    Args:
        grid (Grid):
            The stellar grid.
        agn_grids (tuple of Grid):
            The narrow and broad line region grids.

    Returns:
        EmissionModel:
            The model.
    """
    stars = PacmanEmission(grid, dust_curve=Calzetti2000())
    stars.add_label_prefix("stellar")
    agn = _agn_model(agn_grids)
    agn.add_label_prefix("agn")
    intrinsic = EmissionModel(
        label="combined", combine=(stars, agn), emitter="galaxy"
    )
    attenuated = AttenuatedEmission(
        dust_curve=PowerLaw(slope=-1),
        apply_to=intrinsic,
        emitter="galaxy",
        label="attenuated",
    )
    dust = DustEmission(
        dust_emission_model=Greybody(30 * K, 1.2),
        dust_lum_intrinsic=intrinsic,
        dust_lum_attenuated=attenuated,
        emitter="galaxy",
        label="dust_emission",
    )
    return EmissionModel(
        label="total", combine=(attenuated, dust), emitter="galaxy"
    )


def _check_against_alone(population, make_model, line_ids=None):
    """Check all of a model's emission against each galaxy on its own.

    Args:
        population (GalaxyPopulation):
            The population.
        make_model (callable):
            Makes the emission model.
        line_ids (list of str):
            The lines to compare, if any.
    """
    # Run them all at once, then one at a time. (Use the same model since the
    # test grids disagree on the wavelengths of lines, and which is used for
    # generated emission depends on the order of the models)
    model = make_model()
    model.set_per_population(True)
    spectra = population.get_spectra(model)
    kinds = ["spectra"]
    if line_ids is not None:
        lines = population.get_lines(line_ids, model)
        kinds.append("lines")
    model.set_per_population(False)
    for gal in population.galaxies:
        gal.get_spectra(model)
        if line_ids is not None:
            gal.get_lines(line_ids, model)

    # What is returned is the root's emission
    where = {
        "galaxy": lambda obj: obj,
        "stellar": lambda obj: obj.stars,
        "blackhole": lambda obj: obj.black_holes,
    }
    root = where[model.emitter](population)
    assert root.spectra[model.label] is spectra
    if line_ids is not None:
        assert root.lines[model.label] is lines

    # Every label is in the same place and has each galaxy's emission
    compared = 0
    for emitter in {m.emitter for m in model._models.values()}:
        for kind in kinds:
            together = getattr(where[emitter](population), kind)
            for i, gal in enumerate(population.galaxies):
                alone = getattr(where[emitter](gal), kind)
                assert set(together) == set(alone)
                for label, emission in alone.items():
                    for attr in (
                        ("lnu",)
                        if kind == "spectra"
                        else ("luminosity", "continuum")
                    ):
                        got = getattr(together[label], attr).ndview
                        assert got.shape[0] == population.ngalaxies
                        np.testing.assert_allclose(
                            got[i],
                            getattr(emission, attr).ndview,
                            rtol=1e-10,
                            err_msg=f"{label} {kind} {attr} (galaxy {i})",
                        )
                        compared += 1
    assert compared > 0


class TestBlackHoles:
    """Tests for the emission of the galaxies' black holes."""

    @pytest.mark.parametrize(
        "disc_transmission", ["weighted_combination", "random"]
    )
    def test_emission(self, agn_grids, disc_transmission):
        """Each black hole has its own emission (with no stars needed).

        This includes any random choices made when a black hole was made.

        Args:
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
            disc_transmission (str):
                How the disc emission is transmitted.
        """
        population = GalaxyPopulation(
            [Galaxy(black_holes=bh) for bh in _black_holes()]
        )
        assert population.stars is None
        _check_against_alone(
            population,
            lambda: _agn_model(agn_grids, disc_transmission=disc_transmission),
            LINE_IDS,
        )

    def test_one_black_hole(self, agn_grids):
        """A population of one galaxy still has a row per galaxy.

        Args:
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        population = GalaxyPopulation([Galaxy(black_holes=_black_holes()[1])])
        _check_against_alone(
            population, lambda: _agn_model(agn_grids), LINE_IDS
        )

    def test_shared_values(self, agn_grids):
        """Black holes which all agree on a value work the same.

        Args:
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        black_holes = _black_holes(
            mass=[1e8 * Msun] * 5,
            metallicity=[0.01] * 5,
            theta_torus=[10 * deg] * 5,
        )
        population = GalaxyPopulation(
            [Galaxy(black_holes=bh) for bh in black_holes]
        )
        _check_against_alone(population, lambda: _agn_model(agn_grids))

    def test_used_black_hole(self, agn_grids):
        """What a model leaves on a black hole isn't taken as a parameter.

        Args:
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        black_holes = _black_holes()
        black_holes[0].get_spectra(_agn_model(agn_grids))
        assert hasattr(black_holes[0], "log10masses")
        population = GalaxyPopulation(
            [Galaxy(black_holes=bh) for bh in black_holes]
        )
        _check_against_alone(population, lambda: _agn_model(agn_grids))

    def test_missing_component(self, test_grid, agn_grids):
        """A component only some galaxies have can't be used.

        Args:
            test_grid (Grid):
                The test grid fixture.
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        galaxies = _active_galaxies(test_grid)
        galaxies[3].black_holes = None
        population = GalaxyPopulation(galaxies)
        assert population.black_holes is None
        for model in (
            _agn_model(agn_grids),
            _total_model(test_grid, agn_grids),
        ):
            model.set_per_population(True)
            with pytest.raises(
                exceptions.InconsistentArguments, match="blackhole"
            ):
                population.get_spectra(model)

        # The stars still can
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        model.set_per_population(True)
        assert population.get_spectra(model).shape[0] == 5

        # And parameters are only for stars
        with pytest.raises(exceptions.InconsistentArguments, match="tau_v"):
            GalaxyPopulation([Galaxy(black_holes=BlackHole())], tau_v=1)


class TestGalaxyLevel:
    """Tests for the emission of the galaxies as a whole."""

    def test_stars_and_black_holes(self, test_grid, agn_grids):
        """Everything matches for a model using all of the emitters.

        Args:
            test_grid (Grid):
                The test grid fixture.
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        _check_against_alone(
            GalaxyPopulation(_active_galaxies(test_grid)),
            lambda: _total_model(test_grid, agn_grids),
            LINE_IDS,
        )

    def test_stars_only(self, test_grid):
        """A galaxy level model can be for stars alone.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        _check_against_alone(
            GalaxyPopulation(_galaxies(test_grid, {"tau_v": [0.5] * 5})),
            lambda: PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                dust_emission=Greybody(40 * K, 1.5),
                stellar_dust=False,
            ),
            LINE_IDS,
        )

    def test_reused_emission(self, test_grid):
        """A model can use the galaxy level emission of an earlier one.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        population = GalaxyPopulation(
            _galaxies(test_grid, {"tau_v": np.linspace(0.1, 1, 5)})
        )
        model = PacmanEmission(
            test_grid,
            dust_curve=Calzetti2000(),
            dust_emission=Greybody(40 * K, 1.5),
            stellar_dust=False,
        )
        model.set_per_population(True)
        first = population.get_spectra(model)
        twice = EmissionModel(
            label="twice",
            combine=("total", "total"),
            emitter="galaxy",
            lam=test_grid.lam,
        )
        np.testing.assert_allclose(
            population.get_spectra(twice).lnu, 2 * first.lnu
        )

    def test_model_unchanged(self, test_grid, agn_grids):
        """The model can still be used with a single galaxy afterwards.

        Args:
            test_grid (Grid):
                The test grid fixture.
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        galaxies = _active_galaxies(test_grid)
        model = _total_model(test_grid, agn_grids)
        model.set_per_population(True)
        together = GalaxyPopulation(galaxies).get_spectra(model)
        assert not any(
            m.per_population
            for m in model._models.values()
            if m.emitter == "galaxy"
        )
        model.set_per_population(False)
        np.testing.assert_allclose(
            galaxies[2].get_spectra(model).lnu, together.lnu[2], rtol=1e-10
        )

    def test_needs_per_population(self, test_grid, agn_grids):
        """The components' models must be per population.

        Args:
            test_grid (Grid):
                The test grid fixture.
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
        """
        population = GalaxyPopulation(_active_galaxies(test_grid))
        with pytest.raises(
            exceptions.InconsistentArguments, match="per population"
        ):
            population.get_spectra(_total_model(test_grid, agn_grids))

    def test_catalogue_properties(self, test_grid):
        """Anything else on the galaxies doesn't stop them being used.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        galaxies = _galaxies(test_grid, {})
        galaxies[1].flag = 1
        with pytest.warns(match="flag"):
            population = GalaxyPopulation(galaxies)
        assert not hasattr(population._emitters["galaxy"], "flag")
