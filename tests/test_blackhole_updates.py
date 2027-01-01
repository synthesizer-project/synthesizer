"""Tests that black holes stay consistent when their properties are set."""

import copy
import pickle

import numpy as np
import pytest
from unyt import K, Lsun, Msun, c, cm, deg, erg, km, rad, s, yr

from synthesizer.emission_models import BlackHoleEmissionModel, UnifiedAGN
from synthesizer.emission_models.generators.dust import Greybody
from synthesizer.emission_models.utils import get_param
from synthesizer.exceptions import InconsistentArguments
from synthesizer.grid import Grid
from synthesizer.parametric import BlackHole
from synthesizer.particle import BlackHoles, Galaxy, Stars

PLURALS = {
    "mass": "masses",
    "accretion_rate": "accretion_rates",
    "accretion_rate_eddington": "accretion_rates_eddington",
    "epsilon": "epsilons",
    "metallicity": "metallicities",
    "inclination": "inclinations",
    "spin": "spins",
}
DERIVED = (
    "mass",
    "accretion_rate",
    "accretion_rate_eddington",
    "bolometric_luminosity",
    "eddington_luminosity",
    "eddington_ratio",
    "shakura_sunyaev_temperature",
    "blue_bump_temperature",
    "cosine_inclination",
    "torus_fraction",
    "covering_fraction",
    "escape_fraction",
    "transmission_fraction_escape",
    "transmission_fraction_nlr",
    "transmission_fraction_blr",
)
START = {
    "mass": 1e8 * Msun,
    "accretion_rate_eddington": 0.1,
    "inclination": 10 * deg,
    "metallicity": 0.01,
    "covering_fraction_blr": 0.1,
    "covering_fraction_nlr": 0.1,
}


@pytest.fixture(scope="module")
def grids():
    """Get the narrow and broad line region grids."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


def make(particle, **kwargs):
    """Make a parametric black hole, or two particle black holes."""
    params = {**START, **kwargs}
    if not particle:
        return BlackHole(**params)
    return BlackHoles(
        **{
            PLURALS.get(key, key): (
                np.full(2, value)
                if not hasattr(value, "units")
                else np.full(2, value.value) * value.units
            )
            for key, value in params.items()
        }
    )


def value_of(quantity):
    """Get a value without units, so that values can be compared."""
    return np.asarray(getattr(quantity, "value", quantity))


def assert_same(first, second):
    """Check two sets of black holes have the same properties."""
    for name in DERIVED:
        np.testing.assert_allclose(
            value_of(getattr(first, name)),
            value_of(getattr(second, name)),
            rtol=1e-6,
            err_msg=name,
        )


@pytest.mark.parametrize("particle", [False, True])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("mass", 1e9 * Msun),
        ("accretion_rate_eddington", 0.5),
        ("epsilon", 0.3),
        ("inclination", 85 * deg),
        ("inclination", 1.2 * rad),
        ("theta_torus", 40 * deg),
        ("covering_fraction_blr", 0.6),
        ("covering_fraction_nlr", 0.7),
    ],
)
def test_setting_matches_creating(particle, name, value):
    """Setting a property gives the same black hole as creating it so."""
    expected = make(particle, **{name: value})
    black_holes = make(particle)
    setattr(black_holes, name, getattr(expected, name))
    assert_same(black_holes, expected)


@pytest.mark.parametrize("particle", [False, True])
def test_setting_changes_spectra(grids, particle):
    """The spectra follow the properties after an earlier calculation."""
    model = UnifiedAGN(*grids, torus_emission_model=Greybody(1000 * K, 1.5))
    changes = {
        "mass": 9e8 * Msun,
        "inclination": 60 * deg,
        "theta_torus": 20 * deg,
        "covering_fraction_blr": 0.4,
        "metallicity": 0.002,
    }
    expected = make(particle, **changes)
    black_holes = make(particle)
    for bh in (expected, black_holes):
        # Integrated models need one value shared by every black hole
        bh.theta_torus = np.ravel(bh.theta_torus)[0]
        bh.covering_fraction_blr = np.ravel(bh.covering_fraction_blr)[0]
        bh.covering_fraction_nlr = 0.1

    before = black_holes.get_spectra(model).lnu.ndview.copy()
    for name in changes:
        setattr(black_holes, name, getattr(expected, name))
    after = black_holes.get_spectra(model).lnu.ndview
    assert not np.allclose(before, after, atol=0)
    np.testing.assert_allclose(after, expected.get_spectra(model).lnu.ndview)


def test_grid_weights_follow_properties(grids):
    """Weights from an earlier extraction aren't reused."""
    gas = {"ionisation_parameter": 0.01, "hydrogen_density": 1e4 / cm**3}
    model = BlackHoleEmissionModel(
        label="disc", grid=grids[0], extract="incident"
    )
    black_holes = make(True, **gas)
    black_holes.get_spectra(model)
    black_holes.metallicities = np.full(2, 0.002)
    black_holes.inclinations = np.full(2, 70.0) * deg
    expected = make(True, metallicity=0.002, inclination=70 * deg, **gas)
    np.testing.assert_allclose(
        black_holes.get_spectra(model).lnu.ndview,
        expected.get_spectra(model).lnu.ndview,
    )


@pytest.mark.parametrize("particle", [False, True])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("accretion_rate", 2.0 * Msun / yr),
        ("accretion_rate_eddington", 0.3),
        ("bolometric_luminosity", 1e45 * erg / s),
    ],
)
def test_last_accretion_input_is_kept(particle, name, value):
    """Changing the mass keeps the accretion property which was set last."""
    black_holes = make(particle)
    setattr(black_holes, name, value * np.ones_like(black_holes.mass.value))
    kept = value_of(getattr(black_holes, name)).copy()
    black_holes.mass = black_holes.mass * 3
    np.testing.assert_allclose(
        value_of(getattr(black_holes, name)), kept, rtol=1e-6
    )

    # The accretion properties all agree with each other
    luminosity = black_holes.bolometric_luminosity
    np.testing.assert_allclose(
        luminosity.to_value("erg/s"),
        (black_holes.epsilon * black_holes.accretion_rate * c**2).to_value(
            "erg/s"
        ),
        rtol=1e-6,
    )
    for ratio in ("eddington_ratio", "accretion_rate_eddington"):
        np.testing.assert_allclose(
            getattr(black_holes, ratio),
            (luminosity / black_holes.eddington_luminosity).to_value(
                "dimensionless"
            ),
            rtol=1e-6,
        )


def test_bolometric_luminosity_gives_accretion():
    """A mass and bolometric luminosity give the accretion rates."""
    from_eddington = make(False)
    from_luminosity = BlackHole(
        mass=1e8 * Msun,
        bolometric_luminosity=from_eddington.bolometric_luminosity,
        inclination=10 * deg,
        metallicity=0.01,
    )
    assert_same(from_luminosity, from_eddington)


def test_blue_bump_temperature_is_kept():
    """A blue bump temperature which was passed in isn't recalculated."""
    for name in ("blue_bump_temperature", "blue_bump_temperatures"):
        black_holes = BlackHoles(
            masses=np.full(2, 1e8) * Msun,
            accretion_rates=np.ones(2) * Msun / yr,
            **{name: np.full(2, 1e5) * K},
        )
        black_holes.masses = np.full(2, 1e9) * Msun
        for alias in ("blue_bump_temperature", "blue_bump_temperatures"):
            np.testing.assert_allclose(
                getattr(black_holes, alias).to_value("K"), 1e5
            )


@pytest.mark.parametrize(("singular", "plural"), PLURALS.items())
def test_singular_and_plural_names_agree(singular, plural):
    """Setting either name of a property sets both."""
    black_holes = make(True, spin=0.5)
    for name in (singular, plural):
        current = getattr(black_holes, name)
        setattr(black_holes, name, current * 0.5)
        np.testing.assert_allclose(
            value_of(getattr(black_holes, name)), 0.5 * value_of(current)
        )
        assert getattr(black_holes, singular) is getattr(black_holes, plural)


@pytest.mark.parametrize("particle", [False, True])
@pytest.mark.parametrize("copier", ["deepcopy", "pickle"])
def test_copies_stay_consistent(particle, copier):
    """A copy updates its own properties and leaves the original alone."""
    black_holes = make(particle)
    if copier == "deepcopy":
        new = copy.deepcopy(black_holes)
    else:
        new = pickle.loads(pickle.dumps(black_holes))
    assert_same(new, black_holes)
    new.mass = new.mass * 3
    new.inclination = new.inclination * 3
    assert_same(new, make(particle, mass=3e8 * Msun, inclination=30 * deg))
    assert_same(black_holes, make(particle))


class TestExplicitValues:
    """Tests of derived properties which are given explicitly."""

    def test_cosine_inclination(self):
        """The cosine of the inclination can be given instead."""
        params = {k: v for k, v in START.items() if k != "inclination"}
        black_hole = BlackHole(cosine_inclination=0.5, **params)
        assert black_hole.cosine_inclination == 0.5
        np.testing.assert_allclose(black_hole.inclination.to_value("deg"), 60)
        with pytest.raises(InconsistentArguments, match="cosine_inclination"):
            BlackHole(cosine_inclination=0.5, inclination=3 * deg, **params)

    @pytest.mark.parametrize("particle", [False, True])
    def test_dropped_when_the_source_is_set(self, particle):
        """An explicit value is used until what determines it is set."""
        black_holes = make(particle)
        black_holes.torus_fraction = 0.3
        black_holes.cosine_inclination = 0.2
        black_holes.mass = black_holes.mass * 2
        assert black_holes.torus_fraction == 0.3
        assert black_holes.cosine_inclination == 0.2
        black_holes.theta_torus = 45 * deg
        black_holes.inclination = np.full(2, 60.0) * deg
        assert black_holes.torus_fraction == 0.5
        np.testing.assert_allclose(black_holes.cosine_inclination, 0.5)

    def test_passed_to_the_constructor(self):
        """Values passed to the constructor aren't discarded."""
        assert make(False, torus_fraction=0.3).torus_fraction == 0.3
        luminosities = np.array([1e11, 2e11]) * Lsun
        black_holes = BlackHoles(
            masses=np.full(2, 1e8) * Msun,
            bolometric_luminosities=luminosities,
        )
        np.testing.assert_allclose(
            black_holes.bolometric_luminosity.to_value("Lsun"), [1e11, 2e11]
        )

    def test_printing_keeps_values_derived(self):
        """Printing a black hole doesn't change it."""
        black_hole = make(False)
        before = set(vars(black_hole))
        assert "Black" in str(black_hole)
        assert set(vars(black_hole)) == before


class TestRandomSightlines:
    """Tests of the random path of each black hole's disc emission."""

    def test_one_draw_per_black_hole(self):
        """Each black hole has its own sightline, in the right proportions."""
        np.random.seed(1)
        nbh = 20000
        black_holes = BlackHoles(
            masses=np.full(nbh, 1e8) * Msun,
            covering_fraction_blr=0.3,
            covering_fraction_nlr=0.2,
        )
        paths = {
            path: getattr(black_holes, f"random_transmission_fraction_{path}")
            for path in ("blr", "nlr", "escape")
        }
        np.testing.assert_array_equal(sum(paths.values()), np.ones(nbh))
        for path, expected in (("blr", 0.3), ("nlr", 0.2), ("escape", 0.5)):
            np.testing.assert_allclose(paths[path].mean(), expected, atol=0.02)

    def test_fractions_which_sum_to_one(self):
        """Rounding in the covering fractions doesn't raise an error."""
        black_hole = make(
            False, covering_fraction_blr=0.9, covering_fraction_nlr=0.1
        )
        assert black_hole.random_transmission_fraction_escape == 0


def test_defaults_are_not_shared():
    """Editing a default in place doesn't change other black holes."""
    for name in (
        "theta_torus",
        "hydrogen_density_blr",
        "hydrogen_density_nlr",
        "velocity_dispersion_blr",
        "velocity_dispersion_nlr",
    ):
        for particle in (False, True):
            first = getattr(make(particle), name)
            default = first.value.copy()
            first *= 3
            np.testing.assert_allclose(
                getattr(make(particle), name).value, default
            )
    np.testing.assert_allclose(
        make(False).velocity_dispersion_blr.to_value(km / s), 2000
    )


def test_log_values_follow_the_mass():
    """A logged property isn't stored on the black hole."""
    black_hole = make(False)
    assert get_param("log10masses", None, None, black_hole) == 8
    black_hole.mass = 1e9 * Msun
    assert get_param("log10masses", None, None, black_hole) == 9


def test_galaxy_clears_component_weights(test_grid):
    """Clearing a galaxy's weights clears those of its components."""
    stars = Stars(
        initial_masses=np.ones(3) * Msun,
        ages=np.full(3, 1e7) * yr,
        metallicities=np.full(3, 0.01),
    )
    galaxy = Galaxy(stars=stars, black_holes=make(True))
    for component in (galaxy.stars, galaxy.black_holes):
        component._grid_weights["cic"]["test"] = np.ones(3)
    galaxy.clear_weights()
    for component in (galaxy.stars, galaxy.black_holes):
        assert component._grid_weights == {"cic": {}, "ngp": {}}


def test_column_density(grids):
    """The BLR's column density has a default and can be set."""
    _, blr_grid = grids
    assert "column_densities" in blr_grid.axes
    spectra = {}
    for where, black_hole, fixed in (
        ("default", make(False), {}),
        ("23", make(False, column_density_blr=23.0), {}),
        ("22", make(False, column_density_blr=22.0), {}),
        ("22 on the model", make(False), {"column_density_blr": 22.0}),
    ):
        model = UnifiedAGN(
            *grids, torus_emission_model=Greybody(1000 * K, 1.5), **fixed
        )
        black_hole.get_spectra(model)
        spectra[where] = black_hole.spectra["blr"].lnu.ndview
    np.testing.assert_allclose(spectra["default"], spectra["23"])
    np.testing.assert_allclose(spectra["22 on the model"], spectra["22"])
    assert not np.allclose(spectra["22"], spectra["23"], atol=0)
