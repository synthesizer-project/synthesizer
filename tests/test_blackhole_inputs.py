"""Tests that unusual black hole inputs are either handled or rejected."""

import warnings

import numpy as np
import pytest
from synthesizer.extensions.integrated_spectra import compute_integrated_sed
from unyt import (
    K,
    Lsun,
    Mpc,
    Msun,
    cm,
    deg,
    kpc,
    rad,
    unyt_array,
    unyt_quantity,
    yr,
)

from synthesizer.emission_models import BlackHoleEmissionModel, UnifiedAGN
from synthesizer.emission_models.generators.dust import Greybody
from synthesizer.exceptions import InconsistentArguments
from synthesizer.grid import Grid
from synthesizer.parametric import BlackHole
from synthesizer.particle import BlackHoles


@pytest.fixture(scope="module")
def grids():
    """Get the narrow and broad line region grids."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


def make(nbh=3, dtype=np.float64, **kwargs):
    """Make particle black holes which all differ."""
    # Multiplying by a unit can change the precision in older versions of unyt
    steps = np.arange(1, nbh + 1)
    params = {
        "masses": unyt_array((steps * 1e7).astype(dtype), Msun),
        "accretion_rates": unyt_array((steps * 0.05).astype(dtype), Msun / yr),
        "inclinations": unyt_array((steps * 15).astype(dtype), deg),
        "metallicities": (steps * 0.003).astype(dtype),
    }
    params.update(kwargs)
    return BlackHoles(**{k: v for k, v in params.items() if v is not None})


def unified(grids, **kwargs):
    """Make a UnifiedAGN model."""
    return UnifiedAGN(
        *grids, torus_emission_model=Greybody(1000 * K, 1.5), **kwargs
    )


def incident(grids, **kwargs):
    """Make a model which extracts the incident emission."""
    return BlackHoleEmissionModel(
        label="disc",
        grid=grids[0],
        extract="incident",
        ionisation_parameter=0.01,
        hydrogen_density=1e4 / cm**3,
        **kwargs,
    )


class TestFixedWeights:
    """Tests of a bolometric luminosity fixed on a model."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("per_particle", [False, True])
    @pytest.mark.parametrize(
        "luminosity",
        [1e12, 1e12 * Lsun, (1e12 * Lsun).to("erg/s"), np.full(3, 1e12)],
        ids=["plain", "Lsun", "erg/s", "array"],
    )
    def test_same_as_emitter(self, grids, luminosity, per_particle, dtype):
        """Fixing it is the same as scaling each black hole's emission."""
        if np.size(luminosity) == 3:
            luminosity = luminosity.astype(dtype)
        black_holes = make(dtype=dtype)
        black_holes.get_spectra(incident(grids, per_particle=True))
        expected = (
            black_holes.particle_spectra["disc"].lnu
            * (1e12 / black_holes.bolometric_luminosity.to_value("Lsun"))[
                :, None
            ]
        )

        fixed = make(dtype=dtype)
        fixed.get_spectra(
            incident(
                grids,
                bolometric_luminosity=luminosity,
                per_particle=per_particle,
            )
        )
        if per_particle:
            result = fixed.particle_spectra["disc"].lnu
        else:
            result = fixed.spectra["disc"].lnu
            expected = expected.sum(axis=0)
        np.testing.assert_allclose(result.value, expected.value, rtol=1e-4)

    def test_wrong_length(self, grids):
        """A weight per particle needs the right number of values."""
        with pytest.raises(InconsistentArguments, match="bolometric_lum"):
            make().get_spectra(
                incident(grids, bolometric_luminosity=np.ones(2) * Lsun)
            )

    def test_emitter_unchanged(self, grids):
        """The model's value isn't converted in place."""
        luminosity = (1e12 * Lsun).to("erg/s")
        make().get_spectra(incident(grids, bolometric_luminosity=luminosity))
        assert str(luminosity.units) == "erg/s"


class TestWrongLength:
    """Tests of property arrays which don't fit the number of particles."""

    @pytest.mark.parametrize("nvalues", [2, 4])
    def test_black_holes(self, grids, nvalues):
        """Too few or too many values are rejected."""
        black_holes = make(metallicities=np.full(nvalues, 0.01))
        with pytest.raises(InconsistentArguments, match="metallicities has"):
            black_holes.get_spectra(unified(grids))

    @pytest.mark.parametrize("short", ["ages", "mass"])
    def test_extension(self, short):
        """The extension itself doesn't read past the end of an array."""
        sizes = {"ages": 5, "mass": 5, short: 2}
        with pytest.raises(IndexError, match=f"'{short}' has 2 entries"):
            compute_integrated_sed(
                np.ones((3, 4)),
                (np.arange(3.0),),
                (np.ones(sizes["ages"]),),
                np.ones(sizes["mass"]),
                np.array([3, 4], dtype=np.int32),
                1,
                5,
                4,
                "cic",
                1,
                None,
                None,
                None,
                np.float64,
                ("ages", "mass"),
            )


class TestParametricMask:
    """Tests of BlackHole.get_mask."""

    def make(self):
        """Make a parametric black hole at 30 degrees."""
        return BlackHole(
            mass=1e8 * Msun, accretion_rate_eddington=0.1, inclination=30 * deg
        )

    def test_units(self):
        """Any units can be used for the threshold."""
        for thresh in (45 * deg, 0.785 * rad):
            assert np.all(self.make().get_mask("inclination", thresh, "<"))
            assert not np.any(self.make().get_mask("inclination", thresh, ">"))

    def test_alias(self):
        """The threshold can name another attribute."""
        black_hole = self.make()
        assert not np.any(
            black_hole.get_mask("inclination", "theta_torus", "<")
        )

    def test_missing_units(self):
        """A threshold without units is ambiguous, as it is for particles."""
        with pytest.raises(InconsistentArguments, match="has units"):
            self.make().get_mask("inclination", 45, "<")
        with pytest.raises(InconsistentArguments, match="not have units"):
            self.make().get_mask("accretion_rate_eddington", 1 * deg, "<")


def test_random_inclination_isotropic():
    """The cosine of a random inclination is uniform between 0 and 1."""
    black_holes = make(20000)
    black_holes.calculate_random_inclination()
    cosine = np.sort(black_holes.cosine_inclination)
    uniform = (np.arange(cosine.size) + 0.5) / cosine.size
    assert np.max(np.abs(cosine - uniform)) < 0.02


@pytest.mark.parametrize("particle", [False, True])
def test_single_float32(grids, particle):
    """A single float32 black hole gives the float64 result."""
    results = []
    for dtype in (np.float32, np.float64):
        if particle:
            black_hole = make(1, dtype)
        else:
            black_hole = BlackHole(
                mass=unyt_quantity(dtype(1e8), Msun),
                accretion_rate_eddington=dtype(0.1),
                inclination=unyt_quantity(dtype(20), deg),
                metallicity=dtype(0.01),
            )
        results.append(black_hole.get_spectra(unified(grids)).lnu.value)

    # The smallest values can underflow in float32
    np.testing.assert_allclose(*results, rtol=1e-3, atol=1e-3)


class TestSplit:
    """Tests of BlackHoles.split."""

    @pytest.mark.parametrize(
        "accretion",
        [
            {},
            {
                "accretion_rates": None,
                "accretion_rates_eddington": np.linspace(0.1, 0.4, 4),
            },
            {
                "accretion_rates": None,
                "bolometric_luminosities": np.linspace(1, 4, 4) * 1e11 * Lsun,
            },
        ],
        ids=["rate", "eddington", "luminosity"],
    )
    @pytest.mark.parametrize("transmission", ["fractions", "random"])
    def test_same_emission(self, grids, accretion, transmission):
        """The children have the same emission as the black holes."""
        black_holes = make(
            4,
            epsilons=np.linspace(0.05, 0.2, 4),
            spins=np.linspace(0, 0.9, 4),
            covering_fraction_blr=np.linspace(0.1, 0.4, 4),
            covering_fraction_nlr=np.linspace(0.4, 0.1, 4),
            **accretion,
        )
        model = unified(
            grids,
            **(
                {"disc_transmission": "random", "per_particle": True}
                if transmission == "random"
                else {"per_particle": True}
            ),
        )
        children = black_holes.split(3)
        assert [child.nbh for child in children] == [3, 1]
        for name in (
            "mass",
            "accretion_rate",
            "accretion_rate_eddington",
            "bolometric_luminosity",
            "eddington_ratio",
            "blue_bump_temperature",
            "epsilon",
            "spin",
            "metallicity",
            "inclination",
        ):
            np.testing.assert_allclose(
                np.concatenate([getattr(c, name) for c in children]),
                getattr(black_holes, name),
                err_msg=name,
            )

        black_holes.get_spectra(model)
        for child in children:
            child.get_spectra(model)
        np.testing.assert_allclose(
            np.concatenate(
                [c.particle_spectra[model.label].lnu for c in children]
            ),
            black_holes.particle_spectra[model.label].lnu,
        )

    def test_explicit_values(self):
        """Values set in place of calculated ones are kept."""
        temperatures = np.linspace(1e5, 4e5, 4) * K
        black_holes = make(4, blue_bump_temperature=temperatures)
        black_holes.cosine_inclination = np.linspace(0.1, 0.4, 4)
        child = black_holes.split(2)[1]
        np.testing.assert_allclose(child.cosine_inclination, [0.3, 0.4])
        np.testing.assert_allclose(
            child.blue_bump_temperature.to_value("K"), [3e5, 4e5]
        )

    def test_centre(self):
        """The centre isn't mistaken for one value per particle."""
        black_holes = make(
            3, coordinates=np.ones((3, 3)) * Mpc, centre=np.ones(3) * Mpc
        )
        for child in black_holes.split(2):
            np.testing.assert_allclose(child.centre.to_value(kpc), 1000)


class TestNaN:
    """Tests of NaN properties."""

    def test_warns(self, grids):
        """A NaN can't be placed on the grid, so there's a warning."""
        metallicities = np.array([0.01, np.nan, 0.01])
        with pytest.warns(RuntimeWarning, match="1 of the 3 values"):
            make(metallicities=metallicities).get_spectra(incident(grids))

    def test_masked(self, grids):
        """There's no warning about black holes which aren't used."""
        black_holes = make(metallicities=np.array([0.01, np.nan, 0.01]))
        model = incident(
            grids, mask_attr="masses", mask_op="!=", mask_thresh=2e7 * Msun
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*NaN.*")
            black_holes.get_spectra(model)
