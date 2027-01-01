"""Tests that parameters given to the AGN emission models are used."""

import copy

import numpy as np
import pytest
from unyt import K, Msun, cm, deg, m

from synthesizer.emission_models import (
    AGNIntrinsicEmission,
    BlackHoleEmissionModel,
    BLRTransmittedEmission,
    DiscEmission,
    DiscEscapedEmission,
    DiscTransmittedEmission,
    NLRTransmittedEmission,
    UnifiedAGN,
)
from synthesizer.emission_models.generators.dust import Greybody
from synthesizer.emission_models.utils import get_param
from synthesizer.exceptions import InconsistentArguments, MissingAttribute
from synthesizer.grid import Grid
from synthesizer.parametric import BlackHole
from synthesizer.particle import BlackHoles

GAS = {"ionisation_parameter": 0.01, "hydrogen_density": 1e4 / cm**3}
REGION_GAS = {
    "ionisation_parameter_nlr": 0.01,
    "ionisation_parameter_blr": 0.1,
    "hydrogen_density_nlr": 1e4 / cm**3,
    "hydrogen_density_blr": 1e9 / cm**3,
}


@pytest.fixture(scope="module")
def grids():
    """Get the narrow and broad line region grids."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


def make_black_hole(**kwargs):
    """Make a black hole, overriding any of its default parameters."""
    params = {
        "mass": 1e8 * Msun,
        "accretion_rate_eddington": 0.1,
        "inclination": 10 * deg,
        "metallicity": 0.01,
    }
    return BlackHole(**{**params, **kwargs})


def make_unified(grids, **kwargs):
    """Make a UnifiedAGN model."""
    return UnifiedAGN(
        *grids, torus_emission_model=Greybody(1000 * K, 1.5), **kwargs
    )


def make_intrinsic(grids, **kwargs):
    """Make an AGNIntrinsicEmission model."""
    return AGNIntrinsicEmission(*grids, Greybody(1000 * K, 1.5), **kwargs)


def get_lnu(model, black_hole=None, label=None):
    """Get the spectra of a model (or one of its children)."""
    if black_hole is None:
        black_hole = make_black_hole()
    black_hole.get_spectra(model)
    lnu = black_hole.spectra[label or model.label].lnu.ndview
    assert np.any(lnu > 0)
    return lnu


def log_density_axis(grid):
    """Copy a grid, changing its hydrogen density axis to a logged one."""
    grid = copy.deepcopy(grid)
    axis = "hydrogen_densities"
    grid._extract_axes[grid._extract_axes.index(axis)] = f"log10{axis}"
    grid._extract_axes_values[f"log10{axis}"] = np.log10(
        grid._extract_axes_values.pop(axis)
    )
    return grid


class TestUnifiedAGNParameters:
    """Tests of parameters given to UnifiedAGN."""

    @pytest.mark.parametrize("density_unit", [cm**-3, m**-3])
    def test_logged_density_axis(self, grids, density_unit):
        """A density with units works on a grid with a logged density axis."""
        # The grids' own densities, where linear and log interpolation agree
        densities = {
            f"hydrogen_density_{region}": (
                grid.hydrogen_densities[-1].to(density_unit)
            )
            for region, grid in zip(("nlr", "blr"), grids)
        }
        logged = [log_density_axis(grid) for grid in grids]
        np.testing.assert_allclose(
            get_lnu(make_unified(logged), make_black_hole(**densities)),
            get_lnu(make_unified(grids), make_black_hole(**densities)),
            rtol=1e-6,
        )

    @pytest.mark.parametrize(
        ("param", "value"),
        [
            ("hydrogen_density_blr", 1e10 / cm**3),
            ("hydrogen_density_nlr", 1e3 / cm**3),
            ("ionisation_parameter_blr", 0.02),
            ("ionisation_parameter_nlr", 0.05),
            ("covering_fraction_blr", 0.5),
            ("covering_fraction_nlr", 0.4),
            ("torus_fraction", 0.5),
        ],
    )
    def test_same_on_model_and_black_hole(self, grids, param, value):
        """A parameter does the same on the model and the black hole."""
        black_hole = make_black_hole()
        if param == "torus_fraction":
            black_hole.torus_fraction = value
        else:
            black_hole = make_black_hole(**{param: value})

        for label in ("intrinsic", "disc_averaged"):
            np.testing.assert_allclose(
                get_lnu(make_unified(grids, **{param: value}), label=label),
                get_lnu(make_unified(grids), black_hole, label=label),
                err_msg=label,
            )

    def test_covering_fractions_of_several_black_holes(self, grids):
        """A covering fraction on the model joins those per black hole."""
        params = {
            "masses": np.array([1e8, 3e8]) * Msun,
            "accretion_rates_eddington": np.full(2, 0.1),
            "inclinations": np.zeros(2) * deg,
            "metallicities": np.full(2, 0.01),
        }
        nlr = np.array([0.1, 0.3])
        on_model = BlackHoles(
            covering_fraction_blr=np.full(2, 0.2),
            covering_fraction_nlr=nlr,
            **params,
        )
        on_black_holes = BlackHoles(
            covering_fraction_blr=np.full(2, 0.5),
            covering_fraction_nlr=nlr,
            **params,
        )
        on_model.get_spectra(
            make_unified(grids, covering_fraction_blr=0.5, per_particle=True)
        )
        on_black_holes.get_spectra(make_unified(grids, per_particle=True))
        np.testing.assert_allclose(
            on_model.particle_spectra["intrinsic"].lnu.ndview,
            on_black_holes.particle_spectra["intrinsic"].lnu.ndview,
        )

    def test_random_transmission_needs_black_hole_fractions(self, grids):
        """Random sightlines are drawn from the black hole's fractions."""
        with pytest.raises(InconsistentArguments, match="random"):
            make_unified(
                grids, disc_transmission="random", covering_fraction_blr=0.5
            )


class TestSimpleModelParameters:
    """Tests of parameters given to the simple AGN models."""

    @pytest.mark.parametrize(
        ("model", "region"),
        [(NLRTransmittedEmission, 0), (BLRTransmittedEmission, 1)],
    )
    def test_transmitted_covering_fraction(self, grids, model, region):
        """The transmitted emission scales with the covering fraction."""
        low, high = (
            get_lnu(model(grids[region], covering_fraction=frac, **GAS))
            for frac in (0.1, 0.9)
        )
        np.testing.assert_allclose(high, 9 * low)

    @pytest.mark.parametrize(
        "make_model",
        [
            lambda grids, **kw: DiscEscapedEmission(grids[0], **kw),
            lambda grids, **kw: DiscTransmittedEmission(*grids, **kw),
            lambda grids, **kw: DiscEmission(*grids, **kw),
            make_intrinsic,
        ],
    )
    def test_covering_fractions_from_black_hole(self, grids, make_model):
        """Covering fractions left out are read from the black hole."""
        fractions = {
            "covering_fraction_nlr": 0.3,
            "covering_fraction_blr": 0.2,
        }
        np.testing.assert_allclose(
            get_lnu(make_model(grids, **GAS), make_black_hole(**fractions)),
            get_lnu(make_model(grids, **GAS, **fractions)),
        )

    def test_intrinsic_includes_line_regions(self, grids):
        """The intrinsic emission has lines from both line regions."""
        black_hole = make_black_hole()
        model = make_intrinsic(grids, **REGION_GAS)
        total = get_lnu(model, black_hole)
        parts = ("disc", "nlr", "blr", "torus")
        np.testing.assert_allclose(
            total,
            sum(black_hole.spectra[part].lnu.ndview for part in parts),
        )

        # The regions match those of UnifiedAGN, which has the same gas
        unified = make_black_hole()
        unified.get_spectra(make_unified(grids))
        for region in ("nlr", "blr"):
            np.testing.assert_allclose(
                black_hole.spectra[region].lnu.ndview,
                unified.spectra[region].lnu.ndview,
            )

        black_hole.get_lines(["H 1 6562.80A"], model)
        assert np.all(black_hole.lines["intrinsic"].luminosity > 0)

    @pytest.mark.parametrize("region", ["nlr", "blr"])
    def test_gas_of_each_region(self, grids, region):
        """Changing the gas of one line region leaves the other alone."""
        changed = {**REGION_GAS, f"ionisation_parameter_{region}": 0.05}
        first, second = make_black_hole(), make_black_hole()
        first.get_spectra(make_intrinsic(grids, **REGION_GAS))
        second.get_spectra(make_intrinsic(grids, **changed))
        for label in ("nlr", "blr"):
            same = np.allclose(
                first.spectra[label].lnu.ndview,
                second.spectra[label].lnu.ndview,
                atol=0,
            )
            assert same == (label != region)

    @pytest.mark.parametrize(
        "make_model",
        [
            lambda grids, **kw: NLRTransmittedEmission(grids[0], **kw),
            lambda grids, **kw: DiscEscapedEmission(grids[0], **kw),
            lambda grids, **kw: DiscTransmittedEmission(*grids, **kw),
            lambda grids, **kw: DiscEmission(*grids, **kw),
            make_intrinsic,
        ],
    )
    def test_scale_by_applied_once(self, grids, make_model):
        """scale_by only scales the model itself, not its children too."""
        black_hole = make_black_hole()
        np.testing.assert_allclose(
            get_lnu(make_model(grids, scale_by="torus_fraction", **GAS)),
            black_hole.torus_fraction * get_lnu(make_model(grids, **GAS)),
        )


class TestParameterAliases:
    """Tests of fixed parameters which name another parameter."""

    def _make_model(self, grids, **kwargs):
        """Make a model which fixes some parameters."""
        return BlackHoleEmissionModel(
            grid=grids[0], label="test", extract="incident", **kwargs
        )

    def test_alias_prefers_the_model(self, grids):
        """An alias finds a value on the model before the emitter's."""
        black_hole = make_black_hole(ionisation_parameter_nlr=0.03)
        alias = {"ionisation_parameter": "ionisation_parameter_nlr"}
        for fixed, expected in (
            ({}, 0.03),
            ({"ionisation_parameter_nlr": 0.05}, 0.05),
        ):
            model = self._make_model(grids, **alias, **fixed)
            value = get_param("ionisation_parameters", model, None, black_hole)
            assert value == expected

    def test_own_name_reads_the_emitter(self, grids):
        """A parameter fixed to its own name uses the emitter's value."""
        model = self._make_model(grids, tau_v="tau_v")
        black_hole = make_black_hole(tau_v=0.7)
        assert get_param("tau_v", model, None, black_hole) == 0.7

    def test_cycle_raises(self, grids):
        """Parameters which name each other raise an error."""
        model = self._make_model(grids, first="second", second="first")
        with pytest.raises(MissingAttribute, match="Cyclic"):
            get_param("first", model, None, make_black_hole())
