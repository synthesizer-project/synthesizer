"""Test suite for the UnifiedAGN emission model."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from unyt import K, Mpc, Msun, deg, km, s, yr

from synthesizer.emission_models.agn.unified_agn import UnifiedAGN
from synthesizer.emission_models.base_model import BlackHoleEmissionModel
from synthesizer.emission_models.generators.dust.greybody import Greybody
from synthesizer.emission_models.transformers.broadening import (
    DopplerBroadening,
)
from synthesizer.emission_models.transformers.dust_attenuation import PowerLaw
from synthesizer.emission_models.utils import get_param
from synthesizer.exceptions import (
    InconsistentArguments,
    InconsistentParameter,
)
from synthesizer.grid import Grid
from synthesizer.particle.blackholes import BlackHoles


def make_black_holes(
    covering_fraction_blr,
    covering_fraction_nlr,
):
    """Create a black hole population with controlled covering fractions."""
    nblackholes = len(np.atleast_1d(covering_fraction_blr))
    return BlackHoles(
        masses=np.ones(nblackholes) * 1e6 * Msun,
        accretion_rates=np.ones(nblackholes) * Msun / yr,
        inclinations=np.zeros(nblackholes) * deg,
        coordinates=np.zeros((nblackholes, 3)) * Mpc,
        covering_fraction_blr=covering_fraction_blr,
        covering_fraction_nlr=covering_fraction_nlr,
    )


def make_unified_agn(
    test_grid,
    disc_transmission="weighted_combination",
    variant="intrinsic",
    **model_kwargs,
):
    """Create a UnifiedAGN model for testing."""
    kwargs = {}
    if variant in {"attenuated", "total"}:
        kwargs["diffuse_dust_curve"] = PowerLaw(slope=-1)
    if variant == "total":
        kwargs["diffuse_dust_emission_model"] = Greybody(
            temperature=10**4 * K,
            emissivity=2,
        )

    return UnifiedAGN(
        nlr_grid=test_grid,
        blr_grid=test_grid,
        torus_emission_model=Greybody(temperature=10**4 * K, emissivity=2),
        disc_transmission=disc_transmission,
        **kwargs,
        **model_kwargs,
    )


def get_intrinsic_model(model):
    """Return the intrinsic UnifiedAGN model carrying transmission branches."""
    return model.intrinsic if hasattr(model, "intrinsic") else model


def make_no_weight_bh_grid(tmp_path: Path):
    """Write a minimal BH-compatible grid with WeightVariable='None'."""
    grid_path = tmp_path / "bh_no_weight_grid.hdf5"

    with h5py.File(grid_path, "w") as hdf:
        hdf.attrs["axes"] = np.array(
            ["mass", "accretion_rate"],
            dtype=object,
        )
        hdf.attrs["WeightVariable"] = "None"

        axes = hdf.create_group("axes")

        mass = axes.create_dataset(
            "mass",
            data=np.array([1.0e6, 2.0e6, 3.0e6]),
        )
        mass.attrs["Units"] = "Msun"
        mass.attrs["log_on_read"] = False

        accretion_rate = axes.create_dataset(
            "accretion_rate",
            data=np.array([0.5, 1.0, 2.0]),
        )
        accretion_rate.attrs["Units"] = "Msun/yr"
        accretion_rate.attrs["log_on_read"] = False

        spectra = hdf.create_group("spectra")
        wavelength = spectra.create_dataset(
            "wavelength",
            data=np.array([1000.0, 1500.0, 2000.0]),
        )
        wavelength.attrs["Units"] = "angstrom"

        spectra.create_dataset("incident", data=np.ones((3, 3, 3)))
        spectra.create_dataset(
            "transmitted",
            data=np.full((3, 3, 3), 0.5),
        )
        spectra.create_dataset(
            "nebular",
            data=np.full((3, 3, 3), 0.25),
        )
        spectra.create_dataset(
            "nebular_continuum",
            data=np.full((3, 3, 3), 0.1),
        )

    return Grid(grid_path.name, grid_dir=grid_path.parent, ignore_lines=True)


class TestUnifiedAGN:
    """Test suite for UnifiedAGN transmission behavior."""

    @pytest.mark.parametrize(
        ("variant", "expected_label"),
        [
            ("intrinsic", "intrinsic"),
            ("attenuated", "attenuated"),
            ("total", "total"),
        ],
    )
    def test_default_disc_transmission_is_weighted_combination(
        self,
        test_grid,
        variant,
        expected_label,
    ):
        """Test the default disc transmission branch."""
        model = make_unified_agn(test_grid, variant=variant)

        assert model.label == expected_label
        assert model["disc_transmitted"].combine[0].label == (
            "disc_transmitted_weighted_combination"
        )

    @pytest.mark.parametrize("variant", ["intrinsic", "attenuated", "total"])
    def test_weighted_combination_uses_transmission_fraction_attrs(
        self,
        test_grid,
        variant,
    ):
        """Test weighted transmission uses deterministic emitter attrs."""
        black_holes = make_black_holes(
            covering_fraction_blr=np.array([0.2, 0.3]),
            covering_fraction_nlr=np.array([0.1, 0.4]),
        )
        model = make_unified_agn(test_grid, variant=variant)

        assert model["disc_escaped"].transformer._required_params == (
            "transmission_fraction_escape",
        )
        assert model["disc_transmitted_nlr"].transformer._required_params == (
            "transmission_fraction_nlr",
        )
        assert model["disc_transmitted_blr"].transformer._required_params == (
            "transmission_fraction_blr",
        )

        escape = get_param(
            "transmission_fraction_escape",
            model["disc_escaped"],
            None,
            black_holes,
        )
        nlr = get_param(
            "transmission_fraction_nlr",
            model["disc_transmitted_nlr"],
            None,
            black_holes,
        )
        blr = get_param(
            "transmission_fraction_blr",
            model["disc_transmitted_blr"],
            None,
            black_holes,
        )

        np.testing.assert_allclose(escape, [0.7, 0.3])
        np.testing.assert_allclose(nlr, [0.1, 0.4])
        np.testing.assert_allclose(blr, [0.2, 0.3])

    @pytest.mark.parametrize("variant", ["intrinsic", "attenuated", "total"])
    def test_random_disc_transmission_uses_random_fraction_attrs(
        self,
        test_grid,
        variant,
    ):
        """Test random transmission resolves the random one-hot attrs."""
        np.random.seed(0)
        black_holes = make_black_holes(
            covering_fraction_blr=np.array([0.2, 0.3, 0.0]),
            covering_fraction_nlr=np.array([0.1, 0.4, 0.5]),
        )
        model = make_unified_agn(
            test_grid,
            disc_transmission="random",
            variant=variant,
        )
        intrinsic_model = get_intrinsic_model(model)

        assert (
            intrinsic_model.disc_escaped.fixed_parameters[
                "transmission_fraction_escape"
            ]
            == "random_transmission_fraction_escape"
        )
        assert (
            intrinsic_model.disc_transmitted_nlr.fixed_parameters[
                "transmission_fraction_nlr"
            ]
            == "random_transmission_fraction_nlr"
        )
        assert (
            intrinsic_model.disc_transmitted_blr.fixed_parameters[
                "transmission_fraction_blr"
            ]
            == "random_transmission_fraction_blr"
        )

        escape = get_param(
            "transmission_fraction_escape",
            intrinsic_model.disc_escaped,
            None,
            black_holes,
        )
        nlr = get_param(
            "transmission_fraction_nlr",
            intrinsic_model.disc_transmitted_nlr,
            None,
            black_holes,
        )
        blr = get_param(
            "transmission_fraction_blr",
            intrinsic_model.disc_transmitted_blr,
            None,
            black_holes,
        )

        np.testing.assert_allclose(
            escape,
            black_holes.random_transmission_fraction_escape,
        )
        np.testing.assert_allclose(
            nlr,
            black_holes.random_transmission_fraction_nlr,
        )
        np.testing.assert_allclose(
            blr,
            black_holes.random_transmission_fraction_blr,
        )

    @pytest.mark.parametrize(
        ("disc_transmission", "expected"),
        [
            ("none", (1.0, 0.0, 0.0)),
            ("escaped", (1.0, 0.0, 0.0)),
            ("nlr", (0.0, 1.0, 0.0)),
            ("blr", (0.0, 0.0, 1.0)),
        ],
    )
    @pytest.mark.parametrize("variant", ["intrinsic", "attenuated", "total"])
    def test_forced_disc_transmission_modes(
        self,
        test_grid,
        disc_transmission,
        expected,
        variant,
    ):
        """Test forced transmission modes use fixed scalars."""
        black_holes = make_black_holes(
            covering_fraction_blr=np.array([0.2]),
            covering_fraction_nlr=np.array([0.1]),
        )
        model = make_unified_agn(
            test_grid,
            disc_transmission=disc_transmission,
            variant=variant,
        )
        intrinsic_model = get_intrinsic_model(model)

        assert (
            intrinsic_model.disc_escaped.fixed_parameters[
                "transmission_fraction_escape"
            ]
            == expected[0]
        )
        assert (
            intrinsic_model.disc_transmitted_nlr.fixed_parameters[
                "transmission_fraction_nlr"
            ]
            == expected[1]
        )
        assert (
            intrinsic_model.disc_transmitted_blr.fixed_parameters[
                "transmission_fraction_blr"
            ]
            == expected[2]
        )

        escape = get_param(
            "transmission_fraction_escape",
            intrinsic_model.disc_escaped,
            None,
            black_holes,
        )
        nlr = get_param(
            "transmission_fraction_nlr",
            intrinsic_model.disc_transmitted_nlr,
            None,
            black_holes,
        )
        blr = get_param(
            "transmission_fraction_blr",
            intrinsic_model.disc_transmitted_blr,
            None,
            black_holes,
        )

        assert escape == expected[0]
        assert nlr == expected[1]
        assert blr == expected[2]

    @pytest.mark.parametrize("variant", ["intrinsic", "attenuated", "total"])
    def test_covering_fraction_edge_case_sum_to_unity(
        self, test_grid, variant
    ):
        """Test full covering leaves no deterministic escape fraction."""
        black_holes = make_black_holes(
            covering_fraction_blr=np.array([0.25]),
            covering_fraction_nlr=np.array([0.75]),
        )
        model = make_unified_agn(test_grid, variant=variant)

        escape = get_param(
            "transmission_fraction_escape",
            model["disc_escaped"],
            None,
            black_holes,
        )
        nlr = get_param(
            "transmission_fraction_nlr",
            model["disc_transmitted_nlr"],
            None,
            black_holes,
        )
        blr = get_param(
            "transmission_fraction_blr",
            model["disc_transmitted_blr"],
            None,
            black_holes,
        )

        assert escape == 0.0
        assert nlr == 0.75
        assert blr == 0.25

    @pytest.mark.parametrize("variant", ["intrinsic", "attenuated", "total"])
    def test_line_regions_are_unbroadened_by_default(
        self,
        test_grid,
        variant,
    ):
        """Test BLR/NLR labels are unchanged without velocity dispersions."""
        model = get_intrinsic_model(
            make_unified_agn(test_grid, variant=variant)
        )

        assert model.nlr.label == "nlr"
        assert model.blr.label == "blr"
        assert model.nlr.transformer._required_params == (
            "covering_fraction_nlr",
        )
        assert model.blr.transformer._required_params == (
            "covering_fraction_blr",
        )

    @pytest.mark.parametrize("variant", ["intrinsic", "attenuated", "total"])
    def test_line_regions_are_broadened_when_velocity_dispersion_is_set(
        self,
        test_grid,
        variant,
    ):
        """Test velocity dispersions add final BLR/NLR broadening models."""
        model = get_intrinsic_model(
            make_unified_agn(
                test_grid,
                variant=variant,
                velocity_dispersion_blr=2000.0 * km / s,
                velocity_dispersion_nlr=500.0 * km / s,
            )
        )

        assert model.nlr.label == "nlr"
        assert model.blr.label == "blr"
        assert model.nlr._apply_to_label == "unbroadened_nlr"
        assert model.blr._apply_to_label == "unbroadened_blr"
        assert isinstance(model.nlr.transformer, DopplerBroadening)
        assert isinstance(model.blr.transformer, DopplerBroadening)
        assert model.nlr.fixed_parameters["velocity_dispersion_nlr"] == (
            500.0 * km / s
        )
        assert model.blr.fixed_parameters["velocity_dispersion_blr"] == (
            2000.0 * km / s
        )

    def test_invalid_disc_transmission_raises(self, test_grid):
        """Test invalid transmission options are rejected."""
        with pytest.raises(InconsistentParameter):
            make_unified_agn(test_grid, disc_transmission="definitely_wrong")

    def test_spectra_generation_with_string_none_weight_var(
        self,
        tmp_path,
    ):
        """BH extraction should work when grid metadata stores 'None'."""
        no_weight_grid = make_no_weight_bh_grid(tmp_path)
        black_holes = make_black_holes(
            covering_fraction_blr=np.array([0.2, 0.3]),
            covering_fraction_nlr=np.array([0.1, 0.4]),
        )
        model = BlackHoleEmissionModel(
            grid=no_weight_grid,
            label="disc_incident_isotropic",
            extract="incident",
            cosine_inclination=0.5,
            hydrogen_density="hydrogen_density_blr",
            ionisation_parameter="ionisation_parameter_blr",
        )

        assert no_weight_grid._weight_var is None

        spectra = black_holes.get_spectra(model)

        assert spectra is not None
        assert model.label in black_holes.spectra
        assert black_holes.spectra[model.label].shape[-1] == len(model.lam)


class TestScaleBy:
    """Tests for the scaling of the torus by the torus fraction."""

    LINE_IDS = ("H 1 6562.80A", "O 3 5006.84A")

    @pytest.fixture(scope="class")
    def agn_grids(self):
        """Get the narrow and broad line region grids."""
        return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")

    def _get_torus(self, agn_grids, theta_torus, per_particle):
        """Get the torus emission of three otherwise identical black holes.

        Args:
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
            theta_torus (float/list of float):
                The torus angle of each black hole in degrees.
            per_particle (bool):
                Whether to get the emission of each black hole.

        Returns:
            list of tuple:
                The emission of each black hole (None unless per particle)
                and their sum, for the spectra and then the line continua.
        """
        black_holes = BlackHoles(
            masses=np.full(3, 1e8) * Msun,
            accretion_rates_eddington=np.full(3, 0.1),
            inclinations=np.zeros(3) * deg,
            metallicities=np.full(3, 0.01),
            theta_torus=np.array(theta_torus) * deg,
        )
        model = UnifiedAGN(
            *agn_grids,
            torus_emission_model=Greybody(temperature=1000 * K, emissivity=2),
        )
        model.set_per_particle(per_particle)
        black_holes.get_spectra(model)
        black_holes.get_lines(self.LINE_IDS, model)
        spectra, lines = (
            black_holes.particle_spectra,
            black_holes.particle_lines,
        )
        return [
            (
                spectra["torus"].lnu.ndview if per_particle else None,
                black_holes.spectra["torus"].lnu.ndview,
            ),
            (
                lines["torus"].continuum.ndview if per_particle else None,
                black_holes.lines["torus"].continuum.ndview,
            ),
        ]

    @pytest.mark.parametrize("per_particle", [True, False])
    def test_shared_scaling(self, agn_grids, per_particle):
        """Spectra and lines are both scaled by the torus fraction."""
        narrow = self._get_torus(agn_grids, 9.0, per_particle)
        wide = self._get_torus(agn_grids, 18.0, per_particle)
        for (_, first), (_, second) in zip(narrow, wide):
            assert np.any(first > 0)
            np.testing.assert_allclose(second, 2 * first)

    def test_scaling_per_black_hole(self, agn_grids):
        """Each black hole's torus is scaled by its own torus fraction."""
        same = self._get_torus(agn_grids, [9.0, 9.0, 9.0], True)
        different = self._get_torus(agn_grids, [9.0, 18.0, 27.0], True)
        for (first, _), (second, summed) in zip(same, different):
            assert np.any(first > 0)
            for i in range(3):
                np.testing.assert_allclose(second[i], (i + 1) * first[i])
            np.testing.assert_allclose(second.sum(axis=0), summed)

    def _get_nebular(self, agn_grids, scale_by, per_particle):
        """Get the nebular emission of two black holes.

        Args:
            agn_grids (tuple of Grid):
                The narrow and broad line region grids.
            scale_by (str/None):
                The attribute to scale the emission by.
            per_particle (bool):
                Whether to get the emission of each black hole.

        Returns:
            tuple:
                The black holes and a function which gets their lines.
        """
        black_holes = BlackHoles(
            masses=np.array([1e8, 3e8]) * Msun,
            accretion_rates_eddington=np.full(2, 0.1),
            inclinations=np.zeros(2) * deg,
            metallicities=np.full(2, 0.01),
            theta_torus=np.array([9.0, 18.0]) * deg,
        )
        model = BlackHoleEmissionModel(
            label="nebular",
            grid=agn_grids[0],
            extract="nebular",
            hydrogen_density="hydrogen_density_nlr",
            ionisation_parameter="ionisation_parameter_nlr",
            scale_by=scale_by,
            per_particle=per_particle,
        )
        return black_holes, lambda: black_holes.get_lines(self.LINE_IDS, model)

    @pytest.mark.parametrize("scale_by", ["torus_fraction", "mass"])
    def test_line_luminosities(self, agn_grids, scale_by):
        """Line luminosities are scaled too, including by a Quantity."""
        unscaled, get_unscaled = self._get_nebular(agn_grids, None, True)
        scaled, get_scaled = self._get_nebular(agn_grids, scale_by, True)
        get_unscaled()
        get_scaled()
        factor = {
            "torus_fraction": np.array([0.1, 0.2]),
            "mass": scaled.mass.ndview,
        }[scale_by]
        for attr in ("luminosity", "continuum"):
            before = getattr(unscaled.particle_lines["nebular"], attr).ndview
            after = getattr(scaled.particle_lines["nebular"], attr).ndview
            assert np.all(before > 0)
            np.testing.assert_allclose(after, before * factor[:, np.newaxis])
            np.testing.assert_allclose(
                getattr(scaled.lines["nebular"], attr).ndview,
                after.sum(axis=0),
            )

    def test_integrated_line_luminosities(self, agn_grids):
        """Integrated lines are scaled by a single value (in any shape)."""
        unscaled, get_unscaled = self._get_nebular(agn_grids, None, False)
        get_unscaled()
        for value in (0.3, np.array([0.3])):
            scaled, get_scaled = self._get_nebular(agn_grids, "factor", False)
            scaled.factor = value
            get_scaled()
            for attr in ("luminosity", "continuum"):
                np.testing.assert_allclose(
                    getattr(scaled.lines["nebular"], attr).ndview,
                    0.3 * getattr(unscaled.lines["nebular"], attr).ndview,
                )

    def test_integrated_lines_need_one_value(self, agn_grids):
        """A value per black hole isn't mistaken for one per line."""
        _, get_lines = self._get_nebular(agn_grids, "torus_fraction", False)
        assert len(self.LINE_IDS) == 2
        with pytest.raises(InconsistentArguments, match="per particle"):
            get_lines()
