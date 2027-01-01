"""Tests of the dust emission, templates and masks used by emission models."""

import copy

import numpy as np
import pytest
from unyt import Hz, K, Lsun, Msun, angstrom, cm, deg, erg, s, yr

from synthesizer.emission_models import (
    BimodalPacmanEmission,
    BlackHoleEmissionModel,
    PacmanEmission,
    TemplateEmission,
    UnifiedAGN,
)
from synthesizer.emission_models.attenuation import PowerLaw
from synthesizer.emission_models.generators.dust import (
    Blackbody,
    Casey12,
    Greybody,
)
from synthesizer.exceptions import InconsistentArguments
from synthesizer.grid import Grid, Template
from synthesizer.parametric import BlackHole
from synthesizer.particle import BlackHoles, Stars

LINES = ["H 1 6562.80A", "H 1 4861.32A"]


@pytest.fixture(scope="module")
def grids():
    """Get the narrow and broad line region grids."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


@pytest.fixture
def template(grids):
    """Get a flat template."""
    lam = grids[0].lam.copy()
    return Template(lam, np.ones(lam.size) * erg / s / Hz)


def make_black_holes(nbh=3, **kwargs):
    """Make particle black holes which all differ."""
    return BlackHoles(
        masses=np.arange(1, nbh + 1) * 1e7 * Msun,
        accretion_rates=np.linspace(0.1, 0.4, nbh) * Msun / yr,
        inclinations=np.full(nbh, 20.0) * deg,
        metallicities=np.full(nbh, 0.01),
        **kwargs,
    )


def make_stars():
    """Make young and old particle stars."""
    return Stars(
        initial_masses=np.full(4, 1e7) * Msun,
        ages=np.array([1e6, 5e6, 1e8, 1e9]) * yr,
        metallicities=np.full(4, 0.01),
        redshift=1.0,
    )


def dusty_agn(grids, dust, **kwargs):
    """Make a UnifiedAGN model with diffuse dust."""
    return UnifiedAGN(
        *grids,
        torus_emission_model=Greybody(1000 * K, 1.5),
        diffuse_dust_curve=PowerLaw(slope=-1),
        diffuse_dust_emission_model=dust,
        tau_v=1.0,
        **kwargs,
    )


def disc(grids, **kwargs):
    """Make a model which extracts the incident emission of the disc."""
    return BlackHoleEmissionModel(
        label="disc",
        grid=grids[0],
        extract="incident",
        ionisation_parameter=0.01,
        hydrogen_density=1e4 / cm**3,
        **kwargs,
    )


def luminosity(emitter, label):
    """Get a bolometric luminosity without units."""
    return emitter.spectra[label].bolometric_luminosity.to_value("Lsun")


class TestCMBHeating:
    """Tests of CMB heating within an emission model."""

    @pytest.mark.parametrize(
        "generator",
        [
            lambda cmb: Blackbody(20 * K, do_cmb_heating=cmb),
            lambda cmb: Greybody(20 * K, 1.5, do_cmb_heating=cmb),
            lambda cmb: Casey12(20 * K, 1.5, 2.0, do_cmb_heating=cmb),
        ],
        ids=["blackbody", "greybody", "casey12"],
    )
    @pytest.mark.parametrize("per_particle", [False, True])
    def test_uses_redshift(self, grids, generator, per_particle):
        """The heating is that at the redshift of the emitter."""
        label = "diffuse_dust_emission"
        spectra = []
        for cmb in (False, True):
            black_holes = make_black_holes(redshift=10)
            black_holes.get_spectra(
                dusty_agn(grids, generator(cmb), per_particle=per_particle)
            )
            spectra.append(black_holes.spectra[label].lnu.value)

        # Compare with the generator on its own
        lam = grids[0].lam
        cold = generator(False).get_spectra(lam).lnu.value
        hot = generator(True).get_spectra(lam, redshift=10).lnu.value
        peak = np.argmax(hot)
        np.testing.assert_allclose(
            spectra[1][peak] / spectra[0][peak], hot[peak] / cold[peak], 1e-4
        )
        assert hot[peak] > 2 * cold[peak]

    def test_redshift_per_particle(self, grids):
        """Each black hole can have its own redshift."""
        label = "diffuse_dust_emission"
        dust = Greybody(20 * K, 1.5, do_cmb_heating=True)
        model = dusty_agn(grids, dust, per_particle=True)
        black_holes = make_black_holes(redshift=np.array([0.5, 5.0, 10.0]))
        black_holes.get_spectra(model)
        for ind, redshift in enumerate((0.5, 5.0, 10.0)):
            single = make_black_holes(redshift=redshift)
            single.get_spectra(model)
            np.testing.assert_allclose(
                black_holes.particle_spectra[label].lnu[ind],
                single.particle_spectra[label].lnu[ind],
            )

    def test_missing_redshift(self, grids):
        """There has to be a redshift to heat the dust."""
        dust = Greybody(20 * K, 1.5, do_cmb_heating=True)
        with pytest.raises(InconsistentArguments, match="needs a redshift"):
            make_black_holes().get_spectra(dusty_agn(grids, dust))


class TestSharedGenerators:
    """Tests of using one dust emission generator in several models."""

    def test_agn_and_stars(self, grids, test_grid):
        """The models don't change each other."""
        label = "diffuse_dust_emission"
        results = []
        for shared in (True, False):
            dust = Greybody(30 * K, 1.5)
            other = dust if shared else copy.copy(dust)
            agn = dusty_agn(grids, dust)
            stellar = PacmanEmission(test_grid, tau_v=0.5, dust_emission=other)
            black_holes, stars = make_black_holes(), make_stars()
            black_holes.get_spectra(agn)
            stars.get_spectra(
                PacmanEmission(
                    test_grid,
                    tau_v=0.5,
                    dust_emission=other,
                    stellar_dust=True,
                )
            )
            assert "attenuated" in stellar._models
            results.append(
                (
                    luminosity(black_holes, label),
                    luminosity(stars, "dust_emission"),
                )
            )
            assert not dust.is_energy_balance
        np.testing.assert_allclose(*results)

    def test_torus_and_diffuse_dust(self, grids):
        """One generator can be both the torus and the diffuse dust."""
        results = []
        for shared in (True, False):
            dust = Greybody(100 * K, 1.5)
            model = UnifiedAGN(
                *grids,
                torus_emission_model=dust,
                diffuse_dust_curve=PowerLaw(slope=-1),
                diffuse_dust_emission_model=(
                    dust if shared else copy.copy(dust)
                ),
                tau_v=1.0,
            )
            black_holes = make_black_holes()
            black_holes.get_spectra(model)
            results.append(
                [
                    luminosity(black_holes, label)
                    for label in ("torus", "diffuse_dust_emission")
                ]
            )
        np.testing.assert_allclose(*results)

    def test_birth_cloud_and_ism(self, test_grid):
        """One generator can be both the birth cloud and ISM dust."""
        results = []
        for shared in (True, False):
            dust = Greybody(30 * K, 1.5)
            model = BimodalPacmanEmission(
                test_grid,
                tau_v_ism=0.5,
                tau_v_birth=0.7,
                dust_emission_ism=dust,
                dust_emission_birth=dust if shared else copy.copy(dust),
                stellar_dust=True,
            )
            stars = make_stars()
            stars.get_spectra(model)
            results.append(luminosity(stars, "dust_emission"))
        np.testing.assert_allclose(*results)


class TestTemplates:
    """Tests of templates with several black holes."""

    def test_integrated(self, grids, template):
        """An integrated template is summed and can be combined."""
        black_holes = make_black_holes()
        model = BlackHoleEmissionModel(
            label="total",
            combine=(TemplateEmission(template, "blackhole"), disc(grids)),
        )
        black_holes.get_spectra(model)
        black_holes.get_lines(LINES, model)
        assert black_holes.spectra["template"].shape == (grids[0].nlam,)
        np.testing.assert_allclose(
            luminosity(black_holes, "template"),
            black_holes.bolometric_luminosity.to_value("Lsun").sum(),
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            black_holes.spectra["total"].lnu,
            black_holes.spectra["template"].lnu
            + black_holes.spectra["disc"].lnu,
        )
        assert black_holes.lines["total"].shape == (2,)

    @pytest.mark.parametrize("per_particle", [False, True])
    @pytest.mark.parametrize(
        "fixed", [1e12, 1e12 * Lsun, (1e12 * Lsun).to("erg/s")]
    )
    def test_fixed_luminosity(self, template, fixed, per_particle):
        """A luminosity fixed on the model applies to each black hole."""
        black_holes = make_black_holes()
        black_holes.get_spectra(
            TemplateEmission(
                template,
                "blackhole",
                bolometric_luminosity=fixed,
                per_particle=per_particle,
            )
        )
        np.testing.assert_allclose(
            luminosity(black_holes, "template"), 3e12, rtol=1e-5
        )

    @pytest.mark.parametrize("per_particle", [False, True])
    def test_mask(self, template, per_particle):
        """Masked out black holes don't emit."""
        black_holes = make_black_holes()
        black_holes.get_spectra(
            TemplateEmission(
                template,
                "blackhole",
                mask_attr="masses",
                mask_op=">",
                mask_thresh=1.5e7 * Msun,
                per_particle=per_particle,
            )
        )
        np.testing.assert_allclose(
            luminosity(black_holes, "template"),
            black_holes.bolometric_luminosity.to_value("Lsun")[1:].sum(),
            rtol=1e-5,
        )

    def test_wrong_length(self, template):
        """There must be one luminosity or one for each black hole."""
        model = TemplateEmission(
            template, "blackhole", bolometric_luminosity=np.ones(2) * Lsun
        )
        with pytest.raises(InconsistentArguments, match="has 2 values"):
            make_black_holes().get_spectra(model)

    def test_parametric(self, template):
        """A parametric black hole can use a template."""
        black_hole = BlackHole(mass=1e8 * Msun, accretion_rate_eddington=0.1)
        black_hole.get_spectra(TemplateEmission(template, "blackhole"))
        assert black_hole.spectra["template"].lnu.ndim == 1
        np.testing.assert_allclose(
            luminosity(black_hole, "template"),
            black_hole.bolometric_luminosity.to_value("Lsun"),
            rtol=1e-5,
        )


class TestTransformationMasks:
    """Tests of masks on models which transform an emission."""

    MASK = {
        "mask_attr": "masses",
        "mask_op": ">",
        "mask_thresh": 1.5e7 * Msun,
    }

    def attenuate(self, model, **kwargs):
        """Make a model which attenuates another."""
        return BlackHoleEmissionModel(
            label="attenuated",
            apply_to=model,
            dust_curve=PowerLaw(slope=-1),
            tau_v=1.0,
            **kwargs,
        )

    def test_partial_mask(self, grids):
        """Part of an integrated emission can't be attenuated."""
        model = self.attenuate(disc(grids), **self.MASK)
        with pytest.raises(InconsistentArguments, match="only selects part"):
            make_black_holes().get_spectra(model)

    def test_per_particle(self, grids):
        """Each particle's emission can be attenuated separately."""
        black_holes = make_black_holes()
        black_holes.get_spectra(
            self.attenuate(
                disc(grids, per_particle=True),
                per_particle=True,
                **self.MASK,
            )
        )
        same = np.isclose(
            black_holes.particle_spectra["attenuated"].bolometric_luminosity,
            black_holes.particle_spectra["disc"].bolometric_luminosity,
        )
        np.testing.assert_array_equal(same, [True, False, False])

    def test_same_mask(self, grids):
        """The mask is allowed if the emission was extracted with it."""
        results = []
        for mask in (self.MASK, {}):
            black_holes = make_black_holes()
            black_holes.get_spectra(
                self.attenuate(disc(grids, **self.MASK), **mask)
            )
            results.append(luminosity(black_holes, "attenuated"))
        np.testing.assert_allclose(*results)

    def test_all_or_nothing(self, grids):
        """A mask which selects everything or nothing can be applied."""
        black_holes = make_black_holes()
        results = {}
        for thresh in (1e6, 1e9):
            mask = {**self.MASK, "mask_thresh": thresh * Msun}
            black_holes.get_spectra(self.attenuate(disc(grids), **mask))
            results[thresh] = luminosity(black_holes, "attenuated")
        intrinsic = luminosity(black_holes, "disc")
        assert results[1e6] < 0.9 * intrinsic
        np.testing.assert_allclose(results[1e9], intrinsic)
        assert black_holes.spectra["attenuated"].lam[0] > 0 * angstrom
