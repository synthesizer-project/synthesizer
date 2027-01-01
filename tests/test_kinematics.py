"""Tests of the broadening and velocity shifts applied by emission models."""

import numpy as np
import pytest
from unyt import Hz, K, Msun, angstrom, c, cm, deg, erg, km, s, yr

from synthesizer.emission_models import (
    BlackHoleEmissionModel,
    IncidentEmission,
    UnifiedAGN,
)
from synthesizer.emission_models.generators.dust import Greybody
from synthesizer.emission_models.transformers import (
    DopplerBroadening,
    ThermalBroadening,
)
from synthesizer.emissions import LineCollection, Sed
from synthesizer.exceptions import InconsistentArguments
from synthesizer.grid import Grid
from synthesizer.parametric import BlackHole
from synthesizer.particle import BlackHoles, Stars

LINES = ["H 1 6562.80A", "H 1 4861.32A"]


@pytest.fixture(scope="module")
def grids():
    """Get the narrow and broad line region grids."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


@pytest.fixture(scope="module")
def cut_grid():
    """Get a stellar grid which ends where there is still emission."""
    return Grid("test_grid.hdf5", lam_lims=(1000 * angstrom, 10000 * angstrom))


def make_black_holes(nbh):
    """Make particle black holes which all differ."""
    return BlackHoles(
        masses=np.linspace(1e7, 1e8, nbh) * Msun,
        accretion_rates=np.linspace(0.1, 0.4, nbh) * Msun / yr,
        inclinations=np.linspace(5, 70, nbh) * deg,
        metallicities=np.full(nbh, 0.01),
    )


def unified(grids, broadened, **kwargs):
    """Make a UnifiedAGN model with or without broadened line regions."""
    if broadened:
        kwargs["velocity_dispersion_blr"] = 2000 * km / s
        kwargs["velocity_dispersion_nlr"] = 500 * km / s
    return UnifiedAGN(
        *grids, torus_emission_model=Greybody(1000 * K, 1.5), **kwargs
    )


class TestBroadening:
    """Tests of broadened spectra and lines."""

    @pytest.mark.parametrize("nbh", [1, 3, 4, 7])
    def test_per_particle(self, grids, nbh):
        """Any number of black holes can be broadened."""
        model = unified(grids, True, per_particle=True)
        black_holes = make_black_holes(nbh)
        black_holes.get_spectra(model)
        spectra = black_holes.particle_spectra["blr"]
        assert spectra.lnu.shape[0] == nbh
        assert spectra._lnu.flags.c_contiguous
        np.testing.assert_allclose(
            spectra.lnu.sum(axis=0), black_holes.spectra["blr"].lnu, rtol=1e-5
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_contiguous(self, dtype):
        """Broadened spectra keep their precision and order."""
        lam = np.linspace(1000, 2000, 200) * angstrom
        sed = Sed(lam, np.ones((6, 200), dtype=dtype) * erg / s / Hz)
        broadened = sed.doppler_broaden(300 * km / s)
        assert broadened._lnu.flags.c_contiguous
        assert broadened._lnu.dtype == dtype

    @pytest.mark.parametrize("per_sed", [False, True])
    @pytest.mark.parametrize("limits", [(4000, 6000), (10, 1e7)])
    def test_centred(self, limits, per_sed):
        """Broadening a feature doesn't move it."""
        lam = np.geomspace(*limits, 20000)
        lnu = np.exp(-0.5 * ((lam - 5000) / 50) ** 2)
        sed = Sed(lam * angstrom, np.tile(lnu, (2, 1)) * erg / s / Hz)
        sigma = 1000 * km / s
        if per_sed:
            sigma = np.full(2, 1000) * km / s
        broadened = sed.doppler_broaden(sigma)

        def centre(lnu):
            """Get the centre of the feature in velocity."""
            velocity = np.log(lam / 5000) * c.to_value(km / s)
            return np.sum(lnu * velocity) / np.sum(lnu)

        for row in broadened.lnu.value:
            assert abs(centre(row) - centre(lnu)) < 0.1

    @pytest.mark.parametrize("per_particle", [False, True])
    def test_lines_unchanged(self, grids, per_particle):
        """Broadening doesn't change the luminosities of lines."""
        results = []
        for broadened in (True, False):
            model = unified(grids, broadened, per_particle=per_particle)
            black_holes = make_black_holes(5)
            black_holes.get_spectra(model)
            black_holes.get_lines(LINES, model)
            results.append(black_holes.lines)
        for label in ("nlr", "blr", "intrinsic"):
            np.testing.assert_allclose(
                results[0][label].luminosity, results[1][label].luminosity
            )
            np.testing.assert_allclose(
                results[0][label].continuum, results[1][label].continuum
            )

    @pytest.mark.parametrize("cls", [DopplerBroadening, ThermalBroadening])
    def test_lines_copied(self, cls):
        """The lines are a copy, so scaling them leaves the originals."""
        lines = LineCollection(
            line_ids=LINES,
            lam=np.array([6562.8, 4861.32]) * angstrom,
            lum=np.ones(2) * erg / s,
            cont=np.ones(2) * erg / s / Hz,
        )
        result = cls()._transform(lines, None, None, None, None)
        result.scale(3.0, inplace=True)
        np.testing.assert_allclose(lines.luminosity.to_value(erg / s), 1)
        np.testing.assert_allclose(result.luminosity.to_value(erg / s), 3)


class TestVelocityShift:
    """Tests of velocity shifted spectra."""

    @pytest.mark.parametrize("method", ["cic", "ngp"])
    @pytest.mark.parametrize("velocity", [-3000, -100, 0, 100, 3000])
    def test_grid_ends(self, cut_grid, velocity, method):
        """There is no false emission at the ends of the wavelengths."""
        stars = Stars(
            initial_masses=np.full(1, 1e6) * Msun,
            ages=np.full(1, 1e7) * yr,
            metallicities=np.full(1, 0.01),
            velocities=np.array([[0.0, 0.0, velocity]]) * km / s,
        )
        rest, shifted = (
            stars.get_spectra(
                IncidentEmission(cut_grid, label=str(shift), vel_shift=shift),
                grid_assignment_method=method,
            ).lnu.value
            for shift in (False, True)
        )

        # Compare with the spectrum shifted by interpolation
        lam = cut_grid.lam.value
        factor = 1 + velocity / c.to_value(km / s)
        ratio = shifted / np.interp(lam / factor, lam, rest)

        # Nothing is known about what should shift in from outside the grid,
        # but that can only be missing emission
        assert np.all(ratio > -1e-6)
        assert np.all(ratio < 1.02)
        known = (lam / factor >= lam[1]) & (lam / factor <= lam[-2])
        np.testing.assert_allclose(ratio[known], 1, rtol=0.02)

    @pytest.mark.parametrize("per_particle", [False, True])
    def test_parametric(self, grids, per_particle):
        """A parametric black hole has no velocity to shift by."""
        black_hole = BlackHole(
            mass=1e8 * Msun,
            accretion_rate_eddington=0.1,
            inclination=30 * deg,
            metallicity=0.01,
        )
        model = BlackHoleEmissionModel(
            label="disc",
            grid=grids[0],
            extract="incident",
            ionisation_parameter=0.01,
            hydrogen_density=1e4 / cm**3,
            per_particle=per_particle,
            vel_shift=True,
        )
        with pytest.raises(InconsistentArguments, match="parametric Black"):
            black_hole.get_spectra(model)
