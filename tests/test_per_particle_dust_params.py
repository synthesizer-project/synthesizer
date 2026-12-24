"""Tests for dust parameters holding one value per particle.

Tests cover:
- dust curve parameters holding one value per particle
- dust emission generator parameters holding one value per particle
- the per particle helpers in synthesizer.emission_models.utils
"""

import numpy as np
import pytest
from unyt import Hz, K, Msun, Myr, angstrom, um

from synthesizer import exceptions
from synthesizer.emission_models import PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000, PowerLaw
from synthesizer.emission_models.generators.dust.blackbody import Blackbody
from synthesizer.emission_models.generators.dust.casey12 import Casey12
from synthesizer.emission_models.generators.dust.greybody import Greybody
from synthesizer.emission_models.utils import (
    check_per_particle_params,
    get_per_particle_params,
)
from synthesizer.particle import Stars

LINE_IDS = ["H 1 6562.80A", "H 1 4861.32A", "O 3 5006.84A"]

MASSES = np.array([1.0, 2.0, 0.5, 3.0, 1.5]) * 1e6 * Msun
AGES = np.array([3.0, 20.0, 150.0, 800.0, 3000.0]) * Myr
METALLICITIES = np.array([0.002, 0.008, 0.014, 0.004, 0.02])


def _select(params, index):
    """Get every particle's values, or one particle's.

    Args:
        params (dict):
            One value per particle of each parameter.
        index (int):
            The particle (all of them if None).

    Returns:
        dict:
            The values.
    """
    if index is None:
        return params
    return {key: value[index] for key, value in params.items()}


def _stars(params, index=None):
    """Make particle stars, or one of them on its own.

    Args:
        params (dict):
            One value per particle of each emitter parameter.
        index (int):
            The particle to make on its own, with its own (single) value of
            each parameter (all of them if None).

    Returns:
        Stars:
            The particles.
    """
    # (Copied, since Stars converts its inputs' units in place, which would
    # leave a converted view of these arrays inconsistent with its base)
    part = slice(None) if index is None else slice(index, index + 1)
    return Stars(
        MASSES[part].copy(),
        AGES[part].copy(),
        METALLICITIES[part].copy(),
        **_select(params, index),
    )


def _compare(make_model, params, lines=True):
    """Check per particle emission against each particle on its own.

    Args:
        make_model (callable):
            Makes the emission model for every particle (None) or for the
            particle with the given index.
        params (dict):
            One value per particle of each emitter parameter.
        lines (bool):
            Whether to compare the lines too.
    """
    # (Lines from dust emission need the emitter's spectra first)
    stars = _stars(params)
    model = make_model(None)
    model.set_per_particle(True)
    stars.get_spectra(model)
    if lines:
        stars.get_lines(LINE_IDS, model)
    for i in range(MASSES.size):
        alone = _stars(params, i)
        alone_model = make_model(i)
        spectra = alone.get_spectra(alone_model)
        np.testing.assert_allclose(
            stars.particle_spectra[model.label].lnu.ndview[i],
            spectra.lnu.ndview,
            rtol=1e-12,
            atol=0,
        )
        if lines:
            got = stars.particle_lines[model.label]
            expected = alone.get_lines(LINE_IDS, alone_model)
            np.testing.assert_allclose(
                got.luminosity.ndview[i],
                expected.luminosity.ndview,
                rtol=1e-12,
            )
            np.testing.assert_allclose(
                got.continuum.ndview[i], expected.continuum.ndview, rtol=1e-12
            )


class TestPerParticleDustCurves:
    """Tests for dust curve parameters with one value per particle."""

    PARAMS = {
        "tau_v": np.array([0.1, 0.5, 1.2, 0.8, 0.5]),
        "slope": np.array([-0.4, 0.2, 0.6, 0.0, 0.2]),
        "ampl": np.array([0.0, 1.0, 3.0, 2.0, 1.0]),
    }

    def test_calzetti(self, test_grid):
        """Calzetti2000 with its own slope and bump for each particle.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        _compare(
            lambda index: PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(slope="slope", ampl="ampl"),
            ),
            self.PARAMS,
        )

    def test_shared_tau_v(self, test_grid):
        """A curve parameter can vary while tau_v is shared.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        _compare(
            lambda index: PacmanEmission(
                test_grid, tau_v=0.7, dust_curve=PowerLaw(slope="slope")
            ),
            {"slope": np.array([-1.3, -0.7, -1.0, -0.5, -0.7])},
        )

    def test_transmission_rows(self):
        """get_transmission gives one row per particle.

        Each row must be the curve evaluated with that particle's values.
        """
        curve = Calzetti2000()
        lam = np.linspace(1000, 10000, 50) * angstrom
        transmission = curve.get_transmission(
            self.PARAMS["tau_v"],
            lam,
            slope=self.PARAMS["slope"],
            ampl=self.PARAMS["ampl"],
        )
        assert transmission.shape == (5, 50)
        for i in range(5):
            np.testing.assert_allclose(
                transmission[i],
                Calzetti2000(
                    slope=self.PARAMS["slope"][i], ampl=self.PARAMS["ampl"][i]
                ).get_transmission(self.PARAMS["tau_v"][i], lam),
                rtol=1e-14,
            )

    def test_each_distinct_curve_once(self, monkeypatch):
        """The curve is evaluated once per distinct set of values.

        Args:
            monkeypatch (MonkeyPatch):
                The pytest monkeypatch fixture.
        """
        lam = np.linspace(1000, 10000, 20) * angstrom
        slopes = np.random.default_rng(1).choice([-0.3, 0.0, 0.4], 200)
        calls = []
        get_tau = Calzetti2000.get_tau

        def counted(curve, lam):
            calls.append(curve.slope)
            return get_tau(curve, lam)

        monkeypatch.setattr(Calzetti2000, "get_tau", counted)
        curves = Calzetti2000().get_extinction_curve(lam, slope=slopes)
        assert len(calls) == 3
        assert curves.shape == (200, 20)
        for slope in (-0.3, 0.0, 0.4):
            np.testing.assert_array_equal(
                curves[slopes == slope],
                np.broadcast_to(
                    get_tau(Calzetti2000(slope=slope), lam),
                    ((slopes == slope).sum(), 20),
                ),
            )

    def test_needs_one_spectrum_per_value(self, test_grid):
        """Per-particle curve parameters need one spectrum per particle.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = _stars({})
        stars.tau_v = 0.5
        spectra = stars.get_spectra(PacmanEmission(test_grid))
        lines = stars.get_lines(LINE_IDS, PacmanEmission(test_grid))
        slopes = np.array([0.1, 0.2])
        for emission in (spectra, lines):
            with pytest.raises(
                exceptions.InconsistentArguments,
                match="'slope' hold 2 values .* isn't per particle",
            ):
                emission.apply_attenuation(0.5, Calzetti2000(), slope=slopes)

        # Several spectra, but not one per value
        model = PacmanEmission(test_grid)
        model.set_per_particle(True)
        stars.get_spectra(model)
        with pytest.raises(
            exceptions.InconsistentArguments, match="has 5 particles"
        ):
            stars.particle_spectra[model.label].apply_attenuation(
                0.5, Calzetti2000(), slope=slopes
            )


class TestPerParticleDustEmission:
    """Tests for dust emission parameters with one value per particle."""

    PARAMS = {
        "tau_v": np.array([0.1, 0.5, 1.2, 0.8, 0.5]),
        "temperature": np.array([25.0, 40.0, 60.0, 33.0, 40.0]) * K,
        "emissivity": np.array([1.2, 1.5, 2.0, 1.8, 1.5]),
        "alpha": np.array([1.5, 2.0, 2.5, 1.8, 2.0]),
    }

    @pytest.mark.parametrize(
        "make_generator",
        [
            # Values read off the emitter
            lambda values: Greybody(),
            lambda values: Blackbody(),
            lambda values: Casey12(),
            # Values set on the generator
            lambda values: Greybody(temperature=40 * K, emissivity=1.5),
            lambda values: Greybody(
                temperature=values["temperature"],
                emissivity=values["emissivity"],
                optically_thin=False,
            ),
        ],
        ids=[
            "greybody",
            "blackbody",
            "casey12",
            "greybody-shared",
            "greybody-thick-on-generator",
        ],
    )
    def test_energy_balance(self, test_grid, make_generator):
        """Each particle gets its own dust emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
            make_generator (callable):
                Makes the dust emission generator from the values of every
                particle or of one.
        """
        _compare(
            lambda index: PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                dust_emission=make_generator(_select(self.PARAMS, index)),
            ),
            self.PARAMS,
        )

    @pytest.mark.parametrize("cmb", [False, True], ids=["", "cmb"])
    @pytest.mark.parametrize(
        "make_generator",
        [
            lambda v, cmb: Blackbody(
                temperature=v["temperature"], do_cmb_heating=cmb
            ),
            lambda v, cmb: Greybody(
                temperature=v["temperature"],
                emissivity=v["emissivity"],
                do_cmb_heating=cmb,
            ),
            lambda v, cmb: Greybody(
                temperature=v["temperature"],
                emissivity=v["emissivity"],
                optically_thin=False,
                do_cmb_heating=cmb,
            ),
            lambda v, cmb: Casey12(
                temperature=v["temperature"],
                emissivity=v["emissivity"],
                alpha=v["alpha"],
                do_cmb_heating=cmb,
            ),
        ],
        ids=["blackbody", "greybody", "greybody-thick", "casey12"],
    )
    def test_standalone(self, make_generator, cmb):
        """Without a model, arrays of values give one spectrum each.

        Args:
            make_generator (callable):
                Makes the generator from the values and the CMB flag.
            cmb (bool):
                Whether to apply CMB heating.
        """
        lam = np.logspace(0.5, 3.5, 300) * um
        spectra = make_generator(self.PARAMS, cmb).get_spectra(
            lam, redshift=6.0
        )
        assert spectra.lnu.shape == (5, lam.size)
        for i in range(5):
            alone = make_generator(_select(self.PARAMS, i), cmb)
            np.testing.assert_allclose(
                spectra.lnu.ndview[i],
                alone.get_spectra(lam, redshift=6.0).lnu.ndview,
                rtol=1e-12,
            )

    def test_needs_per_particle_model(self, test_grid):
        """Per-particle values need a per-particle model, one per particle.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """

        def model(per_particle):
            model = PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                dust_emission=Greybody(emissivity=1.5),
            )
            model.set_per_particle(per_particle)
            return model

        # An integrated model scales by one luminosity, for spectra and lines
        # (whose spectra come from a per-particle model here)
        stars = _stars({"temperature": self.PARAMS["temperature"]})
        stars.tau_v = 0.5
        with pytest.raises(
            exceptions.InconsistentArguments, match="isn't per particle"
        ):
            stars.get_spectra(model(False))
        stars.get_spectra(model(True))
        with pytest.raises(
            exceptions.InconsistentArguments, match="isn't per particle"
        ):
            stars.get_lines(LINE_IDS, model(False))

        # One value per particle
        stars = _stars({})
        stars.tau_v = 0.5
        stars.temperature = self.PARAMS["temperature"][:3]
        with pytest.raises(
            exceptions.InconsistentArguments, match="has 5 particles"
        ):
            stars.get_spectra(model(True))

        # Without a model every value gets a row (unscaled)
        generator = Greybody(
            temperature=self.PARAMS["temperature"], emissivity=1.5
        )
        rows = generator._get_normalised_emission(
            generator._extract_params(None, None),
            np.logspace(11, 13, 20) * Hz,
            0.0,
        )
        assert rows.shape == (5, 20)


class TestPerParticleHelpers:
    """Tests for get_per_particle_params and check_per_particle_params."""

    def test_per_particle_params(self):
        """Only arrays of several values hold one value per particle."""
        params = {"a": 1.0, "b": np.array([1.0, 2.0]), "c": "alias"}
        assert list(get_per_particle_params(params)) == ["b"]
        assert get_per_particle_params({"a": np.array([3.0])}) == {}
        with pytest.raises(exceptions.InconsistentArguments):
            get_per_particle_params({"a": np.ones(2), "b": np.ones(3)})

    def test_check(self):
        """Values per particle must match what they apply to."""
        params = {"a": 1.0, "b": np.array([1.0, 2.0])}
        assert list(check_per_particle_params(params, 2, "it")) == ["b"]
        assert check_per_particle_params({"a": 1.0}, None, "it") == {}
        with pytest.raises(
            exceptions.InconsistentArguments, match="it isn't per particle"
        ):
            check_per_particle_params(params, None, "it")
        with pytest.raises(
            exceptions.InconsistentArguments, match="it has 3 particles"
        ):
            check_per_particle_params(params, 3, "it")
