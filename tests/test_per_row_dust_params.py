"""Tests for dust parameters holding one value per particle.

Tests cover:
- dust curve parameters holding one value per particle
- dust emission generator parameters holding one value per particle,
  and generator parameters given as aliases
- the per row helpers in synthesizer.emission_models.utils
"""

import numpy as np
import pytest
from unyt import K, Msun, Myr, angstrom

from synthesizer import exceptions
from synthesizer.emission_models import PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000, PowerLaw
from synthesizer.emission_models.generators.dust.blackbody import Blackbody
from synthesizer.emission_models.generators.dust.casey12 import Casey12
from synthesizer.emission_models.generators.dust.greybody import Greybody
from synthesizer.emission_models.utils import evaluate_per_row, get_row_params
from synthesizer.particle import Stars

LINE_IDS = ["H 1 6562.80A", "H 1 4861.32A", "O 3 5006.84A"]

MASSES = np.array([1.0, 2.0, 0.5, 3.0, 1.5]) * 1e6 * Msun
AGES = np.array([3.0, 20.0, 150.0, 800.0, 3000.0]) * Myr
METALLICITIES = np.array([0.002, 0.008, 0.014, 0.004, 0.02])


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
    if index is None:
        return Stars(MASSES, AGES, METALLICITIES, **params)
    part = slice(index, index + 1)
    return Stars(
        MASSES[part],
        AGES[part],
        METALLICITIES[part],
        **{key: value[index] for key, value in params.items()},
    )


def _compare(make_model, params, lines=True):
    """Check per particle emission against each particle on its own.

    Args:
        make_model (callable):
            Makes the emission model.
        params (dict):
            One value per particle of each emitter parameter.
        lines (bool):
            Whether to compare the lines too.
    """
    # (Lines from dust emission need the emitter's spectra first)
    stars = _stars(params)
    model = make_model()
    model.set_per_particle(True)
    stars.get_spectra(model)
    if lines:
        stars.get_lines(LINE_IDS, model)
    for i in range(MASSES.size):
        alone = _stars(params, i)
        alone_model = make_model()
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
            lambda: PacmanEmission(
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
            lambda: PacmanEmission(
                test_grid, tau_v=0.7, dust_curve=PowerLaw(slope="slope")
            ),
            {"slope": np.array([-1.3, -0.7, -1.0, -0.5, -0.7])},
        )

    def test_transmission_rows(self):
        """get_transmission gives one row per set of values.

        Each row must be the curve evaluated with that row's values.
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


class TestPerParticleDustEmission:
    """Tests for dust emission parameters with one value per particle."""

    PARAMS = {
        "tau_v": np.array([0.1, 0.5, 1.2, 0.8, 0.5]),
        "dust_T": np.array([25.0, 40.0, 60.0, 33.0, 40.0]) * K,
        "beta": np.array([1.2, 1.5, 2.0, 1.8, 1.5]),
        "alpha": np.array([1.5, 2.0, 2.5, 1.8, 2.0]),
    }

    @pytest.mark.parametrize(
        "make_generator",
        [
            lambda: Greybody(temperature=40 * K, emissivity=1.5),
            lambda: Greybody(temperature="dust_T", emissivity="beta"),
            lambda: Blackbody(temperature="dust_T"),
            lambda: Casey12(
                temperature="dust_T", emissivity="beta", alpha="alpha"
            ),
        ],
        ids=["greybody-shared", "greybody", "blackbody", "casey12"],
    )
    def test_energy_balance(self, test_grid, make_generator):
        """Each particle gets its own dust emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
            make_generator (callable):
                Makes the dust emission generator.
        """
        _compare(
            lambda: PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                dust_emission=make_generator(),
            ),
            self.PARAMS,
        )

    def test_alias(self, test_grid):
        """A generator parameter given as a string is read off the emitter.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = _stars({})
        stars.tau_v = 0.5
        stars.dust_T = 35 * K

        def model(temperature):
            return PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                dust_emission=Greybody(
                    temperature=temperature, emissivity=1.6
                ),
            )

        np.testing.assert_allclose(
            stars.get_spectra(model("dust_T")).lnu,
            stars.get_spectra(model(35 * K)).lnu,
            rtol=1e-14,
        )

    def test_casey12_needs_units(self):
        """A fixed Casey12 temperature without units still raises."""
        with pytest.raises(exceptions.MissingUnits):
            Casey12(temperature=40, emissivity=1.5, alpha=2.0)


class TestPerRowHelpers:
    """Tests for get_row_params and evaluate_per_row."""

    def test_row_params(self):
        """Only arrays of several values hold one value per row."""
        params = {"a": 1.0, "b": np.array([1.0, 2.0]), "c": "alias"}
        assert list(get_row_params(params)) == ["b"]
        assert get_row_params({"a": np.array([3.0])}) == {}
        with pytest.raises(exceptions.InconsistentArguments):
            get_row_params({"a": np.ones(2), "b": np.ones(3)})

    def test_each_distinct_set_once(self):
        """The function is called once per distinct set, keeping units."""
        calls = []

        def func(x, y, z):
            calls.append((x, y))
            assert hasattr(y, "units")
            return np.array([x, float(y.value), z])

        out = evaluate_per_row(
            {
                "x": np.array([1.0, 2.0, 1.0, 3.0]),
                "y": np.array([5.0, 6.0, 5.0, 6.0]) * K,
                "z": 9.0,
            },
            func,
        )
        assert len(calls) == 3
        np.testing.assert_array_equal(
            out, [[1, 5, 9], [2, 6, 9], [1, 5, 9], [3, 6, 9]]
        )

    def test_no_rows(self):
        """Without per row values the function is called as it is."""
        assert evaluate_per_row({"x": 2.0}, lambda x: x * 3) == 6.0
