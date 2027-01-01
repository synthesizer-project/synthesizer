"""A test suite for parametric Stars methods introduced in PR #1153.

Tests cover:
- calculate_surviving_sfzh
- calculate_surviving_sfh
- calculate_surviving_mass
- calculate_initial_mass_at_age
- calculate_surviving_mass_at_age
"""

import numpy as np
import pytest
from astropy.cosmology import Planck18
from scipy.integrate import quad
from unyt import (
    Gyr,
    K,
    Msun,
    Myr,
    angstrom,
    cm,
    dimensionless,
    kg,
    kpc,
    m,
    unyt_array,
    unyt_quantity,
    yr,
)

import synthesizer.parametric.stars as stars_module
from synthesizer import exceptions
from synthesizer.emission_models import (
    BimodalPacmanEmission,
    IncidentEmission,
    PacmanEmission,
    StellarEmissionModel,
)
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.emission_models.generators.dust.greybody import Greybody
from synthesizer.instruments import FilterCollection, Instrument
from synthesizer.parametric import (
    SFH,
    Annuli,
    Dist,
    Galaxy,
    PerPopulation,
    PointSource,
    Sersic2D,
    ZDist,
)
from synthesizer.parametric.stars import Stars, rebin_axis, union_edges
from synthesizer.particle import Stars as ParticleStars
from synthesizer.pipeline import Pipeline
from synthesizer.units import Units, convert_in_place
from synthesizer.utils.util_funcs import get_attr_unit_conversion


@pytest.fixture
def instantaneous_stars(test_grid):
    """Return a parametric Stars with an instantaneous burst at 10 Myr."""
    return Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=1e7 * yr,
        metal_dist=0.01,
        initial_mass=1e10 * Msun,
    )


@pytest.fixture
def constant_sfh_stars(test_grid):
    """Return a parametric Stars with a uniform SFH across all age bins."""
    n_ages = len(test_grid.log10ages)
    n_metals = len(test_grid.metallicities)
    # Uniform SFH distributed equally across age bins
    sf_hist = np.ones(n_ages)
    sf_hist = sf_hist / sf_hist.sum()  # normalise
    metal_dist = np.ones(n_metals) / n_metals
    return Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=sf_hist,
        metal_dist=metal_dist,
        initial_mass=1e10 * Msun,
        grid=test_grid,
    )


@pytest.fixture
def surviving_mass_stars(test_grid):
    """Constant SFH constructed with surviving_mass."""
    n_ages = len(test_grid.log10ages)
    n_metals = len(test_grid.metallicities)
    # Uniform SFH distributed equally across age bins
    sf_hist = np.ones(n_ages)
    sf_hist = sf_hist / sf_hist.sum()  # normalise
    metal_dist = np.ones(n_metals) / n_metals
    return Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=sf_hist,
        metal_dist=metal_dist,
        surviving_mass=1e10 * Msun,
        grid=test_grid,
    )


@pytest.fixture
def sfzh_stars(test_grid):
    """Return a parametric Stars constructed from an explicit SFZH."""
    n_ages = len(test_grid.log10ages)
    n_metals = len(test_grid.metallicities)

    sfzh = np.ones((n_ages, n_metals))

    return Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sfzh=sfzh,
        initial_mass=1e10 * Msun,
    )


class TestSurvivingMassNormalisation:
    """Tests surviving_mass SFZHs have the correct shape."""

    def test_sfzh_normalisation_is_scalar(self, surviving_mass_stars):
        """sfzh_normalisation must be a scalar."""
        assert np.shape(surviving_mass_stars.sfzh_normalisation) == ()

    def test_sfzh_shape_preserved(
        self, constant_sfh_stars, surviving_mass_stars
    ):
        """The SFZH shape is preserved.

        The SFZH shape should be the same regardless of whether the
        initial_mass or surviving_mass is used.
        """
        mask = constant_sfh_stars.sfzh > 0
        ratios = (
            surviving_mass_stars.sfzh[mask] / constant_sfh_stars.sfzh[mask]
        )
        np.testing.assert_allclose(
            ratios, np.full_like(ratios, ratios[0]), rtol=1e-6
        )

    def test_constant_sfh_remains_constant(self, surviving_mass_stars):
        """Check the SFH remains constant.

        The constant_sfh_stars forms the same mass in each age bin, and
        the same should be true after rescaling.
        """
        sf_hist = np.sum(surviving_mass_stars.sfzh, axis=1)
        np.testing.assert_allclose(
            sf_hist, np.full_like(sf_hist, sf_hist[0]), rtol=1e-6
        )

    def test_initial_mass_matches_shape_based_normalisation(
        self, constant_sfh_stars, surviving_mass_stars, test_grid
    ):
        """Check initial masses are consistent.

        The initial_mass computed from surviving_mass must match a
        single scalar normalisation of the SFZH shape.
        """
        surviving_mass = surviving_mass_stars.surviving_mass

        # Use constant_sfh_stars' SFZH as the shape reference.
        shape_sfzh = constant_sfh_stars.sfzh
        expected_norm = surviving_mass.to("Msun").value / np.sum(
            shape_sfzh * test_grid.stellar_fraction
        )
        expected_initial_mass = expected_norm * np.sum(shape_sfzh)

        assert surviving_mass_stars.initial_mass.to(
            "Msun"
        ).value == pytest.approx(expected_initial_mass, rel=1e-6)

    def test_surviving_mass_matches_requested(self, surviving_mass_stars):
        """Check the surviving mass matches the requested value.

        Sum of sfzh * stellar_fraction should equal the requested
        surviving_mass.
        """
        recovered = np.sum(
            surviving_mass_stars.sfzh * surviving_mass_stars.stellar_fraction
        )
        assert recovered == pytest.approx(
            surviving_mass_stars.surviving_mass.to("Msun").value, rel=1e-8
        )


class TestCalculateSurvivingSFZH:
    """Tests for Stars.calculate_surviving_sfzh."""

    def test_returns_array(self, instantaneous_stars, test_grid):
        """Test that calculate_surviving_sfzh returns a numpy array."""
        result = instantaneous_stars.calculate_surviving_sfzh(test_grid)
        assert isinstance(result, np.ndarray)

    def test_shape_matches_sfzh(self, instantaneous_stars, test_grid):
        """Test that the surviving SFZH has the same shape as sfzh."""
        result = instantaneous_stars.calculate_surviving_sfzh(test_grid)
        assert result.shape == instantaneous_stars.sfzh.shape

    def test_values_le_sfzh(self, instantaneous_stars, test_grid):
        """Test that surviving SFZH <= the SFZH values."""
        result = instantaneous_stars.calculate_surviving_sfzh(test_grid)
        assert np.all(result <= instantaneous_stars.sfzh + 1e-30)

    def test_values_non_negative(self, instantaneous_stars, test_grid):
        """Test that surviving SFZH values are non-negative."""
        result = instantaneous_stars.calculate_surviving_sfzh(test_grid)
        assert np.all(result >= 0)

    def test_sum_matches_surviving_mass(self, instantaneous_stars, test_grid):
        """Test that the sum of surviving SFZH equals the surviving mass."""
        surviving_sfzh = instantaneous_stars.calculate_surviving_sfzh(
            test_grid
        )
        surviving_mass = instantaneous_stars.calculate_surviving_mass(
            test_grid
        )
        assert np.isclose(
            np.sum(surviving_sfzh) * Msun, surviving_mass, rtol=1e-10
        )

    def test_uniform_stellar_fraction_scales_correctly(
        self, constant_sfh_stars, test_grid
    ):
        """Test that surviving SFZH is sfzh * stellar_fraction."""
        result = constant_sfh_stars.calculate_surviving_sfzh(test_grid)
        expected = constant_sfh_stars.sfzh * test_grid.stellar_fraction
        np.testing.assert_allclose(result, expected, rtol=1e-10)


class TestCalculateSurvivingSFH:
    """Tests for Stars.calculate_surviving_sfh."""

    def test_returns_array(self, instantaneous_stars, test_grid):
        """Test that calculate_surviving_sfh returns a numpy array."""
        result = instantaneous_stars.calculate_surviving_sfh(test_grid)
        assert isinstance(result, np.ndarray)

    def test_shape_is_1d_with_n_ages(self, instantaneous_stars, test_grid):
        """Test that surviving SFH is 1D with length = number of age bins."""
        result = instantaneous_stars.calculate_surviving_sfh(test_grid)
        assert result.ndim == 1
        assert len(result) == len(test_grid.log10ages)

    def test_values_non_negative(self, instantaneous_stars, test_grid):
        """Test that surviving SFH values are non-negative."""
        result = instantaneous_stars.calculate_surviving_sfh(test_grid)
        assert np.all(result >= 0)

    def test_sum_matches_surviving_sfzh_sum(
        self, constant_sfh_stars, test_grid
    ):
        """Test that the sum of surviving SFH = the sum of surviving SFZH."""
        surviving_sfh = constant_sfh_stars.calculate_surviving_sfh(test_grid)
        surviving_sfzh = constant_sfh_stars.calculate_surviving_sfzh(test_grid)
        assert np.isclose(
            np.sum(surviving_sfh), np.sum(surviving_sfzh), rtol=1e-10
        )

    def test_is_metallicity_marginalisation_of_sfzh(
        self, constant_sfh_stars, test_grid
    ):
        """Test that surviving SFH is the sum of surviving SFZH."""
        surviving_sfh = constant_sfh_stars.calculate_surviving_sfh(test_grid)
        surviving_sfzh = constant_sfh_stars.calculate_surviving_sfzh(test_grid)
        expected = np.sum(surviving_sfzh, axis=1)
        np.testing.assert_allclose(surviving_sfh, expected, rtol=1e-10)


class TestCalculateSurvivingMass:
    """Tests for Stars.calculate_surviving_mass."""

    def test_returns_unyt_quantity(self, instantaneous_stars, test_grid):
        """Test that calculate_surviving_mass returns a unyt quantity."""
        from unyt import unyt_quantity

        result = instantaneous_stars.calculate_surviving_mass(test_grid)
        assert isinstance(result, unyt_quantity)

    def test_units_are_solar_masses(self, instantaneous_stars, test_grid):
        """Test that the returned quantity has solar mass units."""
        result = instantaneous_stars.calculate_surviving_mass(test_grid)
        # Should be convertible to Msun without error
        result_msun = result.to("Msun")
        assert result_msun.units == Units().mass

    def test_surviving_mass_le_initial_mass(
        self,
        instantaneous_stars,
        test_grid,
    ):
        """Test that surviving mass is <= to the initial mass."""
        surviving = instantaneous_stars.calculate_surviving_mass(test_grid)
        initial = instantaneous_stars.initial_mass
        assert surviving <= initial + 1e-30 * Msun

    def test_surviving_mass_positive(self, instantaneous_stars, test_grid):
        """Test that surviving mass is positive."""
        result = instantaneous_stars.calculate_surviving_mass(test_grid)
        assert result > 0 * Msun

    def test_uses_surviving_sfzh(self, constant_sfh_stars, test_grid):
        """Test that surviving mass equals sum of surviving SFZH * Msun."""
        surviving_mass = constant_sfh_stars.calculate_surviving_mass(test_grid)
        surviving_sfzh = constant_sfh_stars.calculate_surviving_sfzh(test_grid)
        expected = np.sum(surviving_sfzh) * Msun
        assert np.isclose(surviving_mass, expected, rtol=1e-10)


class TestCalculateInitialMassAtAge:
    """Tests for Stars.calculate_initial_mass_at_age."""

    def test_returns_unyt_quantity(self, instantaneous_stars):
        """Test that calculate_initial_mass_at_age returns a unyt quantity."""
        from unyt import unyt_quantity

        result = instantaneous_stars.calculate_initial_mass_at_age(50 * Myr)
        assert isinstance(result, unyt_quantity)

    def test_units_are_solar_masses(self, instantaneous_stars):
        """Test that the returned quantity has solar mass units."""
        result = instantaneous_stars.calculate_initial_mass_at_age(50 * Myr)
        result_msun = result.to("Msun")
        assert result_msun.units == Units().mass

    def test_age_less_than_burst_returns_initial_mass(
        self, instantaneous_stars
    ):
        """Test that querying before the burst age returns the initial mass.

        The instantaneous_stars fixture has a burst at 10 Myr (1e7 yr).
        Querying at age=5 Myr (older than 5 Myr in lookback time) should
        include the 10 Myr burst, returning the full initial mass.
        """
        result = instantaneous_stars.calculate_initial_mass_at_age(5 * Myr)
        initial = instantaneous_stars.initial_mass
        # The burst at 10 Myr is older than 5 Myr, so it should be included
        assert np.isclose(
            result.to("Msun").value, initial.to("Msun").value, rtol=0.01
        )

    def test_age_greater_than_burst_returns_zero(self, instantaneous_stars):
        """Test that querying after the burst age returns near-zero mass.

        The instantaneous_stars fixture has a burst at 10 Myr.
        Querying at age=50 Myr should exclude the 10 Myr burst (which is
        more recent than 50 Myr lookback time), returning ~0.
        """
        result = instantaneous_stars.calculate_initial_mass_at_age(50 * Myr)
        assert result.to("Msun").value == pytest.approx(0.0, abs=1.0)

    def test_very_small_age_returns_initial_mass(self, constant_sfh_stars):
        """Test that querying at a very small age returns the initial mass.

        With a tiny lookback time, all stellar populations are older than the
        query age, so the returned mass should equal the total initial mass.
        """
        # Use a very small age (smaller than the smallest age bin lower edge)
        result = constant_sfh_stars.calculate_initial_mass_at_age(1e4 * yr)
        initial = constant_sfh_stars.initial_mass
        assert np.isclose(
            result.to("Msun").value, initial.to("Msun").value, rtol=0.01
        )

    def test_very_large_age_returns_zero(self, constant_sfh_stars):
        """Test that querying at a very large age returns ~0 mass.

        With a lookback time larger than the oldest age bin, no stellar
        populations are older than the query age, so the result should be ~0.
        """
        result = constant_sfh_stars.calculate_initial_mass_at_age(1e12 * yr)
        assert result.to("Msun").value == pytest.approx(0.0, abs=1.0)

    def test_mass_decreases_with_increasing_age(self, constant_sfh_stars):
        """Test that returned mass is monotonically non-increasing with age.

        As the lookback age increases, fewer and fewer stellar populations
        are older than the query age, so the returned mass should decrease.
        """
        ages = [1 * Myr, 10 * Myr, 100 * Myr, 1000 * Myr]
        masses = [
            constant_sfh_stars.calculate_initial_mass_at_age(a)
            .to("Msun")
            .value
            for a in ages
        ]
        for i in range(len(masses) - 1):
            assert masses[i] >= masses[i + 1] - 1e-10

    def test_accepts_float_in_years(self, instantaneous_stars):
        """Test that calculate_initial_mass_at_age accepts float in years."""
        # @accepts(age=yr) should allow passing a float treated as years
        result = instantaneous_stars.calculate_initial_mass_at_age(5e6 * yr)
        assert result > 0 * Msun

    def test_result_bounded_by_initial_mass(self, constant_sfh_stars):
        """Test that the result is always <= initial_mass."""
        for age in [1 * Myr, 10 * Myr, 100 * Myr, 500 * Myr]:
            result = constant_sfh_stars.calculate_initial_mass_at_age(age)
            assert result <= constant_sfh_stars.initial_mass + 1e-30 * Msun

    def test_nonzero_age_with_sfzh(self, sfzh_stars):
        """Test that an explicit SFZH works at a non-zero age."""
        result = sfzh_stars.calculate_initial_mass_at_age(100 * Myr)
        assert result >= 0 * Msun
        assert result <= sfzh_stars.initial_mass + 1e-30 * Msun

    def test_nonzero_age_with_array_sfh(self, constant_sfh_stars):
        """Test that array-based SFH and ZH work at a non-zero age."""
        result = constant_sfh_stars.calculate_initial_mass_at_age(100 * Myr)
        assert result >= 0 * Msun
        assert result <= constant_sfh_stars.initial_mass + 1e-30 * Msun

    def test_sfzh_is_not_modified(self, constant_sfh_stars):
        """Test that SFZH is unchanged by calculate_initial_mass_at_age."""
        sfzh = constant_sfh_stars.sfzh.copy()

        constant_sfh_stars.calculate_initial_mass_at_age(100 * Myr)

        np.testing.assert_array_equal(constant_sfh_stars.sfzh, sfzh)


class TestCalculateSurvivingMassAtAge:
    """Tests for Stars.calculate_surviving_mass_at_age."""

    def test_returns_unyt_quantity(self, instantaneous_stars, test_grid):
        """Test that calculate_surviving_mass_at_age returns unyt quantity."""
        from unyt import unyt_quantity

        result = instantaneous_stars.calculate_surviving_mass_at_age(
            50 * Myr, test_grid
        )
        assert isinstance(result, unyt_quantity)

    def test_units_are_solar_masses(self, instantaneous_stars, test_grid):
        """Test that the returned quantity has solar mass units."""
        result = instantaneous_stars.calculate_surviving_mass_at_age(
            50 * Myr, test_grid
        )
        result_msun = result.to("Msun")
        assert result_msun.units == Units().mass

    def test_surviving_le_initial_at_same_age(
        self, constant_sfh_stars, test_grid
    ):
        """Test that surviving mass at age <= initial mass at the same age."""
        age = 10 * Myr
        surviving = constant_sfh_stars.calculate_surviving_mass_at_age(
            age, test_grid
        )
        initial = constant_sfh_stars.calculate_initial_mass_at_age(age)
        assert surviving <= initial + 1e-30 * Msun

    def test_very_small_age_returns_surviving_mass(
        self, constant_sfh_stars, test_grid
    ):
        """Test at small lookback age, result approaches total surviving mass.

        With a tiny lookback time, all populations are included, so the
        result should approach calculate_surviving_mass(grid).
        """
        result = constant_sfh_stars.calculate_surviving_mass_at_age(
            1e4 * yr, test_grid
        )
        total_surviving = constant_sfh_stars.calculate_surviving_mass(
            test_grid
        )
        assert np.isclose(
            result.to("Msun").value,
            total_surviving.to("Msun").value,
            rtol=0.01,
        )

    def test_very_large_age_returns_zero(self, constant_sfh_stars, test_grid):
        """Test that at a very large lookback age, the result is ~0."""
        result = constant_sfh_stars.calculate_surviving_mass_at_age(
            1e12 * yr, test_grid
        )
        assert result.to("Msun").value == pytest.approx(0.0, abs=1.0)

    def test_non_negative(self, constant_sfh_stars, test_grid):
        """Test that surviving mass at age is non-negative."""
        for age in [1 * Myr, 10 * Myr, 100 * Myr]:
            result = constant_sfh_stars.calculate_surviving_mass_at_age(
                age, test_grid
            )
            assert result >= 0 * Msun

    def test_mass_decreases_with_increasing_age(
        self, constant_sfh_stars, test_grid
    ):
        """Test surviving mass is monotonically non-increasing with age."""
        ages = [1 * Myr, 10 * Myr, 100 * Myr, 1000 * Myr]
        masses = [
            constant_sfh_stars.calculate_surviving_mass_at_age(a, test_grid)
            .to("Msun")
            .value
            for a in ages
        ]
        for i in range(len(masses) - 1):
            assert masses[i] >= masses[i + 1] - 1e-10

    def test_age_greater_than_burst_returns_zero(
        self, instantaneous_stars, test_grid
    ):
        """Test querying after the burst age returns near-zero surviving mass.

        The instantaneous_stars fixture has a burst at 10 Myr.
        Querying at 50 Myr should give ~0 since the burst is more recent.
        """
        result = instantaneous_stars.calculate_surviving_mass_at_age(
            50 * Myr, test_grid
        )
        assert result.to("Msun").value == pytest.approx(0.0, abs=1.0)

    def test_age_less_than_burst_returns_positive(
        self, instantaneous_stars, test_grid
    ):
        """Test querying before the burst age returns positive surviving mass.

        The instantaneous_stars fixture has a burst at 10 Myr.
        Querying at 5 Myr should give positive surviving mass since the 10 Myr
        burst is older than 5 Myr lookback time.
        """
        result = instantaneous_stars.calculate_surviving_mass_at_age(
            5 * Myr, test_grid
        )
        assert result.to("Msun").value > 0

    def test_nonzero_age_with_sfzh(self, sfzh_stars, test_grid):
        """Test that an explicit SFZH works at a non-zero age."""
        result = sfzh_stars.calculate_surviving_mass_at_age(
            100 * Myr, test_grid
        )
        initial = sfzh_stars.calculate_initial_mass_at_age(100 * Myr)
        assert result >= 0 * Msun
        assert result <= initial + 1e-30 * Msun

    def test_nonzero_age_with_array_sfh(self, constant_sfh_stars, test_grid):
        """Test that array-based SFH and ZH work at a non-zero age."""
        result = constant_sfh_stars.calculate_surviving_mass_at_age(
            100 * Myr, test_grid
        )
        initial = constant_sfh_stars.calculate_initial_mass_at_age(100 * Myr)
        assert result >= 0 * Msun
        assert result <= initial + 1e-30 * Msun


class TestGetAtEarlierTime:
    """Tests for getting a parametric Stars at an earlier time."""

    def test_age_offset_is_required(self, instantaneous_stars):
        """Test that omitting the age offset raises a clear TypeError."""
        with pytest.raises(TypeError):
            instantaneous_stars.get_at_earlier_time()

    def test_earlier_time_removes_young_mass(self, instantaneous_stars):
        """Test that shifting past a 10 Myr burst removes all its mass."""
        earlier = instantaneous_stars.get_at_earlier_time(20 * Myr)
        assert np.isclose(earlier.sfzh.sum(), 0.0)

    def test_earlier_time_shifts_point_masses(self, sfzh_stars):
        """Test that an explicit SFZH keeps the mass older than the offset.

        Args:
            sfzh_stars (Stars):
                The explicit SFZH Stars fixture.
        """
        # Rewind by an offset lying between two of the age points
        offset = 150 * Myr
        earlier = sfzh_stars.get_at_earlier_time(offset)

        # Only the points older than the offset had formed by then, and
        # shifting them to younger ages can't move them off the axes
        expected = sfzh_stars.sfzh[sfzh_stars.ages > offset].sum()
        assert np.isclose(earlier.sfzh.sum(), expected)

    def test_earlier_time_on_axis_point(self, sfzh_stars):
        """Test that an offset on an age point keeps that point's mass.

        The point then has an age of exactly zero, however the offset
        reached years (a unit round trip can move it by a round off).

        Args:
            sfzh_stars (Stars):
                The explicit SFZH Stars fixture.
        """
        # Loop over offsets lying on each of the age points
        ages = sfzh_stars.ages.to_value(yr)
        for age in ages:
            # Rewind by the offset after a round trip through Gyr
            offset = (age / 1e9) * Gyr
            mass = sfzh_stars.calculate_initial_mass_at_age(offset)

            # The points at least as old as the offset had formed by then
            expected = sfzh_stars.sfzh[ages >= age].sum()
            assert np.isclose(mass.to_value(Msun), expected), (
                f"An offset of {age} yr kept the wrong points"
            )


class TestAddition:
    """Tests for adding parametric Stars and Galaxies."""

    @staticmethod
    def _make_stars(test_grid, **kwargs):
        """Return a parametric Stars with a constant SFH."""
        return Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=100 * Myr),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    def test_shared_attributes_survive_addition(self, test_grid):
        """Test that attributes shared by both Stars are kept."""
        morph = PointSource(offset=[0, 0] * kpc)
        stars1 = self._make_stars(test_grid, fesc=0.1, morphology=morph)
        stars2 = self._make_stars(test_grid, fesc=0.1, morphology=morph)
        combined = stars1 + stars2
        assert combined.fesc == 0.1
        assert combined.morphology is morph
        assert np.allclose(combined.sfzh, stars1.sfzh + stars2.sfzh)

    def test_differing_attributes_become_per_population(self, test_grid):
        """Escape fractions the Stars disagree on become one per population.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Add two Stars with different escape fractions
        stars1 = self._make_stars(test_grid, fesc=0.1)
        stars2 = self._make_stars(test_grid, fesc=0.2)
        combined = stars1 + stars2

        # Each population keeps its own escape fraction
        np.testing.assert_allclose(combined.fesc, [0.1, 0.2])

    def test_galaxy_addition_with_lines(self, test_grid):
        """Test that galaxies with lines can be added together."""
        model = IncidentEmission(test_grid)
        galaxies = []
        for _ in range(2):
            gal = Galaxy(self._make_stars(test_grid))
            gal.stars.get_spectra(model)
            gal.stars.get_lines(test_grid.available_lines[:2], model)
            galaxies.append(gal)
        combined = galaxies[0] + galaxies[1]
        label = model.label
        assert np.allclose(
            combined.stars.lines[label].luminosity,
            galaxies[0].stars.lines[label].luminosity
            + galaxies[1].stars.lines[label].luminosity,
        )


class TestFunctionSFZHEdgeBins:
    """Tests that function based SFZHs populate the outermost grid bins."""

    def test_oldest_age_bin_populated(self, test_grid):
        """Test a constant SFH beyond the oldest grid age fills the last bin.

        With a unit SFR the mass formed is the oldest grid age (the SFH is
        binned up to the oldest grid age) and the oldest point receives some
        of it.
        """
        ages = 10**test_grid.log10ages
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=2 * ages[-1] * yr),
            metal_dist=0.01,
        )
        assert stars.sf_hist[-1] > 0
        assert np.isclose(stars.sf_hist.sum(), ages[-1], rtol=1e-10)

    def test_most_metal_rich_bin_populated(self, test_grid):
        """Test a ZDist peaked at the highest grid Z fills the last bin."""
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=1e7 * yr,
            metal_dist=ZDist.Normal(
                mean=test_grid.metallicities[-1],
                sigma=0.002,
            ),
        )
        assert stars.metal_dist[-1] > 0


class TestCalculateAverageSFR:
    """Tests for the average SFR of a parametric Stars."""

    def test_constant_sfh_over_full_range(self, test_grid):
        """Test a unit SFR covering the whole grid averages to 1 Msun/yr.

        The oldest bin must end at the oldest grid age, as it does when the
        SFZH is integrated, otherwise its mass is spread past the range.
        """
        ages = 10**test_grid.log10ages
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=2 * ages[-1] * yr),
            metal_dist=0.01,
        )
        sfr = stars.calculate_average_sfr(t_range=(0, ages[-1]))
        assert np.isclose(sfr.to("Msun/yr").value, 1.0, rtol=1e-6)

    def test_sfzh_array_point_on_range_edge(self):
        """Mass at a point of an SFZH array is spread between midpoints.

        A point lying on the end of the range must contribute the part of
        its midpoint bin inside the range rather than all or nothing.
        """
        # Put all the mass at the 1e8 yr point of an SFZH array
        log10ages = np.array([7.0, 7.5, 8.0, 8.5])
        sfzh = np.zeros((4, 1))
        sfzh[2, 0] = 1e9
        stars = Stars(log10ages, np.array([0.01]), sfzh=sfzh)

        # The point's bin runs between the midpoints to its neighbours
        ages = 10**log10ages
        low, high = (ages[1] + ages[2]) / 2, (ages[2] + ages[3]) / 2
        expected = 1e9 * (ages[2] - low) / (high - low) / ages[2]

        # Only the part of that bin below 1e8 yr is in the range
        sfr = stars.calculate_average_sfr(t_range=(0, ages[2]))
        assert np.isclose(float(sfr.ndview), expected, rtol=1e-10)

    def test_coincident_points_keep_their_mass(self):
        """Points at the same age are one point holding both masses."""
        # Two zero width age bins at the same age
        stars = Stars.from_binned(
            np.array([1e8, 1e8, 1e8]),
            np.array([0.01, 0.02]),
            np.array([[1e9], [1e9]]),
            log10ages=np.array([7.0, 8.0, 9.0]),
            metallicities=np.array([0.01, 0.02]),
        )

        # A single point's bin runs from 0 to 1e8 yr, all inside the range
        sfr = stars.calculate_average_sfr(t_range=(0, 2e8))
        assert np.isclose(float(sfr.ndview), 2e9 / 2e8, rtol=1e-10)


class TestGetSFZHRemap:
    """Tests for remapping a parametric SFZH onto new axes."""

    def test_remap_to_different_length_axes(self, test_grid):
        """Test remapping onto axes of a different length conserves mass."""
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=100 * Myr),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
        )
        new_log10ages = np.linspace(6, 10, 20)
        remapped = stars.get_sfzh(new_log10ages, test_grid.metallicities)
        assert remapped.sfzh.shape == (20, len(test_grid.metallicities))
        assert np.isclose(remapped.sfzh.sum(), stars.sfzh.sum())

    def test_decreasing_axes(self, test_grid):
        """Test decreasing axes give the increasing SFZH reversed.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """

        def make_stars(log10ages, metallicities):
            """Make a constant SFH population on the given axes.

            Args:
                log10ages (np.ndarray of float):
                    The log10 ages of the axis.
                metallicities (np.ndarray of float):
                    The metallicities of the axis.

            Returns:
                Stars:
                    The population.
            """
            return Stars(
                log10ages,
                metallicities,
                sf_hist=SFH.Constant(max_age=100 * Myr),
                metal_dist=0.01,
                initial_mass=1e9 * Msun,
            )

        # Make the same population on increasing and decreasing axes
        log10ages = np.linspace(6, 9, 31)
        increasing = make_stars(log10ages, test_grid.metallicities)
        decreasing = make_stars(log10ages[::-1], test_grid.metallicities[::-1])

        # The SFZH must be the same, just in the axes' order
        np.testing.assert_allclose(
            decreasing.sfzh,
            increasing.sfzh[::-1, ::-1],
            rtol=0,
            atol=1e-14 * increasing.sfzh.max(),
        )

        # And so must remapping onto decreasing axes
        np.testing.assert_allclose(
            increasing.get_sfzh(log10ages[::-1], test_grid.metallicities).sfzh,
            increasing.sfzh[::-1],
            rtol=0,
            atol=1e-14 * increasing.sfzh.max(),
        )


def _set_age_bin(stars, lo, hi, mass, metallicity_index=0):
    """Give a Stars a single finite age bin at one metallicity point.

    This replaces the Stars' bins in place.

    Args:
        stars (Stars):
            The parametric Stars to modify.
        lo (float):
            The lower age edge of the bin (yr).
        hi (float):
            The upper age edge of the bin (yr).
        mass (float):
            The mass in the bin (Msun).
        metallicity_index (int):
            The index of the metallicity axis point the bin sits at.
    """
    # Build a single bin, finite in age and a point in metallicity
    metals = np.asarray(stars.metallicities)
    masses = np.zeros((1, 1, 1))
    masses[0, 0, 0] = mass
    stars._set_bins(
        {
            "ages": np.array([lo, hi]),
            "metallicities": np.repeat(metals[metallicity_index], 2),
        },
        masses,
    )


class TestBinStorage:
    """Tests for the binned representation of a parametric Stars."""

    def test_sfzh_view_matches_input(self, test_grid):
        """An SFZH on the axes must be returned unchanged by the view.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Create a Stars from a random SFZH on the grid axes
        sfzh = np.random.default_rng(0).random(
            (test_grid.log10ages.size, test_grid.metallicities.size)
        )
        stars = Stars(test_grid.log10ages, test_grid.metallicities, sfzh=sfzh)

        # The SFZH view must reproduce the input
        np.testing.assert_allclose(stars.sfzh, sfzh, rtol=1e-12)

    def test_sfzh_view_is_read_only(self, instantaneous_stars):
        """The SFZH view can't be modified in place.

        Args:
            instantaneous_stars (Stars):
                The instantaneous burst Stars fixture.
        """
        # Writing into the view must raise
        with pytest.raises(ValueError):
            instantaneous_stars.sfzh[0, 0] = 1.0

    def test_bins_are_read_only(self, test_grid):
        """The bins can't be modified in place, but the inputs still can.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Create a Stars from binned masses
        edges = np.array([0.0, 1e7, 1e8])
        masses = np.ones((2, 1))
        stars = Stars.from_binned(
            edges,
            np.array([0.01, 0.01]),
            masses,
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )

        # Writing into the masses or edges must raise
        with pytest.raises(ValueError):
            stars.bin_masses[...] *= 2
        with pytest.raises(ValueError):
            stars.get_bin_edges("ages", values_only=True)[0] = 1.0

        # The arrays we passed in must still be ours to change
        edges[0] = 1.0
        masses[0] = 2.0

    def test_input_sfzh_is_not_modified(self, test_grid):
        """Normalising to an initial mass must not touch the input array.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Create a Stars normalised to an initial mass from a unit SFZH
        sfzh = np.ones(
            (test_grid.log10ages.size, test_grid.metallicities.size)
        )
        Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sfzh=sfzh,
            initial_mass=1e9 * Msun,
        )

        # The caller's array must be unchanged
        assert np.all(sfzh == 1.0)

    def test_setting_bins_clears_derived_state(self, test_grid):
        """New bins must invalidate the SFZH view and stored weights.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Create a Stars and get its spectra, which stores grid weights
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=1e7 * yr,
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
        )
        model = IncidentEmission(test_grid)
        lnu = stars.get_spectra(model).lnu.copy()

        # Double the bin masses
        stars._set_bins(stars._bin_edges, stars.bin_masses * 2)

        # The SFZH view and the spectra must both reflect the new masses
        np.testing.assert_allclose(stars.sfzh.sum(), 2e9)
        np.testing.assert_allclose(stars.get_spectra(model).lnu, 2 * lnu)


# The bound parametric masks use for an open end of a range
BIG = np.finfo(np.float64).max


class TestMask:
    """Tests for range masks on binned parametric populations."""

    @pytest.fixture
    def stars(self, test_grid):
        """Return a Stars with a single 5-20 Myr bin.

        Args:
            test_grid (Grid):
                The test grid fixture.

        Returns:
            Stars:
                A Stars holding 1 Msun in a 5-20 Myr bin at the fourth
                metallicity point.
        """
        # Create any Stars on the grid axes, then replace its bins
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=1e7 * yr,
            metal_dist=0.01,
        )
        _set_age_bin(stars, 5e6, 2e7, 1.0, metallicity_index=3)
        return stars

    def test_axis_conditions_set_ranges(self, stars):
        """Conditions on a bin axis bound its range in linear units.

        Args:
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # A strict log10 upper bound sits one step below 10 Myr
        mask = stars.get_mask("log10ages", 7, "<")
        assert mask[0, 0] == -BIG
        assert mask[0, 1] == np.nextafter(1e7, -np.inf)

        # A non-strict bound with units sits exactly on 10 Myr
        mask = stars.get_mask("ages", 10 * Myr, ">=")
        assert mask[0, 0] == 1e7
        assert mask[0, 1] == BIG

        # The metallicity axis is left open
        np.testing.assert_array_equal(mask[1], [-BIG, BIG])

    def test_conditions_combine(self, stars):
        """Conditions on one axis intersect and on others are independent.

        Args:
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # Combine 8 Myr <= age <= 12 Myr with Z <= 0.002
        mask = stars.get_mask("ages", 8 * Myr, ">=")
        mask = stars.get_mask("ages", 12 * Myr, "<=", mask=mask)
        mask = stars.get_mask("metallicities", 0.002, "<=", mask=mask)

        # Each axis must hold its own range
        np.testing.assert_array_equal(mask, [[8e6, 1.2e7], [-BIG, 0.002]])

    def test_singular_axis_names(self, stars):
        """Singular axis names mask the bin axes like the plural names.

        Args:
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # Combine the same conditions as above using singular names
        mask = stars.get_mask("age", 8 * Myr, ">=")
        mask = stars.get_mask("log10age", np.log10(1.2e7), "<=", mask=mask)
        mask = stars.get_mask("metallicity", 0.002, "<=", mask=mask)

        # Each axis must hold its own range
        np.testing.assert_allclose(mask, [[8e6, 1.2e7], [-BIG, 0.002]])

    def test_threshold_not_modified(self, stars):
        """Masking on the ages leaves the threshold's units alone.

        Args:
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # Mask with a threshold in Myr
        thresh = 10 * Myr
        stars.get_mask("ages", thresh, ">=")

        # The threshold must still be in Myr
        assert thresh.units == Myr
        assert thresh.value == 10

    def test_strictness_on_points(self, test_grid):
        """A point on the threshold fails "<" and passes "<=".

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Put all the mass on a single grid point
        sfzh = np.zeros(
            (test_grid.log10ages.size, test_grid.metallicities.size)
        )
        sfzh[5, 2] = 1.0
        stars = Stars(test_grid.log10ages, test_grid.metallicities, sfzh=sfzh)
        thresh = test_grid.log10ages[5] * dimensionless

        # A strict bound at the point excludes it
        model = IncidentEmission(test_grid)
        model.add_mask("log10ages", "<", thresh)
        assert np.all(stars.get_spectra(model).lnu == 0)

        # A non-strict bound at the point keeps all of it
        model = IncidentEmission(test_grid)
        model.add_mask("log10ages", "<=", thresh)
        expected = stars.get_spectra(IncidentEmission(test_grid)).lnu
        np.testing.assert_allclose(stars.get_spectra(model).lnu, expected)

    def test_equality(self, stars):
        """Test "==" collapses the range and "!=" is rejected on a bin axis.

        Args:
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # Equality allows only the threshold itself
        mask = stars.get_mask("ages", 10 * Myr, "==")
        np.testing.assert_array_equal(mask[0], [1e7, 1e7])

        # Inequality can't be a single range
        with pytest.raises(exceptions.InconsistentArguments):
            stars.get_mask("ages", 10 * Myr, "!=")

    def test_threshold_on_axis_point(self, sfzh_stars):
        """A threshold exactly on an axis point must act as for a particle.

        The point masses of an explicit SFZH sit exactly on the age axis, so
        a log10 age threshold equal to one of the axis points must include
        or exclude that point just as comparing the log10 ages would,
        regardless of round off between the threshold and the bin edges.

        Args:
            sfzh_stars (Stars):
                The explicit SFZH Stars fixture.
        """
        # Every age point holds the same mass
        nages = len(sfzh_stars.log10ages)
        point_mass = sfzh_stars.sfzh.sum() / nages

        # Mask at every axis point with every operator a range can express
        for i, log10age in enumerate(sfzh_stars.log10ages):
            for op, npass in (
                ("<=", i + 1),
                ("<", i),
                (">=", nages - i),
                (">", nages - i - 1),
                ("==", 1),
            ):
                # Get the mass passing the mask
                mask = sfzh_stars.get_mask("log10ages", float(log10age), op)
                masked = sfzh_stars._bins_to_axes(
                    sfzh_stars._bin_edges, sfzh_stars.bin_masses, mask=mask
                )

                # It must be the mass of the points passing the condition
                assert np.isclose(masked.sum(), npass * point_mass), (
                    f"log10ages {op} {log10age} kept the wrong points"
                )

    def test_threshold_on_burst(self, test_grid):
        """A log10 age threshold on a burst must act as for a particle.

        A burst lies between the age points, where the round off made
        turning the log10 threshold linear is largest relative to the age.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Loop over bursts at a range of ages
        for age in np.arange(105.0, 3000.0, 97.0):
            # Make the burst
            burst = Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=age * Myr,
                metal_dist=0.01,
                initial_mass=1 * Msun,
            )
            total = burst.sfzh.sum()

            # Mask at exactly the burst's log10 age with every operator a
            # range can express
            thresh = float(np.log10(age * 1e6))
            for op, passes in (
                ("<=", True),
                ("<", False),
                (">=", True),
                (">", False),
                ("==", True),
            ):
                # Get the mass passing the mask
                mask = burst.get_mask("log10ages", thresh, op)
                masked = burst._bins_to_axes(
                    burst._bin_edges, burst.bin_masses, mask=mask
                )

                # It must be all or none of the burst
                assert np.isclose(masked.sum(), total if passes else 0.0), (
                    f"log10ages {op} log10({age} Myr) kept the wrong mass"
                )

    def test_invalid_masks_raise(self, stars):
        """Unknown operators and malformed masks must raise.

        Args:
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # An unknown operator
        with pytest.raises(exceptions.InconsistentArguments):
            stars.get_mask("ages", 10 * Myr, "~")

        # A mask with the wrong shape to combine with
        with pytest.raises(exceptions.InconsistentArguments):
            stars.get_mask("ages", 10 * Myr, "<", mask=np.ones(3, bool))

    def test_masked_extraction_matches_clipped_bin(self, test_grid, stars):
        """A masked straddling bin must equal the clipped bin on its own.

        Masking a 5-20 Myr bin at 10 Myr must give exactly the emission of
        a 5-10 Myr bin holding the passing fraction of the mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # Get the spectra of the bin masked below 10 Myr
        model = IncidentEmission(test_grid)
        model.add_mask("log10ages", "<", 7 * dimensionless)
        masked = stars.get_spectra(model).lnu

        # Get the unmasked spectra of the equivalent clipped bin
        clipped = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=1e7 * yr,
            metal_dist=0.01,
        )
        _set_age_bin(clipped, 5e6, 1e7, 5.0 / 15.0, metallicity_index=3)
        expected = clipped.get_spectra(IncidentEmission(test_grid)).lnu

        # Both must agree
        np.testing.assert_allclose(masked, expected, rtol=1e-10)

    def test_masked_weights_are_stored_per_mask(self, test_grid, stars):
        """Masked extractions only reuse the weights of an identical mask.

        Masked weights only apply to their own mask, so reusing them for
        any other extraction would give it the wrong weights.

        Args:
            test_grid (Grid):
                The test grid fixture.
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # Extract with two identical masks and their complement
        young = IncidentEmission(test_grid, label="young")
        young.add_mask("log10ages", "<", 7 * dimensionless)
        also_young = IncidentEmission(test_grid, label="also_young")
        also_young.add_mask("log10ages", "<", 7 * dimensionless)
        old = IncidentEmission(test_grid, label="old")
        old.add_mask("log10ages", ">=", 7 * dimensionless)
        for model in (young, also_young, old):
            stars.get_spectra(model)

        # The identical masks share their stored weights
        assert len(stars._grid_weights["bic"]) == 2

        # The identical masks agree, and the complementary masks sum to the
        # unmasked emission
        np.testing.assert_allclose(
            stars.spectra["young"].lnu, stars.spectra["also_young"].lnu
        )
        np.testing.assert_allclose(
            stars.spectra["young"].lnu + stars.spectra["old"].lnu,
            stars.get_spectra(IncidentEmission(test_grid)).lnu,
        )

    def test_fixed_parameter_masks_whole_population(self, test_grid, stars):
        """A mask on a fixed model parameter includes or excludes it all.

        Args:
            test_grid (Grid):
                The test grid fixture.
            stars (Stars):
                The single 5-20 Myr bin Stars fixture.
        """
        # A model with a fixed fesc of 0.3
        model = IncidentEmission(test_grid, fesc=0.3)

        # A passing condition leaves every range open
        mask = stars.get_mask("fesc", 0.5, "<", attr_override_obj=model)
        assert np.all(mask[:, 0] == -BIG) and np.all(mask[:, 1] == BIG)

        # A failing condition empties a range, excluding everything
        mask = stars.get_mask("fesc", 0.1, "<", attr_override_obj=model)
        assert np.any(mask[:, 0] > mask[:, 1])

        # The extracted spectra must be zero
        model.add_mask("fesc", "<", 0.1 * dimensionless)
        assert np.all(stars.get_spectra(model).lnu == 0)


class TestBinnedSFH:
    """Tests for binning SFH and metallicity distribution functions."""

    def test_piecewise_constant_sfh_is_exact(self, test_grid, monkeypatch):
        """A piecewise constant SFH doesn't depend on the subdivisions.

        Its bin edges are breakpoints, so every fine bin has a constant SFR
        and the uniform mass within each bin is exact.

        Args:
            test_grid (Grid):
                The test grid fixture.
            monkeypatch (pytest.MonkeyPatch):
                The pytest fixture used to change SFZH_SUBDIVISIONS.
        """
        # Get the SFZH of a piecewise constant SFH with 1 and 8 subdivisions
        sfh = SFH.Continuity(logsfr_ratios=np.array([0.3, -0.2]))
        sfzhs = []
        for subdivisions in (1, 8):
            monkeypatch.setattr(
                stars_module, "SFZH_SUBDIVISIONS", subdivisions
            )
            sfzhs.append(
                Stars(
                    test_grid.log10ages,
                    test_grid.metallicities,
                    sf_hist=sfh,
                    metal_dist=0.01,
                ).sfzh
            )

        # Both must agree
        np.testing.assert_allclose(sfzhs[0], sfzhs[1], rtol=1e-12)

    def test_breakpoints_are_bin_edges(self, test_grid):
        """No age bin may straddle an SFH breakpoint.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Create a constant SFH with breakpoints between grid ages
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=37 * Myr, min_age=3 * Myr),
            metal_dist=0.01,
        )

        # Both breakpoints must be age bin edges
        edges = stars.get_bin_edges("ages", values_only=True)
        assert np.any(np.isclose(edges, 37e6, rtol=1e-12))
        assert np.any(np.isclose(edges, 3e6, rtol=1e-12))

    @pytest.mark.parametrize(
        ("sf_hist", "metal_dist"),
        [
            (1e7 * yr, ZDist.Normal(0.01, 0.005)),
            (SFH.Constant(max_age=50 * Myr), 0.004),
            (SFH.Constant(max_age=50 * Myr), ZDist.DeltaConstant(0.004)),
        ],
    )
    def test_mixed_routes(self, test_grid, sf_hist, metal_dist):
        """Points and bins can be mixed across the two axes.

        Args:
            test_grid (Grid):
                The test grid fixture.
            sf_hist (unyt_quantity/SFH.*):
                The SFH, either an instantaneous age or a function.
            metal_dist (float/ZDist.*):
                The metallicity distribution, either an instantaneous
                metallicity or a function.
        """
        # Create a Stars mixing a point on one axis with bins on the other
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=sf_hist,
            metal_dist=metal_dist,
            initial_mass=1e9 * Msun,
        )

        # All of the mass must reach the SFZH
        np.testing.assert_allclose(stars.sfzh.sum(), 1e9, rtol=1e-10)

    def test_constant_sfh_matches_particles(self, test_grid):
        """A constant SFH must match particles spread evenly over its ages.

        The particles are placed at evenly spaced ages (a deterministic
        quadrature rather than a random sample) so they converge to the
        exact answer, which the binned SFH must agree with.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Create the binned constant SFH
        model = IncidentEmission(test_grid)
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=50 * Myr),
            metal_dist=0.004,
            initial_mass=1e9 * Msun,
        )

        # Create equal mass particles at evenly spaced ages over 0-50 Myr
        nparts = 50000
        particles = ParticleStars(
            initial_masses=np.full(nparts, 1e9 / nparts) * Msun,
            ages=(np.arange(nparts) + 0.5) / nparts * 5e7 * yr,
            metallicities=np.full(nparts, 0.004),
        )

        # The spectra must agree wherever the flux isn't negligible
        param = stars.get_spectra(model).lnu.value
        part = particles.get_spectra(model).lnu.value
        good = part > part.max() * 1e-6
        assert good.any()
        np.testing.assert_allclose(param[good], part[good], rtol=2e-3)


class TestSFHCDF:
    """Tests for binning SFH functions with their CDFs."""

    def test_narrow_gaussian_is_resolved(self, test_grid):
        """A burst far narrower than the age axis spacing keeps its mass."""
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Gaussian(peak_age=3e9 * yr, sigma=1e6 * yr),
            metal_dist=0.01,
        )
        np.testing.assert_allclose(
            stars.sfzh.sum(), np.sqrt(np.pi) * 1e6, rtol=1e-6
        )

    @pytest.mark.parametrize(
        "sfh",
        [
            SFH.Constant(max_age=100 * Myr, min_age=10 * Myr),
            SFH.Gaussian(
                peak_age=1e9 * yr,
                sigma=3e8 * yr,
                max_age=3e9 * yr,
                min_age=1e8 * yr,
            ),
            SFH.Exponential(tau=1e9 * yr, max_age=5e9 * yr, min_age=2e8 * yr),
            SFH.Exponential(tau=-2e9 * yr, max_age=5e9 * yr),
            SFH.DecliningExponential(tau=12 * Myr, max_age=2.9e9 * yr),
            SFH.DelayedExponential(
                tau=1e9 * yr, max_age=5e9 * yr, min_age=1e8 * yr
            ),
            SFH.LogNormal(tau=0.5, peak_age=1e9 * yr, max_age=5e9 * yr),
            SFH.LogNormal(tau=0.1, peak_age=9.8e9 * yr, max_age=1e10 * yr),
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr, alpha=-5, beta=5, max_age=5e9 * yr
            ),
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr, alpha=0.9, beta=3, max_age=1.3e10 * yr
            ),
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr, alpha=0.5, beta=0.5, max_age=5e9 * yr
            ),
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr, alpha=0.1, beta=1e3, max_age=1.3e10 * yr
            ),
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr,
                alpha=2,
                beta=3,
                min_age=1e6 * yr,
                max_age=5e9 * yr,
            ),
            SFH.Continuity(logsfr_ratios=np.array([0.3, -0.2])),
            # tau much larger than the ages, where closed forms can cancel
            SFH.Exponential(tau=1e20 * yr, max_age=1e10 * yr),
            SFH.DelayedExponential(tau=1e15 * yr, max_age=1e10 * yr),
            # A steep SFR down to a small min_age
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr,
                alpha=2,
                beta=3,
                min_age=1 * yr,
                max_age=1e10 * yr,
            ),
            # beta close to 1
            SFH.DoublePowerLaw(
                peak_age=1e9 * yr,
                alpha=0.5,
                beta=1 + 1e-10,
                max_age=1e10 * yr,
            ),
        ],
    )
    def test_cdf_matches_quad(self, sfh):
        """Binned masses must match direct integration of the SFR."""
        edges = np.array([0, 5e6, 3e7, 2e8, 9e8, 1.5e9, 4e9, 6e9, 1e10])
        expected = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            # Split each bin at its breakpoints and into log spaced pieces
            # from the youngest of them, so quad can follow steep SFRs (e.g.
            # a power law down to a small min_age)
            points = [p for p in sfh._get_breakpoints() if lo < p < hi]
            start = min([p for p in [lo, *points] if p > 0], default=hi * 1e-8)
            pieces = np.unique([lo, hi, *points, *np.geomspace(start, hi, 50)])
            expected.append(
                sum(
                    quad(
                        sfh.get_sfr, a, b, limit=2000, epsabs=0, epsrel=1e-12
                    )[0]
                    for a, b in zip(pieces[:-1], pieces[1:])
                )
            )
        expected = np.array(expected)
        np.testing.assert_allclose(
            sfh.get_bin_masses(edges),
            expected,
            rtol=0,
            atol=1e-8 * np.abs(expected).max(),
        )

    def test_inverted_constant_forms_no_mass(self):
        """A Constant SFH with min_age > max_age forms no mass."""
        sfh = SFH.Constant(max_age=10 * yr, min_age=20 * yr)
        np.testing.assert_array_equal(
            sfh.get_cdf(np.array([0.0, 15.0, 30.0])), 0.0
        )

    def test_added_sfhs_do_not_depend_on_grouping(self):
        """Adding three SFHs sums their SFRs however they are grouped."""
        # Three unit SFR constants covering consecutive 10 Myr windows
        a = SFH.Constant(max_age=1e7 * yr)
        b = SFH.Constant(min_age=1e7 * yr, max_age=2e7 * yr)
        c = SFH.Constant(min_age=2e7 * yr, max_age=3e7 * yr)
        edges = np.array([0, 1e7, 2e7, 3e7])

        # Each window should form the same mass in either grouping
        for combined in ((a + b) + c, a + (b + c)):
            np.testing.assert_allclose(combined.get_bin_masses(edges), 1e7)

    def test_empty_combined_sfh_forms_no_mass(self):
        """A CombinedSFH without components forms no mass."""
        edges = np.array([0, 1e7, 1e9, 1e10])
        np.testing.assert_array_equal(
            SFH.CombinedSFH([]).get_bin_masses(edges), 0.0
        )

    @pytest.mark.parametrize(
        ("sf_hist", "metal_dist"),
        [
            # A Gaussian SFH peaking far beyond the oldest age
            (
                SFH.Gaussian(
                    peak_age=1e13 * yr, sigma=1e8 * yr, max_age=1e14 * yr
                ),
                0.01,
            ),
            # A Normal ZDist centred far above the highest metallicity
            (
                SFH.Constant(max_age=100 * Myr),
                ZDist.Normal(mean=0.09, sigma=0.005),
            ),
        ],
    )
    def test_no_mass_on_the_axes_raises(self, test_grid, sf_hist, metal_dist):
        """Normalising an SFZH with no mass must raise, not give NaN."""
        with pytest.raises(exceptions.InconsistentArguments):
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=sf_hist,
                metal_dist=metal_dist,
                initial_mass=1e10 * Msun,
            )

    def test_divergent_double_power_law_raises(self):
        """A DoublePowerLaw with infinite mass at age zero must raise."""
        with pytest.raises(exceptions.InconsistentArguments):
            SFH.DoublePowerLaw(peak_age=1e9 * yr, alpha=1.5, beta=3)

    def test_normal_zdist_cdf_matches_quad(self):
        """Binned metallicity weights must match direct integration."""
        zdist = ZDist.Normal(0.01, 0.005)
        edges = np.array([0, 1e-3, 5e-3, 0.01, 0.02, 0.04])
        expected = [
            quad(zdist.get_dist_weight, lo, hi, epsabs=0, epsrel=1e-12)[0]
            for lo, hi in zip(edges[:-1], edges[1:])
        ]
        np.testing.assert_allclose(
            zdist.get_bin_weights(edges), expected, rtol=0, atol=1e-12
        )

    @pytest.mark.parametrize(
        "zdist",
        [ZDist.Normal(0.01, 0.005), ZDist.Normal(1e-4, 2e-5)],
    )
    def test_numerical_zdist_cdf_matches_closed_form(self, zdist):
        """The numerical ZDist CDF must match a closed form."""
        edges = np.array([0, 1e-3, 5e-3, 0.01, 0.02, 0.04])
        expected = zdist.get_cdf(edges)
        np.testing.assert_allclose(
            ZDist.Common.get_cdf(zdist, edges),
            expected,
            rtol=0,
            atol=1e-12 * expected.max(),
        )


class TestBinConsumers:
    """Tests for the methods built on the population's bins."""

    def test_earlier_time_is_exact(self, test_grid):
        """A constant SFH 30 Myr earlier is the same SFH 30 Myr shorter.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Make a 100 Myr constant SFH and step it back 30 Myr
        model = IncidentEmission(test_grid)
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=100 * Myr),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
        )
        earlier = stars.get_at_earlier_time(30 * Myr)

        # It must match a 70 Myr constant SFH with 70% of the mass
        direct = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=70 * Myr),
            metal_dist=0.01,
            initial_mass=0.7e9 * Msun,
        )
        np.testing.assert_allclose(earlier.initial_mass, 0.7e9 * Msun)
        np.testing.assert_allclose(
            stars.calculate_initial_mass_at_age(30 * Myr), 0.7e9 * Msun
        )
        np.testing.assert_allclose(
            earlier.get_spectra(model).lnu,
            direct.get_spectra(model).lnu,
            rtol=1e-8,
        )

    def test_surviving_mass_off_grid_matches_particles(self, test_grid):
        """Surviving mass on axes other than the grid's matches particles.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # An SFZH on axes that don't match the grid's
        log10ages = np.linspace(6.05, 9.95, 7)
        metallicities = np.array([0.0005, 0.003, 0.017])
        sfzh = np.random.default_rng(3).random((7, 3))
        stars = Stars(log10ages, metallicities, sfzh=sfzh)

        # The same masses as particles at the axis points
        ages, metals = np.meshgrid(10**log10ages, metallicities, indexing="ij")
        particles = ParticleStars(
            initial_masses=sfzh.ravel() * Msun,
            ages=ages.ravel() * yr,
            metallicities=metals.ravel(),
        )

        # Both must give the same surviving mass on the grid
        np.testing.assert_allclose(
            stars.calculate_surviving_mass(test_grid),
            particles.calculate_surviving_mass(test_grid),
            rtol=1e-10,
        )

    def test_get_sfzh_is_lossless(self, test_grid):
        """Remapping keeps the bins so remapping back recovers the SFZH.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Make some stars to remap
        model = IncidentEmission(test_grid)
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.DelayedExponential(tau=1e9 * yr, max_age=5e9 * yr),
            metal_dist=ZDist.Normal(0.01, 0.005),
            initial_mass=1e9 * Msun,
        )
        # Remapping onto coarse axes keeps all the mass
        coarse = stars.get_sfzh(np.linspace(6, 11, 6), np.array([1e-4, 0.02]))
        assert coarse.sfzh.shape == (6, 2)
        np.testing.assert_allclose(coarse.sfzh.sum(), 1e9, rtol=1e-10)
        # Remapping back recovers the SFZH and the spectra are unchanged
        back = coarse.get_sfzh(test_grid.log10ages, test_grid.metallicities)
        np.testing.assert_allclose(back.sfzh, stars.sfzh, rtol=1e-10)
        np.testing.assert_allclose(
            coarse.get_spectra(model).lnu,
            stars.get_spectra(model).lnu,
            rtol=1e-10,
        )

    def test_get_sfzh_keeps_attributes(self, test_grid):
        """Attributes set after construction survive remapping.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Make some stars and attach a parameter after construction
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=1e8 * yr),
            metal_dist=ZDist.DeltaConstant(metallicity=0.01),
            initial_mass=1e9 * Msun,
        )
        stars.tau_v = 0.3

        # The parameter must be on the remapped stars, on new and same axes
        for log10ages in (np.linspace(6, 11, 6), test_grid.log10ages):
            remapped = stars.get_sfzh(log10ages, test_grid.metallicities)
            assert remapped.tau_v == 0.3

    def test_addition_with_different_edges(self, test_grid):
        """Adding populations binned differently sums their emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Make three Stars binned in different ways
        model = IncidentEmission(test_grid)
        sfzh = np.random.default_rng(4).random(
            (test_grid.log10ages.size, test_grid.metallicities.size)
        )
        components = [
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Constant(max_age=50 * Myr),
                metal_dist=ZDist.Normal(0.01, 0.005),
                initial_mass=1e9 * Msun,
            ),
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Gaussian(peak_age=2e9 * yr, sigma=3e8 * yr),
                metal_dist=0.004,
                initial_mass=1e9 * Msun,
            ),
            Stars(test_grid.log10ages, test_grid.metallicities, sfzh=sfzh),
        ]
        # Their sum must emit what they do separately, with all their mass
        combined = components[0] + components[1] + components[2]
        expected = sum(c.get_spectra(model).lnu for c in components)
        np.testing.assert_allclose(
            combined.get_spectra(model).lnu, expected, rtol=1e-10
        )
        np.testing.assert_allclose(
            combined.initial_mass, 2e9 * Msun + sfzh.sum() * Msun
        )

    def test_average_sfr_with_straddling_bins(self, test_grid):
        """A unit SFR averages to 1 over a range cutting through bins.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # A constant SFH with no mass given has a unit SFR
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=100 * Myr),
            metal_dist=0.01,
        )
        # The average over a range cutting through bins is 1 Msun/yr
        sfr = stars.calculate_average_sfr(t_range=(25 * Myr, 60 * Myr))
        assert str(sfr.units) == "Msun/yr"
        np.testing.assert_allclose(sfr.value, 1.0, rtol=1e-10)


class TestRebinning:
    """Tests for combining bins with different edges."""

    def test_union_keeps_points(self):
        """Zero width bins survive the union of edges."""
        edges = union_edges(np.array([1.0, 1.0, 3.0]), np.array([0.0, 2.0]))
        np.testing.assert_array_equal(edges, [0.0, 1.0, 1.0, 2.0, 3.0])

    def test_rebin_conserves_and_splits(self):
        """Finite bins split by width and points move to points."""
        edges = np.array([1.0, 1.0, 3.0])
        new_edges = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
        masses = np.array([[2.0, 4.0]])
        rebinned = rebin_axis(masses, 1, edges, new_edges)
        np.testing.assert_allclose(rebinned, [[0.0, 2.0, 2.0, 2.0]])

    def test_rebin_repeated_points(self):
        """Several zero width bins at one value each keep their own mass."""
        # Three zero width bins at 0 (as left by clipping bins to an age
        # of zero), a finite bin and a zero width bin at 2
        edges = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0])
        masses = np.array([[1.0, 2.0, 4.0, 8.0, 16.0]])

        # The union with edges repeating 0 even more often adds an empty
        # zero width bin at 0 and splits the finite bin
        new_edges = union_edges(edges, np.array([0.0] * 5 + [1.0]))
        np.testing.assert_array_equal(
            new_edges, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0]
        )
        rebinned = rebin_axis(masses, 1, edges, new_edges)
        np.testing.assert_allclose(
            rebinned, [[1.0, 2.0, 4.0, 0.0, 4.0, 4.0, 16.0]]
        )


class TestPopulations:
    """Tests for Stars holding several populations."""

    @pytest.fixture
    def populations(self, test_grid):
        """Return three differently binned single population Stars.

        Args:
            test_grid (Grid):
                The test grid fixture.

        Returns:
            list of Stars:
                The three populations.
        """
        return [
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Constant(max_age=50 * Myr),
                metal_dist=ZDist.Normal(0.01, 0.005),
                initial_mass=1e9 * Msun,
            ),
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.DelayedExponential(tau=1e9 * yr, max_age=4e9 * yr),
                metal_dist=0.004,
                initial_mass=2e9 * Msun,
            ),
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=1e7 * yr,
                metal_dist=0.02,
                initial_mass=5e8 * Msun,
            ),
        ]

    def test_populations_are_kept(self, populations):
        """Combining keeps every population and its mass.

        Args:
            populations (list of Stars):
                The three populations fixture.
        """
        # Each population keeps its own row of the bin masses
        combined = Stars.from_populations(populations)
        assert combined.bin_masses.shape[0] == 3
        np.testing.assert_allclose(
            combined.bin_masses.sum(axis=tuple(range(1, 3))),
            [1e9, 2e9, 5e8],
            rtol=1e-10,
        )

    @pytest.mark.parametrize("masked", [False, True])
    def test_integrated_emission_is_the_sum(
        self, test_grid, populations, masked
    ):
        """One extraction of all populations equals the sum of each.

        Args:
            test_grid (Grid):
                The test grid fixture.
            populations (list of Stars):
                The three populations fixture.
            masked (bool):
                Whether to mask on age.
        """
        # Get a model, optionally masked
        model = IncidentEmission(test_grid)
        if masked:
            model.add_mask("log10ages", "<", 7.3 * dimensionless)
        # The combined emission must be the sum of each population's
        combined = Stars.from_populations(populations)
        expected = sum(p.get_spectra(model).lnu for p in populations)
        np.testing.assert_allclose(
            combined.get_spectra(model).lnu, expected, rtol=1e-10
        )

    def test_named_access(self, test_grid):
        """Populations can be looked up by name with their own parameters.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Make a disk and a bulge with their own tau_v
        populations = [
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=sfh,
                metal_dist=0.01,
                initial_mass=mass * Msun,
                tau_v=tau_v,
            )
            for sfh, mass, tau_v in (
                (SFH.Constant(max_age=1e9 * yr), 1e9, 0.8),
                (
                    SFH.DelayedExponential(tau=5e8 * yr, max_age=8e9 * yr),
                    2e9,
                    0.2,
                ),
            )
        ]
        # Combine them by name, giving one tau_v per population
        disk, bulge = populations
        stars = Stars.from_populations(disk=disk, bulge=bulge)
        np.testing.assert_allclose(stars.tau_v, [0.8, 0.2])

        # Looking a population up gives its own parameters and mass
        bulge = stars["bulge"]
        assert bulge.npop == 1
        assert bulge.tau_v == 0.2
        np.testing.assert_allclose(bulge.initial_mass, 2e9 * Msun)
        np.testing.assert_allclose(stars[0].tau_v, 0.8)


class TestPopulationDescription:
    """Tests that the description of the populations is carried around."""

    @pytest.fixture
    def combined(self, test_grid):
        """Return two named populations with their own temperature.

        Args:
            test_grid (Grid):
                The test grid fixture.

        Returns:
            Stars:
                The combined populations.
        """
        return Stars.from_populations(
            **{
                name: Stars(
                    test_grid.log10ages,
                    test_grid.metallicities,
                    sf_hist=SFH.Constant(max_age=max_age),
                    metal_dist=0.01,
                    initial_mass=1e9 * Msun,
                    temperature=temperature,
                    tau_v=0.3,
                )
                for name, max_age, temperature in (
                    ("young", 50 * Myr, 30 * K),
                    ("old", 1 * Gyr, 50 * K),
                )
            }
        )

    def test_integrated_generator_needs_per_population(
        self, combined, test_grid
    ):
        """An integrated generator can't use a parameter per population.

        Args:
            combined (Stars):
                The combined populations fixture.
            test_grid (Grid):
                The test grid fixture.
        """
        # A greybody taking its temperature from the emitter (one per
        # population) on an integrated model
        incident = IncidentEmission(test_grid)
        attenuated = StellarEmissionModel(
            "attenuated", apply_to=incident, transformer=Calzetti2000()
        )
        model = StellarEmissionModel(
            "dust",
            generator=Greybody(
                emissivity=1.5, intrinsic=incident, attenuated=attenuated
            ),
        )

        # This must point to per_population=True rather than fail to
        # broadcast
        with pytest.raises(
            exceptions.InconsistentArguments, match="per_population=True"
        ):
            combined.get_spectra(model)

    def test_integrated_generator_with_its_own_value(
        self, combined, test_grid
    ):
        """An integrated generator can use its own value for a parameter.

        A value set on the generator overrides the emitter's, so the
        emitter's one per population is never used.

        Args:
            combined (Stars):
                The combined populations fixture.
            test_grid (Grid):
                The test grid fixture.
        """
        # A greybody with its own temperature on an integrated model
        incident = IncidentEmission(test_grid)
        attenuated = StellarEmissionModel(
            "attenuated", apply_to=incident, transformer=Calzetti2000()
        )
        model = StellarEmissionModel(
            "dust",
            generator=Greybody(
                temperature=40 * K,
                emissivity=1.5,
                intrinsic=incident,
                attenuated=attenuated,
            ),
        )

        # This must give the summed emission of the populations
        combined.get_spectra(model)
        expected = sum(
            combined[name].get_spectra(model).lnu for name in ("young", "old")
        )
        np.testing.assert_allclose(
            combined.spectra["dust"].lnu, expected, rtol=1e-10
        )

    def test_per_population_generator(self, combined, test_grid):
        """A per population generator gives each population its own row.

        Args:
            combined (Stars):
                The combined populations fixture.
            test_grid (Grid):
                The test grid fixture.
        """

        def make_model(per_population):
            """Make a greybody model taking the emitter's temperature.

            Args:
                per_population (bool):
                    Whether the model is per population.

            Returns:
                StellarEmissionModel:
                    The dust emission model.
            """
            incident = IncidentEmission(
                test_grid, per_population=per_population
            )
            attenuated = StellarEmissionModel(
                "attenuated",
                apply_to=incident,
                transformer=Calzetti2000(),
                per_population=per_population,
            )
            return StellarEmissionModel(
                "dust",
                generator=Greybody(
                    emissivity=1.5, intrinsic=incident, attenuated=attenuated
                ),
                per_population=per_population,
            )

        # Each row must match its population extracted on its own
        combined.get_spectra(make_model(True))
        for i, name in enumerate(("young", "old")):
            alone = combined[name].get_spectra(make_model(False))
            np.testing.assert_allclose(
                combined.population_spectra["dust"].lnu[i],
                alone.lnu,
                rtol=1e-10,
            )

    def test_units_survive_combining(self, combined):
        """Parameters with units keep them, per population or shared.

        Args:
            combined (Stars):
                The combined populations fixture.
        """
        # A differing parameter has one value per population, with units
        np.testing.assert_array_equal(combined.temperature, [30, 50] * K)
        assert combined["old"].temperature == 50 * K

        # A shared one stays a single value
        assert combined.tau_v == 0.3

    def test_unset_parameters_are_dropped(self, test_grid):
        """A parameter only some populations have set isn't combined.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Make one population with a temperature and one where it is None
        populations = [
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Constant(max_age=50 * Myr),
                metal_dist=0.01,
                initial_mass=1e9 * Msun,
                temperature=temperature,
            )
            for temperature in (30 * K, None)
        ]

        # Combining them warns and leaves the temperature unset
        with pytest.warns(match="Only some of the populations"):
            combined = Stars.from_populations(populations)
        assert getattr(combined, "temperature", None) is None

    def test_description_survives_remapping(self, combined, test_grid):
        """An earlier time or new axes keep the names and parameters.

        Args:
            combined (Stars):
                The combined populations fixture.
            test_grid (Grid):
                The test grid fixture.
        """
        # Loop over the two ways of remapping the populations
        for remapped in (
            combined.get_at_earlier_time(10 * Myr),
            combined.get_sfzh(
                test_grid.log10ages[::2], test_grid.metallicities
            ),
        ):
            assert remapped.population_names == ["young", "old"]
            np.testing.assert_array_equal(
                remapped.temperature, combined.temperature
            )
            assert remapped["old"].temperature == 50 * K
            assert remapped.tau_v == 0.3

    def test_earlier_time_then_addition_conserves_mass(self, test_grid):
        """Adding to Stars clipped at an axis age keeps every point's mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Put mass on three ages of the axes
        sfzh = np.zeros(
            (test_grid.log10ages.size, test_grid.metallicities.size)
        )
        sfzh[[2, 5, 8], 1] = (4.0, 3.0, 2.0)
        stars = Stars(test_grid.log10ages, test_grid.metallicities, sfzh=sfzh)

        # Going back to exactly the middle age leaves several zero width
        # bins at an age of zero, one of them holding mass
        earlier = stars.get_at_earlier_time(10 ** test_grid.log10ages[5] * yr)
        np.testing.assert_allclose(earlier.bin_masses.sum(), 5.0)

        # Adding rebins these onto shared edges without moving the mass
        combined = earlier + stars
        np.testing.assert_allclose(combined.bin_masses[0].sum(), 5.0)
        np.testing.assert_allclose(combined.bin_masses[1].sum(), 9.0)
        np.testing.assert_allclose(combined[0].sfzh, earlier.sfzh)


class TestPerPopulationEmission:
    """Tests for the emission of each population with its own parameters."""

    TAU_V = (0.1, 0.5, 1.2)
    FESC = (0.0, 0.2, 0.4)

    def _populations(self, test_grid):
        """Return three populations with their own tau_v and fesc.

        Args:
            test_grid (Grid):
                The test grid fixture.

        Returns:
            list of Stars:
                The three populations.
        """
        sfhs = (
            SFH.Constant(max_age=50 * Myr),
            SFH.DelayedExponential(tau=1e9 * yr, max_age=4e9 * yr),
            SFH.Gaussian(peak_age=5e8 * yr, sigma=1e8 * yr),
        )
        return [
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=sfh,
                metal_dist=ZDist.Normal(0.01, 0.005),
                initial_mass=1e9 * Msun,
                tau_v=tau_v,
                fesc=fesc,
                fesc_ly_alpha=0.1,
            )
            for sfh, tau_v, fesc in zip(sfhs, self.TAU_V, self.FESC)
        ]

    def test_integrated_model_needs_per_population(self, test_grid):
        """An integrated model can't apply a parameter per population.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Populations with their own tau_v and fesc must raise
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        combined = Stars.from_populations(self._populations(test_grid))
        with pytest.raises(
            exceptions.InconsistentArguments, match="per_population=True"
        ):
            combined.get_spectra(model)

        # A value shared by every population is fine
        shared = Stars.from_populations(
            [
                Stars(
                    test_grid.log10ages,
                    test_grid.metallicities,
                    sf_hist=1e7 * yr,
                    metal_dist=0.01,
                    initial_mass=1e9 * Msun,
                    tau_v=0.3,
                    fesc=0.1,
                    fesc_ly_alpha=0.1,
                )
                for _ in range(2)
            ]
        )
        shared.get_spectra(model)

    def test_mask_excluding_some_populations(self, test_grid):
        """A mask on a per population value excludes whole populations.

        The emission must then be that of the populations passing the mask,
        with any ranges along the bin axes still applied to them.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Combine the populations and get them on their own for comparison
        combined = Stars.from_populations(self._populations(test_grid))
        alone = self._populations(test_grid)

        # A mask on tau_v passes only the last two populations, and a mask
        # on age cuts through all of their bins
        mask = combined.get_mask("tau_v", 0.3, ">")
        mask = combined.get_mask("ages", 100 * Myr, "<", mask=mask)
        assert mask.shape == (3, len(combined.bin_axes), 2)
        np.testing.assert_array_equal(
            combined.get_population_mask(mask), [False, True, True]
        )

        def make_model(tau_v_mask, **kwargs):
            """Make an incident model masked on age and optionally tau_v.

            Args:
                tau_v_mask (bool):
                    Whether to also mask on tau_v.
                **kwargs (dict):
                    Any other arguments for the model.

            Returns:
                IncidentEmission:
                    The masked model.
            """
            model = IncidentEmission(test_grid, **kwargs)
            model.add_mask("ages", "<", 100 * Myr)
            if tau_v_mask:
                model.add_mask("tau_v", ">", 0.3 * dimensionless)
            return model

        # The integrated emission is that of the included populations
        spec = combined.get_spectra(make_model(True))
        expected = sum(
            pop.get_spectra(make_model(False)).lnu for pop in alone[1:]
        )
        np.testing.assert_allclose(spec.lnu, expected, rtol=1e-10)

        # Per population, the excluded population doesn't emit at all
        combined.get_spectra(make_model(True, per_population=True))
        pop_spec = combined.population_spectra["incident"].lnu
        assert np.all(pop_spec[0] == 0)
        np.testing.assert_allclose(pop_spec.sum(axis=0), expected, rtol=1e-10)

    def test_mask_excluding_every_population(self, test_grid):
        """A condition every population fails excludes them all.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        combined = Stars.from_populations(self._populations(test_grid))

        # No population has a tau_v this high, so the mask keeps a single
        # set of (empty) ranges and no population is included
        mask = combined.get_mask("tau_v", 5.0, ">")
        assert mask.ndim == 2
        assert not combined.get_population_mask(mask).any()

        # While a mask they all pass doesn't tell them apart
        mask = combined.get_mask("tau_v", 0.0, ">")
        assert combined.get_population_mask(mask) is None

    def test_per_population_aliases_per_particle(self, test_grid):
        """per_population is an alias of per_particle.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Setting either flag sets both
        model = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        assert model.per_population and model.per_particle
        model.set_per_population(False)
        assert not model.per_population and not model.per_particle

        # Setting them to different values raises
        with pytest.raises(exceptions.InconsistentArguments):
            IncidentEmission(
                test_grid, per_particle=True, per_population=False
            )

    def test_population_photometry(self, test_grid):
        """A Galaxy gets photometry for each of its Stars' populations.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Get some filters and per population spectra
        filters = FilterCollection(
            tophat_dict={
                "U": {"lam_eff": 3500 * angstrom, "lam_fwhm": 500 * angstrom},
                "V": {"lam_eff": 5500 * angstrom, "lam_fwhm": 800 * angstrom},
            },
            new_lam=test_grid.lam,
        )
        combined = Stars.from_populations(self._populations(test_grid))
        model = IncidentEmission(test_grid, per_population=True)
        combined.get_spectra(model)
        # The galaxy's photometry includes each population's
        galaxy = Galaxy(stars=combined, redshift=0.0)
        galaxy.get_photo_lnu(filters)
        photo = combined.population_photo_lnu[model.label]
        expected = combined.population_spectra[model.label].get_photo_lnu(
            filters
        )
        np.testing.assert_allclose(
            photo.photometry.value, expected.photometry.value
        )
        assert photo.photometry.shape == (2, 3)

    @pytest.mark.parametrize("bimodal", [False, True])
    def test_matches_separate_populations(self, test_grid, bimodal):
        """Per population parameters match each population on its own.

        One per population extraction of the combined Stars must give, for
        every emission in the model tree, each population's emission and
        their sum exactly as extracting each population separately with its
        own scalar parameters does.

        Args:
            test_grid (Grid):
                The test grid fixture.
            bimodal (bool):
                Whether to use the bimodal (birth cloud and ISM) model.
        """

        def make_model(per_population):
            """Make the model being tested.

            Args:
                per_population (bool):
                    Whether the model is per population.

            Returns:
                EmissionModel:
                    The model.
            """
            if bimodal:
                return BimodalPacmanEmission(
                    test_grid,
                    tau_v_ism="tau_v",
                    tau_v_birth="tau_v",
                    dust_curve_ism=Calzetti2000(),
                    dust_curve_birth=Calzetti2000(),
                    per_population=per_population,
                )
            return PacmanEmission(
                test_grid,
                dust_curve=Calzetti2000(),
                per_population=per_population,
            )

        # Get each population's emission on its own
        expected = {}
        for stars in self._populations(test_grid):
            stars.get_spectra(make_model(False))
            for label, sed in stars.spectra.items():
                expected.setdefault(label, []).append(sed.lnu.value)

        combined = Stars.from_populations(self._populations(test_grid))
        combined.tau_v = np.array(self.TAU_V)
        combined.get_spectra(make_model(True))

        # Every emission must match per population and in total
        for label, rows in expected.items():
            rows = np.array(rows)
            scale = np.abs(rows).max()
            np.testing.assert_allclose(
                combined.population_spectra[label].lnu.value,
                rows,
                rtol=0,
                atol=1e-12 * scale,
            )
            np.testing.assert_allclose(
                combined.spectra[label].lnu.value,
                rows.sum(axis=0),
                rtol=0,
                atol=1e-12 * scale,
            )

    def test_lines_match_separate_populations(self, test_grid):
        """Per population lines match each population on its own.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Get each population's lines on its own
        lines = test_grid.available_lines[:6]
        expected = {}
        for stars in self._populations(test_grid):
            stars.get_lines(
                lines, PacmanEmission(test_grid, dust_curve=Calzetti2000())
            )
            for label, lc in stars.lines.items():
                expected.setdefault(label, []).append(lc.luminosity.value)

        combined = Stars.from_populations(self._populations(test_grid))
        combined.tau_v = np.array(self.TAU_V)
        combined.get_lines(
            lines,
            PacmanEmission(
                test_grid, dust_curve=Calzetti2000(), per_population=True
            ),
        )

        # Every population's lines must match
        for label, rows in expected.items():
            rows = np.array(rows)
            np.testing.assert_allclose(
                combined.population_lines[label].luminosity.value,
                rows,
                rtol=0,
                atol=1e-12 * max(np.abs(rows).max(), 1.0),
            )


class TestPopulationAccessAndImaging:
    """Tests for named populations and their morphologies."""

    @staticmethod
    def _filters(test_grid):
        """Return two top hat filters on the grid's wavelengths.

        Args:
            test_grid (Grid):
                The test grid fixture.

        Returns:
            FilterCollection:
                A UV and a red top hat filter.
        """
        return FilterCollection(
            tophat_dict={
                "f1": {"lam_eff": 2000 * angstrom, "lam_fwhm": 400 * angstrom},
                "f2": {"lam_eff": 6000 * angstrom, "lam_fwhm": 1e3 * angstrom},
            },
            new_lam=test_grid.lam,
        )

    @staticmethod
    def _population(test_grid, sfh, tau_v, morphology=None):
        """Return a single population with its own tau_v and morphology.

        Args:
            test_grid (Grid):
                The test grid fixture.
            sfh (SFH.*):
                The star formation history of the population.
            tau_v (float):
                The V band optical depth of the population.
            morphology (MorphologyBase):
                The morphology of the population, if any.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=sfh,
            metal_dist=ZDist.Normal(0.01, 0.005),
            initial_mass=1e9 * Msun,
            tau_v=tau_v,
            fesc=0.1,
            fesc_ly_alpha=0.1,
            morphology=morphology,
        )

    def _bulge_and_disk(self, test_grid):
        """Return a bulge and a disk with different SFHs and morphologies.

        Args:
            test_grid (Grid):
                The test grid fixture.

        Returns:
            list of Stars:
                The bulge and the disk.
        """
        return [
            self._population(
                test_grid,
                SFH.DelayedExponential(tau=5e8 * yr, max_age=8e9 * yr),
                0.2,
                Sersic2D(r_eff=1 * kpc, sersic_index=4),
            ),
            self._population(
                test_grid,
                SFH.Constant(max_age=1e9 * yr),
                0.8,
                Sersic2D(
                    r_eff=4 * kpc, sersic_index=1, ellipticity=0.5, theta=0.3
                ),
            ),
        ]

    def test_morphology_must_describe_every_population(self, test_grid):
        """A population morphology for the wrong number of populations raises.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Three populations but only two annuli
        stars = Stars.from_populations(
            [
                self._population(test_grid, SFH.Constant(max_age=1e9 * yr), 0)
                for _ in range(3)
            ]
        )
        stars.morphology = Annuli(
            Sersic2D(r_eff=1 * kpc), unyt_array([0.0, 1.0, np.inf], kpc)
        )

        # Neither picking out a population nor combining makes sense
        with pytest.raises(
            exceptions.InconsistentArguments, match="describes 2 populations"
        ):
            stars[2]
        with pytest.raises(
            exceptions.InconsistentArguments, match="describes 2 populations"
        ):
            stars + stars

    def test_shared_population_morphology_is_repeated(self, test_grid):
        """Stars sharing one Annuli combine to an Annuli for each.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        annuli = Annuli(
            Sersic2D(r_eff=1 * kpc), np.array([0.0, 1.0, np.inf]) * kpc
        )
        pair = Stars.from_populations(
            [
                self._population(test_grid, SFH.Constant(max_age=age), 0.2)
                for age in (1e8 * yr, 1e9 * yr)
            ]
        )
        pair.morphology = annuli

        # Combining the pair with itself needs the two annuli twice over
        combined = pair + pair
        assert combined.npop == 4
        assert isinstance(combined.morphology, PerPopulation)
        assert combined.morphology.npop == 4

    def test_named_access(self, test_grid):
        """Populations can be looked up by name with their own parameters.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        bulge, disk = self._bulge_and_disk(test_grid)
        stars = Stars.from_populations(bulge=bulge, disk=disk)
        np.testing.assert_allclose(stars.tau_v, [0.2, 0.8])
        assert isinstance(stars.morphology, PerPopulation)
        disk = stars["disk"]
        assert disk.npop == 1
        assert disk.tau_v == 0.8
        assert disk.morphology.r_eff == 4 * kpc
        np.testing.assert_allclose(disk.initial_mass, 1e9 * Msun)
        np.testing.assert_allclose(stars[0].tau_v, 0.2)

    def test_images_of_several_models_at_once(self, test_grid):
        """Imaging several models together matches imaging each alone.

        Every model's images are made in a single call, which must give
        each model the images it would have on its own.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        per_pop = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        stars = Stars.from_populations(self._bulge_and_disk(test_grid))
        stars.get_spectra(per_pop)
        stars.get_population_photo_lnu(filters)

        # Image the models together and then each on its own
        labels = ("emergent", "incident", "intrinsic")
        together = stars.get_images_luminosity(
            *labels, fov=20 * kpc, instrument=imager
        )
        for label in labels:
            alone = stars.get_images_luminosity(
                label, fov=20 * kpc, instrument=imager
            )
            for code in filters.filter_codes:
                np.testing.assert_allclose(
                    together[label][code].arr, alone[code].arr, rtol=1e-12
                )
                assert together[label][code].units == alone[code].units

    def test_images_of_models_in_different_units(self, test_grid):
        """Models whose photometry is in different units image correctly.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        per_pop = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        stars = Stars.from_populations(self._bulge_and_disk(test_grid))
        stars.get_spectra(per_pop)
        stars.get_population_photo_lnu(filters)

        # Image one model on its own, then give its photometry other units
        alone = stars.get_images_luminosity(
            "incident", fov=20 * kpc, instrument=imager
        )
        incident = stars.population_photo_lnu["incident"]
        convert_in_place(incident.photometry, "W/Hz")

        # Imaging it alongside another model must give the same images
        together = stars.get_images_luminosity(
            "emergent", "incident", fov=20 * kpc, instrument=imager
        )
        for code in filters.filter_codes:
            image = together["incident"][code]
            np.testing.assert_allclose(
                image.arr
                * get_attr_unit_conversion(image.units, alone[code].units),
                alone[code].arr,
                rtol=1e-10,
            )

    def test_indexed_population_images(self, test_grid):
        """A population looked up by name is imaged like it is on its own.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())

        # Image the disk on its own
        _, disk = self._bulge_and_disk(test_grid)
        disk.get_spectra(model)
        disk.get_photo_lnu(filters)
        expected = disk.get_images_luminosity(
            "emergent", fov=20 * kpc, instrument=imager
        )["f1"].arr

        # Image the disk taken from the combined populations
        per_pop = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        stars = Stars.from_populations(*self._bulge_and_disk(test_grid))
        stars.get_spectra(per_pop)
        disk = stars[1]
        disk.get_photo_lnu(filters)
        image = disk.get_images_luminosity(
            "emergent", fov=20 * kpc, instrument=imager
        )["f1"].arr

        # It must have its own parameters and the disk's image
        assert disk.model_param_cache["attenuated"]["tau_v"] == 0.8
        np.testing.assert_allclose(
            image, expected, rtol=0, atol=1e-12 * expected.max()
        )

    def test_bulge_and_disk_images(self, test_grid):
        """Images, cubes and line maps are the sum over the populations.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        ifu = Instrument(
            "ifu",
            resolution=0.5 * kpc,
            lam=np.linspace(1500, 7000, 20) * angstrom,
        )
        lines = test_grid.available_lines[:3]
        line_imager = Instrument("lines", line_ids=lines, resolution=0.2 * kpc)
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())

        expected = {"image": 0, "cube": 0, "map": 0}
        for stars in self._bulge_and_disk(test_grid):
            stars.get_spectra(model)
            stars.get_lines(lines, model)
            stars.get_photo_lnu(filters)
            expected["image"] += stars.get_images_luminosity(
                "emergent", fov=20 * kpc, instrument=imager
            )["f1"].arr
            expected["cube"] += stars.get_data_cube(
                "emergent", fov=20 * kpc, instrument=ifu
            ).arr
            expected["map"] += stars.get_line_maps_luminosity(
                "emergent",
                line_ids=lines,
                fov=20 * kpc,
                instrument=line_imager,
            )[lines[0]].arr

        per_pop = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        stars = Stars.from_populations(self._bulge_and_disk(test_grid))
        stars.get_spectra(per_pop)
        stars.get_lines(lines, per_pop)
        stars.get_population_photo_lnu(filters)
        image = stars.get_images_luminosity(
            "emergent", fov=20 * kpc, instrument=imager
        )["f1"].arr
        cube = stars.get_data_cube(
            "emergent", fov=20 * kpc, instrument=ifu
        ).arr
        line_map = stars.get_line_maps_luminosity(
            "emergent", line_ids=lines, fov=20 * kpc, instrument=line_imager
        )[lines[0]].arr
        for name, result in (
            ("image", image),
            ("cube", cube),
            ("map", line_map),
        ):
            np.testing.assert_allclose(
                result,
                expected[name],
                rtol=0,
                atol=1e-12 * expected[name].max(),
            )

        # The image holds the populations' light, less the little of it
        # falling outside the field of view
        total = stars.population_photo_lnu["emergent"]["f1"].ndview.sum()
        assert 0.95 * total < image.sum() < total

    def test_single_annulus_images_without_population_photometry(
        self, test_grid
    ):
        """One annulus taken from a Stars is imaged like any population.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        model = PacmanEmission(test_grid, dust_curve=Calzetti2000())
        stars = Stars.from_populations(
            [
                self._population(
                    test_grid, SFH.Constant(max_age=(2 + 4 * i) * 1e8 * yr), 0
                )
                for i in range(2)
            ]
        )
        stars.morphology = Annuli(
            Sersic2D(r_eff=3 * kpc, sersic_index=1),
            np.array([0, 2, np.inf]) * kpc,
        )

        # The inner annulus is wholly inside the image, so with only the
        # integrated photometry it should hold all of its light
        inner = stars[0]
        inner.get_spectra(model)
        inner.get_photo_lnu(filters)
        image = inner.get_images_luminosity(
            "emergent", fov=30 * kpc, instrument=imager
        )["f1"].arr
        np.testing.assert_allclose(
            image.sum(), inner.photo_lnu["emergent"]["f1"].value, rtol=1e-3
        )

    def test_population_morphology_needs_population_photometry(
        self, test_grid
    ):
        """Imaging populations without their photometry says what to do.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        model = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )

        # Only get the integrated photometry of a bulge and disk
        stars = Stars.from_populations(self._bulge_and_disk(test_grid))
        stars.get_spectra(model)
        stars.get_photo_lnu(filters)
        with pytest.raises(
            exceptions.MissingPhotometryType, match="per_population"
        ):
            stars.get_images_luminosity(
                "emergent", fov=20 * kpc, instrument=imager
            )

    def test_annuli_images(self, test_grid):
        """An Annuli image is the sum of each annulus imaged on its own.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.2 * kpc)
        model = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        annuli = Annuli(
            Sersic2D(r_eff=3 * kpc, sersic_index=1),
            np.array([0, 1, 2, 4, 7, np.inf]) * kpc,
        )
        populations = [
            self._population(
                test_grid,
                SFH.Constant(max_age=(2 + 4 * i) * 1e8 * yr),
                0.2 * i,
            )
            for i in range(5)
        ]
        stars = Stars.from_populations(populations)
        stars.morphology = annuli
        stars.get_spectra(model)
        stars.get_population_photo_lnu(filters)
        image = stars.get_images_luminosity(
            "emergent", fov=30 * kpc, instrument=imager
        )["f1"].arr

        expected = 0
        for i, population in enumerate(populations):
            population.morphology = annuli.get_population_morphology(i)
            population.get_spectra(model)
            population.get_photo_lnu(filters)
            expected += population.get_images_luminosity(
                "emergent", fov=30 * kpc, instrument=imager
            )["f1"].arr
        # (each Annuli refines the pixels near its own edges, so the
        # sampling differs slightly between them)
        np.testing.assert_allclose(
            image, expected, rtol=0, atol=1e-4 * expected.max()
        )

        # The annuli inside the image hold exactly their light, and the
        # outer one loses only what lies beyond the image (at least the
        # light within the inscribed 15 kpc ellipse is kept)
        lums = stars.population_photo_lnu["emergent"]["f1"].value
        frac = annuli.profile.get_enclosed_fraction(np.array([7, 15]) * kpc)
        kept = (frac[1] - frac[0]) / (1 - frac[0])
        assert image.sum() <= lums.sum() * (1 + 1e-10)
        assert image.sum() >= lums[:-1].sum() + kept * lums[-1]

    def test_pipeline(self, test_grid):
        """Multi population parametric galaxies run through a Pipeline.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        filters = self._filters(test_grid)
        imager = Instrument("img", filters=filters, resolution=0.5 * kpc)
        model = PacmanEmission(
            test_grid, dust_curve=Calzetti2000(), per_population=True
        )
        galaxies = [
            Galaxy(Stars.from_populations(self._bulge_and_disk(test_grid)))
            for _ in range(3)
        ]
        pipeline = Pipeline(emission_model=model, nthreads=1, verbose=0)
        pipeline.add_galaxies(list(galaxies))
        pipeline.get_spectra()
        pipeline.get_photometry_luminosities(imager)
        pipeline.get_lines(test_grid.available_lines[:3])
        pipeline.get_images_luminosity(imager, fov=20 * kpc)
        pipeline.run()

        # The Pipeline adapts its model to its instruments so compare with a
        # fresh one
        direct = Stars.from_populations(self._bulge_and_disk(test_grid))
        direct.get_spectra(
            PacmanEmission(
                test_grid, dust_curve=Calzetti2000(), per_population=True
            )
        )
        np.testing.assert_allclose(
            np.asarray(
                pipeline.io_buffers.lnu_spectra["Stars"]["emergent"][0]
            ),
            direct.spectra["emergent"].lnu.value,
            rtol=1e-10,
        )

        # And the images are those of the populations imaged directly
        direct.get_population_photo_lnu(filters)
        image = direct.get_images_luminosity(
            "emergent", fov=20 * kpc, instrument=imager
        )["f1"].arr
        images = pipeline.io_buffers.images_lum["Stars"]["img"]["emergent"]
        for galaxy_image in np.asarray(images["f1"]):
            np.testing.assert_allclose(
                galaxy_image, image, rtol=0, atol=1e-10 * image.max()
            )


class TestFromBinned:
    """Tests for creating Stars from binned masses."""

    EDGES = np.array([2e9, 5e8, 1e8, 1e7, 1e6])
    METALS = np.array([0.002, 0.006, 0.014, 0.02])

    def test_matches_constant_bins(self, test_grid):
        """Binned masses equal the same bins built from constant SFHs.

        Lookback (decreasing) age edges with one metallicity per age bin
        (zero width metallicity bins) must give exactly the emission of a
        constant SFH in each bin.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        model = IncidentEmission(test_grid)
        bin_masses = np.array([3e8, 1e8, 5e7, 1e7])
        z_edges = np.repeat(self.METALS, 2)
        masses = np.zeros((4, z_edges.size - 1))
        masses[np.arange(4), 2 * np.arange(4)] = bin_masses
        binned = Stars.from_binned(
            self.EDGES,
            z_edges,
            masses,
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )

        constant = None
        for i in range(4):
            stars = Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Constant(
                    min_age=self.EDGES[i + 1] * yr, max_age=self.EDGES[i] * yr
                ),
                metal_dist=ZDist.DeltaConstant(metallicity=self.METALS[i]),
                initial_mass=bin_masses[i] * Msun,
            )
            constant = stars if constant is None else constant + stars
        np.testing.assert_allclose(
            binned.initial_mass, bin_masses.sum() * Msun
        )
        np.testing.assert_allclose(
            binned.get_spectra(model).lnu,
            constant.get_spectra(model).lnu,
            rtol=1e-10,
        )

    def test_populations_and_parameters(self, test_grid):
        """Several populations can be binned at once with their own names.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Bin three named populations with their own tau_v
        masses = np.random.default_rng(5).random((3, 4, 2))
        stars = Stars.from_binned(
            self.EDGES,
            np.array([0.001, 0.01, 0.03]),
            masses,
            names=["a", "b", "c"],
            tau_v=np.array([0.1, 0.2, 0.3]),
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )

        # Each population keeps its own parameters and mass
        assert stars.npop == 3
        assert stars["b"].tau_v == 0.2
        np.testing.assert_allclose(
            stars["c"].initial_mass, masses[2].sum() * Msun
        )

    def test_single_precision_inputs(self, test_grid):
        """Single precision inputs with units are stored as doubles.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = Stars.from_binned(
            (self.EDGES / 1e6).astype(np.float32) * Myr,
            self.METALS.astype(np.float32),
            np.ones((4, 3), dtype=np.float32) * Msun,
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )

        # The edges are in yr and everything is double precision
        np.testing.assert_allclose(
            stars.get_bin_edges("ages"), self.EDGES[::-1] * yr
        )
        assert stars.get_bin_edges("ages").dtype == np.float64
        assert stars.bin_masses.dtype == np.float64

        # So the extraction accepts them
        stars.get_spectra(IncidentEmission(test_grid))

    def test_nothing_is_mapped_until_needed(self, test_grid):
        """The SFZH, SFH and metallicity distribution are lazy.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Bin some masses, which shouldn't map them onto the axes
        stars = Stars.from_binned(
            self.EDGES,
            self.METALS,
            np.ones((4, 3)),
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )
        assert stars._sfzh_view is None

        # They are mapped once the SFH or metallicities are asked for
        np.testing.assert_allclose(stars.sf_hist, stars.sfzh.sum(axis=1))
        np.testing.assert_allclose(stars.metal_dist, stars.sfzh.sum(axis=0))
        np.testing.assert_allclose(stars.sf_hist.sum(), 12.0)

    def test_default_axes(self):
        """The axes default to the distinct positive bin edges."""
        # Lookback edges ending at zero with zero width metallicity bins
        stars = Stars.from_binned(
            self.EDGES,
            np.repeat(self.METALS[:2], 2),
            np.ones((4, 3)),
        )

        # The axes are the positive edges, and the view holds all the mass
        np.testing.assert_allclose(stars.log10ages, np.log10(self.EDGES[::-1]))
        np.testing.assert_allclose(stars.metallicities, self.METALS[:2])
        np.testing.assert_allclose(stars.sfzh.sum(), 12.0)

        # Too few distinct edges to make an axis must raise
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_binned(
                np.array([0.0, 1e7]), np.array([0.01, 0.01]), np.ones((1, 1))
            )

    def test_bad_shapes_raise(self, test_grid):
        """Masses must match the edges.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_binned(
                self.EDGES,
                np.array([0.001, 0.01]),
                np.ones((3, 1)),
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )

    def test_nan_masses_warn_and_hold_no_mass(self, test_grid):
        """NaN masses are zeroed with a warning.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Bin masses with one NaN, leaving the caller's array alone
        masses = np.ones((4, 2))
        masses[0, 0] = np.nan
        with pytest.warns(RuntimeWarning, match="1 NaN"):
            stars = Stars.from_binned(
                self.EDGES,
                np.array([0.001, 0.01, 0.03]),
                masses,
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )

        # The NaN bin holds no mass
        np.testing.assert_allclose(stars.initial_mass.value, 7.0)
        assert np.isnan(masses[0, 0])

    @pytest.mark.parametrize(
        "masses, names",
        [
            (np.ones(4), None),
            (np.full((4, 2), np.inf), None),
            (np.full((4, 2), -1.0), None),
            (np.ones((2, 4, 2)), ["disk", "disk"]),
        ],
    )
    def test_bad_masses_and_names_raise(self, test_grid, masses, names):
        """Bad masses (1D, Inf or negative) and repeated names are refused.

        Args:
            test_grid (Grid):
                The test grid fixture.
            masses (np.ndarray):
                The bin masses to try.
            names (list of str):
                The population names to try, or None.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_binned(
                self.EDGES,
                np.array([0.001, 0.01, 0.03]),
                masses,
                names=names,
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )


def test_scale_mass_by_luminosity_rescales_sfh(test_grid, filters_UVJ):
    """Rescaling the mass keeps the SFH and metal dist in step with SFZH."""
    # Make some stars with spectra to scale
    stars = Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=SFH.Constant(max_age=100 * Myr),
        metal_dist=ZDist.DeltaConstant(metallicity=0.01),
        initial_mass=1e9 * Msun,
    )
    model = IncidentEmission(test_grid)
    stars.get_spectra(model)

    # Scale the mass to double the luminosity in the V band
    vband = filters_UVJ["V"]
    lum = stars.spectra[model.label].get_photo_lnu(filters_UVJ)["V"]
    stars.scale_mass_by_luminosity(2 * lum, vband, model.label)

    # The SFH and metal dist are the rescaled SFZH's projections, and the
    # SFH carries the rescaled mass (roughly double, the filter integrals
    # differ slightly)
    np.testing.assert_allclose(stars.sfh, np.sum(stars.sfzh, axis=1))
    np.testing.assert_allclose(stars.metal_dist, np.sum(stars.sfzh, axis=0))
    np.testing.assert_allclose(np.sum(stars.sfh), 2e9, rtol=1e-3)


def test_scale_mass_rescales_population_spectra(test_grid, filters_UVJ):
    """Rescaling the mass keeps each population's spectra in step.

    Args:
        test_grid (Grid):
            The test grid fixture.
        filters_UVJ (FilterCollection):
            The UVJ filters fixture.
    """
    # Make two populations with integrated and per population spectra
    stars = Stars.from_populations(
        [
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Constant(max_age=max_age),
                metal_dist=0.01,
                initial_mass=1e9 * Msun,
            )
            for max_age in (50 * Myr, 1 * Gyr)
        ]
    )
    model = IncidentEmission(test_grid, per_population=True)
    stars.get_spectra(model)

    # Get the photometry of each population (from a single label)
    stars.get_population_photo_lnu(filters_UVJ, limit_to=model.label)
    assert model.label in stars.population_photo_lnu

    # Scale the mass to double the luminosity in the V band
    lum = stars.spectra[model.label].get_photo_lnu(filters_UVJ)["V"]
    stars.scale_mass_by_luminosity(2 * lum, filters_UVJ["V"], model.label)

    # The populations still sum to the integrated spectra
    np.testing.assert_allclose(
        stars.population_spectra[model.label].lnu.sum(axis=0),
        stars.spectra[model.label].lnu,
    )

    # And the photometry of the unscaled spectra is gone
    assert stars.population_photo_lnu == {}
    assert stars.population_spectra[model.label].photo_lnu is None


def test_sfzh_shape_is_validated(test_grid):
    """An explicit SFZH that doesn't match the axes must raise.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # A 1D array would otherwise broadcast along the age axis
    with pytest.raises(exceptions.InconsistentArguments):
        Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sfzh=np.ones(test_grid.metallicities.size),
        )


def test_float32_axes_sfzh_spectra(test_grid):
    """An explicit SFZH on float32 axes still produces spectra.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Make some stars on float32 axes from an explicit SFZH
    stars = Stars(
        test_grid.log10ages.astype(np.float32),
        test_grid.metallicities,
        sfzh=np.ones((test_grid.log10ages.size, test_grid.metallicities.size)),
    )

    # The spectra must be finite and non-zero
    model = IncidentEmission(test_grid)
    sed = stars.get_spectra(model)
    assert np.all(np.isfinite(sed.lnu))
    assert np.sum(sed.lnu) > 0


def test_instant_sf_not_modified(test_grid):
    """Building Stars from an instantaneous SFH leaves its units alone.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Make some stars with an instantaneous SFH in Myr
    age = 10 * Myr
    Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=age,
        metal_dist=0.01,
    )

    # The age must still be in Myr
    assert age.units == Myr
    assert age.value == 10


def test_scale_mass_single_population_spectra(test_grid, filters_UVJ):
    """Rescaling one population's mass scales its spectra only once.

    Args:
        test_grid (Grid):
            The test grid fixture.
        filters_UVJ (FilterCollection):
            The UVJ filters fixture.
    """
    # Make a single population with integrated and per population spectra
    stars = Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=SFH.Constant(max_age=100 * Myr),
        metal_dist=0.01,
        initial_mass=1e9 * Msun,
    )
    model = IncidentEmission(test_grid, per_population=True)
    stars.get_spectra(model)

    # Scale the mass to double the luminosity in the V band
    lum = stars.spectra[model.label].get_photo_lnu(filters_UVJ)["V"]
    stars.scale_mass_by_luminosity(2 * lum, filters_UVJ["V"], model.label)

    # Both spectra must be doubled (not quadrupled, the filter integrals
    # differ slightly) and still agree
    new_lum = stars.spectra[model.label].get_photo_lnu(filters_UVJ)["V"]
    np.testing.assert_allclose(new_lum.value, 2 * lum.value, rtol=1e-3)
    np.testing.assert_allclose(
        stars.population_spectra[model.label].lnu[0],
        stars.spectra[model.label].lnu,
    )


def test_combined_parameters_keep_units(test_grid):
    """Combining parameters with units converts them to the first's units.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Make two populations with a parameter in different units
    populations = [
        Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=10 * Myr,
            metal_dist=0.01,
            initial_mass=1e8 * Msun,
            timescale=timescale,
        )
        for timescale in (1 * Myr, 1 * Gyr)
    ]

    # The combined parameter is in the first population's units
    combined = Stars.from_populations(populations)
    assert combined.timescale.units == Myr
    np.testing.assert_allclose(combined.timescale.value, [1.0, 1000.0])

    # And the originals are untouched
    assert populations[1].timescale.units == Gyr


def test_masked_population_lines_match_integrated(test_grid):
    """Masked per population lines sum to the masked integrated lines.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Make two populations spanning the mask's age threshold
    populations = [
        Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=max_age),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
        )
        for max_age in (50 * Myr, 1 * Gyr)
    ]
    lines = test_grid.available_lines[:4]
    mask = {"mask_attr": "ages", "mask_thresh": 20 * Myr, "mask_op": "<"}

    # Get the masked lines per population and integrated
    per_pop = Stars.from_populations(populations)
    per_pop.get_lines(
        lines, IncidentEmission(test_grid, per_population=True, **mask)
    )
    integrated = Stars.from_populations(populations)
    integrated.get_lines(lines, IncidentEmission(test_grid, **mask))

    # Both the luminosities and continua must agree
    pop_lines = per_pop.population_lines["incident"]
    int_lines = integrated.lines["incident"]
    np.testing.assert_allclose(
        pop_lines.luminosity.sum(axis=0), int_lines.luminosity
    )
    np.testing.assert_allclose(
        pop_lines.continuum.sum(axis=0), int_lines.continuum
    )


class TestPopulationInterface:
    """Tests for naming, indexing and iterating over populations."""

    @staticmethod
    def _stars(test_grid, max_age):
        """Make a single population.

        Args:
            test_grid (Grid):
                The test grid fixture.
            max_age (unyt_quantity):
                The age of the oldest stars.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=max_age),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
        )

    def test_named_populations(self, test_grid):
        """Keyword populations are named, positional ones keep their names.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Name two populations by keyword
        stars = Stars.from_populations(
            disk=self._stars(test_grid, 50 * Myr),
            bulge=self._stars(test_grid, 1 * Gyr),
        )
        assert stars.population_names == ["disk", "bulge"]

        # A positional Stars keeps its names alongside new named ones, and a
        # single list works as well as positional arguments
        more = Stars.from_populations(
            stars, halo=self._stars(test_grid, 5 * Myr)
        )
        assert more.population_names == ["disk", "bulge", "halo"]
        listed = Stars.from_populations([stars, more["halo"]])
        assert listed.population_names == ["disk", "bulge", "halo"]

        # A named Stars must hold a single population
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_populations(both=stars)

    def test_lost_names_warn(self, test_grid):
        """Combining named and unnamed populations warns the names are lost.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Combine a named Stars with an unnamed one
        named = Stars.from_populations(disk=self._stars(test_grid, 50 * Myr))
        with pytest.warns(RuntimeWarning, match="unique name"):
            combined = named + self._stars(test_grid, 1 * Gyr)
        assert combined.population_names is None

    def test_population_keeps_its_emission(self, test_grid):
        """A population taken out keeps its row of the emission.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Get the per population spectra and lines of two populations
        stars = Stars.from_populations(
            disk=self._stars(test_grid, 50 * Myr),
            bulge=self._stars(test_grid, 1 * Gyr),
        )
        model = IncidentEmission(test_grid, per_population=True)
        stars.get_spectra(model)
        stars.get_lines(test_grid.available_lines[:3], model)

        # The bulge's own emission is its row, in its own buffers
        bulge = stars["bulge"]
        np.testing.assert_allclose(
            bulge.spectra["incident"].lnu,
            stars.population_spectra["incident"].lnu[1],
        )
        np.testing.assert_allclose(
            bulge.lines["incident"].luminosity,
            stars.population_lines["incident"].luminosity[1],
        )
        assert not np.shares_memory(
            bulge.spectra["incident"].lnu,
            stars.population_spectra["incident"].lnu,
        )
        assert not np.shares_memory(
            bulge.lines["incident"].luminosity,
            stars.population_lines["incident"].luminosity,
        )

    def test_population_keeps_its_observed_emission(self, test_grid):
        """A population taken out keeps its row of the observed spectra.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Get the observed per population spectra of two populations
        stars = Stars.from_populations(
            disk=self._stars(test_grid, 50 * Myr),
            bulge=self._stars(test_grid, 1 * Gyr),
        )
        stars.get_spectra(IncidentEmission(test_grid, per_population=True))
        sed = stars.population_spectra["incident"]
        sed.get_fnu(Planck18, 1.0)

        # The bulge's observed spectra is its row, at the same redshift
        bulge = stars["bulge"].spectra["incident"]
        assert bulge.redshift == 1.0
        np.testing.assert_allclose(bulge.fnu, sed.fnu[1])
        np.testing.assert_allclose(bulge.obslam, sed.obslam)

    def test_iteration(self, test_grid):
        """Iterating gives each population in turn.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Iterate over two named populations
        stars = Stars.from_populations(
            disk=self._stars(test_grid, 50 * Myr),
            bulge=self._stars(test_grid, 1 * Gyr),
        )
        names = [pop.population_names[0] for pop in stars]
        assert names == ["disk", "bulge"]


class TestPopulationEdgeCases:
    """Tests for combining and binning populations in awkward cases."""

    @staticmethod
    def _make(**kwargs):
        """Make a constant SFH population with the given parameters.

        Args:
            **kwargs (dict):
                Any other arguments for the Stars.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            np.linspace(6, 9, 31),
            np.array([1e-3, 1e-2]),
            sf_hist=SFH.Constant(max_age=100 * Myr),
            metal_dist=0.005,
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    def test_row_of_population_values(self):
        """A value per population given as a row can be indexed."""
        stars = Stars.from_populations(
            self._make(tau_v=0.1), self._make(tau_v=0.2)
        )
        stars.tau_v = stars.tau_v.reshape(1, -1)
        assert stars[1].tau_v == 0.2

    def test_column_of_population_values(self):
        """A value per population given as a column can be combined."""
        stars = Stars.from_populations(
            self._make(tau_v=0.1), self._make(tau_v=0.2)
        )
        stars.tau_v = stars.tau_v.reshape(-1, 1)
        combined = Stars.from_populations(stars, self._make(tau_v=0.3))
        np.testing.assert_allclose(combined.tau_v, [0.1, 0.2, 0.3])

    def test_mask_threshold_in_other_dimensionless_units(self):
        """A dimensionless threshold in other units is converted."""
        # Metallicity points at 0.1% and 1%, masking above 0.5%
        mask = self._make().get_mask(
            "metallicities", unyt_quantity(0.5, "percent"), ">"
        )
        assert mask[1, 0] == pytest.approx(0.005)

    @staticmethod
    def _stars(test_grid, **kwargs):
        """Make a single young population.

        Args:
            test_grid (Grid):
                The test grid fixture.
            **kwargs (dict):
                Any parameters for the Stars.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=SFH.Constant(max_age=50 * Myr),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    def test_parameter_on_some_populations_warns(self, test_grid):
        """A parameter only some populations have is dropped with a warning.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Only the first population has a tau_v (in either order)
        with pytest.warns(RuntimeWarning, match="Only some"):
            combined = self._stars(test_grid, tau_v=0.5) + self._stars(
                test_grid
            )
        assert getattr(combined, "tau_v", None) is None
        with pytest.warns(RuntimeWarning, match="Only some"):
            combined = self._stars(test_grid) + self._stars(
                test_grid, tau_v=0.5
            )
        assert getattr(combined, "tau_v", None) is None

    def test_mixed_units_warn(self, test_grid):
        """A parameter given with and without units is dropped with a warning.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Combine a plain value with one carrying units
        with pytest.warns(RuntimeWarning, match="with units"):
            combined = Stars.from_populations(
                self._stars(test_grid, timescale=1e7),
                self._stars(test_grid, timescale=10 * Myr),
            )
        assert getattr(combined, "timescale", None) is None

    def test_fixed_axis_with_population_mask(self, test_grid):
        """A population mask works with a model fixing a bin axis.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Two populations, only the first passing the tau_v mask
        stars = self._stars(test_grid, tau_v=0.3) + self._stars(
            test_grid, tau_v=0.7
        )
        mask = {
            "mask_attr": "tau_v",
            "mask_thresh": 0.5 * dimensionless,
            "mask_op": "<",
        }

        # The integrated emission is the first population's alone
        sed = stars.get_spectra(
            IncidentEmission(test_grid, metallicity=0.01, **mask)
        )
        alone = stars[0].get_spectra(
            IncidentEmission(test_grid, metallicity=0.01)
        )
        np.testing.assert_allclose(sed.lnu, alone.lnu)

        # And per population, the second population emits nothing
        stars.get_spectra(
            IncidentEmission(
                test_grid,
                metallicity=0.01,
                per_population=True,
                label="per_pop",
                **mask,
            )
        )
        per_pop = stars.population_spectra["per_pop"].lnu
        np.testing.assert_allclose(per_pop[0], alone.lnu)
        assert not np.any(per_pop[1])

    def test_single_population_lines_own_their_buffers(self, test_grid):
        """A single population's lines don't share the integrated buffers.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Get the per population lines of a single population (every line,
        # since picking out a subset would copy them anyway)
        stars = self._stars(test_grid)
        stars.get_lines(
            test_grid.available_lines,
            IncidentEmission(test_grid, per_population=True),
        )

        # They match the integrated lines without sharing memory
        for attr in ("luminosity", "continuum"):
            pop = getattr(stars.population_lines["incident"], attr)
            integrated = getattr(stars.lines["incident"], attr)
            np.testing.assert_allclose(pop[0], integrated)
            assert not np.shares_memory(pop, integrated)

    def test_fixed_axis_with_every_population_excluded(self, test_grid):
        """Excluded populations don't trip the fixed axis mask check.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Two populations, neither passing the tau_v mask
        stars = self._stars(test_grid, tau_v=0.3) + self._stars(
            test_grid, tau_v=0.7
        )

        # Fix the metallicity and also mask the emitter's metallicities,
        # which is only refused for populations that still contribute
        model = IncidentEmission(
            test_grid, log10metallicities=-2.0, per_population=True
        )
        model.add_mask("tau_v", ">", 5.0 * dimensionless)
        model.add_mask("metallicities", "<", 0.02 * dimensionless)
        stars.get_spectra(model)

        # Nothing emits
        assert not np.any(stars.population_spectra["incident"].lnu)

    def test_population_mask_flattens_values(self, test_grid):
        """One value per population is compared as a vector.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Two populations with their tau_v in a column
        stars = Stars.from_binned(
            np.array([0.0, 1e7]),
            np.array([0.001, 0.02]),
            np.ones((2, 1, 1)),
            tau_v=np.array([[0.3], [0.7]]),
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )

        # Only the first passes
        np.testing.assert_array_equal(
            stars.get_population_mask(stars.get_mask("tau_v", 0.5, "<")),
            [True, False],
        )

    def test_from_binned_leaves_inputs_alone(self, test_grid):
        """Binning doesn't convert the caller's arrays.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Decreasing edges in Myr and masses in kg
        age_edges = np.array([10.0, 1.0, 0.0]) * Myr
        masses = np.array([[1.0], [2.0]]) * 1e30 * kg
        stars = Stars.from_binned(
            age_edges,
            np.array([0.001, 0.02]),
            masses,
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )

        # The inputs are unchanged
        assert age_edges.units == Myr
        np.testing.assert_allclose(age_edges.value, [10.0, 1.0, 0.0])
        assert masses.units == kg
        np.testing.assert_allclose(masses.value, [[1e30], [2e30]])

        # And the Stars holds them in yr and Msun
        np.testing.assert_allclose(
            stars.get_bin_edges("ages", values_only=True), [0.0, 1e6, 1e7]
        )
        np.testing.assert_allclose(
            stars.initial_mass.value, 3e30 / (1 * Msun).in_base("mks").value
        )

    def test_from_binned_rejects_mass(self, test_grid):
        """Binned masses can't also be given a total mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_binned(
                np.array([0.0, 1e7]),
                np.array([0.001, 0.02]),
                np.ones((1, 1)),
                initial_mass=1e9 * Msun,
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )


def _write_axis_grid(tmp_path, test_grid, axis, values, units):
    """Write a grid with a third axis and return it.

    The incident spectra of the test grid are scaled by a different factor
    at each value of the third axis, so it changes the emission.

    Args:
        tmp_path (Path):
            The temporary directory to write the grid to.
        test_grid (Grid):
            The test grid fixture.
        axis (str):
            The name of the third axis.
        values (np.ndarray of float):
            The three values along the third axis.
        units (str):
            The units of the third axis.

    Returns:
        Grid:
            The grid with the third axis.
    """
    import h5py

    from synthesizer.grid import Grid

    nlam = 100
    spectra = test_grid.spectra["incident"][..., ::50][..., :nlam]
    spectra = spectra[:, :, None, :] * np.array([1.0, 3.0, 10.0])[:, None]
    with h5py.File(tmp_path / f"{axis}_grid.hdf5", "w") as hf:
        hf.attrs["axes"] = ["ages", "metallicities", axis]
        hf.attrs["WeightVariable"] = "initial_masses"
        for name, axis_values, axis_units in (
            ("ages", test_grid._axes_values["ages"], "yr"),
            ("metallicities", test_grid.metallicities, "dimensionless"),
            (axis, values, units),
        ):
            hf[f"axes/{name}"] = axis_values
            hf[f"axes/{name}"].attrs["Units"] = axis_units
            hf[f"axes/{name}"].attrs["log_on_read"] = True
        hf["spectra/incident"] = spectra
        hf["spectra/incident"].attrs["Units"] = "erg/(Hz*s)"
        hf["spectra/wavelength"] = test_grid.lam.value[::50][:nlam]
        hf["spectra/wavelength"].attrs["Units"] = "Å"
        hf["star_fraction"] = test_grid.stellar_fraction
    return Grid(f"{axis}_grid.hdf5", grid_dir=str(tmp_path), ignore_lines=True)


@pytest.fixture
def u_grid(tmp_path, test_grid):
    """Write a grid with an ionisation parameter axis and return it.

    Args:
        tmp_path (Path):
            The temporary directory to write the grid to.
        test_grid (Grid):
            The test grid fixture.

    Returns:
        Grid:
            The grid with an ionisation parameter axis.
    """
    return _write_axis_grid(
        tmp_path,
        test_grid,
        "ionisation_parameter",
        np.array([1e-4, 1e-3, 1e-2]),
        "dimensionless",
    )


@pytest.fixture
def nh_grid(tmp_path, test_grid):
    """Write a grid with a hydrogen density axis (in cm**-3) and return it.

    Args:
        tmp_path (Path):
            The temporary directory to write the grid to.
        test_grid (Grid):
            The test grid fixture.

    Returns:
        Grid:
            The grid with a hydrogen density axis.
    """
    return _write_axis_grid(
        tmp_path,
        test_grid,
        "hydrogen_density",
        np.array([1e1, 1e2, 1e3]),
        "cm**-3",
    )


class TestGridAxes:
    """Tests for parametric populations on grids with more axes."""

    U = 3e-3

    @staticmethod
    def _sfzh(grid):
        """Return a random SFZH on a grid's age and metallicity axes.

        Args:
            grid (Grid):
                The grid whose axes the SFZH is on.

        Returns:
            np.ndarray:
                The (n_age, n_metallicity) SFZH.
        """
        return np.random.default_rng(4).random(
            (grid.log10ages.size, grid.metallicities.size)
        )

    @staticmethod
    def _lnu(stars, grid, **model_kwargs):
        """Return the incident spectra of an emitter.

        Args:
            stars (Stars):
                The emitter.
            grid (Grid):
                The grid to extract from.
            **model_kwargs (dict):
                Any arguments for the IncidentEmission model.

        Returns:
            np.ndarray:
                The incident spectra.
        """
        model = IncidentEmission(grid, **model_kwargs)
        return stars.get_spectra(model).lnu.value

    def _particles(self, grid, sfzh, u):
        """Return particles at the SFZH's axis points with one U.

        Args:
            grid (Grid):
                The grid whose axis points the particles sit at.
            sfzh (np.ndarray):
                The mass at each (age, metallicity) point.
            u (float):
                The ionisation parameter of every particle.

        Returns:
            ParticleStars:
                The particles.
        """
        ages, metals = np.meshgrid(
            grid._axes_values["ages"], grid.metallicities, indexing="ij"
        )
        return ParticleStars(
            initial_masses=sfzh.ravel() * Msun,
            ages=ages.ravel() * yr,
            metallicities=metals.ravel(),
            ionisation_parameter=np.full(sfzh.size, u),
        )

    def test_value_on_stars_matches_particles(self, u_grid):
        """A U attribute on the Stars is a delta, exactly as particles.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        stars = Stars(
            u_grid.log10ages,
            u_grid.metallicities,
            sfzh=sfzh,
            ionisation_parameter=self.U,
        )
        np.testing.assert_allclose(
            self._lnu(stars, u_grid),
            self._lnu(self._particles(u_grid, sfzh, self.U), u_grid),
            rtol=1e-10,
        )

    def test_model_value_and_single_point_axis_match(self, u_grid):
        """A model fixed parameter and a one point axis give the same delta.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        on_model = self._lnu(
            Stars(u_grid.log10ages, u_grid.metallicities, sfzh=sfzh),
            u_grid,
            ionisation_parameter=self.U,
        )
        binned = self._lnu(
            Stars(
                u_grid.log10ages,
                u_grid.metallicities,
                sfzh=sfzh,
                ionisation_parameter=[self.U],
                ionisation_parameter_dist=[1.0],
            ),
            u_grid,
        )
        reference = self._lnu(self._particles(u_grid, sfzh, self.U), u_grid)
        np.testing.assert_allclose(on_model, reference, rtol=1e-10)
        np.testing.assert_allclose(binned, reference, rtol=1e-10)

    def test_joint_bins_are_the_sum_of_their_slices(self, u_grid):
        """from_binned with a joint U axis sums its U slices.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        age_edges = [1e6, 1e7, 1e8]
        metal_edges = [0.002, 0.002, 0.01, 0.01]
        masses = np.random.default_rng(5).random((2, 3, 3))
        masses[:, 1] = 0.0  # nothing between the metallicity points
        masses[..., 1] = 0.0  # or between the U points
        joint = Stars.from_binned(
            age_edges,
            metal_edges,
            masses,
            ionisation_parameter_edges=[2e-4, 2e-4, 5e-3, 5e-3],
            log10ages=u_grid.log10ages,
            metallicities=u_grid.metallicities,
        )
        assert joint.bin_axes == (
            "ages",
            "metallicities",
            "ionisation_parameter",
        )
        slices = sum(
            self._lnu(
                Stars.from_binned(
                    age_edges,
                    metal_edges,
                    masses[..., iu],
                    ionisation_parameter=u,
                    log10ages=u_grid.log10ages,
                    metallicities=u_grid.metallicities,
                ),
                u_grid,
            )
            for iu, u in ((0, 2e-4), (2, 5e-3))
        )
        np.testing.assert_allclose(self._lnu(joint, u_grid), slices)
        # The SFZH view sums over the U axis
        np.testing.assert_allclose(joint.sfzh.sum(), masses.sum())

    def test_axis_distribution(self, u_grid):
        """A distribution along an axis splits the mass by weight.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        stars = Stars(
            u_grid.log10ages,
            u_grid.metallicities,
            sfzh=sfzh,
            ionisation_parameter=[2e-4, 5e-3],
            ionisation_parameter_dist=[1.0, 3.0],
        )
        expected = 0.25 * self._lnu(
            self._particles(u_grid, sfzh, 2e-4), u_grid
        ) + 0.75 * self._lnu(self._particles(u_grid, sfzh, 5e-3), u_grid)
        np.testing.assert_allclose(self._lnu(stars, u_grid), expected)

    def test_per_population_values(self, u_grid):
        """Populations with their own U are each a delta at their value.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        pops = [
            Stars(
                u_grid.log10ages,
                u_grid.metallicities,
                sfzh=sfzh,
                ionisation_parameter=u,
            )
            for u in (2e-4, 5e-3)
        ]
        combined = Stars.from_populations(pops)
        np.testing.assert_allclose(combined.ionisation_parameter, [2e-4, 5e-3])
        separate = [self._lnu(p, u_grid) for p in pops]
        np.testing.assert_allclose(self._lnu(combined, u_grid), sum(separate))

        # The emission of each population is at its own value
        model = IncidentEmission(u_grid, per_population=True)
        combined.get_spectra(model)
        np.testing.assert_allclose(
            combined.population_spectra["incident"].lnu.value, separate
        )

    def test_per_population_values_as_a_column(self, u_grid):
        """A column of values per population matches a flat array of them.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        pops = [
            Stars(
                u_grid.log10ages,
                u_grid.metallicities,
                sfzh=sfzh,
                ionisation_parameter=u,
            )
            for u in (2e-4, 5e-3)
        ]
        expected = self._lnu(Stars.from_populations(pops), u_grid)
        column = Stars.from_populations(pops)
        column.ionisation_parameter = np.array([[2e-4], [5e-3]])
        np.testing.assert_allclose(self._lnu(column, u_grid), expected)

    def test_per_population_values_with_population_mask(self, u_grid):
        """A mask excluding populations keeps the others at their own U.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        # Three populations, two sharing a value
        sfzh = self._sfzh(u_grid)
        pops = [
            Stars(
                u_grid.log10ages,
                u_grid.metallicities,
                sfzh=sfzh,
                ionisation_parameter=u,
            )
            for u in (2e-4, 5e-3, 5e-3)
        ]
        combined = Stars.from_populations(pops)

        # A mask on the value drops the first population
        model = IncidentEmission(u_grid)
        model.add_mask("ionisation_parameter", ">", 1e-3 * dimensionless)
        spec = combined.get_spectra(model).lnu.value
        separate = [self._lnu(p, u_grid) for p in pops]
        np.testing.assert_allclose(spec, separate[1] + separate[2])

        # And the others still emit at their own values
        model = IncidentEmission(u_grid, per_population=True)
        model.add_mask("ionisation_parameter", ">", 1e-3 * dimensionless)
        combined.get_spectra(model)
        pop_spec = combined.population_spectra["incident"].lnu.value
        assert np.all(pop_spec[0] == 0)
        np.testing.assert_allclose(pop_spec[1:], separate[1:])

    def test_extraction_leaves_units_alone(self, nh_grid):
        """Extracting doesn't convert the value of an axis in place.

        Args:
            nh_grid (Grid):
                The grid with a hydrogen density axis.
        """
        density = 3e8 * m**-3
        stars = Stars(
            nh_grid.log10ages,
            nh_grid.metallicities,
            sfzh=self._sfzh(nh_grid),
            hydrogen_density=density,
        )
        stars.get_spectra(IncidentEmission(nh_grid))
        assert density.units == m**-3
        assert stars.hydrogen_density.units == m**-3

    def test_changed_values_dont_reuse_weights(self, u_grid):
        """Changing the U of the populations never reuses stored weights.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)

        def combine(values):
            """Combine two populations of different mass at the given U.

            Args:
                values (tuple of float):
                    The ionisation parameter of each population.

            Returns:
                Stars:
                    The combined populations.
            """
            return Stars.from_populations(
                [
                    Stars(
                        u_grid.log10ages,
                        u_grid.metallicities,
                        sfzh=sfzh * (i + 1),
                        ionisation_parameter=u,
                    )
                    for i, u in enumerate(values)
                ]
            )

        # Extract, storing the weights
        stars = combine((2e-4, 5e-3))
        before = self._lnu(stars, u_grid)

        # Swapping the values leaves the same distinct values, so only
        # which population holds which has changed
        stars.ionisation_parameter = np.array([5e-3, 2e-4])
        after = self._lnu(stars, u_grid)
        np.testing.assert_allclose(
            after, self._lnu(combine((5e-3, 2e-4)), u_grid)
        )
        assert not np.allclose(after, before)

    def test_mask_on_further_axis(self, u_grid):
        """A mask on a further bin axis keeps only the passing part.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        stars = Stars(
            u_grid.log10ages,
            u_grid.metallicities,
            sfzh=sfzh,
            ionisation_parameter=[2e-4, 5e-3],
            ionisation_parameter_dist=[1, 1],
        )
        # Only the upper of the two ionisation parameters passes the mask
        mask = stars.get_mask("ionisation_parameter", 1e-3, ">")
        assert mask.shape == (3, 2)
        model = IncidentEmission(u_grid)
        model.add_mask("ionisation_parameter", ">", 1e-3 * dimensionless)
        expected = 0.5 * self._lnu(self._particles(u_grid, sfzh, 5e-3), u_grid)
        np.testing.assert_allclose(
            stars.get_spectra(model).lnu.value, expected
        )

    def test_bin_axis_missing_from_grid_is_summed(self, test_grid):
        """A bin axis the grid doesn't have is summed over.

        Args:
            test_grid (Grid):
                The test grid fixture (without an ionisation parameter).
        """
        # Make the same SFZH with and without an ionisation parameter axis
        sfzh = self._sfzh(test_grid)
        plain = Stars(test_grid.log10ages, test_grid.metallicities, sfzh=sfzh)
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sfzh=sfzh,
            ionisation_parameter=[2e-4, 5e-3],
            ionisation_parameter_dist=[1, 3],
        )

        # The emission doesn't depend on the axis the grid doesn't have,
        # with or without a mask on the axes it does have
        for masked in (False, True):
            lnus = []
            for emitter in (stars, plain):
                model = IncidentEmission(test_grid)
                if masked:
                    model.add_mask("ages", "<", 100 * Myr)
                lnus.append(emitter.get_spectra(model).lnu.value)
            np.testing.assert_allclose(lnus[0], lnus[1], rtol=1e-10)

        # Extracting again reuses the stored weights (the masses aren't
        # summed over the missing axis this time) and gives the same answer
        model = IncidentEmission(test_grid)
        np.testing.assert_allclose(
            stars.get_spectra(model).lnu.value,
            stars.get_spectra(model).lnu.value,
            rtol=1e-10,
        )

        # A mask on the missing axis still applies, here it only keeps the
        # upper point holding 3/4 of the mass
        unmasked = plain.get_spectra(IncidentEmission(test_grid)).lnu.value
        model = IncidentEmission(test_grid)
        model.add_mask("ionisation_parameter", ">", 1e-3 * dimensionless)
        np.testing.assert_allclose(
            stars.get_spectra(model).lnu.value, 0.75 * unmasked, rtol=1e-10
        )

        # A finite bin keeps the fraction of it inside the mask, so cutting
        # a single bin along the missing axis in half halves the emission
        age_edges = np.array([1e7, 1e8])
        metal_edges = np.array([0.005, 0.02])
        binned = Stars.from_binned(
            age_edges,
            metal_edges,
            np.ones((1, 1, 1)),
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
            ionisation_parameter_edges=[1e-4, 1e-2],
        )
        full = binned.get_spectra(IncidentEmission(test_grid)).lnu.value
        model = IncidentEmission(test_grid)
        model.add_mask("ionisation_parameter", ">", 5.05e-3 * dimensionless)
        np.testing.assert_allclose(
            binned.get_spectra(model).lnu.value, 0.5 * full, rtol=1e-10
        )

    def test_missing_value_raises(self, u_grid):
        """A grid axis with no bins or value raises.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        stars = Stars(
            u_grid.log10ages, u_grid.metallicities, sfzh=self._sfzh(u_grid)
        )
        with pytest.raises(exceptions.MissingAttribute):
            self._lnu(stars, u_grid)

    def test_model_value_overrides_axis_by_either_name(self, u_grid):
        """A U fixed on the model replaces the bins along U.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        sfzh = self._sfzh(u_grid)
        stars = Stars(
            u_grid.log10ages,
            u_grid.metallicities,
            sfzh=sfzh,
            ionisation_parameter=[2e-4],
            ionisation_parameter_dist=[1.0],
        )
        reference = self._lnu(self._particles(u_grid, sfzh, self.U), u_grid)

        # The grid's axis is log10, fix it by both names
        for fixed in (
            {"ionisation_parameter": self.U},
            {"log10ionisation_parameter": np.log10(self.U)},
        ):
            np.testing.assert_allclose(
                self._lnu(stars, u_grid, **fixed), reference, rtol=1e-10
            )

    def test_axis_order_must_match_to_combine(self, test_grid):
        """Populations with their axes in another order can't add.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        sfzh = self._sfzh(test_grid)
        first, second = (
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sfzh=sfzh,
                **{f"{axis}_dist": [1.0] for axis in axes},
                **axes,
            )
            for axes in (
                {"ionisation_parameter": 1e-3, "hydrogen_density": 1e2},
                {"hydrogen_density": 1e2, "ionisation_parameter": 1e-3},
            )
        )
        with pytest.raises(exceptions.InconsistentAddition):
            first + second

    def test_zero_weights_raise(self, test_grid):
        """Weights that can't be normalised are rejected.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sfzh=self._sfzh(test_grid),
                ionisation_parameter=[1e-4, 1e-3],
                ionisation_parameter_dist=[0.0, 0.0],
            )

    def test_negative_weights_raise(self):
        """Negative weights can't make negative bin masses."""
        # The weights sum to a positive number, but one bin would be negative
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_binned(
                np.array([0.0, 1e7, 1e8]) * yr,
                [1e-3, 1e-2, 3e-2],
                np.ones((2, 2)),
                ionisation_parameter=[1e-4, 1e-3],
                ionisation_parameter_dist=[-1.0, 3.0],
            )


class TestAgeDependence:
    """Tests for distributions that depend on the stars' age."""

    def test_zero_metallicity_keeps_log_split(self):
        """A metallicity of zero at some ages doesn't change the others.

        Zero can't be placed on a log spaced axis, so it is clamped onto the
        lowest metallicity, while every other value is still split between
        its neighbouring metallicities in log space.
        """
        # Zero metallicity at young ages, 0.002 at old ones
        stars = Stars(
            np.linspace(6, 9, 31),
            np.array([1e-3, 1e-2]),
            sf_hist=SFH.Constant(max_age=1 * Gyr),
            metal_dist=lambda age: np.where(age < 1e8, 0.0, 0.002),
            initial_mass=1e9 * Msun,
        )

        # The old mass is split in log space between the points either side
        # of 0.002 (and the young mass is all at the lowest metallicity)
        masses = stars.bin_masses[0]
        edges = stars.get_bin_edges("metallicities", values_only=True)
        old = masses[-masses.shape[0] // 4 :].sum(axis=0)
        lo, hi = edges[:-1][old > 0]
        frac = np.log10(0.002 / lo) / np.log10(hi / lo)
        np.testing.assert_allclose(
            old[old > 0] / old.sum(), [1 - frac, frac], rtol=1e-6
        )
        young = masses[: masses.shape[0] // 4].sum(axis=0)
        assert young[0] == young.sum()

    MAX_AGE = 5e8

    @staticmethod
    def _z_of_t(age):
        """A linear enrichment history (age as a unyt quantity).

        Args:
            age (unyt_quantity/unyt_array):
                The age of the stars.

        Returns:
            float/np.ndarray:
                The metallicity at each age.
        """
        return 0.02 - 0.018 * (age / (5e8 * yr))

    def _stars(self, grid, metal_dist, **kwargs):
        """Return a constant SFH population with a metallicity dist.

        Args:
            grid (Grid):
                The grid whose axes the population is defined on.
            metal_dist (ZDist.*/callable/float):
                The metallicity distribution.
            **kwargs (dict):
                Any other arguments for the Stars.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            grid.log10ages,
            grid.metallicities,
            sf_hist=SFH.Constant(max_age=self.MAX_AGE * yr),
            metal_dist=metal_dist,
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    def _dense_particles(self, n=20000, **attrs):
        """Return particles spread uniformly over the constant SFH.

        Args:
            n (int):
                The number of particles.
            **attrs (dict):
                Functions of age giving any other particle attributes.

        Returns:
            ParticleStars:
                The particles.
        """
        ages = self.MAX_AGE * (np.arange(n) + 0.5) / n
        return ParticleStars(
            initial_masses=np.full(n, 1e9 / n) * Msun,
            ages=ages * yr,
            metallicities=self._z_of_t(ages * yr),
            **{k: f(ages * yr) for k, f in attrs.items()},
        )

    @staticmethod
    def _lnu(stars, grid, **model_kwargs):
        """Return the incident spectra of an emitter.

        Args:
            stars (Stars):
                The emitter.
            grid (Grid):
                The grid to extract from.
            **model_kwargs (dict):
                Any arguments for the IncidentEmission model.

        Returns:
            np.ndarray:
                The incident spectra.
        """
        return stars.get_spectra(
            IncidentEmission(grid, **model_kwargs)
        ).lnu.value

    def test_constant_functions_match_fixed_values(self, test_grid):
        """A constant function of age gives the age independent result.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        for fixed, func in (
            (ZDist.DeltaConstant(metallicity=0.01), lambda age: 0.01),
            (
                ZDist.DeltaConstant(metallicity=0.01),
                lambda age: ZDist.DeltaConstant(metallicity=0.01),
            ),
            (
                ZDist.Normal(mean=0.01, sigma=0.003),
                lambda age: ZDist.Normal(mean=0.01, sigma=0.003),
            ),
        ):
            np.testing.assert_allclose(
                self._lnu(self._stars(test_grid, func), test_grid),
                self._lnu(self._stars(test_grid, fixed), test_grid),
                rtol=1e-10,
            )

    def test_enrichment_history_matches_particles(self, test_grid):
        """Z(t) averaged over each age bin matches dense particles.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(test_grid, self._z_of_t)
        np.testing.assert_allclose(
            self._lnu(stars, test_grid),
            self._lnu(self._dense_particles(), test_grid),
            rtol=1e-3,
        )

    def test_lognormal_cdf(self):
        """The LogNormal CDF matches integrating its distribution."""
        dist = ZDist.LogNormal(log10metallicity=-2.0, sigma=0.3)
        for z in (0.003, 0.01, 0.05):
            expected = quad(dist._weight, 0.0, z, points=[0.01], limit=200)[0]
            np.testing.assert_allclose(dist.get_cdf([z])[0], expected)

    def test_age_dependent_axis_matches_particles(self, u_grid):
        """U(age) along a U axis matches particles carrying U(age).

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """

        def u_of_age(age):
            """Return an ionisation parameter falling with age.

            Args:
                age (unyt_array):
                    The ages of the samples.

            Returns:
                unyt_array:
                    The ionisation parameter at each age.
            """
            return 1e-2 * (1e-4 / 1e-2) ** (age / (5e8 * yr))

        stars = self._stars(
            u_grid,
            self._z_of_t,
            ionisation_parameter=10 ** np.linspace(-4, -2, 9),
            ionisation_parameter_dist=u_of_age,
        )
        particles = self._dense_particles(ionisation_parameter=u_of_age)
        np.testing.assert_allclose(
            self._lnu(stars, u_grid), self._lnu(particles, u_grid), rtol=1e-3
        )

    def test_age_dependent_value_needs_points(self, test_grid):
        """A function of age needs the axis to place its values on.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            self._stars(
                test_grid,
                0.01,
                ionisation_parameter_dist=lambda age: 1e-3,
            )

    def test_age_dependent_value_with_units(self, test_grid):
        """A function of age can return values with the axis' units.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid,
            0.01,
            hydrogen_density=np.array([10.0, 100.0, 1000.0]) * cm**-3,
            hydrogen_density_dist=lambda age: np.full(age.shape, 1e8) / m**3,
        )

        # All the mass is at the middle point (1e8 m**-3 is 100 cm**-3)
        along_axis = np.sum(stars.bin_masses, axis=(0, 1, 2))
        np.testing.assert_allclose(along_axis[2], np.sum(along_axis))

    def test_enrichment_beyond_axis_keeps_its_value(self, test_grid):
        """An age dependent metallicity beyond the axis isn't clamped.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(test_grid, lambda age: 0.5)
        assert stars.get_bin_edges("metallicities", values_only=True)[-1] == (
            0.5
        )


class TestGridAxesEdgeCases:
    """Tests for parametric populations on grids with further axes."""

    @staticmethod
    def _stars(grid, **kwargs):
        """Make a constant SFH population on a grid's age and Z axes.

        Args:
            grid (Grid):
                The grid whose axes to use.
            **kwargs (dict):
                Any other arguments for the Stars.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            grid.log10ages,
            grid.metallicities,
            sf_hist=SFH.Constant(max_age=1e9 * yr),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    def test_dist_with_array_parameters_raises(self, test_grid):
        """A distribution with array parameters needs a function of age.

        Without one there is nothing saying which distribution each bin
        takes, so the mass would be spread wrongly.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments, match="array"):
            self._stars(
                test_grid,
                ionisation_parameter=np.logspace(-4, -1, 10),
                ionisation_parameter_dist=Dist.LogNormal(
                    log10mean=np.array([-2.0, -3.0]), sigma=0.3
                ),
            )

    def test_surviving_mass_with_further_axes(self, test_grid, u_grid):
        """Surviving masses on a grid with further axes sum over them.

        Args:
            test_grid (Grid):
                The test grid fixture.
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        # The same stars on grids with and without the U axis (which
        # share their stellar fraction)
        stars = self._stars(u_grid, ionisation_parameter=1e-3)
        np.testing.assert_allclose(
            stars.calculate_surviving_mass(u_grid),
            stars.calculate_surviving_mass(test_grid),
        )
        assert stars.calculate_surviving_sfzh(u_grid).shape == (
            u_grid.log10ages.size,
            u_grid.metallicities.size,
        )

        # No ionisation parameter is needed, the stellar fraction is only
        # defined on the ages and metallicities
        np.testing.assert_allclose(
            self._stars(u_grid).calculate_surviving_mass(u_grid),
            stars.calculate_surviving_mass(test_grid),
        )

        # Normalising by a surviving mass works too
        surviving = Stars(
            u_grid.log10ages,
            u_grid.metallicities,
            sf_hist=SFH.Constant(max_age=1e9 * yr),
            metal_dist=0.01,
            surviving_mass=1e9 * Msun,
            grid=u_grid,
            ionisation_parameter=1e-3,
        )
        np.testing.assert_allclose(
            surviving.calculate_surviving_mass(u_grid), 1e9 * Msun
        )

    def test_changed_value_is_used(self, u_grid):
        """Changing a value on the Stars changes the emission.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        # Extract once, then change the ionisation parameter
        stars = self._stars(u_grid, ionisation_parameter=1e-4)
        stars.get_spectra(IncidentEmission(u_grid))
        stars.ionisation_parameter = 1e-2
        changed = stars.get_spectra(IncidentEmission(u_grid)).lnu

        # It must match a fresh Stars with the new value
        fresh = self._stars(u_grid, ionisation_parameter=1e-2)
        np.testing.assert_allclose(
            changed, fresh.get_spectra(IncidentEmission(u_grid)).lnu
        )

    def test_age_dependent_distribution_outside_edges_raises(self, test_grid):
        """An age dependent distribution leaving its axis must raise.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """

        # Young stars get a U far beyond the axis
        def dist(age):
            """Return a normal whose mean depends on age.

            Args:
                age (unyt_array):
                    The ages of the samples.

            Returns:
                Dist.Normal:
                    The distribution at each age.
            """
            return Dist.Normal(
                mean=np.where(age > 1e8 * yr, 5e-3, 1.0), sigma=1e-3
            )

        with pytest.raises(exceptions.InconsistentArguments):
            self._stars(
                test_grid,
                ionisation_parameter=np.array([1e-4, 1e-3, 1e-2]),
                ionisation_parameter_dist=dist,
            )

    def test_scalar_function_of_age(self, test_grid):
        """A function of age returning one value keeps all the mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Every age gets the same U
        stars = self._stars(
            test_grid,
            ionisation_parameter=np.array([1e-4, 1e-3, 1e-2]),
            ionisation_parameter_dist=lambda age: 1e-3,
        )
        np.testing.assert_allclose(stars.bin_masses.sum(), 1e9)

        # And all of it sits at that U (the middle point's zero width bin)
        along_axis = np.sum(stars.bin_masses, axis=(0, 1, 2))
        np.testing.assert_allclose(along_axis[2], 1e9)

    def test_function_of_age_beyond_axis_keeps_its_value(self, test_grid):
        """A value beyond the points of the axis isn't clamped onto them.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid,
            ionisation_parameter=np.array([1e-4, 1e-3, 1e-2]),
            ionisation_parameter_dist=lambda age: 0.5,
        )
        edges = stars.get_bin_edges("ionisation_parameter", values_only=True)
        assert edges[-1] == 0.5

        # All the mass is at that value (the last zero width bin)
        along_axis = np.sum(stars.bin_masses, axis=(0, 1, 2))
        np.testing.assert_allclose(along_axis[-1], 1e9)

    def test_function_of_age_is_weighted_by_mass_formed(self, test_grid):
        """A function of age is averaged over the mass formed in a bin.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Mass in a binned age bin is uniform in age, so a U stepping half
        # way through a single wide bin puts half the mass at each U (the
        # samples are log spaced, so weighting them equally would put most
        # of the mass at the young U)
        stars = Stars.from_binned(
            np.array([1.0, 100.0]) * Myr,
            [0.01, 0.01],
            np.array([[1e9]]) * Msun,
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
            ionisation_parameter=[1e-4, 1e-2],
            ionisation_parameter_dist=lambda age: np.where(
                age < 50 * Myr, 1e-4, 1e-2
            ),
        )
        along_axis = np.sum(stars.bin_masses, axis=(0, 1, 2))
        np.testing.assert_allclose(along_axis / 1e9, [0.5, 0.0, 0.5], atol=0.1)

    def test_edges_as_quantities_keep_units(self, test_grid):
        """Edges given as a list of quantities keep their units.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = Stars.from_binned(
            [1e6, 1e7],
            [0.001, 0.01],
            np.ones((1, 1, 1)),
            hydrogen_density_edges=[1e7 / m**3, 1e8 / m**3],
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )
        assert stars._bin_units["hydrogen_density"] == m**-3

    def test_dimensionless_edges_are_unitless(self, test_grid):
        """Dimensionless edges act like unitless ones.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # The same axis with and without dimensionless units
        kwargs = {
            "log10ages": test_grid.log10ages,
            "metallicities": test_grid.metallicities,
        }
        dimensionless_edges = Stars.from_binned(
            [1e6, 1e7],
            [0.001, 0.01],
            np.ones((1, 1, 1)),
            ionisation_parameter_edges=np.array([1e-4, 1e-3]) * dimensionless,
            **kwargs,
        )
        unitless_edges = Stars.from_binned(
            [1e6, 1e7],
            [0.001, 0.01],
            np.ones((1, 1, 1)),
            ionisation_parameter_edges=np.array([1e-4, 1e-3]),
            **kwargs,
        )

        # A plain threshold masks them and they can be combined
        dimensionless_edges.get_mask("ionisation_parameter", 5e-4, ">")
        assert (dimensionless_edges + unitless_edges).npop == 2


class TestAxisInterface:
    """Tests for the forms an axis and its distribution can be given in."""

    @staticmethod
    def _stars(grid, **kwargs):
        """Return a constant SFH population with further axes.

        Args:
            grid (Grid):
                The grid whose axes the population is defined on.
            **kwargs (dict):
                The axes and their distributions.

        Returns:
            Stars:
                The population.
        """
        return Stars(
            grid.log10ages,
            grid.metallicities,
            sf_hist=SFH.Constant(max_age=1e8 * yr),
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    def test_weights_are_zero_width_bins(self, test_grid):
        """Weights at the points of an axis are zero width bins.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid,
            ionisation_parameter=[1e-3, 1e-1],
            ionisation_parameter_dist=[3.0, 1.0],
        )

        # The axis is an attribute, as the ages and metallicities are, and
        # isn't mistaken for a parameter with a value per population
        assert stars.bin_axes == (
            "ages",
            "metallicities",
            "ionisation_parameter",
        )
        np.testing.assert_array_equal(stars.ionisation_parameter, [1e-3, 1e-1])
        assert "ionisation_parameter" not in stars._parameter_names

        # Each point holds its share of the mass, with nothing between them
        np.testing.assert_array_equal(
            stars._bin_edges["ionisation_parameter"], [1e-3, 1e-3, 1e-1, 1e-1]
        )
        np.testing.assert_allclose(
            np.sum(stars._bin_masses, axis=(0, 1, 2)), [7.5e8, 0.0, 2.5e8]
        )

    def test_distribution_is_integrated_between_points(self, test_grid):
        """A distribution object puts its weight in bins of the axis.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        points = np.logspace(-4, -1, 7)
        dist = Dist.LogNormal(log10mean=-2.5, sigma=0.3)
        stars = self._stars(
            test_grid,
            ionisation_parameter=points,
            ionisation_parameter_dist=dist,
        )

        # The bins span the axis and hold the distribution's weight in each
        edges = stars._bin_edges["ionisation_parameter"]
        assert edges[0] == 0.0 and edges[-1] == points[-1]
        weights = dist.get_bin_weights(edges)
        np.testing.assert_allclose(
            np.sum(stars._bin_masses, axis=(0, 1, 2)),
            1e9 * weights / weights.sum(),
        )

    def test_axis_attribute_follows_the_stars(self, test_grid):
        """The axis attribute keeps its units and survives derived Stars.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        points = np.array([10.0, 100.0, 1000.0]) * cm**-3
        stars = self._stars(
            test_grid,
            hydrogen_density=points,
            hydrogen_density_dist=Dist.LogNormal(log10mean=2.0, sigma=0.3),
        )
        assert stars.hydrogen_density.units == cm**-3
        np.testing.assert_array_equal(stars.hydrogen_density, points)

        # Stars derived from it without changing the axis keep the points
        for derived in (stars.get_at_earlier_time(10 * Myr), stars[0]):
            np.testing.assert_array_equal(derived.hydrogen_density, points)

        # Joint bins have no points, so the axis is their distinct edges
        joint = Stars.from_binned(
            [1e6, 1e7],
            [0.01, 0.01],
            np.ones((1, 1, 2)),
            ionisation_parameter_edges=[1e-3, 1e-2, 1e-1],
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )
        np.testing.assert_array_equal(
            joint.ionisation_parameter, [1e-3, 1e-2, 1e-1]
        )

    def test_generic_distributions(self):
        """The generic distributions integrate to one and back ZDist."""
        # All the weight of each lies well inside these edges
        edges = np.linspace(1e-6, 1.0, 2001)
        normal = Dist.Normal(mean=0.5, sigma=0.05)
        lognormal = Dist.LogNormal(log10mean=-1.0, sigma=0.1)
        for dist in (normal, lognormal):
            np.testing.assert_allclose(dist.get_bin_weights(edges).sum(), 1.0)

        # The metallicity log-normal is the generic one under another name
        zdist = ZDist.LogNormal(log10metallicity=-1.0, sigma=0.1)
        assert isinstance(zdist, Dist.LogNormal)
        np.testing.assert_array_equal(
            zdist.get_cdf(edges), lognormal.get_cdf(edges)
        )

    def test_from_binned_edges_and_value_raise(self, test_grid):
        """from_binned can't take both edges and a value for an axis.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments, match="Got both"):
            Stars.from_binned(
                [1e6, 1e7],
                [0.01, 0.01],
                np.ones((1, 1, 2)),
                ionisation_parameter_edges=[1e-3, 1e-2, 1e-1],
                ionisation_parameter=1e-2,
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )

    def test_from_binned_takes_a_distribution(self):
        """from_binned combines an axis and its distribution with the bins."""
        stars = Stars.from_binned(
            np.array([0.0, 1e7, 1e8]) * yr,
            [1e-3, 1e-2, 3e-2],
            np.ones((2, 2)),
            ionisation_parameter=[1e-3, 1e-2],
            ionisation_parameter_dist=[1.0, 3.0],
        )
        assert stars.bin_masses.shape == (1, 2, 2, 3)
        np.testing.assert_allclose(
            np.sum(stars.bin_masses, axis=(0, 1, 2)), [1.0, 0.0, 3.0]
        )

    def test_distribution_on_a_single_point(self, test_grid):
        """A distribution along a single point puts all the mass there.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid,
            ionisation_parameter=1e-3,
            ionisation_parameter_dist=Dist.LogNormal(-1.0, 0.1),
        )
        np.testing.assert_allclose(
            stars.get_bin_edges("ionisation_parameter"), [1e-3, 1e-3]
        )

    def test_negative_axis_has_no_bin_up_to_zero(self, test_grid):
        """A distribution on a negative axis stops at its last point.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid,
            slope=[-3.0, -2.0, -1.0],
            slope_dist=Dist.Normal(-2.0, 0.3),
        )
        edges = stars.get_bin_edges("slope")
        assert edges[0] == -3.0 and edges[-1] == -1.0

    def test_scaled_dimensionless_units_are_applied(self, test_grid):
        """An axis in a scaled dimensionless unit is stored as fractions.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid,
            covering_fraction=unyt_array([10.0, 50.0], "percent"),
            covering_fraction_dist=[1.0, 1.0],
        )
        np.testing.assert_allclose(
            np.unique(stars.get_bin_edges("covering_fraction")), [0.1, 0.5]
        )

    def test_function_of_age_output_is_left_alone(self, test_grid):
        """The array a function of age returns keeps its units.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        value = np.array([2e8]) * m**-3
        self._stars(
            test_grid,
            hydrogen_density=np.array([1e2, 1e3]) * cm**-3,
            hydrogen_density_dist=lambda ages: value,
        )
        assert value.units == m**-3 and value.value[0] == 2e8

    def test_value_without_distribution_is_an_attribute(self, test_grid):
        """An argument without a distribution is an attribute, not an axis.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(test_grid, ionisation_parameter=1e-3)
        assert stars.bin_axes == ("ages", "metallicities")
        assert stars.ionisation_parameter == 1e-3

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"ionisation_parameter_dist": [1.0]},
            {
                "ionisation_parameter": [1e-3, 1e-2],
                "ionisation_parameter_dist": [1.0],
            },
            {
                "ionisation_parameter": [1e-2, 1e-3],
                "ionisation_parameter_dist": [1.0, 1.0],
            },
            {
                "ionisation_parameter": [1e-3, 1e-3],
                "ionisation_parameter_dist": [1.0, 1.0],
            },
            {
                "log10ionisation_parameter": [-2.0],
                "log10ionisation_parameter_dist": [1.0],
            },
            {
                "ionisation_parameter": [1e-3, 1e-2],
                "ionisation_parameter_dist": [1.0, np.inf],
            },
            {
                "ionisation_parameter": [1e-3, np.nan, 1e-2],
                "ionisation_parameter_dist": [1.0, 1.0, 1.0],
            },
            {
                "ionisation_parameter": [1e-3, 1e-2],
                "ionisation_parameter_dist": lambda ages: np.nan,
            },
            {
                "ionisation_parameter": [1e-3, 1e-2],
                "ionisation_parameter_dist": Dist.Normal(5e-3, 0.0),
            },
            {
                "metallicity": [1e-3, 1e-2],
                "metallicity_dist": [1.0, 1.0],
            },
            {"ionisation_parameter_edges": [1e-3, 1e-2]},
        ],
    )
    def test_bad_axes_raise(self, test_grid, kwargs):
        """Malformed axes and unusable names raise.

        Args:
            test_grid (Grid):
                The test grid fixture.
            kwargs (dict):
                The malformed axis and distribution.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            self._stars(test_grid, **kwargs)

    @pytest.mark.parametrize(
        "axis", ["log10ionisation_parameter", "metallicities"]
    )
    def test_bad_edge_names_raise(self, test_grid, axis):
        """from_binned rejects log10 and repeated edge names.

        Args:
            test_grid (Grid):
                The test grid fixture.
            axis (str):
                The unusable axis name.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            Stars.from_binned(
                [1e6, 1e7],
                [0.001, 0.01],
                np.ones((1, 1, 1)),
                **{f"{axis}_edges": [-3.0, -2.0]},
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )

    def test_age_functions_get_full_array(self, test_grid):
        """Functions of age are called once with every sample's age.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        shapes = []

        def dist(age):
            """Record the shape of the ages and return a distribution.

            Args:
                age (unyt_array):
                    The ages of the samples.

            Returns:
                Dist.Normal:
                    The distribution at each age.
            """
            shapes.append(np.shape(age))
            return Dist.Normal(0.01 + 0.0 * age / yr, 1e-3)

        self._stars(
            test_grid,
            ionisation_parameter=[1e-4, 1e-2],
            ionisation_parameter_dist=dist,
        )
        assert len(shapes) == 1 and len(shapes[0]) == 2

    def test_metallicity_function_returning_nan_raises(self, test_grid):
        """A metallicity function of age must return numbers.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        with pytest.raises(exceptions.InconsistentArguments):
            Stars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=SFH.Constant(max_age=1e8 * yr),
                metal_dist=lambda age: np.nan,
                initial_mass=1e9 * Msun,
            )

    def test_function_as_a_parameter_raises(self):
        """A distribution's parameters are numbers, not functions."""
        with pytest.raises(exceptions.InconsistentArguments):
            Dist.Normal(lambda age: 0.01, 1e-3).get_cdf([0.01])

    @pytest.mark.parametrize(
        "dist, kwargs",
        [
            (ZDist.Normal, {"mean": 0.01, "sigma": 0.003}),
            (ZDist.LogNormal, {"log10metallicity": -2.0, "sigma": 0.2}),
        ],
    )
    def test_vectorised_bin_weights_match_per_sample(
        self, test_grid, dist, kwargs
    ):
        """The broadcast closed form CDF matches a per sample evaluation.

        Args:
            test_grid (Grid):
                The test grid fixture.
            dist (type):
                The ZDist class.
            kwargs (dict):
                Its fixed parameters, the first made to vary with age.
        """
        # Give the first parameter a value per sample
        name = next(iter(kwargs))
        value = kwargs[name]
        ages = np.array([[1e6, 1e8], [1e9, 5e9]])
        age_dist = dist(**{**kwargs, name: value * (1 + ages / 1e9)})

        # Compare against evaluating each sample separately
        edges = np.array([0.0, 0.003, 0.01, 0.02, 0.05])
        expected = np.array(
            [
                dist(
                    **{**kwargs, name: value * (1 + age / 1e9)}
                ).get_bin_weights(edges)
                for age in ages.ravel()
            ]
        ).reshape(ages.shape + (edges.size - 1,))
        np.testing.assert_allclose(age_dist.get_bin_weights(edges), expected)


class TestAxisCoverage:
    """Tests for further axes combined with other features."""

    @staticmethod
    def _stars(grid, **kwargs):
        """Return a constant SFH population on a grid's age and Z axes.

        Args:
            grid (Grid):
                The grid whose axes the population is defined on.
            **kwargs (dict):
                Any other arguments for the Stars.

        Returns:
            Stars:
                The population.
        """
        kwargs.setdefault("metal_dist", 0.01)
        return Stars(
            grid.log10ages,
            grid.metallicities,
            sf_hist=SFH.Constant(max_age=1e8 * yr),
            initial_mass=1e9 * Msun,
            **kwargs,
        )

    @staticmethod
    def _lnu(stars, grid):
        """Return the incident spectra of an emitter.

        Args:
            stars (Stars):
                The emitter.
            grid (Grid):
                The grid to extract from.

        Returns:
            np.ndarray:
                The incident spectra.
        """
        return stars.get_spectra(IncidentEmission(grid)).lnu.ndview

    def test_constant_age_dependent_axis(self, test_grid):
        """A distribution with a constant function of age matches.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        points = np.array([1e-4, 1e-3, 1e-2, 1e-1])
        fixed = self._stars(
            test_grid,
            ionisation_parameter=points,
            ionisation_parameter_dist=Dist.Normal(3e-3, 2e-3),
        )
        aged = self._stars(
            test_grid,
            ionisation_parameter=points,
            ionisation_parameter_dist=lambda age: Dist.Normal(
                3e-3 + 0.0 * age / yr, 2e-3
            ),
        )
        np.testing.assert_allclose(aged._bin_masses, fixed._bin_masses)

    def test_lognormal_stars(self, test_grid):
        """A LogNormal metallicity distribution keeps the mass.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = self._stars(
            test_grid, metal_dist=ZDist.LogNormal(-2.0, sigma=0.3)
        )
        assert np.all(np.isfinite(stars._bin_masses))
        np.testing.assert_allclose(np.sum(stars._bin_masses), 1e9)

    def test_lognormal_cdf_at_and_below_zero(self):
        """The LogNormal CDF is zero at and below zero, without warnings."""
        with np.errstate(all="raise"):
            cdf = ZDist.LogNormal(-2.0, sigma=0.3).get_cdf(
                np.array([-1.0, 0.0, 1.0])
            )
        np.testing.assert_allclose(cdf, [0.0, 0.0, 1.0])

    def test_edge_units_converted_at_extraction(self, nh_grid):
        """Edges in other units are converted to the grid's.

        Args:
            nh_grid (Grid):
                The grid with a hydrogen density axis in cm**-3.
        """
        kwargs = {
            "log10ages": nh_grid.log10ages,
            "metallicities": nh_grid.metallicities,
        }
        masses = np.ones((1, 1, 1)) * Msun
        in_m = Stars.from_binned(
            [1e6, 1e7],
            [0.01, 0.01],
            masses,
            hydrogen_density_edges=[1e8 / m**3, 1e8 / m**3],
            **kwargs,
        )
        in_cm = Stars.from_binned(
            [1e6, 1e7],
            [0.01, 0.01],
            masses,
            hydrogen_density_edges=[1e2 / cm**3, 1e2 / cm**3],
            **kwargs,
        )
        np.testing.assert_allclose(
            self._lnu(in_m, nh_grid), self._lnu(in_cm, nh_grid)
        )

    def test_from_populations_unions_axis_edges(self, u_grid):
        """Populations at different values along an axis combine exactly.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        low = self._stars(
            u_grid,
            ionisation_parameter=[1e-4],
            ionisation_parameter_dist=[1.0],
        )
        high = self._stars(
            u_grid,
            ionisation_parameter=[1e-2],
            ionisation_parameter_dist=[1.0],
        )
        combined = Stars.from_populations(low=low, high=high)

        # Both values are kept and the emission is the sum of the two
        edges = combined._bin_edges["ionisation_parameter"]
        assert {1e-4, 1e-2} <= set(edges)
        np.testing.assert_allclose(
            self._lnu(combined, u_grid),
            self._lnu(low, u_grid) + self._lnu(high, u_grid),
        )

    def test_from_populations_keeps_union_of_axis_points(self, u_grid):
        """The combined axis points are the union of the populations'.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
        """
        # Make two populations with different points, one with a
        # distribution (so its bin edges are much finer than its points)
        low = self._stars(
            u_grid,
            ionisation_parameter=[1e-4, 1e-3],
            ionisation_parameter_dist=[1.0, 1.0],
        )
        high = self._stars(
            u_grid,
            ionisation_parameter=[1e-3, 1e-2],
            ionisation_parameter_dist=Dist.LogNormal(
                log10mean=-2.5, sigma=0.1
            ),
        )
        combined = Stars.from_populations(low=low, high=high)

        # We should have the points we gave, not every distinct bin edge
        np.testing.assert_allclose(
            combined.ionisation_parameter, [1e-4, 1e-3, 1e-2]
        )

    @pytest.mark.parametrize("npop", [1, 3])
    def test_plural_axis_name_matches_grid_axis(self, u_grid, npop):
        """Bins along the plural of a grid axis' name are the same axis.

        Args:
            u_grid (Grid):
                The grid with an ionisation parameter axis.
            npop (int):
                The number of populations (with 3 there is one per point,
                so the points could be mistaken for a value per population).
        """
        # Make the same populations under the singular and plural names
        points = [1e-4, 1e-3, 1e-2]
        singular = Stars.from_populations(
            [
                self._stars(
                    u_grid,
                    ionisation_parameter=points,
                    ionisation_parameter_dist=[1.0, 0.0, 0.0],
                )
                for _ in range(npop)
            ]
        )
        plural = Stars.from_populations(
            [
                self._stars(
                    u_grid,
                    ionisation_parameters=points,
                    ionisation_parameters_dist=[1.0, 0.0, 0.0],
                )
                for _ in range(npop)
            ]
        )

        # They should emit exactly the same
        np.testing.assert_allclose(
            self._lnu(plural, u_grid), self._lnu(singular, u_grid)
        )

    def test_distribution_outside_axis_warns(self, test_grid):
        """A distribution with weight beyond the axis points warns.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # Half of this distribution is below the first point
        with pytest.warns(RuntimeWarning, match="outside the range"):
            self._stars(
                test_grid,
                slope=[-3.0, -2.0, -1.0],
                slope_dist=Dist.Normal(-3.0, 0.3),
            )


def test_scale_mass_clears_stale_photometry(test_grid, filters_UVJ):
    """Rescaling the mass drops the photometry of the unscaled spectra.

    Args:
        test_grid (Grid):
            The test grid fixture.
        filters_UVJ (FilterCollection):
            The UVJ filters fixture.
    """
    # Make some stars with spectra and photometry (from a single label)
    stars = Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=SFH.Constant(max_age=100 * Myr),
        metal_dist=ZDist.DeltaConstant(metallicity=0.01),
        initial_mass=1e9 * Msun,
    )
    model = IncidentEmission(test_grid)
    stars.get_spectra(model)
    stars.get_photo_lnu(filters_UVJ, limit_to=model.label)
    assert model.label in stars.photo_lnu

    # Scale the mass to double the luminosity in the V band
    lum = stars.photo_lnu[model.label]["V"]
    stars.scale_mass_by_luminosity(2 * lum, filters_UVJ["V"], model.label)

    # The photometry of the unscaled spectra is gone
    assert stars.photo_lnu == {}
    assert stars.spectra[model.label].photo_lnu is None
