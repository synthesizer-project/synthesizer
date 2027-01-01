"""A test suite for particle based Stars."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from unyt import Myr, kpc, unyt_array

from synthesizer import exceptions
from synthesizer.exceptions import InconsistentAddition
from synthesizer.parametric.stars import Stars as ParaStars
from synthesizer.particle.gas import Gas
from synthesizer.particle.stars import Stars


def test_get_spectra_forwards_out_dtype(particle_stars_A):
    """Public get_spectra should pass out_dtype through to the backend."""
    emission_model = MagicMock()
    emission_model.per_particle = False
    emission_model.label = "mock"
    emission_model._get_spectra.return_value = ({"mock": MagicMock()}, {})

    particle_stars_A.get_spectra(emission_model, out_dtype=np.float64)

    assert (
        emission_model._get_spectra.call_args.kwargs["out_dtype"] is np.float64
    )


def test_cant_add_different_types(particle_stars_A, particle_gas_A):
    """Test we can't add different types of particles together."""
    with pytest.raises(InconsistentAddition):
        particle_stars_A + particle_gas_A


def test_add_stars(particle_stars_A, particle_stars_B):
    """Test we can add two Stars objects together."""
    assert isinstance(particle_stars_A + particle_stars_B, Stars)


def test_add_stars_same_size():
    """Test adding two equally sized Stars objects combines them cleanly."""
    # Make two Stars objects with the same number of particles, a centre,
    # per particle escape fractions and a custom attribute
    stars = [
        Stars(
            initial_masses=unyt_array(np.full(5, 1e6), units="Msun"),
            ages=unyt_array(np.linspace(1, 100, 5), units="Myr"),
            metallicities=np.full(5, 0.01),
            redshift=1.0,
            coordinates=unyt_array(np.random.rand(5, 3), units="kpc"),
            centre=unyt_array(np.zeros(3), units="kpc"),
            fesc=np.full(5, 0.1),
            custom_attr=np.arange(5, dtype=float),
        )
        for _ in range(2)
    ]

    # Add them together
    combined = stars[0] + stars[1]

    # Check we have all the particles and the centre is still a position
    assert combined.nparticles == 10
    assert combined.nstars == 10
    assert combined.centre.shape == (3,)

    # Check the escape fractions and custom attribute came along, and that
    # nothing else was registered as a custom attribute
    assert combined.fesc.shape == (10,)
    assert combined.custom_attr.shape == (10,)
    assert combined._custom_attr_names == ["custom_attr"]


@pytest.mark.parametrize("nother", (5, 7))
def test_add_stars_with_particle_redshifts(nother):
    """Test adding Stars with a redshift per particle combines them.

    Args:
        nother (int): The number of particles in the second Stars object.
    """
    # Make two Stars objects with a redshift for every particle
    stars = [
        Stars(
            initial_masses=unyt_array(np.full(n, 1e6), units="Msun"),
            ages=unyt_array(np.linspace(1, 100, n), units="Myr"),
            metallicities=np.full(n, 0.01),
            redshift=np.full(n, z),
        )
        for n, z in ((5, 1.0), (nother, 2.0))
    ]

    # Add them together
    combined = stars[0] + stars[1]

    # Each particle should have kept its own redshift
    assert combined.nparticles == 5 + nother
    assert np.all(combined.redshift[:5] == 1.0)
    assert np.all(combined.redshift[5:] == 2.0)


def test_add_gas_same_size():
    """Test adding two equally sized Gas objects combines them cleanly."""
    # Make two Gas objects with the same number of particles and a centre
    gas = [
        Gas(
            masses=unyt_array(np.full(5, 1e6), units="Msun"),
            metallicities=np.full(5, 0.01),
            redshift=1.0,
            coordinates=unyt_array(np.random.rand(5, 3), units="kpc"),
            centre=unyt_array(np.zeros(3), units="kpc"),
            dust_to_metal_ratio=0.3,
        )
        for _ in range(2)
    ]

    # Add them together
    combined = gas[0] + gas[1]

    # Check we have all the particles and the centre is still a position
    assert combined.nparticles == 10
    assert combined.masses.shape == (10,)
    assert combined.centre.shape == (3,)

    # Check nothing was registered as a custom attribute
    assert combined._custom_attr_names == []


def test_cant_add_stars_different_redshifts(
    particle_stars_A, particle_stars_B
):
    """Test we can't add two Stars objects with different redshifts."""
    particle_stars_B.redshift = 2.0

    with pytest.raises(InconsistentAddition):
        particle_stars_A + particle_stars_B


def test_add_stars_with_different_attributes(
    particle_stars_A, particle_stars_B
):
    """Test we can add two Stars objects with different attributes."""
    particle_stars_B.dummy_attr = None

    assert isinstance(particle_stars_A + particle_stars_B, Stars)


def test_parametric_young_stars(particle_stars_A, test_grid):
    """Test parametric_young_stars replacing young star particles."""
    particle_stars_A.parametric_young_stars(
        age=10 * Myr,
        parametric_sfh="constant",
        grid=test_grid,
    )

    assert isinstance(particle_stars_A, Stars)
    assert isinstance(particle_stars_A._parametric_young_stars, ParaStars)
    assert isinstance(particle_stars_A._old_stars, Stars)
    assert isinstance(particle_stars_A.young_stars_parametrisation, dict)
    assert particle_stars_A.young_stars_parametrisation["age"] == 10 * Myr
    assert (
        particle_stars_A.young_stars_parametrisation["parametrisation"]
        == "constant"
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"tau_v": 0.3},
        {"softening_lengths": unyt_array(np.full(50, 0.1), units="kpc")},
    ],
)
def test_parametric_young_stars_keeps_arrays_consistent(extra, test_grid):
    """Test parametric_young_stars with a scalar tau_v or softening lengths.

    Args:
        extra (dict):
            The extra attribute to attach to the Stars.
        test_grid (Grid):
            The test grid fixture.
    """
    # Make some stars either side of the age threshold
    stars = Stars(
        initial_masses=unyt_array(np.full(50, 1e6), units="Msun"),
        ages=unyt_array(np.linspace(1, 100, 50), units="Myr"),
        metallicities=np.full(50, 0.01),
        redshift=1.0,
        current_masses=unyt_array(np.full(50, 1e6), units="Msun"),
        **extra,
    )
    total_mass = np.sum(stars.initial_masses)

    # Replace the young stars, we should be told what is lost
    with pytest.warns(RuntimeWarning, match="do not inherit"):
        stars.parametric_young_stars(
            age=10 * Myr,
            parametric_sfh="constant",
            grid=test_grid,
        )

    # Check every array agrees on the number of stars and the mass is
    # conserved
    assert stars.masses.shape == (stars.nparticles,)
    assert stars.log10ages.shape == (stars.nparticles,)
    assert stars.log10metallicities.shape == (stars.nparticles,)
    np.testing.assert_allclose(np.sum(stars.initial_masses), total_mass)


def test_calculate_radii(particle_stars_A):
    """Test that we can calculate the radii of stars."""
    with pytest.raises(
        exceptions.InconsistentArguments,
        match="Can't calculate radii without a centre.",
    ):
        particle_stars_A.get_radii()

    particle_stars_A.centre = np.array([1.0, 0.0, 2.0]) * kpc

    assert isinstance(particle_stars_A.get_radii(), np.ndarray)
    assert (particle_stars_A.radii <= 6 * kpc).all()


class TestWeightedAttributes:
    """Tests for checking the weighted attributes work correctly."""

    def test_mass_weighted_age(self, unit_mass_stars):
        """Test that mass weighted age is calculated correctly."""
        result = unit_mass_stars.get_mass_weighted_age()
        expected = 2.0 * Myr
        assert np.isclose(result, expected), f"Age: {result} != {expected}"

    def test_mass_weighted_metallicity(self, unit_mass_stars):
        """Test that mass weighted metallicity is calculated correctly."""
        result = unit_mass_stars.get_mass_weighted_metallicity()
        expected = 0.02
        assert np.isclose(result, expected), f"Z: {result} != {expected}"

    def test_mass_weighted_optical_depth(self, unit_mass_stars):
        """Test that mass weighted optical depth is calculated correctly."""
        result = unit_mass_stars.get_mass_weighted_optical_depth()
        expected = 0.2
        assert np.isclose(result, expected), f"tau_V: {result} != {expected}"

    def test_weighted_attr_coordinates_initial_masses(self, unit_mass_stars):
        """Test weighted coordinates using 'initial_masses'."""
        result = unit_mass_stars.get_weighted_attr(
            "coordinates",
            "initial_masses",
            axis=0,
        )
        expected = np.array([1.0, 1.0, 1.0]) * kpc
        assert np.allclose(result, expected)

    def test_weighted_attr_coordinates_current_masses(self, unit_mass_stars):
        """Test weighted coordinates using current_masses."""
        result = unit_mass_stars.get_weighted_attr(
            "coordinates",
            unit_mass_stars.current_masses,
            axis=0,
        )
        expected = np.array([1.0, 1.0, 1.0]) * kpc
        assert np.allclose(result, expected)

    def test_weighted_attr_coordinates_invalid_axis(self, unit_mass_stars):
        """Test that using an invalid axis raises an exception."""
        with pytest.raises(
            TypeError,
            match="Axis must be specified when "
            "shapes of a and weights differ.",
        ):
            unit_mass_stars.get_weighted_attr(
                "coordinates",
                "initial_masses",
            )
        with pytest.raises(
            np.exceptions.AxisError,
            match="axis: axis 3 is out of bounds for array of dimension 2",
        ):
            unit_mass_stars.get_weighted_attr(
                "coordinates",
                "initial_masses",
                axis=3,
            )

    def test_invalid_attr(self, unit_mass_stars):
        """Test that using a non-existent attribute raises an exception."""
        with pytest.raises(
            AttributeError,
            match="'Stars' object has no attribute 'not_an_attribute'",
        ):
            unit_mass_stars.get_weighted_attr(
                "not_an_attribute", "initial_masses"
            )

    def test_invalid_mass_weight_attr(self, unit_mass_stars):
        """Test that using a non-existent weight raises an exception."""
        with pytest.raises(
            AttributeError,
            match="'Stars' object has no attribute 'not_an_attribute'",
        ):
            unit_mass_stars.get_weighted_attr(
                "coordinates", "not_an_attribute"
            )

    def test_lum_weighted_age(self, unit_emission_stars):
        """Test that luminosity weighted age is calculated correctly."""
        result = unit_emission_stars.get_lum_weighted_age("FAKE", "fake")
        expected = 2.0 * Myr
        assert np.isclose(result, expected), f"Age: {result} != {expected}"

    def test_flux_weighted_age(self, unit_emission_stars):
        """Test that flux weighted age is calculated correctly."""
        result = unit_emission_stars.get_flux_weighted_age("FAKE", "fake")
        expected = 2.0 * Myr
        assert np.isclose(result, expected), f"Age: {result} != {expected}"

    def test_lum_weighted_metallicity(self, unit_emission_stars):
        """Test that luminosity weighted metallicity is  correct."""
        result = unit_emission_stars.get_lum_weighted_metallicity(
            "FAKE", "fake"
        )
        expected = 0.02
        assert np.isclose(result, expected), f"Z: {result} != {expected}"

    def test_flux_weighted_metallicity(self, unit_emission_stars):
        """Test that flux weighted metallicity is calculated correctly."""
        result = unit_emission_stars.get_flux_weighted_metallicity(
            "FAKE", "fake"
        )
        expected = 0.02
        assert np.isclose(result, expected), f"Z: {result} != {expected}"

    def test_lum_weighted_optical_depth(self, unit_emission_stars):
        """Test that luminosity weighted optical depth is  correct."""
        result = unit_emission_stars.get_lum_weighted_optical_depth(
            "FAKE", "fake"
        )
        expected = 0.2
        assert np.isclose(result, expected), f"tau_V: {result} != {expected}"

    def test_flux_weighted_optical_depth(self, unit_emission_stars):
        """Test that flux weighted optical depth is calculated correctly."""
        result = unit_emission_stars.get_flux_weighted_optical_depth(
            "FAKE", "fake"
        )
        expected = 0.2
        assert np.isclose(result, expected), f"tau_V: {result} != {expected}"

    def test_weighted_attr_coordinates_luminosity(self, unit_emission_stars):
        """Test weighted coordinates using luminosity."""
        result = unit_emission_stars.get_lum_weighted_attr(
            "coordinates",
            "FAKE",
            "fake",
            axis=0,
        )
        expected = np.array([1.0, 1.0, 1.0]) * kpc
        assert np.allclose(result, expected)

    def test_weighted_attr_coordinates_flux(self, unit_emission_stars):
        """Test weighted coordinates using flux."""
        result = unit_emission_stars.get_flux_weighted_attr(
            "coordinates",
            "FAKE",
            "fake",
            axis=0,
        )
        expected = np.array([1.0, 1.0, 1.0]) * kpc
        assert np.allclose(result, expected)

    def test_invalid_attr_lum_weighted(self, unit_emission_stars):
        """Test that using a non-existent attribute raises an exception."""
        with pytest.raises(
            AttributeError,
            match="'Stars' object has no attribute 'not_an_attribute'",
        ):
            unit_emission_stars.get_lum_weighted_attr(
                "not_an_attribute",
                "FAKE",
                "fake",
            )

    def test_invalid_attr_flux_weighted(self, unit_emission_stars):
        """Test that using a non-existent attribute raises an exception."""
        with pytest.raises(
            AttributeError,
            match="'Stars' object has no attribute 'not_an_attribute'",
        ):
            unit_emission_stars.get_flux_weighted_attr(
                "not_an_attribute",
                "FAKE",
                "fake",
            )

    def test_invalid_spec_key(self, unit_emission_stars):
        """Test that using a non-existent key raises an exception."""
        with pytest.raises(
            KeyError,
            match="'not_a_key'",
        ):
            unit_emission_stars.get_lum_weighted_attr(
                "ages",
                "not_a_key",
                "fake",
            )

    def test_invalid_phot_key(self, unit_emission_stars):
        """Test that using a non-existent key raises an exception."""
        with pytest.raises(
            KeyError,
            match="'Filter code not_a_key not found"
            " in photometry collection.'",
        ):
            unit_emission_stars.get_lum_weighted_attr(
                "ages",
                "FAKE",
                "not_a_key",
            )
