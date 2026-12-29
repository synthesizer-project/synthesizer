"""A suite of tests to ensure that the Extractor classes work as expected."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from unyt import Hz, Msun, Myr, deg, erg, s, yr

from synthesizer.emission_models import IncidentEmission
from synthesizer.emission_models.extractors.extractor import (
    DopplerShiftedParticleExtractor,
    IntegratedDopplerShiftedParticleExtractor,
    IntegratedParametricExtractor,
    IntegratedParticleExtractor,
    ParticleExtractor,
    ParticleExtractorBase,
)
from synthesizer.emissions import Sed
from synthesizer.exceptions import (
    InconsistentArguments,
    MissingAttribute,
    UnimplementedFunctionality,
)
from synthesizer.grid import Grid
from synthesizer.parametric import BlackHole as ParametricBlackHole
from synthesizer.parametric import Stars as ParametricStars
from synthesizer.particle import Stars as ParticleStars


# Mock Extractor implementation for testing abstract base class methods
class MockExtractor(ParticleExtractorBase):
    """Mock implementation of the Extractor class for testing purposes."""

    def generate_lnu(self, *args, **kwargs):
        """Mock implementation of generate_lnu method."""
        return "mock_lnu"

    def generate_line(self, *args, **kwargs):
        """Mock implementation of generate_line method."""
        return "mock_line"


# Tests for base Extractor class
def test_extractor_initialization(test_grid):
    """Test that the Extractor base class initializes correctly."""
    # Create a mock extractor
    extractor = MockExtractor(test_grid, "incident")

    # Check that the attributes are correctly set
    assert hasattr(extractor, "_emitter_attributes")
    assert hasattr(extractor, "_grid_axes")
    assert hasattr(extractor, "_axes_units")
    assert hasattr(extractor, "_weight_var")
    assert hasattr(extractor, "_spectra_grid")
    assert hasattr(extractor, "_grid_dims")
    assert hasattr(extractor, "_grid_naxes")
    assert hasattr(extractor, "_grid_nlam")
    assert hasattr(extractor, "_log_emitter_attr")
    assert extractor._grid == test_grid


def test_get_emitter_attrs(
    test_grid, particle_stars_A, nebular_emission_model
):
    """Test that get_emitter_attrs correctly extracts attributes."""
    # Create a mock extractor
    extractor = MockExtractor(test_grid, "incident")

    # Mock the _emitter_attributes, _axes_units, and
    # _log_emitter_attr attributes
    extractor._emitter_attributes = ["age", "metallicity"]
    extractor._axes_units = ["Myr", "dimensionless"]
    extractor._log_emitter_attr = [False, False]
    extractor._weight_var = "initial_mass"

    # Call get_emitter_attrs
    extracted, weight = extractor.get_emitter_attrs(
        particle_stars_A, nebular_emission_model
    )

    # Check that the extracted values and weight are correct
    assert len(extracted) == 2, (
        "Incorrect number of extracted attributes "
        f"(expected 2, got {len(extracted)})"
    )
    assert np.array_equal(
        extracted[0], particle_stars_A.ages.to("Myr").value
    ), (
        f"Ages not equal (extracted: {extracted[0]}, "
        f"expected: {particle_stars_A.ages.to('Myr').value})"
    )
    assert np.array_equal(extracted[1], particle_stars_A.metallicities), (
        f"Metallicities not equal (extracted: {extracted[1]}, "
        f"expected: {particle_stars_A.metallicities})"
    )
    assert np.array_equal(weight, particle_stars_A.initial_masses.value), (
        f"Weights not equal (extracted: {weight}, "
        f"expected: {particle_stars_A.initial_masses.value})"
    )


# Tests for IntegratedParticleExtractor
@patch(
    "synthesizer.emission_models.extractors.extractor.compute_integrated_sed"
)
def test_integrated_particle_generate_lnu(
    mock_compute_integrated_sed,
    test_grid,
    particle_stars_A,
    nebular_emission_model,
):
    """Test that IntegratedParticleExtractor.generate_lnu works correctly."""
    # Create an IntegratedParticleExtractor
    extractor = IntegratedParticleExtractor(test_grid, "incident")

    # Mock the get_emitter_attrs method to return known values
    extractor.get_emitter_attrs = MagicMock(
        return_value=(("mock_extracted",), "mock_weight")
    )

    # Set up the compute_integrated_sed mock to return a known spectrum
    mock_spectrum = np.ones(test_grid.nlam)
    mock_compute_integrated_sed.return_value = (mock_spectrum, None)

    # Call generate_lnu
    result = extractor.generate_lnu(
        particle_stars_A, nebular_emission_model, None, None, "cic", 1
    )

    # Check that compute_integrated_sed was called with the right parameters
    mock_compute_integrated_sed.assert_called_once()
    args = mock_compute_integrated_sed.call_args[0]
    assert args[0] is extractor._spectra_grid  # spectra_grid
    assert args[1] is extractor._grid_axes  # grid_axes
    assert args[2] == ("mock_extracted",)  # extracted
    assert args[3] == "mock_weight"  # weight
    assert args[-1] == (
        *extractor._emitter_attributes,
        extractor._weight_label,
    )

    # Ensure the output sed is "integrated" (has ndim == 1)
    assert result.lnu.ndim == 1, f"Expected 1D lnu, got {result.lnu.ndim}"

    # Check that the result is a Sed object with the right values
    assert isinstance(result, Sed)
    assert np.array_equal(result.lnu, mock_spectrum * erg / s / Hz)


def test_integrated_particle_empty_case(test_grid, nebular_emission_model):
    """Test that generate_lnu handles empty emitters correctly."""
    # Create an IntegratedParticleExtractor
    extractor = IntegratedParticleExtractor(test_grid, "incident")

    # Create a mock emitter with no particles
    mock_emitter = MagicMock()
    mock_emitter.nparticles = 0

    # Patch warn function to check it's called
    with patch(
        "synthesizer.emission_models.extractors.extractor.warn"
    ) as mock_warn:
        # Call generate_lnu
        result = extractor.generate_lnu(
            mock_emitter,
            nebular_emission_model,
            None,
            None,
            "cic",
            1,
            np.float32,
        )

        # Check that warn was called with a message about no particles
        mock_warn.assert_called_once()
        assert "no particles" in mock_warn.call_args[0][0]

        # Check that an empty Sed is returned
        assert isinstance(result, Sed)
        assert np.array_equal(
            result.lnu, np.zeros(test_grid.nlam) * erg / s / Hz
        )
        assert result.lnu.dtype == np.float32


def test_integrated_particle_masked_empty_case(
    test_grid, particle_stars_A, nebular_emission_model
):
    """Test that generate_lnu handles masked empty emitters correctly."""
    # Create an IntegratedParticleExtractor
    extractor = IntegratedParticleExtractor(test_grid, "incident")

    # Create a mask that filters out all particles
    mask = np.zeros(len(particle_stars_A.ages), dtype=bool)

    # Patch warn function to check it's called
    with patch(
        "synthesizer.emission_models.extractors.extractor.warn"
    ) as mock_warn:
        # Call generate_lnu
        result = extractor.generate_lnu(
            particle_stars_A,
            nebular_emission_model,
            mask,
            None,
            "cic",
            1,
            np.float32,
        )

        # Check that warn was called with a message about filtered particles
        mock_warn.assert_called_once()
        assert "filtered out all particles" in mock_warn.call_args[0][0]

        # Check that an empty Sed is returned
        assert isinstance(result, Sed)
        assert np.array_equal(
            result.lnu, np.zeros(test_grid.nlam) * erg / s / Hz
        )
        assert result.lnu.dtype == np.float32


@patch(
    "synthesizer.emission_models.extractors."
    "extractor.compute_part_seds_with_vel_shift",
)
def test_doppler_shifted_generate_lnu(
    mock_compute_part_seds_with_vel_shift,
    test_grid,
    random_part_stars,
    nebular_emission_model,
):
    """Test that doppler shifted generate_lnu works correctly."""
    # Create a DopplerShiftedParticleExtractor
    extractor = DopplerShiftedParticleExtractor(test_grid, "incident")

    # Mock the get_emitter_attrs method to return known values
    extractor.get_emitter_attrs = MagicMock(
        return_value=(("mock_extracted",), "mock_weight")
    )

    # Set up the compute_part_seds_with_vel_shift mock to return
    # a known spectrum
    n_particles = len(random_part_stars.ages)
    mock_spectrum = np.ones((n_particles, test_grid.nlam))
    mock_compute_part_seds_with_vel_shift.return_value = (
        mock_spectrum,
        mock_spectrum,
    )

    # Call generate_lnu
    result, _ = extractor.generate_lnu(
        random_part_stars, nebular_emission_model, None, None, "cic", 1
    )

    # Check that compute_part_seds_with_vel_shift was called with the
    # right parameters
    mock_compute_part_seds_with_vel_shift.assert_called_once()
    args = mock_compute_part_seds_with_vel_shift.call_args[0]
    assert args[0] is extractor._spectra_grid  # spectra_grid
    assert args[2] is extractor._grid_axes  # grid_axes
    assert args[3] == ("mock_extracted",)  # extracted
    assert args[4] == "mock_weight"  # weight
    assert np.shares_memory(args[5], random_part_stars._velocities)

    # Ensure the output sed is "per-particle" (has ndim == 2)
    assert result.lnu.ndim == 2, f"Expected 2D lnu, got {result.lnu.ndim}"

    # Check that the result is a Sed object with the right values
    assert isinstance(result, Sed)
    assert np.array_equal(result.lnu, mock_spectrum * erg / s / Hz)


def test_doppler_shifted_empty_case(test_grid, nebular_emission_model):
    """Test Doppler shifted extraction with an empty emitter."""
    extractor = DopplerShiftedParticleExtractor(test_grid, "incident")
    mock_emitter = MagicMock()
    mock_emitter.nparticles = 0

    with patch(
        "synthesizer.emission_models.extractors.extractor.warn"
    ) as mock_warn:
        particle_sed, integrated_sed = extractor.generate_lnu(
            mock_emitter,
            nebular_emission_model,
            None,
            None,
            "cic",
            1,
        )

    mock_warn.assert_called_once()
    assert "no particles" in mock_warn.call_args[0][0]
    assert isinstance(particle_sed, Sed)
    assert isinstance(integrated_sed, Sed)
    assert particle_sed.lnu.shape == (0, test_grid.nlam)
    assert integrated_sed.lnu.shape == (test_grid.nlam,)
    assert np.all(particle_sed.lnu == 0)
    assert np.all(integrated_sed.lnu == 0)


def test_doppler_shifted_masked_empty_case(
    test_grid, random_part_stars, nebular_emission_model
):
    """Test Doppler shifted extraction when a mask removes all particles."""
    extractor = DopplerShiftedParticleExtractor(test_grid, "incident")
    mask = np.zeros(random_part_stars.nparticles, dtype=bool)

    with patch(
        "synthesizer.emission_models.extractors.extractor.warn"
    ) as mock_warn:
        particle_sed, integrated_sed = extractor.generate_lnu(
            random_part_stars,
            nebular_emission_model,
            mask,
            None,
            "cic",
            1,
        )

    mock_warn.assert_called_once()
    assert "filtered out all particles" in mock_warn.call_args[0][0]
    assert isinstance(particle_sed, Sed)
    assert isinstance(integrated_sed, Sed)
    assert particle_sed.lnu.shape == (
        random_part_stars.nparticles,
        test_grid.nlam,
    )
    assert integrated_sed.lnu.shape == (test_grid.nlam,)
    assert np.all(particle_sed.lnu == 0)
    assert np.all(integrated_sed.lnu == 0)


def test_doppler_shifted_no_velocities(
    test_grid, particle_stars_A, nebular_emission_model
):
    """Test that generate_lnu raises handles missing velocities."""
    # Create a DopplerShiftedParticleExtractor
    extractor = DopplerShiftedParticleExtractor(test_grid, "incident")

    # Ensure particle_stars_A has no velocities
    particle_stars_A._velocities = None

    # Call generate_lnu and check that it raises an
    # InconsistentArguments exception
    with pytest.raises(InconsistentArguments) as excinfo:
        extractor.generate_lnu(
            particle_stars_A,
            nebular_emission_model,
            None,
            None,
            "cic",
            1,
        )

    # Check the exception message
    assert "no star velocities provided" in str(excinfo.value)


@patch(
    "synthesizer.emission_models.extractors."
    "extractor.compute_part_seds_with_vel_shift"
)
def test_integrated_doppler_shifted_generate_lnu(
    mock_compute_part_seds_with_vel_shift,
    test_grid,
    random_part_stars,
    nebular_emission_model,
):
    """Test that doppler shifted generate_lnu works correctly."""
    # Create an IntegratedDopplerShiftedParticleExtractor
    extractor = IntegratedDopplerShiftedParticleExtractor(
        test_grid, "incident"
    )

    # Mock the get_emitter_attrs method to return known values
    extractor.get_emitter_attrs = MagicMock(
        return_value=(("mock_extracted",), "mock_weight")
    )

    # Set up the compute_part_seds_with_vel_shift mock to return a
    # known spectrum
    mock_spectrum = np.ones(test_grid.nlam)
    mock_compute_part_seds_with_vel_shift.return_value = (
        mock_spectrum,
        mock_spectrum,
    )

    # Call generate_lnu
    result = extractor.generate_lnu(
        random_part_stars,
        nebular_emission_model,
        None,
        None,
        "cic",
        1,
    )

    # Check that compute_part_seds_with_vel_shift was called with the
    # right parameters
    mock_compute_part_seds_with_vel_shift.assert_called_once()
    args = mock_compute_part_seds_with_vel_shift.call_args[0]
    assert args[0] is extractor._spectra_grid  # spectra_grid
    assert args[2] is extractor._grid_axes  # grid_axes
    assert args[3] == ("mock_extracted",)  # extracted
    assert args[4] == "mock_weight"  # weight
    assert np.shares_memory(args[5], random_part_stars._velocities)

    # Ensure the output sed is "integrated" (has ndim == 1)
    assert result.lnu.ndim == 1, f"Expected 1D lnu, got {result.lnu.ndim}"

    # Check that the result is a Sed object with the right values
    assert isinstance(result, Sed), f"Expected Sed, got {type(result)}"


@patch(
    "synthesizer.emission_models.extractors.extractor.compute_integrated_sed"
)
@patch(
    "synthesizer.emission_models.extractors.extractor.compute_particle_seds"
)
def test_particle_generate_lnu(
    mock_compute_particle_seds,
    mock_compute_integrated_sed,
    test_grid,
    particle_stars_A,
    nebular_emission_model,
):
    """Test that ParticleExtractor.generate_lnu works correctly."""
    # Create a ParticleExtractor
    extractor = ParticleExtractor(test_grid, "incident")

    # Mock the get_emitter_attrs method to return known values
    extractor.get_emitter_attrs = MagicMock(
        return_value=(("mock_extracted",), "mock_weight")
    )

    # Set up the compute_particle_seds mock to return a known spectrum
    n_particles = len(particle_stars_A.ages)
    mock_spectrum = np.ones((n_particles, test_grid.nlam))
    mock_int_spectrum = np.ones(test_grid.nlam)
    mock_compute_particle_seds.return_value = mock_spectrum
    mock_compute_integrated_sed.return_value = (mock_int_spectrum, None)

    # Call generate_lnu
    part_spec, spec = extractor.generate_lnu(
        particle_stars_A, nebular_emission_model, None, None, "cic", 1
    )

    # Check that compute_particle_seds was called with the right parameters
    mock_compute_particle_seds.assert_called_once()
    args = mock_compute_particle_seds.call_args[0]
    assert args[0] is extractor._spectra_grid  # spectra_grid
    assert args[1] is extractor._grid_axes  # grid_axes
    assert args[2] == ("mock_extracted",)  # extracted
    assert args[3] == "mock_weight"  # weight

    # Check that compute_integrated_sed was called with the right parameters
    mock_compute_integrated_sed.assert_called_once()
    args = mock_compute_integrated_sed.call_args[0]
    assert args[0] is extractor._spectra_grid  # spectra_grid
    assert args[1] is extractor._grid_axes  # grid_axes
    assert args[2] == ("mock_extracted",)  # extracted
    assert args[3] == "mock_weight"  # weight

    # Ensure the output sed is "per-particle" (has ndim == 2)
    assert part_spec.lnu.ndim == 2, (
        f"Expected 2D lnu, got {part_spec.lnu.ndim}"
    )
    assert spec.lnu.ndim == 1, f"Expected 1D lnu, got {spec.lnu.ndim}"

    # Check that the result is a Sed object with the right values
    assert isinstance(part_spec, Sed)
    assert isinstance(spec, Sed)


def test_integrated_parametric_generate_lnu(test_grid, nebular_emission_model):
    """Test a SFZH on the grid axes multiplies the grid spectra directly.

    Args:
        test_grid (Grid):
            The test grid fixture.
        nebular_emission_model (EmissionModel):
            The emission model fixture to extract with.
    """
    # Create a random SFZH defined on the grid's own axes
    extractor = IntegratedParametricExtractor(test_grid, "incident")
    sfzh = np.random.default_rng(0).random(
        (len(test_grid.log10ages), len(test_grid.metallicities))
    )
    stars = ParametricStars(
        test_grid.log10ages,
        test_grid.metallicities,
        sfzh=sfzh,
    )

    # Extract the integrated spectra
    result = extractor.generate_lnu(
        stars,
        nebular_emission_model,
        None,
        None,
        "cic",
        1,
    )

    # Check that the result is an integrated Sed with the right values
    assert isinstance(result, Sed), f"Expected Sed, got {type(result)}"
    assert result.lnu.ndim == 1, f"Expected 1D lnu, got {result.lnu.ndim}"
    expected = np.sum(
        sfzh[..., None] * test_grid.spectra["incident"], axis=(0, 1)
    )
    np.testing.assert_allclose(result.lnu.ndview, expected, rtol=1e-10)


def test_integrated_parametric_off_grid_axes(
    test_grid, nebular_emission_model
):
    """Test a SFZH on other axes is mapped onto the grid like particles.

    Each point of the parametric axes is a zero width bin, so it must be
    spread onto the grid exactly as a particle at that point is by CIC.

    Args:
        test_grid (Grid):
            The test grid fixture.
        nebular_emission_model (EmissionModel):
            The emission model fixture to extract with.
    """
    # Create a random SFZH on axes that don't match the grid's
    log10ages = np.linspace(6.05, 9.95, 7)
    metallicities = np.array([0.0005, 0.003, 0.017])
    sfzh = np.random.default_rng(1).random((log10ages.size, 3))
    stars = ParametricStars(log10ages, metallicities, sfzh=sfzh)

    # Extract the parametric integrated spectra
    param = IntegratedParametricExtractor(test_grid, "incident").generate_lnu(
        stars,
        nebular_emission_model,
        None,
        None,
        "cic",
        1,
    )

    # Place a particle at each (age, metallicity) point holding its mass and
    # extract their integrated spectra with CIC
    ages, metals = np.meshgrid(10**log10ages, metallicities, indexing="ij")
    particles = ParticleStars(
        initial_masses=sfzh.ravel() * Msun,
        ages=ages.ravel() * yr,
        metallicities=metals.ravel(),
    )
    part = IntegratedParticleExtractor(test_grid, "incident").generate_lnu(
        particles,
        nebular_emission_model,
        None,
        None,
        "cic",
        1,
    )

    # The parametric and particle spectra must agree
    np.testing.assert_allclose(param.lnu.ndview, part.lnu.ndview, rtol=1e-10)


def test_integrated_parametric_fixed_axis(test_grid):
    """Test a bin axis fixed by the model puts all the mass at that value.

    This must match particles placed at the same points, which take the
    fixed value in the same way.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Create a random SFZH on the grid's axes
    sfzh = np.random.default_rng(1).random(
        (test_grid.log10ages.size, test_grid.metallicities.size)
    )
    stars = ParametricStars(
        test_grid.log10ages, test_grid.metallicities, sfzh=sfzh
    )

    # A model fixing the age
    model = IncidentEmission(test_grid, log10ages=7.0)

    # Extract the parametric integrated spectra
    param = IntegratedParametricExtractor(test_grid, "incident").generate_lnu(
        stars,
        model,
        None,
        None,
        "cic",
        1,
    )

    # Place a particle at each (age, metallicity) point holding its mass and
    # extract their integrated spectra with the same model
    ages, metals = np.meshgrid(
        10**test_grid.log10ages, test_grid.metallicities, indexing="ij"
    )
    particles = ParticleStars(
        initial_masses=sfzh.ravel() * Msun,
        ages=ages.ravel() * yr,
        metallicities=metals.ravel(),
    )
    part = IntegratedParticleExtractor(test_grid, "incident").generate_lnu(
        particles,
        model,
        None,
        None,
        "cic",
        1,
    )

    # The parametric and particle spectra must agree
    np.testing.assert_allclose(param.lnu.ndview, part.lnu.ndview, rtol=1e-10)


def test_integrated_parametric_fixed_axis_not_reused(test_grid):
    """Test stored BIC weights aren't reused for a model fixing an axis.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """

    def make_stars():
        """Make a fresh parametric Stars on the grid's axes.

        Returns:
            ParametricStars:
                Stars with a random SFZH.
        """
        return ParametricStars(
            test_grid.log10ages,
            test_grid.metallicities,
            sfzh=np.random.default_rng(1).random(
                (test_grid.log10ages.size, test_grid.metallicities.size)
            ),
        )

    # Extract with a model that doesn't fix anything, storing the weights
    stars = make_stars()
    stars.get_spectra(IncidentEmission(test_grid))
    assert len(stars._grid_weights["bic"]) == 1

    # Extract the same stars with a model fixing the age, which stores its
    # own weights
    fixed = stars.get_spectra(IncidentEmission(test_grid, log10ages=7.0))
    assert len(stars._grid_weights["bic"]) == 2

    # This must match fresh stars without any stored weights
    expected = make_stars().get_spectra(
        IncidentEmission(test_grid, log10ages=7.0)
    )
    np.testing.assert_allclose(fixed.lnu, expected.lnu)


def test_integrated_parametric_unbinned_axis(test_grid):
    """Test a grid axis the emitter isn't binned along takes a single value.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Pretend the grid has an extra ionisation parameter axis
    extractor = IntegratedParametricExtractor(test_grid, "incident")
    extractor._emitter_attributes = (
        "log10ages",
        "metallicities",
        "ionisation_parameter",
    )
    extractor._log_emitter_attr = (True, False, False)
    extractor._axes_units = ("yr", "dimensionless", "dimensionless")
    extractor._grid_naxes = 3
    stars = ParametricStars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=1e7 * yr,
        metal_dist=0.01,
    )

    # Get the attributes with a model fixing the ionisation parameter
    model = IncidentEmission(test_grid, ionisation_parameter=0.01)
    extracted, weight, bin_axes, unit_scales = extractor.get_emitter_attrs(
        stars, model
    )

    # The further axis must be a single collapsed bin on a trailing axis of
    # an uncopied view of the masses
    np.testing.assert_array_equal(extracted[2], [0.01, 0.01])
    assert bin_axes == (0, 1, 2)
    assert unit_scales[2] == 1.0
    assert weight.shape == stars.bin_masses.shape + (1,)
    assert np.shares_memory(weight, stars.bin_masses)


def test_parametric_weights_not_reused_on_reduced_grid(test_grid):
    """Test weights stored for a grid aren't reused for a reduced copy.

    A reduced grid keeps its grid's name, so the weights must also be keyed
    by its axes.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """

    def make_stars():
        """Make a fresh parametric population.

        Returns:
            ParametricStars:
                A burst at a single metallicity.
        """
        return ParametricStars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=1e7 * yr,
            metal_dist=0.01,
        )

    # Extract on the full grid (storing the weights) and then on a grid
    # reduced along the metallicity axis
    reduced = test_grid.reduce_axis(0.004, 0.03, "metallicities")
    stars = make_stars()
    stars.get_spectra(IncidentEmission(test_grid))
    reused = stars.get_spectra(IncidentEmission(reduced))

    # This must match fresh stars without any stored weights
    expected = make_stars().get_spectra(IncidentEmission(reduced))
    np.testing.assert_allclose(reused.lnu, expected.lnu)


def test_parametric_weights_key_follows_unbinned_attribute(test_grid):
    """Test changing an attribute a grid axis takes changes the weights key.

    Stored weights must not be reused once the value they were computed at
    has changed.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Pretend the grid has an extra ionisation parameter axis
    extractor = IntegratedParametricExtractor(test_grid, "incident")
    extractor._emitter_attributes = (
        "log10ages",
        "metallicities",
        "ionisation_parameter",
    )
    extractor._log_emitter_attr = (True, False, False)
    extractor._axes_units = ("yr", "dimensionless", "dimensionless")
    extractor._grid_naxes = 3
    stars = ParametricStars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=1e7 * yr,
        metal_dist=0.01,
    )
    model = IncidentEmission(test_grid)

    def get_key(ionisation_parameter):
        """Get the weights key with the Stars at an ionisation parameter.

        Args:
            ionisation_parameter (float):
                The ionisation parameter to give the Stars.

        Returns:
            tuple:
                The key the grid weights would be stored under.
        """
        stars.ionisation_parameter = ionisation_parameter
        extracted, weight, bin_axes, unit_scales = extractor.get_emitter_attrs(
            stars, model
        )
        return extractor._get_weights_key(
            extracted, bin_axes, unit_scales, None
        )

    # The same value shares a key, a new value doesn't
    assert get_key(0.01) == get_key(0.01)
    assert get_key(0.01) != get_key(0.02)


def test_grid_weights_not_reused_with_fixed_parameters(test_grid):
    """Test stored grid weights aren't reused for a model fixing an axis.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """

    def make_stars():
        """Make a fresh set of particle stars.

        Returns:
            ParticleStars:
                Stars spread over a range of ages.
        """
        return ParticleStars(
            initial_masses=np.ones(5) * Msun,
            ages=np.logspace(6, 9, 5) * yr,
            metallicities=np.full(5, 0.01),
        )

    # Extract with a model that doesn't fix anything, storing the weights
    stars = make_stars()
    stars.get_spectra(IncidentEmission(test_grid))
    assert test_grid.grid_name in stars._grid_weights["cic"]

    # Extract the same stars with a model fixing the age
    fixed = stars.get_spectra(IncidentEmission(test_grid, log10ages=7.0))

    # This must match fresh stars without any stored weights
    expected = make_stars().get_spectra(
        IncidentEmission(test_grid, log10ages=7.0)
    )
    np.testing.assert_allclose(fixed.lnu, expected.lnu)


@pytest.mark.parametrize("fixed", ["log10ages", "ages", "log10age", "age"])
def test_grid_weights_not_cached_for_fixed_aliases(test_grid, fixed):
    """Test any name get_param resolves an axis by stops weight caching.

    Args:
        test_grid (Grid):
            The test grid fixture.
        fixed (str):
            The name the model fixes the age axis by.
    """
    # A model fixing the age axis under this name
    model = MagicMock()
    model.fixed_parameters = {fixed: 7.0}

    # The stored weights can't be used for this model
    extractor = IntegratedParticleExtractor(test_grid, "incident")
    assert not extractor._can_cache_grid_weights(model, None)


class TestGridCheck:
    """Tests for the fraction of an emitter outside the grid axes."""

    def test_particles_outside_grid(self, test_grid):
        """The mass of particles older than the grid is reported.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = ParticleStars(
            initial_masses=np.array([1e6, 1e6, 2e6]) * Msun,
            ages=np.array([1e7, 1e8, 1e12]) * yr,  # the last is too old
            metallicities=np.full(3, 0.01),
        )
        assert np.isclose(stars.get_fraction_outside_grid(test_grid), 0.5)

    def test_particles_inside_grid(self, test_grid):
        """Particles inside the grid on every axis aren't reported.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = ParticleStars(
            initial_masses=np.full(2, 1e6) * Msun,
            ages=np.array([1e7, 1e8]) * yr,
            metallicities=np.full(2, 0.01),
        )
        assert stars.get_fraction_outside_grid(test_grid) == 0.0

    def test_parametric_outside_grid(self, test_grid):
        """Parametric mass in an age bin older than the grid is reported.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        # An SFZH with one age bin beyond the oldest grid age, holding a
        # quarter of the mass
        log10ages = np.append(
            test_grid.log10ages, test_grid.log10ages.max() + 1
        )
        sfzh = np.zeros((log10ages.size, test_grid.metallicities.size))
        sfzh[0, 0] = 3.0
        sfzh[-1, 0] = 1.0
        stars = ParametricStars(log10ages, test_grid.metallicities, sfzh=sfzh)
        assert np.isclose(stars.get_fraction_outside_grid(test_grid), 0.25)

    def test_parametric_on_grid_metallicities(self, test_grid):
        """Parametric mass at any of the grid's metallicities is inside it.

        The grid's logged metallicities needn't round trip to the linear
        ones (e.g. 10**log10(0.04) != 0.04), which must not put mass at the
        grid's edge metallicities outside it.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        for metallicity in test_grid.metallicities:
            stars = ParametricStars(
                test_grid.log10ages,
                test_grid.metallicities,
                sf_hist=1e7 * yr,
                metal_dist=float(metallicity),
            )
            assert stars.get_fraction_outside_grid(test_grid) == 0.0

    def test_parametric_needs_stellar_axes(self):
        """Parametric stars can't be compared to a grid without their axes.

        The galaxy relies on the MissingAttribute to skip the component.
        """
        stars = ParametricStars(
            np.array([7.0, 8.0]),
            np.array([0.01]),
            sfzh=np.ones((2, 1)),
        )
        grid = MagicMock(
            axes=["mass", "accretion_rates"],
            _extract_axes=["mass", "accretion_rates"],
            _axes_units={"mass": "Msun", "accretion_rates": "Msun/yr"},
            grid_name="agn",
        )
        with pytest.raises(MissingAttribute):
            stars.get_fraction_outside_grid(grid)

    def test_parametric_black_hole(self):
        """A parametric black hole is compared along every axis of the grid.

        The black hole's single values go through the base component's
        check, with the model mapping the narrow line region's parameters
        onto the grid's axes.
        """
        grid = Grid("test_grid_agn-nlr.hdf5")

        # A model pointing the grid's axes at the narrow line region
        model = MagicMock(
            fixed_parameters={
                "ionisation_parameter": "ionisation_parameter_nlr",
                "hydrogen_density": "hydrogen_density_nlr",
            }
        )

        def make_black_hole(mass):
            """Make a black hole inside the grid on all but the mass axis.

            Args:
                mass (unyt_quantity):
                    The mass of the black hole.

            Returns:
                ParametricBlackHole:
                    The black hole.
            """
            return ParametricBlackHole(
                mass=mass,
                accretion_rate=1 * Msun / yr,
                inclination=75 * deg,
                metallicity=0.005,
                ionisation_parameter_nlr=0.05,
            )

        # A black hole inside the grid along every axis isn't reported
        inside = make_black_hole(3e8 * Msun)
        assert inside.get_fraction_outside_grid(grid, model) == 0.0

        # One more massive than the grid is entirely outside
        outside = make_black_hole(1e12 * Msun)
        assert outside.get_fraction_outside_grid(grid, model) == 1.0

    def test_model_override_not_stored(self, test_grid):
        """A model's unlogged override is used but not left on the stars.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = ParticleStars(
            initial_masses=np.full(2, 1e6) * Msun,
            ages=np.array([1e7, 1e8]) * yr,
            metallicities=np.full(2, 0.01),
        )
        log10ages = stars.log10ages.copy()

        # A model overriding the ages, putting one particle beyond the grid
        model = MagicMock(
            fixed_parameters={"ages": np.array([1e7, 1e12]) * yr}
        )
        assert np.isclose(
            stars.get_fraction_outside_grid(test_grid, model), 0.5
        )

        # The logged ages derived from the model aren't stored on the stars
        assert np.array_equal(stars.log10ages, log10ages)
        assert stars.get_fraction_outside_grid(test_grid) == 0.0

    def test_model_override_in_other_units(self, test_grid):
        """A model's unlogged override needn't be in the grid's units.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = ParticleStars(
            initial_masses=np.full(2, 1e6) * Msun,
            ages=np.array([1e7, 1e8]) * yr,
            metallicities=np.full(2, 0.01),
        )

        # The same override as above (one particle beyond the grid) in Myr
        model = MagicMock(
            fixed_parameters={"ages": np.array([1e1, 1e6]) * Myr}
        )
        assert np.isclose(
            stars.get_fraction_outside_grid(test_grid, model), 0.5
        )

    def test_galaxy_components(self, test_grid):
        """A galaxy reports each component with the grid's axes.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        from synthesizer.particle import Galaxy

        stars = ParticleStars(
            initial_masses=np.array([1e6, 3e6]) * Msun,
            ages=np.array([1e7, 1e12]) * yr,
            metallicities=np.full(2, 0.01),
        )
        galaxy = Galaxy(stars=stars)
        fractions = galaxy.get_fraction_outside_grid(test_grid)
        assert set(fractions) == {"stars"}
        assert np.isclose(fractions["stars"], 0.75)

    def test_grid_wraps_the_emitter(self, test_grid):
        """The grid's method gives the emitter's own answer.

        Args:
            test_grid (Grid):
                The test grid fixture.
        """
        stars = ParticleStars(
            initial_masses=np.array([1e6, 3e6]) * Msun,
            ages=np.array([1e7, 1e12]) * yr,
            metallicities=np.full(2, 0.01),
        )
        assert np.isclose(test_grid.get_fraction_outside_grid(stars), 0.75)


def test_parametric_fixed_axis_alias(test_grid):
    """Test a model fixing a grid axis under an alias is honoured.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Create a Stars on the grid's axes
    stars = ParametricStars(
        test_grid.log10ages,
        test_grid.metallicities,
        sfzh=np.ones((test_grid.log10ages.size, test_grid.metallicities.size)),
    )

    # Fixing the singular linear name must match fixing the grid axis
    exact = stars.get_spectra(
        IncidentEmission(test_grid, log10metallicities=np.log10(0.02))
    )
    alias = stars.get_spectra(IncidentEmission(test_grid, metallicity=0.02))
    np.testing.assert_allclose(alias.lnu, exact.lnu)


def test_parametric_mask_on_fixed_axis_raises(test_grid):
    """Test a mask on a bin axis the model fixes is refused.

    The mask selects on the emitter's own ages, which are lost once the
    bins collapse onto the model's fixed age.

    Args:
        test_grid (Grid):
            The test grid fixture.
    """
    # Create a Stars on the grid's axes
    stars = ParametricStars(
        test_grid.log10ages,
        test_grid.metallicities,
        sfzh=np.ones((test_grid.log10ages.size, test_grid.metallicities.size)),
    )

    # A model fixing the age and masking on the emitter's ages
    model = IncidentEmission(
        test_grid,
        log10ages=7.5,
        mask_attr="ages",
        mask_thresh=10 * Myr,
        mask_op="<",
    )

    # Extracting must refuse rather than drop the selected mass
    with pytest.raises(UnimplementedFunctionality):
        stars.get_spectra(model)
