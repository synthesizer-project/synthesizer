"""Test the velocity shifting of particle spectra works."""

import time

import numpy as np
import pytest
from astropy.cosmology import Planck18
from unyt import km, s

from synthesizer import exceptions


def test_velocity_shift_applys_cic_on_model(
    random_part_stars,
    nebular_emission_model,
):
    """Test the velocity shift of particle spectra."""
    # Tell the model to use the velocity shift
    nebular_emission_model.set_vel_shift(True, set_all=True)

    # Compute the spectra with and without velocity shift
    with_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="cic",
    )
    random_part_stars.clear_all_emissions()
    nebular_emission_model.set_vel_shift(False, set_all=True)
    without_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="cic",
    )
    random_part_stars.clear_all_emissions()

    # Get and print a seed for reproducibility
    seed = int(time.time())
    print(f"Seed for reproducibility: {seed} (use this to reproduce the test)")
    np.random.seed(seed)

    # Ensure that the spectra are different
    assert not np.allclose(with_shift_spec._lnu, without_shift_spec._lnu)


def test_velocity_shift_conservation_cic(
    random_part_stars,
    nebular_emission_model,
):
    """Test the velocity shift of particle spectra."""
    # Compute the spectra with and without velocity shift
    nebular_emission_model.set_vel_shift(True, set_all=True)
    with_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="cic",
    )
    random_part_stars.clear_all_emissions()
    nebular_emission_model.set_vel_shift(False, set_all=True)
    without_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="cic",
    )
    random_part_stars.clear_all_emissions()

    # Get and print a seed for reproducibility
    seed = int(time.time())
    print(f"Seed for reproducibility: {seed} (use this to reproduce the test)")
    np.random.seed(seed)

    # Ensure that the overall flux is conserved, since we know it won't
    # be exactly the same at the edges due to the boundaries of the wavelength
    # array we can instead compare only the central part of the spectra
    # where the spectra overlap
    with_shift_sum = np.sum(with_shift_spec._lnu[100:-100])
    without_shift_sum = np.sum(without_shift_spec._lnu[100:-100])
    assert np.isclose(
        with_shift_sum,
        without_shift_sum,
        rtol=1e-6,
    ), (
        f"The total flux of the spectra is not conserved (seed: {seed}, "
        "with-without/without: "
        f"{(with_shift_sum - without_shift_sum) / without_shift_sum}, "
        f"with: {with_shift_sum}, without: {without_shift_sum})"
    )


def test_velocity_shift_applys_ngp_on_model(
    random_part_stars,
    nebular_emission_model,
):
    """Test the velocity shift of particle spectra."""
    # Tell the model to use the velocity shift
    nebular_emission_model.set_vel_shift(True, set_all=True)

    # Compute the spectra with and without velocity shift
    with_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="ngp",
    )
    random_part_stars.clear_all_emissions()
    nebular_emission_model.set_vel_shift(False, set_all=True)
    without_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="ngp",
    )

    # Get and print a seed for reproducibility
    seed = int(time.time())
    print(f"Seed for reproducibility: {seed} (use this to reproduce the test)")
    np.random.seed(seed)

    # Ensure that the spectra are different
    assert not np.allclose(with_shift_spec._lnu, without_shift_spec._lnu)


def test_velocity_shift_conservation_ngp(
    random_part_stars, nebular_emission_model
):
    """Test the velocity shift of particle spectra."""
    # Compute the spectra with and without velocity shift
    nebular_emission_model.set_vel_shift(True, set_all=True)
    with_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="ngp",
    )
    nebular_emission_model.set_vel_shift(False, set_all=True)
    without_shift_spec = random_part_stars.get_spectra(
        nebular_emission_model,
        grid_assignment_method="ngp",
    )

    # Get and print a seed for reproducibility
    seed = int(time.time())
    print(f"Seed for reproducibility: {seed} (use this to reproduce the test)")
    np.random.seed(seed)

    # Ensure that the overall flux is conserved, since we know it won't
    # be exactly the same at the edges due to the boundaries of the wavelength
    # array we can instead compare only the central part of the spectra
    # where the spectra overlap
    with_shift_sum = np.sum(with_shift_spec._lnu[100:-100])
    without_shift_sum = np.sum(without_shift_spec._lnu[100:-100])
    assert np.isclose(
        with_shift_sum,
        without_shift_sum,
        rtol=1e-6,
    ), (
        f"The total flux of the spectra is not conserved (seed: {seed}, "
        "with-without/without: "
        f"{(with_shift_sum - without_shift_sum) / without_shift_sum}, "
        f"with: {with_shift_sum}, without: {without_shift_sum})"
    )


def test_velocity_shift_flags_spectra(
    random_part_stars,
    nebular_emission_model,
):
    """vel_shift spectra, and those built from them, are flagged."""
    nebular_emission_model.set_vel_shift(True, set_all=True)
    shifted = random_part_stars.get_spectra(
        nebular_emission_model,
    )
    random_part_stars.clear_all_emissions()
    nebular_emission_model.set_vel_shift(False, set_all=True)
    unshifted = random_part_stars.get_spectra(
        nebular_emission_model,
    )
    random_part_stars.clear_all_emissions()

    # The root combines the shifted line and continuum extractions
    assert shifted.vel_shifted
    assert not unshifted.vel_shifted

    # So a peculiar velocity can't be applied on top
    with pytest.raises(exceptions.InconsistentArguments):
        shifted.get_fnu(Planck18, 1.0, peculiar_velocity=500 * km / s)
    unshifted.get_fnu(Planck18, 1.0, peculiar_velocity=500 * km / s)


def test_velocity_shift_rejects_line_of_sight_velocities_per_particle(
    random_part_stars,
    nebular_emission_model,
):
    """Per particle vel_shift spectra can't be Doppler shifted again."""
    nstars = random_part_stars.nparticles
    redshifts = np.linspace(1.0, 2.0, nstars)
    velocities = random_part_stars.get_los_velocities()
    label = nebular_emission_model.label

    # Generate per particle spectra shifted by the particle velocities
    nebular_emission_model.set_per_particle(True)
    nebular_emission_model.set_vel_shift(True, set_all=True)
    random_part_stars.get_spectra(nebular_emission_model)
    shifted = random_part_stars.particle_spectra[label]
    random_part_stars.clear_all_emissions()

    # They are flagged, as is their sum
    assert shifted.vel_shifted
    assert shifted.sum().vel_shifted

    # So the same velocities can't be applied again at observation, with
    # one redshift each...
    with pytest.raises(exceptions.InconsistentArguments):
        shifted.get_fnu(Planck18, redshifts, peculiar_velocity=velocities)

    # ...while without a velocity they are observed as normal
    shifted.get_fnu(Planck18, redshifts)
    assert shifted.fnu.shape[0] == nstars

    # Spectra generated at rest take the velocities at observation
    nebular_emission_model.set_vel_shift(False, set_all=True)
    random_part_stars.get_spectra(nebular_emission_model)
    unshifted = random_part_stars.particle_spectra[label]
    random_part_stars.clear_all_emissions()
    assert not unshifted.vel_shifted
    unshifted.get_fnu(Planck18, redshifts, peculiar_velocity=velocities)
    assert unshifted.fnu.shape[0] == nstars
