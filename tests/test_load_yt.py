"""Tests for the yt load_data submodule."""

import numpy as np
import pytest

yt = pytest.importorskip("yt")

from synthesizer.load_data.load_yt import (  # noqa: E402
    _DEFAULT_FIELD_MAP,
    _available_fields,
    _has_fluid_gas,
    load_yt,
)

NSTARS = 4


def _make_star_dataset(extra_fields=None):
    """Build an in-memory yt particle dataset holding only star particles.

    Args:
        extra_fields (dict):
            Any extra yt fields to attach to the dataset, keyed by the
            (field type, field name) tuple. Default is None.

    Returns:
        yt dataset:
            The stars only particle dataset.
    """
    # Keep yt quiet
    yt.set_log_level(50)

    # Set up the positions and velocities, alongside a second set of
    # positions under names the loader doesn't know about
    data = {}
    for ax in "xyz":
        data[("stars", f"particle_position_{ax}")] = (
            np.linspace(0.4, 0.6, NSTARS),
            "Mpc",
        )
        data[("stars", f"particle_velocity_{ax}")] = (
            np.zeros(NSTARS),
            "km/s",
        )
        data[("stars", f"alt_{ax}")] = (np.full(NSTARS, 0.9), "Mpc")

    # Set up the rest of the stellar properties (again with a second
    # smoothing length the loader doesn't know about)
    data[("stars", "particle_mass")] = (np.full(NSTARS, 1e6), "Msun")
    data[("stars", "metallicity")] = (np.full(NSTARS, 0.01), "dimensionless")
    data[("stars", "particle_age")] = (np.full(NSTARS, 1e8), "yr")
    data[("stars", "particle_smoothing_length")] = (
        np.full(NSTARS, 0.001),
        "Mpc",
    )
    data[("stars", "my_hsml")] = (np.full(NSTARS, 0.005), "Mpc")

    # Include any extra fields we've been handed
    if extra_fields is not None:
        data.update(extra_fields)

    return yt.load_particles(
        data,
        length_unit="Mpc",
        mass_unit="Msun",
        time_unit="yr",
        velocity_unit="km/s",
        bbox=np.array([[0.0, 1.0]] * 3),
    )


def test_field_map_overrides_common_fields():
    """Test field_map entries for the shared particle fields are used."""
    galaxies, _ = load_yt(
        _make_star_dataset(),
        redshifts=0.0,
        particle_types={"gas": None},
        field_map={
            "stars": {
                "smoothing_lengths": ["my_hsml"],
                "coordinates": {
                    "vectors": [],
                    "components": [("alt_x", "alt_y", "alt_z")],
                },
            }
        },
    )
    stars = galaxies[0].stars

    # We should have what we asked for rather than the default fields
    assert np.allclose(stars.smoothing_lengths.to("Mpc").value, 0.005)
    assert np.allclose(stars.coordinates.to("Mpc").value, 0.9)


def test_gfm_initial_mass_is_found():
    """Test the IllustrisTNG initial mass field is used by default."""
    galaxies, _ = load_yt(
        _make_star_dataset(
            {("stars", "GFM_InitialMass"): (np.full(NSTARS, 2e6), "Msun")}
        ),
        redshifts=0.0,
        particle_types={"gas": None},
    )
    stars = galaxies[0].stars

    # The initial masses should not be the (smaller) current masses
    assert np.allclose(stars.initial_masses.to("Msun").value, 2e6)
    assert np.allclose(stars.current_masses.to("Msun").value, 1e6)


def test_initial_mass_fallback_warns():
    """Test falling back on the current masses raises a warning."""
    with pytest.warns(UserWarning, match="current masses are being used"):
        galaxies, _ = load_yt(
            _make_star_dataset(),
            redshifts=0.0,
            particle_types={"gas": None},
        )

    # We should still get the fallback itself
    assert np.allclose(
        galaxies[0].stars.initial_masses.to("Msun").value,
        1e6,
    )


def test_stars_only_dataset_has_no_gas():
    """Test a particle dataset with no gas loads without a gas component."""
    galaxies, field_types = load_yt(_make_star_dataset(), redshifts=0.0)

    # The index fields alone shouldn't have been taken for fluid gas
    assert field_types["gas"] is None
    assert galaxies[0].gas is None
    assert galaxies[0].stars.nparticles == NSTARS


def test_grid_dataset_still_has_fluid_gas():
    """Test gas cells on a grid dataset still count as fluid gas."""
    yt.set_log_level(50)
    ds = yt.load_uniform_grid(
        {("gas", "density"): (np.ones((4, 4, 4)), "g/cm**3")},
        (4, 4, 4),
        length_unit="Mpc",
    )

    # With a mass field or a density we have fluid gas...
    fields = _available_fields(ds)
    fluid_map = _DEFAULT_FIELD_MAP["gas_fluid"]
    assert _has_fluid_gas(fields, fluid_map)
    assert _has_fluid_gas(
        {("index", "cell_volume"), ("gas", "density")},
        fluid_map,
    )

    # ... but not with the index fields alone
    assert not _has_fluid_gas({("index", "cell_volume")}, fluid_map)
