"""Tests for the PhotometryGrid class.

A photometry grid is created once from LOSStellarEmission on the test grid
and compared with photometry computed directly by the standard machinery
for the same stars.
"""

import numpy as np
import pytest
from unyt import unyt_array

from synthesizer import exceptions
from synthesizer.emission_models import LOSStellarEmission
from synthesizer.grid import Grid
from synthesizer.instruments.filters import UVJ
from synthesizer.particle.stars import Stars
from synthesizer.photometry_grid import PhotometryGrid

# The root label of LOSStellarEmission
LABEL = "stellar_total"

# The attributes held fixed across the photometry grid
FIXED = {"young_tau_v": 0.0, "fesc": 0.0, "fesc_ly_alpha": 1.0}


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Create a photometry grid along with what it was made from.

    Args:
        tmp_path_factory (pytest.TempPathFactory):
            The factory for the temporary directory holding the grid file.

    Returns:
        tuple:
            The PhotometryGrid, the emission model, the filters and the
            directory containing the grid file.
    """
    # Set up the model and filters
    grid = Grid("test_grid")
    model = LOSStellarEmission(grid)
    filters = UVJ(new_lam=grid.lam)

    # Sample the optical depth with a node at zero and log spaced nodes
    tau_nodes = np.concatenate(([0.0], np.geomspace(0.01, 30.0, 30)))

    # Create the photometry grid
    grid_dir = tmp_path_factory.mktemp("photometry_grid")
    pgrid = PhotometryGrid.create(
        "test_photometry_grid",
        model,
        filters,
        sampled_axes={"tau_v": tau_nodes},
        fixed=FIXED,
        log_blend_axes=["tau_v"],
        grid_dir=grid_dir,
    )

    return pgrid, model, filters, grid_dir


def get_direct_photo_lnu(model, filters, ages, metallicities, tau_v):
    """Compute photometry directly with the standard machinery.

    Args:
        model (EmissionModel):
            The emission model to run.
        filters (FilterCollection):
            The filters to compute photometry in.
        ages (unyt_array of float):
            The stellar ages.
        metallicities (np.ndarray of float):
            The stellar metallicities.
        tau_v (np.ndarray of float):
            The V-band optical depths.

    Returns:
        np.ndarray of float:
            The photometry per Msun, with shape (nstars, nfilters).
    """
    # Make stars of unit initial mass carrying the fixed attributes
    stars = Stars(
        initial_masses=unyt_array(np.ones(ages.size), units="Msun"),
        ages=ages,
        metallicities=metallicities,
        tau_v=tau_v,
        **{name: np.full(ages.size, value) for name, value in FIXED.items()},
    )

    # Compute the photometry
    stars.get_spectra(model, verbose=False)
    stars.get_particle_photo_lnu(filters, verbose=False)

    return stars.particle_photo_lnu[LABEL].photo_lnu.T


def get_random_stars(nstars=500):
    """Draw random stellar properties spanning the photometry grid.

    Args:
        nstars (int):
            The number of stars to draw.

    Returns:
        tuple:
            The ages, metallicities and optical depths of the stars.
    """
    rng = np.random.default_rng(42)
    ages = unyt_array(10 ** rng.uniform(6.0, 10.5, nstars), units="yr")
    metallicities = 10 ** rng.uniform(-4.5, -1.5, nstars)
    tau_v = 10 ** rng.uniform(-2.5, 1.0, nstars)
    return ages, metallicities, tau_v


def test_axes(setup):
    """Test the axes are the grid's with mask nodes plus the sampled axis."""
    pgrid, model, filters, _ = setup
    grid = PhotometryGrid._get_source_grid(model)

    # The source grid's axes come first, followed by the sampled axis
    assert pgrid.axes == ["ages", "metallicities", "tau_v"]
    assert pgrid.log_blend_axes == ["tau_v"]
    assert pgrid.filter_codes == list(filters.filter_codes)
    assert pgrid.available_photometry == [label for label in pgrid.photo_lnu]
    assert LABEL in pgrid.available_photometry

    # The node on the 10 Myr mask is replaced by one either side of it
    assert pgrid.ages.size == grid.ages.size + 1
    assert not np.any(np.isclose(pgrid.log10ages, 7.0, rtol=0, atol=1e-8))
    assert np.sum(np.isclose(pgrid.log10ages, 7.0, rtol=0, atol=1e-4)) == 2
    assert np.all(np.diff(pgrid.ages) > 0)

    # The other axes are untouched
    assert np.array_equal(pgrid.metallicities, grid.metallicities)
    assert pgrid.shape == (
        pgrid.ages.size,
        pgrid.metallicities.size,
        pgrid.tau_v.size,
        len(filters.filter_codes),
    )
    assert pgrid.nfilters == len(filters.filter_codes)

    # The string representation works
    assert "PHOTOMETRYGRID" in str(pgrid).upper().replace(" ", "")


def test_matches_direct_without_dust(setup):
    """Test the grid reproduces direct photometry on the grid's own axes."""
    pgrid, model, filters, _ = setup
    ages, metallicities, _ = get_random_stars()
    tau_v = np.zeros(ages.size)

    direct = get_direct_photo_lnu(model, filters, ages, metallicities, tau_v)
    looked_up = pgrid.get_photo_lnu(
        LABEL, ages=ages, metallicities=metallicities, tau_v=tau_v
    )

    # Interpolation in age and metallicity is what the model itself does
    assert looked_up.shape == direct.shape
    assert str(looked_up.units) == str(direct.units)
    assert np.allclose(looked_up.value, direct.value, rtol=1e-10, atol=0)


def test_matches_direct_with_dust(setup):
    """Test the log blend along the optical depth axis."""
    pgrid, model, filters, _ = setup
    ages, metallicities, tau_v = get_random_stars()

    direct = get_direct_photo_lnu(model, filters, ages, metallicities, tau_v)
    looked_up = pgrid.get_photo_lnu(
        LABEL, ages=ages, metallicities=metallicities, tau_v=tau_v
    )

    # Between optical depth nodes the blend is approximate
    assert np.allclose(looked_up.value, direct.value, rtol=2e-2, atol=0)

    # On an optical depth node it is exact
    tau_v = np.full(ages.size, pgrid.tau_v[10])
    direct = get_direct_photo_lnu(model, filters, ages, metallicities, tau_v)
    looked_up = pgrid.get_photo_lnu(
        LABEL, ages=ages, metallicities=metallicities, tau_v=tau_v
    )
    assert np.allclose(looked_up.value, direct.value, rtol=1e-10, atol=0)


def test_coordinate_forms(setup):
    """Test coordinates can carry other units or be given in log space."""
    pgrid, _, _, _ = setup
    ages, metallicities, tau_v = get_random_stars(50)

    reference = pgrid.get_photo_lnu(
        LABEL, ages=ages, metallicities=metallicities, tau_v=tau_v
    )

    # Ages in other units are converted to the axis units
    in_myr = pgrid.get_photo_lnu(
        LABEL,
        ages=unyt_array(ages.value / 1e6, units="Myr"),
        metallicities=metallicities,
        tau_v=tau_v,
    )
    assert np.allclose(in_myr.value, reference.value, rtol=1e-12, atol=0)

    # Logged axes can be given in log space
    in_log = pgrid.get_photo_lnu(
        LABEL,
        log10ages=np.log10(ages.value),
        log10metallicities=np.log10(metallicities),
        tau_v=tau_v,
    )
    assert np.allclose(in_log.value, reference.value, rtol=1e-12, atol=0)

    # Coordinates off the end of an axis are clamped to it
    clamped = pgrid.get_photo_lnu(
        LABEL,
        ages=ages,
        metallicities=metallicities,
        tau_v=np.full(ages.size, 1e3),
    )
    edge = pgrid.get_photo_lnu(
        LABEL,
        ages=ages,
        metallicities=metallicities,
        tau_v=np.full(ages.size, pgrid.tau_v[-1]),
    )
    assert np.array_equal(clamped.value, edge.value)


def test_reload(setup):
    """Test a photometry grid loads from its file like a Grid."""
    pgrid, _, _, grid_dir = setup

    loaded = PhotometryGrid("test_photometry_grid", grid_dir=grid_dir)

    assert loaded.axes == pgrid.axes
    assert loaded.filter_codes == pgrid.filter_codes
    assert loaded.log_blend_axes == pgrid.log_blend_axes
    for axis in pgrid.axes:
        assert np.array_equal(getattr(loaded, axis), getattr(pgrid, axis))
    assert np.array_equal(loaded.photo_lnu[LABEL], pgrid.photo_lnu[LABEL])


def test_errors(setup):
    """Test the argument checks."""
    pgrid, model, filters, grid_dir = setup
    ages, metallicities, tau_v = get_random_stars(5)

    # An existing file is not replaced without asking
    with pytest.raises(exceptions.InconsistentArguments):
        PhotometryGrid.create(
            "test_photometry_grid", model, filters, grid_dir=grid_dir
        )

    # A log blended axis must be an axis of the grid
    with pytest.raises(exceptions.InconsistentArguments):
        PhotometryGrid.create(
            "bad_axis",
            model,
            filters,
            log_blend_axes=["tau_v"],
            grid_dir=grid_dir,
        )

    # The label must be on the grid
    with pytest.raises(exceptions.InconsistentArguments):
        pgrid.get_photo_lnu(
            "not_a_label", ages=ages, metallicities=metallicities, tau_v=tau_v
        )

    # Every axis needs coordinates, and only axes can be given
    with pytest.raises(exceptions.InconsistentArguments):
        pgrid.get_photo_lnu(LABEL, ages=ages, metallicities=metallicities)
    with pytest.raises(exceptions.InconsistentArguments):
        pgrid.get_photo_lnu(
            LABEL,
            ages=ages,
            metallicities=metallicities,
            tau_v=tau_v,
            fesc=tau_v,
        )
