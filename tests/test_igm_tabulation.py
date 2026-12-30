"""Tests for tabulated IGM transmissions (IGMBase.tabulate)."""

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from unyt import angstrom, unyt_array

from synthesizer import exceptions
from synthesizer.emission_models.attenuation import Asada25, Inoue14, Madau96

# A coarse table keeps the tests quick
SETTINGS = {"z_max": 10.0, "dz": 0.05}

# Redshifts in the table, including either side of the switches in Inoue14's
# power laws (z = 1.2, 2, 4.7) and the start of Asada25's CGM (z = 6)
REDSHIFTS = np.concatenate(
    [
        np.random.default_rng(0).uniform(0.0, 10.0, 40),
        [1.19, 1.21, 1.99, 2.01, 4.69, 4.71, 5.99, 6.0, 6.01, 10.0],
    ]
)

MODELS = [Inoue14, Asada25, Madau96]


def _exact(igm, z, lam_obs):
    """Compute a model's exact transmission (bypassing any table).

    Args:
        igm (IGMBase): The model.
        z (float): The redshift.
        lam_obs (unyt_array): The observed wavelengths.

    Returns:
        np.ndarray: The exact transmission.
    """
    return np.asarray(
        igm._compute_transmission(z, lam_obs, igm._get_igm_params(None))
    )


@pytest.mark.parametrize("cls", MODELS, ids=lambda c: c.__name__)
def test_matches_exact(cls, lam):
    """Tabulated transmissions are close to the exact ones.

    Args:
        cls (type): The IGM model.
        lam (unyt_array): The rest-frame wavelengths.
    """
    igm = cls().tabulate(lam, **SETTINGS)
    for z in REDSHIFTS:
        tabulated = igm.get_transmission(z, lam * (1 + z))
        exact = _exact(igm, z, lam * (1 + z))
        np.testing.assert_allclose(tabulated, exact, rtol=0, atol=2e-3)

        # Where the exact model transmits nothing (e.g. Madau96's cut), so
        # does the table, and redward of Lyman-alpha nothing is interpolated
        # (Asada25's CGM is computed at the table's own wavelengths, which
        # differ from lam_obs / (1 + z) by round off)
        np.testing.assert_array_equal(tabulated[exact == 0], 0)
        red = lam.value > 1216
        np.testing.assert_allclose(tabulated[red], exact[red], rtol=1e-12)


def test_cgm_is_exact(lam):
    """Asada25's CGM is computed exactly, not interpolated."""
    with_cgm = Asada25().tabulate(lam, **SETTINGS)
    without = Asada25(add_cgm=False).tabulate(lam, **SETTINGS)
    red = lam.value > 1216
    for z in (5.99, 6.0, 7.3):
        lam_obs = lam * (1 + z)
        cgm = with_cgm.get_transmission(z, lam_obs)
        np.testing.assert_allclose(
            cgm[red], _exact(Asada25(), z, lam_obs)[red]
        )
        ratio = cgm[~red] / without.get_transmission(z, lam_obs)[~red]
        if z < 6:
            np.testing.assert_array_equal(ratio, 1)
        else:
            assert np.all(ratio < 1)


@pytest.mark.parametrize("cls", MODELS, ids=lambda c: c.__name__)
def test_batch_matches_single(cls, lam):
    """Each row of get_transmission_batch is get_transmission's.

    Args:
        cls (type): The IGM model.
        lam (unyt_array): The rest-frame wavelengths.
    """
    # Rows in and outside the table, tabulated and exact
    z = np.array([0.3, 3.1, 6.2, 9.9, 12.0])
    for igm in (cls(), cls().tabulate(lam, **SETTINGS)):
        batch = igm.get_transmission_batch(z, lam)
        assert batch.shape == (z.size, lam.size)
        for row, zi in zip(batch, z):
            np.testing.assert_allclose(
                row, igm.get_transmission(zi, lam * (1 + zi)), rtol=1e-12
            )

        # Interpolating with several threads gives the same rows
        np.testing.assert_array_equal(
            igm.get_transmission_batch(z, lam, nthreads=2), batch
        )


def test_falls_back_to_exact(lam):
    """Anything the tables can't answer is computed exactly."""
    igm = Inoue14().tabulate(lam, **SETTINGS)
    z = 3.0

    # A redshift outside the table
    np.testing.assert_array_equal(
        igm.get_transmission(11.0, lam * 12.0), _exact(igm, 11.0, lam * 12.0)
    )

    # A parameter other than the model's own
    scaled = igm.get_transmission(
        z, lam * (1 + z), emitter=SimpleNamespace(scale_tau=2.0)
    )
    np.testing.assert_array_equal(
        scaled, _exact(Inoue14(scale_tau=2.0), z, lam * (1 + z))
    )

    # Observed wavelengths that aren't the rest-frame array times 1 + z
    # (e.g. with a peculiar velocity), or another wavelength array
    for lam_obs in (lam * (1 + z) * 1.001, lam[::2] * (1 + z)):
        np.testing.assert_array_equal(
            igm.get_transmission(z, lam_obs), _exact(igm, z, lam_obs)
        )


def test_single_precision_uses_tables(lam, monkeypatch):
    """Single precision wavelengths still find their tables.

    Recovering float32 rest frame wavelengths from the observed ones is
    only exact to float32 round off, which must not miss the table.

    Args:
        lam (unyt_array): The wavelength fixture.
        monkeypatch (pytest.MonkeyPatch): The monkeypatch fixture.
    """
    # Tabulate on single precision wavelengths
    lam32 = lam.astype(np.float32)
    igm = Inoue14().tabulate(lam32, **SETTINGS)

    # Count the lookups the tables answer
    calls = []
    interpolate = type(igm._tables).interpolate

    def spy(*args, **kwargs):
        """Count a call to the table interpolation.

        Args:
            *args (tuple): The interpolation's arguments.
            **kwargs (dict): The interpolation's keyword arguments.

        Returns:
            np.ndarray: The interpolated transmission.
        """
        calls.append(1)
        return interpolate(*args, **kwargs)

    monkeypatch.setattr(type(igm._tables), "interpolate", spy)

    # Every redshift must come from the tables
    for z in (2.31, 5.77, 8.9):
        igm.get_transmission(z, lam32 * np.float32(1 + z))
    assert len(calls) == 3


def test_sed_fluxes(test_grid):
    """Sed.get_fnu with a tabulated model is close to the exact one.

    Args:
        test_grid (Grid): The test grid fixture.
    """
    from astropy.cosmology import Planck18

    point = test_grid.get_grid_point(log10ages=6.5, metallicities=0.01)
    sed = test_grid.get_sed_at_grid_point(point, spectra_type="incident")
    igm = Inoue14().tabulate(test_grid.lam, **SETTINGS)

    # (Below ~1 A the exact transmission overflows, so isn't compared)
    keep = test_grid.lam.value > 100
    for z in (2.5, 7.0):
        exact = sed.get_fnu(Planck18, z, igm=Inoue14).value[keep]
        tabulated = sed.get_fnu(Planck18, z, igm=igm).value[keep]
        no_igm = sed.get_fnu(Planck18, z).value[keep]
        np.testing.assert_allclose(
            tabulated, exact, rtol=0, atol=2e-3 * no_igm.max()
        )


def test_identity_and_copies(lam):
    """A tabulated model is only equal to its copies, which share tables."""
    igm = Inoue14().tabulate(lam, **SETTINGS)
    copied = copy.deepcopy(igm)
    assert copied._tables is igm._tables
    assert copied == igm and hash(copied) == hash(igm)
    assert igm != Inoue14()
    assert igm != Inoue14().tabulate(lam, **SETTINGS)

    restored = pickle.loads(pickle.dumps(igm))
    np.testing.assert_array_equal(
        restored.get_transmission(4.0, lam * 5.0),
        igm.get_transmission(4.0, lam * 5.0),
    )


def test_tabulate_checks(lam):
    """Models that can't be tabulated as asked raise."""
    # A parameter naming an attribute of the emitter has no value to use
    with pytest.raises(exceptions.InconsistentArguments, match="values"):
        Inoue14(scale_tau="igm_scale_tau").tabulate(lam)

    with pytest.raises(exceptions.InconsistentArguments, match="z_max"):
        Inoue14().tabulate(lam, z_max=1.0, z_min=2.0)

    # Wavelengths given without units are taken to be in Angstrom, and only
    # the wavelengths absorbed (blueward of Lyman-alpha) are tabulated
    igm = Inoue14().tabulate([lam.value, lam[::2]], **SETTINGS)
    assert len(igm._tables.tables) == 2
    _, absorbed, logtau = igm._tables.tables[0]
    np.testing.assert_array_equal(absorbed, lam.value < 1216)
    assert logtau.shape == (igm._tables.z_grid.size, absorbed.sum())


def test_madau96_cut_one_sample_into_the_table():
    """Madau96's cut one sample into the table doesn't zero the first step.

    With z_min = 0.75, 101 A is cut from the second redshift of the table,
    leaving a single sample before the cut.
    """
    lam = np.array([101.0, 500.0]) * angstrom
    igm = Madau96().tabulate(lam, z_min=0.75, z_max=1.0)
    z = 0.76
    np.testing.assert_allclose(
        igm.get_transmission(z, lam * (1 + z)),
        _exact(igm, z, lam * (1 + z)),
        rtol=0,
        atol=2e-3,
    )


@pytest.mark.parametrize("cls", [Inoue14, Asada25], ids=lambda c: c.__name__)
def test_node_on_regime_boundary(cls):
    """A table node exactly on a regime boundary doesn't spoil its cells.

    893 A observed from the node at z = 4.82 is exactly on the boundary of
    the Lyman continuum regimes at 911.8 * (1 + 4.7) A. An optical depth
    missing there is inherited by every redshift between the neighbouring
    nodes.

    Args:
        cls (type): The IGM model.
    """
    lam_vals = np.array([500.0, 893.0, 1000.0])
    lam = unyt_array(lam_vals, angstrom)
    igm = cls().tabulate(lam, z_max=5.0)

    # Make sure a node really is on the boundary
    assert 893.0 * (1.0 + igm._tables.z_grid[241]) == 911.8 * (1.0 + 4.7)

    # Either side of the node the table agrees with the exact model
    for z in (4.81, 4.82, 4.83):
        lam_obs = unyt_array(lam_vals * (1 + z), angstrom)
        np.testing.assert_allclose(
            igm.get_transmission(z, lam_obs),
            _exact(igm, z, lam_obs),
            rtol=0,
            atol=2e-3,
        )
