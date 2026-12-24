"""Tests for tabulated IGM transmissions (IGMBase.tabulate)."""

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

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
    igm = cls().tabulate(lam=lam, **SETTINGS)
    for z in REDSHIFTS:
        tabulated = igm.get_transmission(z, lam * (1 + z))
        exact = _exact(igm, z, lam * (1 + z))
        np.testing.assert_allclose(tabulated, exact, rtol=0, atol=2e-3)

        # Where the exact model transmits nothing (e.g. Madau96's cut), so
        # does the table, and redward of Lyman-alpha nothing is interpolated
        np.testing.assert_array_equal(tabulated[exact == 0], 0)
        red = lam.value > 1216
        np.testing.assert_array_equal(tabulated[red], exact[red])


def test_cgm_is_exact(lam):
    """Asada25's CGM is computed exactly, not interpolated."""
    with_cgm = Asada25().tabulate(lam=lam, **SETTINGS)
    without = Asada25(add_cgm=False).tabulate(lam=lam, **SETTINGS)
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
    for igm in (cls(), cls().tabulate(lam=lam, **SETTINGS)):
        batch = igm.get_transmission_batch(z, lam)
        assert batch.shape == (z.size, lam.size)
        for row, zi in zip(batch, z):
            np.testing.assert_allclose(
                row, igm.get_transmission(zi, lam * (1 + zi)), rtol=1e-12
            )


def test_falls_back_to_exact(lam):
    """Anything the tables can't answer is computed exactly."""
    igm = Inoue14().tabulate(lam=lam, **SETTINGS)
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
    # (e.g. with a peculiar velocity)
    shifted = lam * (1 + z) * 1.001
    np.testing.assert_array_equal(
        igm.get_transmission(z, shifted), _exact(igm, z, shifted)
    )


def test_tabulated_when_seen_twice(lam):
    """A new wavelength array is tabulated the min_hits-th time it is seen."""
    igm = Inoue14().tabulate(**SETTINGS)
    z = 3.0
    first = igm.get_transmission(z, lam * (1 + z))
    np.testing.assert_array_equal(first, _exact(igm, z, lam * (1 + z)))
    assert len(igm._table._entries) == 0
    igm.get_transmission(z + 0.5, lam * (1 + z + 0.5))
    assert len(igm._table._entries) == 1

    # Tabulated straight away with min_hits=1
    igm = Inoue14().tabulate(min_hits=1, **SETTINGS)
    igm.get_transmission(z, lam * (1 + z))
    assert len(igm._table._entries) == 1


def test_sed_fluxes(test_grid):
    """Sed.get_fnu with a tabulated model is close to the exact one.

    Args:
        test_grid (Grid): The test grid fixture.
    """
    from astropy.cosmology import Planck18

    point = test_grid.get_grid_point(log10ages=6.5, metallicities=0.01)
    sed = test_grid.get_sed_at_grid_point(point, spectra_type="incident")
    igm = Inoue14().tabulate(lam=test_grid.lam, **SETTINGS)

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
    """Tabulation is part of a model's identity, and copies share tables."""
    tabulated = Inoue14().tabulate(**SETTINGS)
    assert tabulated != Inoue14()
    assert tabulated == Inoue14().tabulate(**SETTINGS)
    assert hash(tabulated) == hash(Inoue14().tabulate(**SETTINGS))
    assert tabulated != Inoue14().tabulate(z_max=10.0, dz=0.1)
    assert tabulated.is_tabulated and not Inoue14().is_tabulated
    assert tabulated.untabulate() == Inoue14()

    igm = Inoue14().tabulate(lam=lam, **SETTINGS)
    assert copy.deepcopy(igm)._table is igm._table
    restored = pickle.loads(pickle.dumps(igm))
    assert len(restored._table._entries) == 1
    np.testing.assert_array_equal(
        restored.get_transmission(4.0, lam * 5.0),
        igm.get_transmission(4.0, lam * 5.0),
    )


def test_tabulate_checks(lam):
    """Models that can't be tabulated as asked raise."""
    # A parameter naming an attribute of the emitter has no value to use
    with pytest.raises(exceptions.InconsistentArguments, match="values"):
        Inoue14(scale_tau="igm_scale_tau").tabulate()

    # Absorption redward of the wavelengths a model says it tabulates
    class Truncated(Inoue14):
        _tabulated_lam_rest_max = 1000.0

    with pytest.raises(exceptions.InconsistentArguments, match="redward"):
        Truncated().tabulate(lam=lam, **SETTINGS)

    with pytest.raises(exceptions.InconsistentArguments, match="z_max"):
        Inoue14().tabulate(z_max=1.0, z_min=2.0)

    # Wavelengths given without units are taken to be in Angstrom
    igm = Inoue14().tabulate(lam=lam.value, **SETTINGS)
    assert len(igm._table._entries) == 1
