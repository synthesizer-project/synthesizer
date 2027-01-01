"""Test suite for the IGM classes.

TODO: This needs to actually be implemented with proper useful tests.
"""

import numpy as np
import pytest
from unyt import unyt_array

from synthesizer.emission_models.attenuation import Madau96


def test_I14_name(i14):
    """Test the I14 model name."""
    assert isinstance(i14.name, str)


def test_M96_name(m96):
    """Test the M96 model name."""
    assert isinstance(m96.name, str)


def test_I14_transmission(i14, lam):
    """Test the I14 model transmission."""
    z = 2.0
    assert isinstance(i14.get_transmission(z, lam), np.ndarray)


def test_M96_transmission(m96, lam):
    """Test the M96 model transmission."""
    z = 2.0
    assert isinstance(m96.get_transmission(z, lam), np.ndarray)


def test_A24_name(a24):
    """Test the A24 model name."""
    assert isinstance(a24.name, str)


def test_A24_transmission(a24, lam):
    """Test the A24 model transmission."""
    z = 2.0
    assert isinstance(a24.get_transmission(z, lam), np.ndarray)


def test_A24_transmission_high_z(a24, lam):
    """Test the A24 model transmission at high redshift (z>6)."""
    z = 7.0
    transmission = a24.get_transmission(z, lam)
    assert isinstance(transmission, np.ndarray)
    # At high redshift, transmission should be less than 1
    assert np.all(transmission <= 1.0)
    assert np.all(transmission >= 0.0)


def test_A24_without_cgm(lam):
    """Test A24 model with CGM turned off."""
    from synthesizer.emission_models.attenuation import Asada25

    a24_no_cgm = Asada25(add_cgm=False)
    z = 7.0
    transmission = a24_no_cgm.get_transmission(z, lam)
    assert isinstance(transmission, np.ndarray)
    assert np.all(transmission <= 1.0)
    assert np.all(transmission >= 0.0)


def test_A24_sigmoid_params(lam):
    """Test A24 model with custom sigmoid parameters."""
    from synthesizer.emission_models.attenuation import Asada25

    a24_custom = Asada25(sigmoid_params=(4.0, 2.0, 19.0))
    z = 7.0
    transmission = a24_custom.get_transmission(z, lam)
    assert isinstance(transmission, np.ndarray)
    assert np.all(transmission <= 1.0)
    assert np.all(transmission >= 0.0)


def test_igm_params_from_emitter(i14, lam):
    """Parameters on the emitter take precedence over the IGM's own."""
    from types import SimpleNamespace

    from synthesizer.emission_models.attenuation import Inoue14

    # The emitter's value should be used instead of the default
    emitter = SimpleNamespace(scale_tau=2.0)
    np.testing.assert_allclose(
        i14.get_transmission(3.0, lam, emitter=emitter),
        Inoue14(scale_tau=2.0).get_transmission(3.0, lam),
    )

    # A string value names the attribute to use on the emitter
    alias = Inoue14(scale_tau="igm_scale_tau")
    emitter = SimpleNamespace(igm_scale_tau=2.0)
    np.testing.assert_allclose(
        alias.get_transmission(3.0, lam, emitter=emitter),
        Inoue14(scale_tau=2.0).get_transmission(3.0, lam),
    )


def test_A24_params_from_emitter(a24, lam):
    """Asada25 reads all of its parameters from the emitter."""
    from types import SimpleNamespace

    from synthesizer.emission_models.attenuation import Asada25

    params = {
        "sigmoid_params": (4.0, 2.0, 19.0),
        "scale_tau": 0.5,
        "add_cgm": False,
    }
    np.testing.assert_allclose(
        a24.get_transmission(7.0, lam, emitter=SimpleNamespace(**params)),
        Asada25(**params).get_transmission(7.0, lam),
    )


def test_igm_transform_uses_emitter_params(lam):
    """Applying an IGM via _transform uses the emitter's parameters."""
    from types import SimpleNamespace

    from astropy.cosmology import Planck18
    from unyt import Hz, erg, s

    from synthesizer.emission_models.attenuation import Inoue14
    from synthesizer.emissions import Sed

    # The IGM needs the observed wavelengths and redshift on the Sed
    sed = Sed(lam=lam, lnu=np.ones(len(lam)) * erg / s / Hz)
    sed.get_fnu(Planck18, 3.0)

    emitter = SimpleNamespace(scale_tau=2.0, model_param_cache={})
    model = SimpleNamespace(fixed_parameters={}, label="igm")
    out = Inoue14()._transform(sed, emitter, model)

    np.testing.assert_allclose(
        out.lnu.value,
        Inoue14(scale_tau=2.0).get_transmission(3.0, sed.obslam),
    )


def test_igm_transform_parameter_precedence(lam):
    """Model and emission parameters override emitter and IGM defaults."""
    from types import SimpleNamespace

    from astropy.cosmology import Planck18
    from unyt import Hz, erg, s

    from synthesizer.emission_models.attenuation import Inoue14
    from synthesizer.emissions import Sed

    sed = Sed(lam=lam, lnu=np.ones(len(lam)) * erg / s / Hz)
    sed.get_fnu(Planck18, 3.0)
    sed.scale_tau = 3.0
    emitter = SimpleNamespace(scale_tau=4.0, model_param_cache={})
    model = SimpleNamespace(fixed_parameters={"scale_tau": 2.0}, label="igm")
    igm = Inoue14(scale_tau=5.0)

    for expected in (2.0, 3.0, 4.0, 5.0):
        out = igm._transform(sed, emitter, model)
        np.testing.assert_allclose(
            out.lnu.value,
            Inoue14(scale_tau=expected).get_transmission(3.0, sed.obslam),
        )
        if expected == 2.0:
            model.fixed_parameters.clear()
        elif expected == 3.0:
            del sed.scale_tau
        elif expected == 4.0:
            del emitter.scale_tau


def test_igm_equality():
    """IGMs compare by type and transmission-defining parameters."""
    from synthesizer.emission_models.attenuation import (
        Asada25,
        Inoue14,
        Madau96,
    )

    assert Inoue14() == Inoue14()
    assert Inoue14(scale_tau=2) != Inoue14()
    assert Inoue14() != Asada25()
    assert Asada25() == Asada25()
    assert Asada25(sigmoid_params=(1, 2, 3)) != Asada25()
    assert Madau96() == Madau96()
    modified = Madau96()
    modified.coefficients[0] *= 2
    assert Madau96() != modified


def test_igm_transmission_cache(lam):
    """The transmission is reused only for matching inputs."""
    from types import SimpleNamespace

    from synthesizer.emission_models.attenuation import (
        Asada25,
        Inoue14,
        Madau96,
    )

    for igm in (Inoue14(), Madau96(), Asada25()):
        # Matching inputs return the same read-only array
        first = igm.get_transmission(7.0, lam)
        assert igm.get_transmission(7.0, lam.copy()) is first
        assert not first.flags.writeable

        # An equal IGM (e.g. passing the class to get_fnu) shares the cache
        assert type(igm)().get_transmission(7.0, lam) is first

        # A different redshift or wavelength array is recomputed
        params = igm._get_igm_params(None)
        other_z = igm.get_transmission(6.0, lam)
        assert other_z is not first
        np.testing.assert_array_equal(
            other_z, igm._compute_transmission(6.0, lam, params)
        )
        other_lam = igm.get_transmission(6.0, lam[::2])
        np.testing.assert_array_equal(
            other_lam, igm._compute_transmission(6.0, lam[::2], params)
        )

    # A different parameter on the emitter is recomputed
    igm = Inoue14()
    default = igm.get_transmission(3.0, lam)
    scaled = igm.get_transmission(
        3.0, lam, emitter=SimpleNamespace(scale_tau=2.0)
    )
    assert scaled is not default
    np.testing.assert_allclose(
        scaled, Inoue14(scale_tau=2.0).get_transmission(3.0, lam)
    )


def test_I14_lyman_continuum_regime_boundary(i14):
    """A wavelength exactly on lam_l (1 + z2_laf) is not left unabsorbed.

    893 * 5.82 is exactly 911.8 * (1 + 4.7) in double precision, where no
    Lyman continuum LAF regime used to apply and the optical depth was 0.

    Args:
        i14 (Inoue14): The IGM model.
    """
    from unyt import angstrom, unyt_array

    # A wavelength just below, on and just above the boundary
    lam_vals = 893.0 * 5.82 * (1 + np.array([-1e-12, 0.0, 1e-12]))
    lam_obs = unyt_array(lam_vals, angstrom)
    assert lam_vals[1] == 911.8 * (1.0 + 4.7)

    # The optical depth and the transmission barely change across it
    tau = i14.tau_lc_laf(4.82, lam_obs)
    np.testing.assert_allclose(tau, 0.5503, rtol=0, atol=1e-3)
    np.testing.assert_allclose(
        i14.get_transmission(4.82, lam_obs), 0.0780, rtol=0, atol=1e-4
    )


def _madau_tau(z, lam_obs):
    """Compute the optical depth of Madau (1995) at one observed wavelength.

    This is written out from the paper, independently of Madau96: the
    Lyman series lines of Eq. 12 and Eq. 15 (Lyman-alpha to Lyman-delta)
    and the continuum of footnote 3 (the approximate integration of
    Eq. 16), which applies below the Lyman limit lam_L = 912 A with
    x_c = lam_obs / lam_L floored at 1 and x_em = 1 + z. Madau96's cut to
    zero transmission is in neither paper and isn't included.

    Args:
        z (float): The redshift of the emitter.
        lam_obs (float): The observed-frame wavelength (Angstrom).

    Returns:
        float: The effective optical depth.
    """
    # Each line absorbs at and blueward of its wavelength at the emitter
    tau = 0.0
    for lam_j, a_j in (
        (1216.0, 0.0036),
        (1026.0, 0.0017),
        (973.0, 0.0012),
        (950.0, 0.00093),
    ):
        if lam_obs <= lam_j * (1 + z):
            tau += a_j * (lam_obs / lam_j) ** 3.46

    # The continuum absorbs blueward of the Lyman limit at the emitter
    if lam_obs < 912.0 * (1 + z):
        x_c = lam_obs / 912.0
        x_b = max(x_c, 1.0)
        x_em = 1 + z
        tau += (
            0.25 * x_c**3 * (x_em**0.46 - x_b**0.46)
            + 9.4 * x_c**1.5 * (x_em**0.18 - x_b**0.18)
            - 0.7 * x_c**3 * (x_b**-1.32 - x_em**-1.32)
            - 0.023 * (x_em**1.68 - x_b**1.68)
        )

    return tau


def _m96_tau(m96, z, lam_obs):
    """Get Madau96's optical depth at observed wavelengths.

    Args:
        m96 (Madau96): The model.
        z (float): The redshift of the emitter.
        lam_obs (list): The observed-frame wavelengths (Angstrom).

    Returns:
        np.ndarray: The effective optical depth at each wavelength.
    """
    return -np.log(
        m96.get_transmission(z, unyt_array(lam_obs, units="angstrom"))
    )


@pytest.mark.parametrize("z", [1.0, 3.0, 6.0])
def test_M96_matches_paper(m96, z):
    """Madau96 gives the optical depths of Madau (1995).

    The rest-frame wavelengths sit in each band of the Lyman series, either
    side of the Lyman limit, and in the continuum (redward of the cut).

    Args:
        m96 (Madau96): The model.
        z (float): The redshift of the emitter.
    """
    rest = [1250.0, 1100.0, 1000.0, 960.0, 930.0, 913.0, 911.0, 850.0, 780.0]
    lam_obs = [lam * (1 + z) for lam in rest]
    expected = [_madau_tau(z, lam) for lam in lam_obs]
    np.testing.assert_allclose(
        _m96_tau(m96, z, lam_obs), expected, rtol=1e-10, atol=1e-14
    )


@pytest.mark.parametrize("z", [0.5, 3.0, 6.0])
def test_M96_line_edges(m96, z):
    """Each Lyman series line absorbs at and blueward of its edge.

    Stepping across the edge of line j at lam_j (1 + z) adds
    A_j (1 + z)^3.46 to the optical depth (Madau 1995, Eq. 15), which for
    Lyman-delta is 0.113 at z = 3. Exactly on the edge the line absorbs.

    Args:
        m96 (Madau96): The model.
        z (float): The redshift of the emitter.
    """
    for lam_j, a_j in (
        (1216.0, 0.0036),
        (1026.0, 0.0017),
        (973.0, 0.0012),
        (950.0, 0.00093),
    ):
        # Just redward of the edge, on it, and just blueward of it
        edge = lam_j * (1 + z)
        lam_obs = [edge * (1 + 1e-9), edge, edge * (1 - 1e-9)]
        tau = _m96_tau(m96, z, lam_obs)
        step = a_j * (1 + z) ** 3.46
        np.testing.assert_allclose(tau[1] - tau[0], step, rtol=1e-6)
        np.testing.assert_allclose(tau[2], tau[1], rtol=1e-6)
        np.testing.assert_allclose(
            tau, [_madau_tau(z, lam) for lam in lam_obs], rtol=1e-10
        )


@pytest.mark.parametrize("z", [0.5, 3.0, 6.0])
def test_M96_lyman_limit(m96, z):
    """The continuum only absorbs below 912 A, where it starts from zero.

    Between the Lyman limit and Lyman-delta (912 to 950 A in the rest
    frame) only the four lines absorb, and the optical depth is continuous
    across the limit (Madau 1995, Sect. 2.5).

    Args:
        m96 (Madau96): The model.
        z (float): The redshift of the emitter.
    """
    # Only the lines absorb between the limit and Lyman-delta
    lam_obs = [lam * (1 + z) for lam in (912.0, 913.0, 930.0, 949.0)]
    lines = [
        0.0036 * (lam / 1216.0) ** 3.46
        + 0.0017 * (lam / 1026.0) ** 3.46
        + 0.0012 * (lam / 973.0) ** 3.46
        + 0.00093 * (lam / 950.0) ** 3.46
        for lam in lam_obs
    ]
    np.testing.assert_allclose(_m96_tau(m96, z, lam_obs), lines, rtol=1e-10)

    # The continuum switches on continuously just blueward of the limit
    limit = 912.0 * (1 + z)
    tau = _m96_tau(m96, z, [limit * (1 + 1e-9), limit * (1 - 1e-9)])
    np.testing.assert_allclose(tau[1], tau[0], rtol=1e-6)

    # And it does absorb further blueward (above the lines alone)
    lam_blue = 880.0 * (1 + z)
    assert _m96_tau(m96, z, [lam_blue])[0] > 1.01 * (
        (0.0036 / 1216.0**3.46)
        + (0.0017 / 1026.0**3.46)
        + (0.0012 / 973.0**3.46)
        + (0.00093 / 950.0**3.46)
    ) * (lam_blue**3.46)


@pytest.mark.parametrize("z", [0.3, 0.6, 1.0])
def test_M96_continuum_floor(m96, z):
    """Below 912 A in the observed frame the absorbers stop at redshift 0.

    There the absorbers reach down to redshift 0 (Madau 1995, Sect. 2.5),
    so the integration of footnote 3 starts from 1 while x_c, which sets
    the cross section, keeps falling with the wavelength.

    Args:
        m96 (Madau96): The model.
        z (float): The redshift of the emitter.
    """
    # Observed wavelengths below the Lyman limit but redward of the cut
    lam_obs = [450.0, 600.0, 750.0, 900.0, 911.0]
    tau = _m96_tau(m96, z, lam_obs)
    np.testing.assert_allclose(
        tau, [_madau_tau(z, lam) for lam in lam_obs], rtol=1e-10
    )

    # Remove the lines to leave the continuum, written out with a lower
    # bound of 1
    lines = [
        0.0036 * (lam / 1216.0) ** 3.46
        + 0.0017 * (lam / 1026.0) ** 3.46
        + 0.0012 * (lam / 973.0) ** 3.46
        + 0.00093 * (lam / 950.0) ** 3.46
        for lam in lam_obs
    ]
    x_em = 1 + z
    x_c = np.array(lam_obs) / 912.0
    floor = (
        0.25 * x_c**3 * (x_em**0.46 - 1)
        + 9.4 * x_c**1.5 * (x_em**0.18 - 1)
        - 0.7 * x_c**3 * (1 - x_em**-1.32)
        - 0.023 * (x_em**1.68 - 1)
    )
    np.testing.assert_allclose(tau - lines, floor, rtol=1e-8)
    assert np.all(floor > 0)


def test_M96_paths_match_paper(m96):
    """The exact, batch and tabulated paths all give Madau (1995).

    The rest-frame wavelengths sit on and either side of each line edge
    and of the Lyman limit, and the redshifts fall between those of a
    small coarse table, including where the observed wavelength crosses
    912 A (the x_c floor) and where the cut to zero transmission applies.

    Args:
        m96 (Madau96): The model.
    """
    # Wavelengths on and around every edge, and through the continuum
    edges = np.array([1216.0, 1026.0, 973.0, 950.0, 912.0])
    rest = np.sort(
        np.concatenate(
            [
                edges,
                edges - 0.5,
                edges + 0.5,
                np.linspace(250.0, 1300.0, 22),
            ]
        )
    )
    lam = unyt_array(rest, units="angstrom")
    redshifts = np.array([0.013, 0.21, 0.52, 1.03, 1.53, 1.56, 2.49, 2.97])

    # The papers' transmission, with Madau96's cut applied on top
    expected = np.array(
        [
            [
                0.0
                if lam_rest * (1 + z) <= 950.0 * (1 + z) - 1500.0
                else np.exp(-_madau_tau(z, lam_rest * (1 + z)))
                for lam_rest in rest
            ]
            for z in redshifts
        ]
    )
    assert np.any(expected == 0)

    # The exact path, one redshift at a time, and the batch path
    exact = np.array(
        [
            m96.get_transmission(
                z, unyt_array(rest * (1 + z), units="angstrom")
            )
            for z in redshifts
        ]
    )
    np.testing.assert_allclose(exact, expected, rtol=1e-10, atol=1e-14)
    np.testing.assert_array_equal(
        m96.get_transmission_batch(redshifts, lam), exact
    )

    # The tabulated path (interpolated, so only close) cuts the same points
    tabulated = Madau96().tabulate(lam, z_max=3.0, dz=0.05)
    batch = tabulated.get_transmission_batch(redshifts, lam)
    np.testing.assert_allclose(batch, expected, rtol=0, atol=2e-3)
    np.testing.assert_array_equal(batch == 0, expected == 0)
    for i, z in enumerate(redshifts):
        np.testing.assert_array_equal(
            tabulated.get_transmission(
                z, unyt_array(rest * (1 + z), units="angstrom")
            ),
            batch[i],
        )


def test_A24_damping_wing_is_centred_on_lyman_alpha():
    """The Asada25 CGM damping wing must peak at the Lyman-alpha centre."""
    from unyt import angstrom

    from synthesizer.emission_models.attenuation import Asada25

    # Sample the rest frame around Lyman-alpha finely at z=8
    z = 8.0
    lam_rest = np.linspace(1205.0, 1230.0, 2501)
    tau = Asada25().tau_cgm(1e21, z, lam_rest * (1 + z) * angstrom)

    # The optical depth should peak at 1215.67 A
    np.testing.assert_allclose(lam_rest[np.argmax(tau)], 1215.67, atol=0.02)
