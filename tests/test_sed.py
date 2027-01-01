"""A test suite for testing the Sed class."""

import copy

import numpy as np
import pytest
from astropy.cosmology import Planck18
from synthesizer.extensions.observed_spectra import compute_fnu
from synthesizer.extensions.reductions import (
    combine_spectra_2d,
    reduce_particle_spectra,
)
from unyt import (
    Hz,
    Unit,
    angstrom,
    c,
    cm,
    erg,
    km,
    m,
    nJy,
    pc,
    s,
    um,
    unyt_array,
)

from synthesizer import exceptions
from synthesizer.cosmology import get_luminosity_distance
from synthesizer.emission_models.attenuation import PowerLaw
from synthesizer.emissions import Sed
from synthesizer.emissions.sed import Sed


def test_sed_empty(empty_sed):
    """Test the empty SED object."""
    all_zeros = not np.any(empty_sed.lnu)
    assert all_zeros


def test_sed_init_frequency_matches_wavelength_dtype_family():
    """The frequency computed in __init__ should track lam's dtype.

    Regression test: dividing by the ``c`` unyt physical constant always
    upcasts the result to float64 regardless of the dividend's dtype (a
    unyt quirk, not something specific to Sed), so a naive
    ``self.nu = c / self.lam`` in Sed.__init__ silently gave every Sed
    built from a float32 grid a float64 frequency array -- breaking the
    dtype-family invariant enforced everywhere else in the C extensions.
    """
    lam32 = np.linspace(1e3, 1e4, 32).astype(np.float32) * angstrom
    sed32 = Sed(lam32, np.ones(32, dtype=np.float32) * erg / s / Hz)
    assert sed32._lam.dtype == np.float32
    assert sed32._nu.dtype == np.float32
    np.testing.assert_allclose(
        sed32._nu,
        (299792458.0e10 / sed32._lam.astype(np.float64)),
        rtol=1e-6,
    )

    lam64 = np.linspace(1e3, 1e4, 32).astype(np.float64) * angstrom
    sed64 = Sed(lam64, np.ones(32, dtype=np.float64) * erg / s / Hz)
    assert sed64._nu.dtype == np.float64


def test_scale_threaded_row_broadcast_matches_numpy():
    """Threaded row scaling should match NumPy broadcasting."""
    lam = np.linspace(1000, 2000, 4) * angstrom
    lnu = (np.arange(12, dtype=float).reshape(3, 4) + 1.0) * erg / s / Hz
    scaling = np.array([2.0, 3.0, 4.0])

    scaled = Sed(lam=lam, lnu=lnu).scale(scaling, nthreads=2)

    np.testing.assert_allclose(
        scaled.lnu.value,
        lnu.value * scaling[:, None],
    )


def test_scale_threaded_row_broadcast_respects_masks():
    """Threaded row scaling should respect row and wavelength masks."""
    lam = np.linspace(1000, 2000, 4) * angstrom
    lnu = (np.arange(12, dtype=float).reshape(3, 4) + 1.0) * erg / s / Hz
    scaling = np.array([2.0, 3.0, 4.0])
    mask = np.array([True, False, True])
    lam_mask = np.array([False, True, True, False])

    scaled = Sed(lam=lam, lnu=lnu).scale(
        scaling,
        mask=mask,
        lam_mask=lam_mask,
        nthreads=2,
    )

    expected = lnu.value.copy()
    expected[np.ix_(mask, lam_mask)] *= scaling[mask][:, None]
    np.testing.assert_allclose(scaled.lnu.value, expected)


def test_apply_attenuation_uses_separable_row_kernel():
    """Row-wise attenuation should match direct transmission broadcasting."""
    lam = np.linspace(1000, 2000, 4) * angstrom
    lnu = (np.arange(12, dtype=float).reshape(3, 4) + 1.0) * erg / s / Hz
    tau_v = np.array([0.1, 0.2, 0.3])
    mask = np.array([True, False, True])
    dust_curve = PowerLaw(slope=-0.7)

    attenuated = Sed(lam=lam, lnu=lnu).apply_attenuation(
        tau_v=tau_v,
        dust_curve=dust_curve,
        mask=mask,
        nthreads=2,
    )

    transmission = dust_curve.get_transmission(tau_v, lam)
    expected = lnu.value.copy()
    expected[mask] *= transmission[mask]
    np.testing.assert_allclose(attenuated.lnu.value, expected)


def test_apply_attenuation_shared_tau_v_respects_row_mask():
    """A single tau_v must only attenuate the rows the mask selects."""
    # Three rows of spectra sharing a tau_v, the second masked out
    lam = np.linspace(1000, 2000, 4) * angstrom
    lnu = (np.arange(12, dtype=float).reshape(3, 4) + 1.0) * erg / s / Hz
    mask = np.array([True, False, True])
    dust_curve = PowerLaw(slope=-0.7)
    attenuated = Sed(lam=lam, lnu=lnu).apply_attenuation(
        tau_v=0.3,
        dust_curve=dust_curve,
        mask=mask,
    )

    # Only the selected rows are attenuated
    expected = lnu.value.copy()
    expected[mask] *= dust_curve.get_transmission(0.3, lam)
    np.testing.assert_allclose(attenuated.lnu.value, expected)


def test_get_fnu_matches_expected_observer_frame_conversion():
    """Observed-frame flux conversion should match the old formula."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz

    sed = Sed(lam=lam, lnu=lnu)
    z = 2.0
    old_luminosity_distance = get_luminosity_distance(Planck18, z).to(cm)
    expected_fnu = lnu * (1.0 + z) / (4 * np.pi * old_luminosity_distance**2)

    fnu = sed.get_fnu(Planck18, z)

    assert sed._fnu.shape == sed._lnu.shape
    np.testing.assert_allclose(sed._obslam, sed._lam * (1.0 + z))
    np.testing.assert_allclose(sed._obsnu, sed._nu / (1.0 + z))
    assert fnu.units.same_dimensions_as(nJy)
    np.testing.assert_allclose(fnu.to("nJy").value, sed._fnu)
    np.testing.assert_allclose(
        fnu.to("nJy").value,
        expected_fnu.to("nJy").value,
    )


def test_get_fnu_handles_multidimensional_spectra():
    """Observer-frame conversion should work on multidimensional spectra."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = (np.arange(24, dtype=float).reshape(3, 8) + 1.0) * erg / s / Hz

    sed = Sed(lam=lam, lnu=lnu)
    fnu = sed.get_fnu(Planck18, 1.5)

    assert sed._fnu.shape == (3, 8)
    assert fnu.shape == (3, 8)
    assert fnu.units.same_dimensions_as(nJy)


def test_get_fnu0_handles_multidimensional_spectra():
    """Rest-frame flux-at-10pc should match the old formula."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = (np.arange(16, dtype=float).reshape(2, 8) + 1.0) * erg / s / Hz
    expected_fnu = lnu / (4 * np.pi * (10 * pc) ** 2)

    sed = Sed(lam=lam, lnu=lnu)
    fnu = sed.get_fnu0()

    assert sed._fnu.shape == (2, 8)
    assert fnu.shape == (2, 8)
    assert fnu.units.same_dimensions_as(nJy)
    np.testing.assert_allclose(sed._obslam, sed._lam)
    np.testing.assert_allclose(sed._obsnu, sed._nu)
    np.testing.assert_allclose(
        fnu.to("nJy").value,
        expected_fnu.to("nJy").value,
    )


def test_quantity_in_place_conversion_keeps_units_consistent():
    """Converting a Quantity in place must not desync its stored units."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    sed = Sed(lam=lam, lnu=np.ones(8) * erg / s / Hz)

    sed.lnu.convert_to_units("W/Hz")

    # The public value carries the new units
    assert sed.lnu.units == Unit("W/Hz")
    assert np.allclose(sed.lnu.to("erg/s/Hz").value, 1.0)

    # The private value is still in the internal unit system
    assert np.allclose(sed._lnu, 1.0)


def test_private_read_keeps_public_value_aliased():
    """A private read of a converted Quantity must keep the public alias."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    sed = Sed(lam=lam, lnu=np.ones(8) * erg / s / Hz)

    lnu = sed.lnu
    lnu.convert_to_units("W/Hz")
    sed._lnu

    # The stored value was converted back in place rather than replaced
    assert sed.lnu is lnu
    assert lnu.units == erg / s / Hz


def test_deepcopy_shares_units_and_copies_data():
    """Deep copies must copy Quantity data but share the unit objects."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    sed = Sed(lam=lam, lnu=np.ones(8) * erg / s / Hz)

    sed_copy = copy.deepcopy(sed)

    assert sed_copy.lnu.units is sed.lnu.units
    assert not np.shares_memory(sed_copy._lnu, sed._lnu)
    assert np.array_equal(sed_copy.lnu, sed.lnu)


def test_quantity_set_converts_in_place_without_copying():
    """Setting a Quantity in other units must not duplicate the array."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.ones(8) * Unit("W/Hz")
    sed = Sed(lam=lam, lnu=lnu)

    # The caller's array is the stored array, converted in place
    assert sed.lnu is lnu
    assert lnu.units == erg / s / Hz
    assert np.allclose(sed._lnu, 1e7)

    # Read-only arrays can't be converted in place so fall back to a copy
    ro = np.ones(8)
    ro.flags.writeable = False
    ro_lnu = unyt_array(ro, "W/Hz")
    assert not ro_lnu.flags.writeable
    sed.lnu = ro_lnu
    assert ro_lnu.units == Unit("W/Hz")
    assert np.allclose(sed._lnu, 1e7)


def test_get_fnu0_reuses_final_contiguous_wavelength_buffers():
    """Rest-frame flux conversion should alias the final wavelength buffers."""
    lam = np.linspace(1000, 2000, 16)[::2] * angstrom
    lnu = (np.arange(16, dtype=float).reshape(2, 8) + 1.0) * erg / s / Hz

    sed = Sed(lam=lam, lnu=lnu)
    sed.get_fnu0()

    assert np.shares_memory(sed._obslam, sed._lam)
    assert np.shares_memory(sed._obsnu, sed._nu)
    assert sed._lam.flags.c_contiguous
    assert sed._nu.flags.c_contiguous


def test_get_fnu_applies_igm_with_observer_frame_wavelengths():
    """IGM attenuation should use observer-frame wavelengths once."""

    class DummyIGM:
        def __init__(self):
            self.last_z = None
            self.last_lam_obs = None

        def get_transmission(self, redshift, lam_obs, emitter=None):
            self.last_z = redshift
            self.last_lam_obs = lam_obs
            return np.full(lam_obs.shape, 0.5)

    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz
    z = 2.0

    sed = Sed(lam=lam, lnu=lnu)
    baseline = Sed(lam=lam, lnu=lnu).get_fnu(Planck18, z)
    igm = DummyIGM()

    fnu = sed.get_fnu(Planck18, z, igm=igm)

    assert igm.last_z == z
    np.testing.assert_allclose(igm.last_lam_obs.value, sed._obslam)
    np.testing.assert_allclose(fnu.value, 0.5 * baseline.value)


def test_reduce_particle_spectra_supports_float32_inputs_and_outputs():
    """Particle spectra reduction should preserve float32 output requests."""
    part_spectra = np.arange(15, dtype=np.float32).reshape(3, 5)

    reduced = reduce_particle_spectra(part_spectra, 1, np.float32)

    assert reduced.dtype == np.float32
    np.testing.assert_allclose(reduced, np.sum(part_spectra, axis=0))


def test_reduce_particle_spectra_supports_float64_output_from_float32():
    """Particle spectra reduction should allow widening the output dtype."""
    part_spectra = np.arange(15, dtype=np.float32).reshape(3, 5)

    reduced = reduce_particle_spectra(part_spectra, 1, np.float64)

    assert reduced.dtype == np.float64
    np.testing.assert_allclose(
        reduced, np.sum(part_spectra.astype(np.float64), axis=0)
    )


def test_combine_spectra_supports_adaptive_precision_and_nan_masks():
    """Spectrum combination should preserve dtype and ignore NaNs."""
    for dtype in (np.float32, np.float64):
        first = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=dtype)
        second = np.array([[5.0, 6.0], [np.nan, 8.0]], dtype=dtype)

        combined = combine_spectra_2d((first, second), 2)

        assert combined.dtype == dtype
        np.testing.assert_allclose(combined, [[6.0, 6.0], [3.0, 12.0]])


def test_sum_preserves_input_precision():
    """Summing per-particle spectra should keep the luminosity dtype."""
    lam = np.linspace(1000.0, 2000.0, 5) * angstrom
    lnu = (np.arange(15, dtype=np.float32).reshape(3, 5) + 1.0) * erg / s / Hz

    reduced = Sed(lam=lam, lnu=lnu).sum(nthreads=1)

    assert reduced._lnu.dtype == np.float32
    np.testing.assert_allclose(reduced._lnu, np.sum(lnu.value, axis=0))


def test_get_fnu_inherits_lnu_dtype():
    """Observed fluxes should inherit the luminosity dtype by default."""
    lam = np.linspace(1e3, 1e4, 64) * angstrom
    sed32 = Sed(lam, np.ones(64, dtype=np.float32) * erg / s / Hz)
    sed32.get_fnu(Planck18, z=1.0)
    assert sed32._fnu.dtype == np.float32

    sed64 = Sed(lam, np.ones(64, dtype=np.float64) * erg / s / Hz)
    sed64.get_fnu(Planck18, z=1.0)
    assert sed64._fnu.dtype == np.float64


def test_get_fnu_out_dtype_overrides_lnu_dtype():
    """An explicit out_dtype should control the flux dtype."""
    lam = np.linspace(1e3, 1e4, 64) * angstrom
    sed = Sed(lam, np.ones(64, dtype=np.float64) * erg / s / Hz)
    sed.get_fnu(Planck18, z=1.0, out_dtype=np.float32)
    assert sed._fnu.dtype == np.float32

    # And at redshift zero (the get_fnu0 path)
    sed0 = Sed(lam, np.ones(64, dtype=np.float64) * erg / s / Hz)
    sed0.get_fnu(Planck18, z=0.0, out_dtype=np.float32)
    assert sed0._fnu.dtype == np.float32


def test_sed_cast():
    """Sed.cast should cast lnu and fnu in place."""
    lam = np.linspace(1e3, 1e4, 64) * angstrom
    sed = Sed(lam, np.ones(64, dtype=np.float64) * erg / s / Hz)
    sed.get_fnu(Planck18, z=1.0)
    sed.cast(np.float32)
    assert sed._lnu.dtype == np.float32
    assert sed._fnu.dtype == np.float32


def test_ionising_photon_production_rate_multidimensional():
    """The ionising rate must handle multi-spectra Seds.

    Boolean masking the final axis of a 2D array yields a Fortran-ordered
    result; this is a regression test for that reaching the C extension.
    """
    lam = np.logspace(2, 5, 500) * angstrom
    sed = Sed(lam, np.ones((4, 500)) * erg / s / Hz)
    rates = sed.calculate_ionising_photon_production_rate()
    assert rates.shape == (4,)
    assert np.all(rates.value > 0)

    # And the 1D result should match a single row of the 2D result
    sed1d = Sed(lam, np.ones(500) * erg / s / Hz)
    rate1d = sed1d.calculate_ionising_photon_production_rate()
    assert np.isclose(rates[0].value, rate1d.value)


def test_compute_fnu_rejects_non_contiguous_inputs():
    """Strided inputs must be rejected rather than silently misread.

    The kernel walks lnu/lam/nu as flat buffers, so a strided view would
    read the wrong elements. The guard lives in ``is_matching_float_dtypes``;
    this test catches any regression that loosens it.
    """
    lam = np.linspace(1000.0, 2000.0, 10)
    nu = (c / (lam * angstrom)).to(Hz).value
    lnu = np.ones((4, 10))
    out = np.zeros((4, 10))

    def call(lnu_arr, lam_arr, nu_arr):
        compute_fnu(
            lnu_arr, lam_arr, nu_arr, 1.0, 1.0, 1, out, None, None, None
        )

    # The contiguous case is the control: it must not raise.
    call(lnu, lam, nu)

    # Slicing the last axis of a 2D array gives a strided view.
    with pytest.raises(ValueError, match="lnu must be C-contiguous"):
        call(np.ones((4, 20))[:, ::2], lam, nu)

    with pytest.raises(ValueError, match="lam must be C-contiguous"):
        call(lnu, np.linspace(1000.0, 2000.0, 20)[::2], nu)

    with pytest.raises(ValueError, match="nu must be C-contiguous"):
        call(lnu, lam, np.linspace(1e14, 1e15, 20)[::2])


@pytest.mark.parametrize("method", ["average", "trapz"])
def test_measure_window_lnu_keeps_sed_precision(method):
    """Window lnu measurements keep the precision of the Sed."""
    lam = np.linspace(1000.0, 5000.0, 200) * angstrom
    lnu = np.full((3, 200), 1e20, np.float32) * erg / s / Hz
    sed32 = Sed(lam, lnu)
    sed64 = Sed(lam, lnu.astype(np.float64))
    window = (2000.0, 3000.0) * angstrom

    result = sed32.measure_window_lnu(window, integration_method=method)
    reference = sed64.measure_window_lnu(window, integration_method=method)

    assert result.dtype == np.float32
    assert result.shape == (3,)
    np.testing.assert_allclose(result.value, reference.value, rtol=1e-5)


@pytest.mark.parametrize("method", ["average", "trapz"])
def test_measure_window_lnu_of_integer_spectra(method):
    """Integer spectra are measured at float64, like float64 spectra."""
    lam = np.linspace(1000.0, 5000.0, 200) * angstrom
    lnu = np.arange(1, 201) * erg / s / Hz
    window = (2000.0, 3000.0) * angstrom

    result = Sed(lam, lnu).measure_window_lnu(
        window, integration_method=method
    )
    reference = Sed(lam, lnu.astype(np.float64)).measure_window_lnu(
        window, integration_method=method
    )

    assert result.dtype == np.float64
    np.testing.assert_allclose(result.value, reference.value)


def test_get_fnu_peculiar_velocity_zero_matches_default():
    """peculiar_velocity of None or 0 reproduces the cosmological get_fnu."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz
    z = 1.5

    base = Sed(lam=lam, lnu=lnu).get_fnu(Planck18, z)
    none = Sed(lam=lam, lnu=lnu).get_fnu(Planck18, z, peculiar_velocity=None)
    zero = Sed(lam=lam, lnu=lnu).get_fnu(
        Planck18, z, peculiar_velocity=0.0 * km / s
    )

    np.testing.assert_array_equal(none.value, base.value)
    np.testing.assert_allclose(zero.value, base.value)


def test_get_fnu_peculiar_velocity_shifts_to_observed_redshift():
    """Distances are affected by the correct redshift.

    A peculiar velocity shifts to z_obs while the luminosity distance and (1+z)
    factor stay tied to the cosmological z.
    """
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz
    z = 1.0
    v = 600.0 * km / s  # receding

    z_obs = (1.0 + z) * (1.0 + float(v / c)) - 1.0
    d_l = get_luminosity_distance(Planck18, z).to(cm)
    d_l_eff = d_l * (1.0 + z_obs) / (1.0 + z)
    expected = lnu * (1.0 + z_obs) / (4 * np.pi * d_l_eff**2)

    sed = Sed(lam=lam, lnu=lnu)
    fnu = sed.get_fnu(Planck18, z, peculiar_velocity=v)

    np.testing.assert_allclose(sed._obslam, sed._lam * (1.0 + z_obs))
    np.testing.assert_allclose(sed._obsnu, sed._nu / (1.0 + z_obs))
    np.testing.assert_allclose(fnu.to("nJy").value, expected.to("nJy").value)

    # Equivalent velocity units give the same result.
    fnu_ms = Sed(lam=lam, lnu=lnu).get_fnu(
        Planck18, z, peculiar_velocity=v.to(m / s)
    )
    np.testing.assert_allclose(fnu_ms.to("nJy").value, fnu.to("nJy").value)


def test_get_fnu_peculiar_velocity_requires_units():
    """peculiar_velocity without velocity units is rejected."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz

    with pytest.raises(exceptions.MissingUnits):
        Sed(lam=lam, lnu=lnu).get_fnu(Planck18, 1.0, peculiar_velocity=600.0)
    with pytest.raises(exceptions.IncorrectUnits):
        Sed(lam=lam, lnu=lnu).get_fnu(
            Planck18, 1.0, peculiar_velocity=600.0 * cm
        )


def test_get_resampled_sed_keeps_peculiar_velocity_shift():
    """Resampling keeps the observer frame at z_obs."""
    lam = np.linspace(1000, 2000, 16) * angstrom
    lnu = np.linspace(1.0, 16.0, 16) * erg / s / Hz
    z = 1.0
    v = 600.0 * km / s

    sed = Sed(lam=lam, lnu=lnu)
    sed.get_fnu(Planck18, z, peculiar_velocity=v)
    z_obs = (1.0 + z) * (1.0 + float(v / c)) - 1.0
    assert np.isclose(sed.redshift, z_obs)

    resampled = sed.get_resampled_sed(new_lam=lam[2:-2])
    np.testing.assert_allclose(
        resampled._obslam, resampled._lam * (1.0 + z_obs)
    )
    np.testing.assert_allclose(resampled._fnu, sed._fnu[2:-2])


def test_get_fnu_peculiar_velocity_rejects_vel_shifted_sed():
    """A peculiar velocity can't be applied on top of vel_shift spectra."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz

    sed = Sed(lam=lam, lnu=lnu)
    sed.vel_shifted = True

    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, 1.0, peculiar_velocity=600.0 * km / s)

    # Without a peculiar velocity the flux is computed as normal
    sed.get_fnu(Planck18, 1.0)


def test_from_observed_treats_wavelengths_as_observer_frame():
    """from_observed stores the observer frame and derives the rest frame."""
    # Build a simple observer frame spectrum at z=1
    z = 1.0
    obslam = np.linspace(2000, 4000, 16) * angstrom
    fnu = np.linspace(1.0, 16.0, 16) * nJy
    lnu = np.linspace(1.0, 16.0, 16) * erg / s / Hz

    sed = Sed.from_observed(obslam, fnu, z, rest_frame_lnu=lnu)

    # The observer frame arrays are stored as given and the rest frame
    # wavelengths are shifted back by (1 + z)
    np.testing.assert_allclose(sed.obslam, obslam)
    np.testing.assert_allclose(sed.lam, obslam / (1.0 + z))
    np.testing.assert_allclose(sed.obsnu, sed.nu / (1.0 + z))
    np.testing.assert_allclose(sed.fnu, fnu)
    np.testing.assert_allclose(sed.lnu, lnu)
    assert sed.redshift == z


def test_from_observed_without_lnu_is_nan():
    """from_observed leaves the luminosity NaN when it is not passed."""
    # At z=0 the rest and observer frame wavelengths coincide
    obslam = np.linspace(2000, 4000, 16) * angstrom
    sed = Sed.from_observed(obslam, np.ones(16) * nJy, 0.0)

    np.testing.assert_allclose(sed.lam, obslam)
    assert np.isnan(sed.lnu).all()


def test_from_observed_rejects_mismatched_shapes():
    """from_observed raises on fluxes or luminosities of the wrong shape."""
    obslam = np.linspace(2000, 4000, 16) * angstrom

    # Fluxes not defined on the wavelengths
    with pytest.raises(exceptions.InconsistentArguments):
        Sed.from_observed(obslam, np.ones(8) * nJy, 1.0)

    # Luminosities not matching the fluxes
    with pytest.raises(exceptions.InconsistentArguments):
        Sed.from_observed(
            obslam,
            np.ones(16) * nJy,
            1.0,
            rest_frame_lnu=np.ones(8) * erg / s / Hz,
        )


def test_get_resampled_observed_sed_uses_observer_frame():
    """Observer frame resampling puts fnu exactly on the new wavelengths."""
    # Emission only between 5000 and 6000 A in the rest frame, observed at
    # z=1 so between 10000 and 12000 A in the observer frame
    z = 1.0
    lam = np.arange(1000.0, 20001.0, 10.0) * angstrom
    inside = (lam >= 5000 * angstrom) & (lam <= 6000 * angstrom)
    sed = Sed(lam, np.where(inside, 1e28, 0.0) * erg / s / Hz)
    sed.get_fnu(Planck18, z)

    # Resample onto an observer frame grid covering the emission
    new_obslam = np.arange(9000.0, 13001.0, 10.0) * angstrom
    resampled = sed.get_resampled_observed_sed(new_obslam)

    # The observer frame grid is the one we asked for and the rest frame
    # grid is that shifted back by (1 + z)
    np.testing.assert_allclose(resampled.obslam, new_obslam)
    np.testing.assert_allclose(resampled.lam, new_obslam / (1.0 + z))

    # Both the flux and luminosity land in the emission window
    seen = resampled.fnu.value > 0
    assert seen.any()
    assert resampled.obslam[seen].min() >= 9990.0 * angstrom
    assert resampled.obslam[seen].max() <= 12010.0 * angstrom
    np.testing.assert_array_equal(resampled.lnu.value > 0, seen)

    # The resampled spectra keep the source precision
    assert resampled._fnu.dtype == sed._fnu.dtype
    assert resampled._lnu.dtype == sed._lnu.dtype


def test_get_resampled_observed_sed_requires_fnu():
    """Observer frame resampling raises without fluxes."""
    lam = np.linspace(1000, 2000, 16) * angstrom
    sed = Sed(lam, np.ones(16) * erg / s / Hz)

    with pytest.raises(exceptions.MissingSpectraType):
        sed.get_resampled_observed_sed(lam)


def test_get_fnu_leaves_earlier_flux_alone():
    """A flux from an earlier call shouldn't change when we call again."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz
    sed = Sed(lam=lam, lnu=lnu)

    # Get the flux at one redshift and keep hold of its values
    first_fnu = sed.get_fnu(Planck18, 1.0)
    expected = first_fnu.value.copy()

    # Observing again (at a redshift or at 10 pc) shouldn't touch it
    second_fnu = sed.get_fnu(Planck18, 2.0)
    assert not np.shares_memory(first_fnu, second_fnu)
    np.testing.assert_array_equal(first_fnu.value, expected)
    third_fnu = sed.get_fnu0()
    assert not np.shares_memory(second_fnu, third_fnu)
    np.testing.assert_array_equal(first_fnu.value, expected)


def test_get_fnu_leaves_summed_sed_observer_frame_alone():
    """Observing a Sed again shouldn't move the grid of a Sed made from it."""
    lam = np.linspace(1000, 2000, 8) * angstrom
    lnu = np.linspace(1.0, 8.0, 8) * erg / s / Hz
    sed = Sed(lam=lam, lnu=lnu)
    other = Sed(lam=lam, lnu=lnu)

    # Combine two Seds observed at the same redshift
    sed.get_fnu(Planck18, 1.0)
    other.get_fnu(Planck18, 1.0)
    total = sed + other
    expected_obslam = total._obslam.copy()
    expected_obsnu = total._obsnu.copy()

    # Observing one of them at another redshift shouldn't touch the total
    sed.get_fnu(Planck18, 2.0)
    np.testing.assert_array_equal(total._obslam, expected_obslam)
    np.testing.assert_array_equal(total._obsnu, expected_obsnu)
    np.testing.assert_allclose(total._obslam, total._lam * 2.0)


def test_get_resampled_sed_converts_new_lam_units():
    """Rest frame resampling honours the units of the new wavelengths."""
    # A flat spectrum, so any resampling inside the range gives the same value
    lam = np.arange(1000.0, 20001.0, 10.0) * angstrom
    sed = Sed(lam, np.full(lam.size, 1e28) * erg / s / Hz)

    # Resample onto wavelengths given in microns rather than Angstrom
    resampled = sed.get_resampled_sed(new_lam=np.linspace(0.5, 1.5, 20) * um)

    # The new grid is the one we asked for and the spectrum is still flat
    np.testing.assert_allclose(resampled._lam, np.linspace(5000, 15000, 20))
    np.testing.assert_allclose(resampled._lnu, 1e28)


def test_get_resampled_observed_sed_converts_new_lam_units():
    """Observer frame resampling honours the units of the new wavelengths."""
    # A flat spectrum observed at z=1, so between 2000 and 40000 A
    lam = np.arange(1000.0, 20001.0, 10.0) * angstrom
    sed = Sed(lam, np.full(lam.size, 1e28) * erg / s / Hz)
    sed.get_fnu(Planck18, 1.0)

    # Resample onto observer frame wavelengths given in microns
    resampled = sed.get_resampled_observed_sed(np.linspace(0.5, 1.5, 20) * um)

    # The new grid is the one we asked for and the flux is still flat
    np.testing.assert_allclose(resampled._obslam, np.linspace(5000, 15000, 20))
    np.testing.assert_allclose(resampled._fnu, sed._fnu[0])


def test_get_fnu0_resets_redshift():
    """The 10 pc flux forgets the redshift of an earlier get_fnu."""
    # A flat spectrum observed at z=3 and then again at 10 pc
    lam = np.arange(2000.0, 10001.0, 10.0) * angstrom
    sed = Sed(lam, np.full(lam.size, 1e28) * erg / s / Hz)
    sed.get_fnu(Planck18, 3.0)
    sed.get_fnu0()

    # We are back in the rest frame
    assert sed.redshift == 0

    # So resampling keeps the observed wavelengths on the rest frame ones
    # and the (flat) 10 pc flux is carried over
    new_lam = np.arange(3000.0, 6000.0, 50.0) * angstrom
    for resampled in (
        sed.get_resampled_sed(new_lam=new_lam),
        sed.get_resampled_observed_sed(new_lam),
    ):
        np.testing.assert_allclose(resampled._obslam, resampled._lam)
        np.testing.assert_allclose(resampled._fnu, sed._fnu[0])


def test_get_lnu_at_lam_and_nu_interpolate_linearly_by_default():
    """The luminosity between two grid points is interpolated by default."""
    # A spectrum that is linear in both wavelength and frequency space
    lam = np.array([1000.0, 2000.0, 3000.0, 4000.0]) * angstrom
    sed = Sed(lam, np.array([1.0, 2.0, 3.0, 4.0]) * erg / s / Hz)

    # Part way between two wavelengths we get the value part way between
    np.testing.assert_allclose(sed.get_lnu_at_lam(2900 * angstrom).value, 2.9)

    # And the same part way between two frequencies
    nu = sed.nu[1] + 0.9 * (sed.nu[2] - sed.nu[1])
    np.testing.assert_allclose(sed.get_lnu_at_nu(nu).value, 2.9)
