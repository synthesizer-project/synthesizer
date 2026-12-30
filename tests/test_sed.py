"""A test suite for testing the Sed class."""

import copy
import warnings

import numpy as np
import pytest
from astropy.cosmology import Planck18
from synthesizer.extensions.observed_spectra import (
    compute_fnu,
    compute_fnu_per_row,
)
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
    unyt_array,
)

from synthesizer import exceptions
from synthesizer.cosmology import get_luminosity_distance
from synthesizer.emission_models.attenuation import (
    Inoue14,
    Madau96,
    PowerLaw,
)
from synthesizer.emissions import Sed
from synthesizer.emissions.sed import Sed
from synthesizer.emissions.utils import (
    get_inverse_lam_bin_edges,
    get_shared_observed_lam,
)
from synthesizer.instruments import FilterCollection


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


def _uneven_rest_lam():
    """Build rest frame wavelengths with a fine window in a coarse grid.

    Returns:
        np.ndarray:
            Wavelengths at a resolving power of 100 between 500 and 50000
            Angstrom, with one of 1000 between 3000 and 3300 Angstrom.
    """
    coarse = np.exp(np.arange(np.log(500.0), np.log(5e4), 1.0 / 100))
    fine = np.exp(np.arange(np.log(3000.0), np.log(3300.0), 1.0 / 1000))
    outside = (coarse < 3000.0) | (coarse > 3300.0)
    return np.unique(np.concatenate((coarse[outside], fine)))


def _per_row_sed(nrows=5, dtype=np.float64, lam=None):
    """Build smooth spectra, one row per redshift.

    Args:
        nrows (int):
            The number of spectra.
        dtype (np.dtype):
            The dtype of the luminosities.
        lam (np.ndarray):
            The rest frame wavelengths in Angstrom. Defaults to 600
            logarithmically spaced wavelengths from 500 to 50000 Angstrom.

    Returns:
        Sed:
            Power law spectra with a different normalisation and slope on
            each row.
    """
    if lam is None:
        lam = np.geomspace(500.0, 5e4, 600)
    slopes = np.linspace(-1.0, 1.5, nrows)[:, None]
    norms = np.linspace(1.0, 3.0, nrows)[:, None] * 1e28
    lnu = (norms * (lam[None, :] / 5000.0) ** slopes).astype(dtype)
    return Sed(lam * angstrom, lnu * erg / s / Hz)


def _reference_rebin(lam, lnu, shift, obslam):
    """Rebin one spectrum in frequency with a dense overlap matrix.

    Args:
        lam (np.ndarray):
            The rest frame wavelengths.
        lnu (np.ndarray):
            The spectrum on lam.
        shift (float):
            The factor multiplying the wavelengths.
        obslam (np.ndarray):
            The observed wavelengths to rebin onto.

    Returns:
        np.ndarray:
            The average of the shifted spectrum over each observed bin.
    """
    src = get_inverse_lam_bin_edges(lam) / shift
    tgt = get_inverse_lam_bin_edges(obslam)
    overlap = np.minimum(src[None, :-1], tgt[:-1, None]) - np.maximum(
        src[None, 1:], tgt[1:, None]
    )
    return (np.clip(overlap, 0, None) @ lnu) / (tgt[:-1] - tgt[1:])


def _bin_integral(lam, spectrum):
    """Integrate a spectrum over inverse wavelength as the rebin sees it.

    Args:
        lam (np.ndarray):
            The wavelengths of the samples.
        spectrum (np.ndarray):
            The spectrum on lam.

    Returns:
        float:
            The sum of each sample times the width of its bin in inverse
            wavelength (the trapezium rule integral over inverse wavelength,
            which is proportional to frequency).
    """
    return np.sum(spectrum * -np.diff(get_inverse_lam_bin_edges(lam)))


def _row_flux_factors(z):
    """Get the factor converting each row's luminosity to a flux.

    Args:
        z (np.ndarray):
            The redshift of each row.

    Returns:
        np.ndarray:
            The factors taking erg/s/Hz to nJy at each redshift, from the
            array luminosity distances (which get_fnu uses for an array of
            redshifts, and which are within 1e-6 of the scalar distances).
    """
    luminosity_distance_cm = get_luminosity_distance(Planck18, z).to_value(cm)
    return (
        (1 * erg / s / Hz).to_value(nJy * cm**2)
        * (1.0 + z)
        / (4 * np.pi * luminosity_distance_cm**2)
    )


def test_shared_observed_lam_single_redshift_is_shifted_rest_grid():
    """One redshift on a log spaced grid should give the shifted grid."""
    lam = np.geomspace(100.0, 2e5, 3000)

    obslam = get_shared_observed_lam(lam, 2.0, 2.0)

    assert obslam.size == lam.size
    np.testing.assert_allclose(obslam, lam * 3.0, rtol=1e-10)

    # A range of redshifts extends the grid by the shift between its ends
    obslam = get_shared_observed_lam(lam, 0.0, 3.0)
    expected = lam.size + np.log(4.0) / np.log(lam[1] / lam[0])
    assert abs(obslam.size - expected) <= 1
    assert obslam[0] == lam[0]
    assert obslam[-1] >= lam[-1] * 4.0


@pytest.mark.parametrize("z_range", [(1.0, 1.0), (0.5, 0.6), (0.0, 6.0)])
def test_shared_observed_lam_never_undersamples(z_range):
    """No step should exceed the finest rest frame step that can reach it.

    Args:
        z_range (tuple of float):
            The redshift range of the grid.
    """
    lam = _uneven_rest_lam()
    obslam = get_shared_observed_lam(lam, *z_range)

    # The sampling step of each rest frame element
    steps = np.diff(np.log(lam))
    elem_steps = np.minimum(
        np.concatenate((steps[:1], steps)), np.concatenate((steps, steps[-1:]))
    )

    # Brute force the finest step in each observed wavelength's window
    for this_lam, step in zip(obslam[:-1], np.diff(np.log(obslam))):
        in_window = np.nonzero(
            (lam >= this_lam / (1.0 + z_range[1]))
            & (lam <= this_lam / (1.0 + z_range[0]))
        )[0]
        low = np.searchsorted(lam, this_lam / (1.0 + z_range[1])) - 1
        high = np.searchsorted(
            lam, this_lam / (1.0 + z_range[0]), side="right"
        )
        window = np.arange(max(low, 0), min(high, lam.size - 1) + 1)
        assert np.all(np.isin(in_window, window))
        assert step <= elem_steps[window].min() * (1 + 1e-9)

    # The grid spans every redshifted copy of the rest frame grid
    assert obslam[0] == lam[0] * (1.0 + z_range[0])
    assert obslam[-1] >= lam[-1] * (1.0 + z_range[1])

    # The fine window makes the grid finer, but only where it can land
    assert obslam.size > lam.size
    assert np.diff(np.log(obslam)).max() <= steps.max() * (1 + 1e-9)


def test_shared_observed_lam_rejects_bad_inputs():
    """Unordered wavelengths or redshifts should raise."""
    with pytest.raises(exceptions.InconsistentArguments):
        get_shared_observed_lam(np.array([1000.0]), 0.0, 1.0)
    with pytest.raises(exceptions.InconsistentArguments):
        get_shared_observed_lam(np.array([1000.0, 900.0, 1100.0]), 0.0, 1.0)
    with pytest.raises(exceptions.InconsistentArguments):
        get_shared_observed_lam(np.geomspace(100.0, 1e4, 50), 2.0, 1.0)


def test_get_fnu_scalar_redshift_is_unchanged():
    """A single redshift should give exactly what compute_fnu gives."""
    for dtype in (np.float32, np.float64):
        sed = _per_row_sed(dtype=dtype)
        z = 1.7
        fnu = sed.get_fnu(Planck18, z)

        # Repeat the conversion directly with the scaling kernel
        luminosity_distance_cm = get_luminosity_distance(Planck18, z).to_value(
            cm
        )
        luminosity_distance_cm *= (1.0 + z) / (1.0 + float(z))
        conversion = (
            (1 * erg / s / Hz).to_value(nJy * cm**2)
            * (1.0 + z)
            / (4 * np.pi * luminosity_distance_cm**2)
        )
        expected = np.empty_like(sed._lnu)
        obslam = np.empty_like(sed._lam)
        obsnu = np.empty_like(sed._nu)
        compute_fnu(
            sed._lnu,
            sed._lam,
            sed._nu,
            1.0 + z,
            conversion,
            1,
            expected,
            obslam,
            obsnu,
            dtype,
        )

        # Everything matches bit for bit and keeps the rest frame shape
        assert fnu.shape == sed._lnu.shape
        assert sed._fnu.dtype == dtype
        assert sed.redshift == z
        np.testing.assert_array_equal(sed._fnu, expected)
        np.testing.assert_array_equal(sed._obslam, obslam)
        np.testing.assert_array_equal(sed._obsnu, obsnu)

    # A shared grid makes no sense for a single redshift
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, 1.7, z_range=(1.0, 2.0))


def test_get_fnu_array_of_one_redshift_is_the_shifted_rest_grid():
    """Equal redshifts on a log spaced grid should match a single redshift."""
    sed = _per_row_sed()
    z = 2.0
    fnu = sed.get_fnu(Planck18, np.full(5, z))
    obslam = sed._obslam.copy()
    obsnu = sed._obsnu.copy()
    fnu = sed._fnu.copy()

    # The redshifts are stored as an array
    assert sed.redshift.shape == (5,)

    # The shared grid is the shifted rest frame grid, so nothing is rebinned
    # and only the distances differ (the array distances are interpolated to
    # 1e-6, which enters the flux squared)
    sed.get_fnu(Planck18, z)
    assert fnu.shape == sed._fnu.shape
    np.testing.assert_allclose(obslam, sed._obslam, rtol=1e-10)
    np.testing.assert_allclose(obsnu, sed._obsnu, rtol=1e-10)
    np.testing.assert_allclose(fnu, sed._fnu, rtol=5e-6)


def test_get_fnu_array_matches_scalar_calls():
    """Each row should match its own single redshift call on a continuum."""
    sed = _per_row_sed()
    z = np.array([3.1, 0.4, 5.9, 1.2, 0.4])
    fnu = sed.get_fnu(Planck18, z)

    # One shared 1D observed grid, which is not the shape of lnu
    assert sed._obslam.ndim == 1 and sed._obsnu.ndim == 1
    assert fnu.shape == (5, sed._obslam.size)
    assert sed._obslam.size > sed._lam.size
    assert fnu.units.same_dimensions_as(nJy)
    np.testing.assert_allclose(
        sed._obsnu, c.to_value("angstrom*Hz") / sed._obslam
    )
    assert sed.redshift is z

    factors = _row_flux_factors(z)
    for irow in range(5):
        one = Sed(sed.lam, sed.lnu[irow])
        one.get_fnu(Planck18, float(z[irow]))

        # The frequency integral over the bins is conserved to rounding
        # (the observed frequencies are the rest frame ones over 1 + z)
        np.testing.assert_allclose(
            _bin_integral(sed._obslam, sed._fnu[irow]),
            _bin_integral(sed._lam, sed._lnu[irow])
            * factors[irow]
            / (1.0 + z[irow]),
            rtol=1e-12,
        )

        # That is the trapezium integral photometry uses, so it matches
        # the single redshift spectrum's (to the 1e-6 of the distances)
        np.testing.assert_allclose(
            np.trapezoid(sed._fnu[irow], sed._obsnu),
            np.trapezoid(one._fnu, one._obsnu),
            rtol=5e-6,
        )

        # The row is the frequency weighted rebin of the shifted spectrum
        reference = _reference_rebin(
            sed._lam,
            sed._lnu[irow] * factors[irow],
            1.0 + z[irow],
            sed._obslam,
        )
        np.testing.assert_allclose(sed._fnu[irow], reference, rtol=1e-10)

        # Nothing lands more than a bin outside the redshifted rest frame
        # grid
        outside = (sed._obslam < one._obslam[0] * 0.98) | (
            sed._obslam > one._obslam[-1] * 1.02
        )
        assert outside.any()
        assert np.all(sed._fnu[irow][outside] == 0)

        # Away from the ends a smooth continuum agrees with the single
        # redshift spectrum to 1e-4 (bin averages against point samples)
        inside = (sed._obslam > one._obslam[2]) & (
            sed._obslam < one._obslam[-3]
        )
        np.testing.assert_allclose(
            sed._fnu[irow][inside],
            np.interp(sed._obslam[inside], one._obslam, one._fnu),
            rtol=1e-4,
        )


def test_get_fnu_array_conserves_a_line_but_spreads_it():
    """A line in one element keeps its flux but not its peak."""
    lam = np.geomspace(500.0, 5e4, 600)
    lnu = np.zeros((2, lam.size))
    lnu[:, 300] = 1e30
    sed = Sed(lam * angstrom, lnu * erg / s / Hz)
    z = np.array([1.03, 2.57])
    sed.get_fnu(Planck18, z)

    factors = _row_flux_factors(z)
    for irow in range(2):
        # The line flux is conserved, over no more than two elements, so
        # its peak is lower than the single element it started in
        np.testing.assert_allclose(
            _bin_integral(sed._obslam, sed._fnu[irow]),
            _bin_integral(sed._lam, sed._lnu[irow])
            * factors[irow]
            / (1.0 + z[irow]),
            rtol=1e-12,
        )
        peak = 1e30 * factors[irow]
        assert np.count_nonzero(sed._fnu[irow]) == 2
        assert 0.5 * peak <= sed._fnu[irow].max() < peak


def test_get_fnu_array_handles_a_coarse_rest_grid():
    """Widely spaced wavelengths should still give finite, conserved flux."""
    # Each wavelength is ten times the last, so an edge extrapolated half a
    # step in wavelength beyond the first sample would be negative
    lam = np.array([1.0, 10.0, 100.0, 1e3, 1e4])
    edges = get_inverse_lam_bin_edges(lam)
    assert np.all(np.isfinite(edges)) and np.all(edges > 0)
    assert np.all(np.diff(edges) < 0)
    assert edges[0] == 1.0 / lam[0] and edges[-1] == 1.0 / lam[-1]
    np.testing.assert_allclose(
        edges[1:-1], 0.5 * (1.0 / lam[:-1] + 1.0 / lam[1:])
    )

    # The bin widths sum to the trapezium rule over inverse wavelength
    np.testing.assert_allclose(
        _bin_integral(lam, lam), -np.trapezoid(lam, 1.0 / lam), rtol=1e-12
    )

    # The rebin on this grid is finite, positive and conserves the flux
    lnu = np.array([[1.0, 2.0, 3.0, 2.0, 1.0], [5.0, 4.0, 3.0, 2.0, 1.0]])
    sed = Sed(lam * angstrom, lnu * 1e28 * erg / s / Hz)
    z = np.array([0.5, 2.0])
    sed.get_fnu(Planck18, z)
    factors = _row_flux_factors(z)
    assert np.all(np.isfinite(sed._fnu)) and np.all(sed._fnu >= 0)
    for irow in range(2):
        np.testing.assert_allclose(
            _bin_integral(sed._obslam, sed._fnu[irow]),
            _bin_integral(sed._lam, sed._lnu[irow])
            * factors[irow]
            / (1.0 + z[irow]),
            rtol=1e-12,
        )


def test_get_fnu_array_shares_one_axis_with_z_range():
    """Calls with the same z_range should share their observed grid."""
    sed = _per_row_sed()
    z = np.array([3.1, 0.4, 5.9, 1.2, 0.4])
    sed.get_fnu(Planck18, z, z_range=(0.0, 8.0))
    obslam = sed._obslam.copy()
    fnu = sed._fnu.copy()

    # The grid is wider than the one the redshifts alone would give
    assert obslam[0] == sed._lam[0]
    assert obslam[-1] >= sed._lam[-1] * 9.0

    # Two chunks of the rows land on the same grid with the same values
    for rows in (slice(0, 2), slice(2, 5)):
        chunk = Sed(sed.lam, sed.lnu[rows])
        chunk.get_fnu(Planck18, z[rows], z_range=(0.0, 8.0))
        np.testing.assert_array_equal(chunk._obslam, obslam)
        np.testing.assert_array_equal(chunk._fnu, fnu[rows])

    # Without z_range the chunk gets its own narrower grid
    chunk.get_fnu(Planck18, z[2:])
    assert chunk._obslam.size < obslam.size

    # Redshifts outside the range can't be held by the grid
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, z, z_range=(1.0, 8.0))
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, z, z_range=(0.0, 5.0))


def test_get_fnu_array_handles_unsorted_and_float32_redshifts():
    """Row order and the redshift dtype should not matter."""
    sed = _per_row_sed()
    z = np.array([3.1, 0.4, 5.9, 1.2, 0.4], dtype=np.float32)
    sed.get_fnu(Planck18, z)
    fnu = sed._fnu.copy()
    obslam = sed._obslam.copy()

    # The float32 redshifts are kept as given
    assert sed.redshift is z

    # The same redshifts in double precision give the same result
    sed.get_fnu(Planck18, z.astype(np.float64))
    np.testing.assert_array_equal(sed._obslam, obslam)
    np.testing.assert_array_equal(sed._fnu, fnu)

    # Sorting the rows by redshift just reorders the result
    order = np.argsort(z)
    sorted_sed = Sed(sed.lam, sed.lnu[order])
    sorted_sed.get_fnu(Planck18, z[order])
    np.testing.assert_array_equal(sorted_sed._obslam, obslam)
    np.testing.assert_array_equal(sorted_sed._fnu, fnu[order])


def test_get_fnu_array_keeps_precision_and_thread_invariance():
    """The flux should keep the lnu dtype whatever the thread count."""
    z = np.array([3.1, 0.4, 5.9, 1.2, 0.4])
    sed64 = _per_row_sed(dtype=np.float64)
    sed32 = _per_row_sed(dtype=np.float32)
    sed64.get_fnu(Planck18, z)
    sed32.get_fnu(Planck18, z)

    # Each flux inherits the precision of its luminosity
    assert sed64._fnu.dtype == np.float64
    assert sed32._fnu.dtype == np.float32
    np.testing.assert_allclose(sed32._fnu, sed64._fnu, rtol=1e-5)

    # Float32 wavelengths give float32 observed axes
    lam32 = Sed(unyt_array(sed32._lam.astype(np.float32), angstrom), sed32.lnu)
    lam32.get_fnu(Planck18, z)
    assert lam32._obslam.dtype == np.float32
    assert lam32._obsnu.dtype == np.float32

    # Rounding the wavelengths moves the grid by a fraction of a step, so
    # compare the frequency integrals rather than the elements
    np.testing.assert_allclose(
        [_bin_integral(lam32._obslam, row) for row in lam32._fnu],
        [_bin_integral(sed64._obslam, row) for row in sed64._fnu],
        rtol=1e-5,
    )

    # The output dtype can be overridden
    serial = sed32._fnu.copy()
    sed32.get_fnu(Planck18, z, out_dtype=np.float64)
    assert sed32._fnu.dtype == np.float64
    np.testing.assert_allclose(sed32._fnu, sed64._fnu, rtol=1e-5)

    # Threads don't change the answer and the buffer is reused
    sed32.get_fnu(Planck18, z)
    buffer = sed32._fnu
    sed32.get_fnu(Planck18, z, nthreads=4)
    assert np.shares_memory(sed32._fnu, buffer)
    np.testing.assert_array_equal(sed32._fnu, serial)


def test_get_fnu_array_handles_extra_leading_axes():
    """Redshifts should match all the leading axes of lnu."""
    sed = _per_row_sed(nrows=6)
    z = np.linspace(0.5, 3.0, 6)
    sed.get_fnu(Planck18, z)

    # The same spectra stacked as (2, 3, nlam) with (2, 3) redshifts
    stacked = Sed(sed.lam, sed.lnu.reshape(2, 3, -1))
    fnu = stacked.get_fnu(Planck18, z.reshape(2, 3))
    assert fnu.shape == (2, 3, sed._obslam.size)
    np.testing.assert_array_equal(stacked._fnu.reshape(6, -1), sed._fnu)


def test_get_fnu_array_rejects_bad_redshifts():
    """Redshifts which don't fit the spectra should raise."""
    sed = _per_row_sed()

    # An integrated spectrum has no rows
    with pytest.raises(exceptions.InconsistentArguments):
        sed.sum().get_fnu(Planck18, np.array([1.0, 2.0]))

    # The wrong number of redshifts
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, np.array([1.0, 2.0]))

    # Redshifts must be positive and finite
    for bad in (0.0, -0.5, np.nan, np.inf):
        with pytest.raises(exceptions.InconsistentArguments):
            sed.get_fnu(Planck18, np.array([1.0, 2.0, bad, 1.0, 1.0]))


def _rebinned_scalar_fnu(sed, z, igm):
    """Observe each row at its own single redshift and rebin the result.

    Args:
        sed (Sed):
            Spectra already observed with an array of redshifts, whose
            shared observed grid the rows are rebinned onto.
        z (np.ndarray):
            The redshift of each row.
        igm (IGMBase):
            The IGM model passed to each single redshift get_fnu call (or
            None).

    Returns:
        np.ndarray:
            The single redshift flux of each row (attenuated on its own
            observed wavelengths by get_fnu), rebinned onto the shared
            grid by the dense reference rebin, which knows nothing of the
            IGM.
    """
    lnu = sed._lnu.reshape(-1, sed._lam.size)
    out = np.empty((lnu.shape[0], sed._obslam.size))
    for irow, this_z in enumerate(np.asarray(z, dtype=np.float64).ravel()):
        one = Sed(sed.lam, unyt_array(lnu[irow], sed.lnu.units))
        one.get_fnu(Planck18, float(this_z), igm=igm)
        out[irow] = _reference_rebin(
            sed._lam, one._fnu, 1.0 + this_z, sed._obslam
        )
    return out


@pytest.mark.parametrize("igm_class", [Inoue14, Madau96])
@pytest.mark.parametrize("tabulated", [True, False])
def test_get_fnu_array_applies_igm_per_row(igm_class, tabulated):
    """Each row should be attenuated at its own redshift.

    Args:
        igm_class (type):
            The IGM model to test.
        tabulated (bool):
            Whether the model is tabulated (to a redshift below the highest
            row, which falls back to the exact transmission) or not.
    """
    sed = _per_row_sed()
    z = np.array([3.1, 0.4, 5.9, 1.2, 4.82])
    igm = igm_class()
    if tabulated:
        igm.tabulate(sed.lam, z_max=5.0)

    # Without the IGM
    sed.get_fnu(Planck18, z)
    no_igm = sed._fnu.copy()

    # With it, an untabulated model warns that it is slow
    if tabulated:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"(?s).*not\s+tabulated")
            fnu = sed.get_fnu(Planck18, z, igm=igm)
    else:
        with pytest.warns(RuntimeWarning, match=r"not\s+tabulated"):
            fnu = sed.get_fnu(Planck18, z, igm=igm)

    # The shared grid and the redshifts are as without the IGM
    assert fnu.shape == no_igm.shape
    assert sed.redshift is z

    # Each row is the rebin of its own single redshift call with the same
    # model (to the 1e-6 of the array distances; the absolute tolerance
    # covers the fully absorbed elements)
    expected = _rebinned_scalar_fnu(sed, z, igm)
    for irow in range(z.size):
        np.testing.assert_allclose(
            sed._fnu[irow],
            expected[irow],
            rtol=5e-6,
            atol=1e-12 * no_igm[irow].max(),
        )

        # Blueward of Lyman alpha the row is absorbed...
        lya = 1216.0 * (1.0 + z[irow])
        blue = (sed._obslam < 0.95 * lya) & (no_igm[irow] > 0)
        assert blue.any()
        assert np.all(sed._fnu[irow][blue] < no_igm[irow][blue])

        # ...and more than a bin redward of it the row is untouched
        red = sed._obslam > 1.02 * lya
        np.testing.assert_array_equal(sed._fnu[irow][red], no_igm[irow][red])

    # A class works like an instance
    if not tabulated:
        with pytest.warns(RuntimeWarning, match=r"not\s+tabulated"):
            sed.get_fnu(Planck18, z, igm=igm_class)
        np.testing.assert_allclose(
            sed._fnu, expected, rtol=5e-6, atol=1e-12 * no_igm.max()
        )


@pytest.mark.parametrize("igm_class", [Inoue14, Madau96])
def test_get_fnu_array_igm_leaves_unabsorbed_spectra_unchanged(igm_class):
    """Spectra with nothing blueward of Lyman alpha should be unchanged.

    Args:
        igm_class (type):
            The IGM model to test.
    """
    lam = np.geomspace(1300.0, 5e4, 400)
    sed = _per_row_sed(lam=lam)
    z = np.array([3.1, 0.4, 5.9, 1.2, 4.82])
    sed.get_fnu(Planck18, z)
    no_igm = sed._fnu.copy()

    # Tabulated transmissions are exactly 1
    sed.get_fnu(Planck18, z, igm=igm_class().tabulate(sed.lam, z_max=7.0))
    np.testing.assert_array_equal(sed._fnu, no_igm)

    # As are exact ones
    with pytest.warns(RuntimeWarning, match=r"not\s+tabulated"):
        sed.get_fnu(Planck18, z, igm=igm_class())
    np.testing.assert_array_equal(sed._fnu, no_igm)


def test_get_fnu_array_igm_keeps_precision_order_and_threads():
    """The dtype, row order, blocks and threads should not change a row."""
    # More rows than fit in a single block of transmissions
    nrows = 600
    rng = np.random.default_rng(42)
    z = rng.uniform(0.3, 6.0, nrows)
    sed64 = _per_row_sed(nrows=nrows, dtype=np.float64)
    sed32 = _per_row_sed(nrows=nrows, dtype=np.float32)
    igm = Inoue14().tabulate(sed64.lam, z_max=6.0)
    sed64.get_fnu(Planck18, z, igm=igm)
    sed32.get_fnu(Planck18, z, igm=igm)

    # Each flux inherits the precision of its luminosity
    assert sed64._fnu.dtype == np.float64
    assert sed32._fnu.dtype == np.float32
    scale = sed64._fnu.max(axis=1, keepdims=True)
    np.testing.assert_allclose(
        sed32._fnu / scale, sed64._fnu / scale, rtol=1e-5, atol=1e-6
    )

    # Every row matches its own single redshift call, whichever block it
    # fell in
    expected = _rebinned_scalar_fnu(sed64, z, igm)
    np.testing.assert_allclose(
        sed64._fnu / scale, expected / scale, rtol=5e-6, atol=1e-12
    )

    # Starting part way through moves the block boundaries without
    # changing any row
    fnu = sed64._fnu.copy()
    obslam = sed64._obslam.copy()
    z_range = (z.min(), z.max())
    part = Sed(sed64.lam, sed64.lnu[100:])
    part.get_fnu(Planck18, z[100:], igm=igm, z_range=z_range)
    np.testing.assert_array_equal(part._obslam, obslam)
    np.testing.assert_array_equal(part._fnu, fnu[100:])

    # Sorting the rows by redshift just reorders the result
    order = np.argsort(z)
    sorted_sed = Sed(sed64.lam, sed64.lnu[order])
    sorted_sed.get_fnu(Planck18, z[order], igm=igm)
    np.testing.assert_array_equal(sorted_sed._fnu, fnu[order])

    # Single precision redshifts are used as the doubles they convert to
    z32 = z.astype(np.float32)
    sed64.get_fnu(Planck18, z32, igm=igm, z_range=(0.2, 6.1))
    from_single = sed64._fnu.copy()
    sed64.get_fnu(
        Planck18, z32.astype(np.float64), igm=igm, z_range=(0.2, 6.1)
    )
    np.testing.assert_array_equal(sed64._fnu, from_single)

    # Threads don't change the answer
    serial = sed32._fnu.copy()
    sed32.get_fnu(Planck18, z, igm=igm, nthreads=4)
    np.testing.assert_array_equal(sed32._fnu, serial)

    # The output dtype can be overridden
    sed32.get_fnu(Planck18, z, igm=igm, out_dtype=np.float64)
    assert sed32._fnu.dtype == np.float64

    # Extra leading axes are just more rows
    stacked = Sed(sed64.lam, sed64.lnu[:6].reshape(2, 3, -1))
    stacked.get_fnu(Planck18, z[:6].reshape(2, 3), igm=igm, z_range=z_range)
    np.testing.assert_array_equal(stacked._fnu.reshape(6, -1), fnu[:6])


def test_get_fnu_array_igm_honours_a_finer_tabulation():
    """A finer redshift step should be used, and be closer to exact."""
    sed = _per_row_sed()
    z = np.array([4.803, 4.811, 4.817, 4.829, 4.836])
    coarse = Inoue14().tabulate(sed.lam, z_min=4.7, z_max=4.9)
    fine = Inoue14().tabulate(sed.lam, z_min=4.7, z_max=4.9, dz=0.001)

    # The default step is unchanged and the finer one is what was asked for
    np.testing.assert_allclose(np.diff(coarse._tables.z_grid), 0.02)
    np.testing.assert_allclose(np.diff(fine._tables.z_grid), 0.001)

    # Get the error of each against the exact transmission
    sed.get_fnu(Planck18, z)
    scale = sed._fnu.max(axis=1, keepdims=True)
    exact = _rebinned_scalar_fnu(sed, z, Inoue14())
    errors = {}
    for name, igm in (("coarse", coarse), ("fine", fine)):
        sed.get_fnu(Planck18, z, igm=igm)

        # Each model's own tables were used
        np.testing.assert_allclose(
            sed._fnu / scale,
            _rebinned_scalar_fnu(sed, z, igm) / scale,
            rtol=5e-6,
            atol=1e-12,
        )
        errors[name] = np.max(np.abs(sed._fnu - exact) / scale)

    # The finer tables are closer to the exact transmission
    assert errors["fine"] < 0.2 * errors["coarse"]
    assert errors["fine"] < 1e-5


def test_get_fnu_scalar_redshift_with_igm_is_unchanged():
    """A single redshift with an IGM should give exactly what it did."""
    z = 4.82
    for dtype in (np.float32, np.float64):
        for igm in (Inoue14(), Inoue14, Madau96()):
            sed = _per_row_sed(dtype=dtype)
            fnu = sed.get_fnu(Planck18, z, igm=igm)

            # Repeat the conversion directly with the scaling kernel
            luminosity_distance_cm = get_luminosity_distance(
                Planck18, z
            ).to_value(cm)
            conversion = (
                (1 * erg / s / Hz).to_value(nJy * cm**2)
                * (1.0 + z)
                / (4 * np.pi * luminosity_distance_cm**2)
            )
            expected = np.empty_like(sed._lnu)
            obslam = np.empty_like(sed._lam)
            obsnu = np.empty_like(sed._nu)
            compute_fnu(
                sed._lnu,
                sed._lam,
                sed._nu,
                1.0 + z,
                conversion,
                1,
                expected,
                obslam,
                obsnu,
                dtype,
            )

            # Multiply the one transmission into every row, in place
            model = igm() if callable(igm) else igm
            expected *= model.get_transmission(z, obslam * angstrom)

            # Everything matches bit for bit and keeps the rest frame shape
            assert fnu.shape == sed._lnu.shape
            assert sed._fnu.dtype == dtype
            np.testing.assert_array_equal(sed._fnu, expected)
            np.testing.assert_array_equal(sed._obslam, obslam)
            np.testing.assert_array_equal(sed._obsnu, obsnu)


def test_compute_fnu_per_row_transmission():
    """The kernel should apply a transmission per rest frame element."""
    lam = np.geomspace(500.0, 5e4, 20)
    obslam = get_shared_observed_lam(lam, 1.0, 2.0)
    src = get_inverse_lam_bin_edges(lam)
    tgt = get_inverse_lam_bin_edges(obslam)
    lnu = np.random.default_rng(1).uniform(1.0, 2.0, (3, lam.size))
    shifts = np.array([2.0, 2.5, 3.0])
    ones = np.ones(3)
    args = (lnu, src, tgt, shifts, ones, 1)

    # No transmission, however it is spelt
    plain = np.empty((3, obslam.size))
    compute_fnu_per_row(*args, plain)
    out = np.empty((3, obslam.size))
    compute_fnu_per_row(*args, out, None, None)
    np.testing.assert_array_equal(out, plain)

    # A transmission of 1 changes nothing
    compute_fnu_per_row(*args, out, None, np.ones(lnu.shape))
    np.testing.assert_array_equal(out, plain)

    # A transmission is the same as attenuating the spectra first
    transmission = np.random.default_rng(2).uniform(0.0, 1.0, lnu.shape)
    compute_fnu_per_row(*args, out, None, transmission)
    attenuated = np.empty((3, obslam.size))
    compute_fnu_per_row(lnu * transmission, *args[1:], attenuated)
    np.testing.assert_allclose(out, attenuated, rtol=1e-13)

    # The wrong shape, dtype or type
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission[:2])
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission[:, :-1])
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission.astype(np.float32))
    with pytest.raises(TypeError):
        compute_fnu_per_row(*args, out, None, transmission.tolist())


def test_get_fnu_scalar_after_array_restores_rest_frame_shape():
    """A single redshift after an array should go back to the old shapes."""
    sed = _per_row_sed()
    sed.get_fnu(Planck18, np.linspace(0.5, 3.0, 5))
    sed.get_fnu(Planck18, 1.0)

    assert sed._fnu.shape == sed._lnu.shape
    assert sed.redshift == 1.0
    np.testing.assert_allclose(sed._obslam, sed._lam * 2.0)

    # And at 10 pc
    sed.get_fnu(Planck18, np.linspace(0.5, 3.0, 5))
    sed.get_fnu0()
    assert sed._fnu.shape == sed._lnu.shape


def test_sum_and_arithmetic_on_the_shared_observed_grid():
    """Summing and adding should work on the shared observed grid."""
    sed = _per_row_sed()
    z = np.array([3.1, 0.4, 5.9, 1.2, 0.4])
    sed.get_fnu(Planck18, z)

    # The sum is the sum of the rows, with no single redshift
    total = sed.sum()
    np.testing.assert_allclose(total._fnu, sed._fnu.sum(axis=0), rtol=1e-12)
    np.testing.assert_array_equal(total._obslam, sed._obslam)
    np.testing.assert_array_equal(total._obsnu, sed._obsnu)
    assert total.redshift is None

    # Sums add and subtract on the shared grid
    double = total + total
    np.testing.assert_allclose(double._fnu, 2 * total._fnu)
    np.testing.assert_array_equal(double._obslam, sed._obslam)
    assert double.redshift is None
    np.testing.assert_allclose((double - total)._fnu, total._fnu)

    # So do the rows themselves
    double = sed + sed
    np.testing.assert_allclose(double._fnu, 2 * sed._fnu)
    assert double.redshift is z

    # Spectra on different observed grids can't be combined
    other = _per_row_sed()
    other.get_fnu(Planck18, z, z_range=(0.0, 8.0))
    with pytest.raises(exceptions.InconsistentAddition):
        sed + other
    with pytest.raises(exceptions.InconsistentAddition):
        sed - other

    # Photometry works on the shared grid as it is
    filters = FilterCollection(
        tophat_dict={
            "band": {
                "lam_min": 1.0e4 * angstrom,
                "lam_max": 1.5e4 * angstrom,
            }
        },
        new_lam=sed.obslam,
    )
    photometry = sed.get_photo_fnu(filters)
    assert photometry["band"].shape == (5,)
    np.testing.assert_allclose(
        total.get_photo_fnu(filters)["band"],
        photometry["band"].sum(),
        rtol=1e-10,
    )


def test_single_redshift_resampling_rejects_a_shared_grid():
    """Methods relating the frames by one redshift should raise."""
    sed = _per_row_sed()
    sed.get_fnu(Planck18, np.linspace(0.5, 3.0, 5))
    new_lam = np.geomspace(1000.0, 2e4, 100) * angstrom

    for this_sed in (sed, sed.sum()):
        with pytest.raises(exceptions.InconsistentArguments):
            this_sed.get_resampled_sed(new_lam=new_lam)
        with pytest.raises(exceptions.InconsistentArguments):
            this_sed.get_resampled_observed_sed(new_lam)


def test_compute_fnu_per_row_rejects_inconsistent_arrays():
    """The kernel should reject arrays which don't fit together."""
    lam = np.geomspace(500.0, 5e4, 20)
    obslam = get_shared_observed_lam(lam, 1.0, 2.0)
    src = get_inverse_lam_bin_edges(lam)
    tgt = get_inverse_lam_bin_edges(obslam)
    lnu = np.ones((3, lam.size))
    ones = np.ones(3)
    out = np.empty((3, obslam.size))

    # The edges decrease, with one more than the samples
    assert src.shape == (lam.size + 1,)
    assert np.all(np.diff(src) < 0)

    # The wrong number of edges, rows or the wrong output dtype
    with pytest.raises(ValueError):
        compute_fnu_per_row(lnu, src[:-1], tgt, ones, ones, 1, out)
    with pytest.raises(ValueError):
        compute_fnu_per_row(lnu, src, tgt, ones[:2], ones, 1, out)
    with pytest.raises(ValueError):
        compute_fnu_per_row(lnu, src, tgt, ones, ones, 1, out, np.float32)
    with pytest.raises(ValueError):
        compute_fnu_per_row(
            lnu, src, tgt, ones.astype(np.float32), ones, 1, out
        )
    with pytest.raises(TypeError):
        compute_fnu_per_row(lnu, list(src), tgt, ones, ones, 1, out)


def _rebinned_scalar_velocity_fnu(sed, z, velocity, igm):
    """Observe each row at its own redshift and velocity and rebin it.

    Args:
        sed (Sed):
            Spectra already observed with an array of redshifts, whose
            shared observed grid the rows are rebinned onto.
        z (np.ndarray):
            The cosmological redshift of each row.
        velocity (np.ndarray):
            The line of sight peculiar velocity of each row in km/s.
        igm (IGMBase):
            The IGM model passed to each single redshift get_fnu call (or
            None).

    Returns:
        np.ndarray:
            The single redshift, single velocity flux of each row, rebinned
            from its own observed wavelengths onto the shared grid by the
            dense reference rebin.
    """
    lnu = sed._lnu.reshape(-1, sed._lam.size)
    out = np.empty((lnu.shape[0], sed._obslam.size))
    for irow in range(lnu.shape[0]):
        one = Sed(sed.lam, unyt_array(lnu[irow], sed.lnu.units))
        one.get_fnu(
            Planck18,
            float(z[irow]),
            igm=igm,
            peculiar_velocity=float(velocity[irow]) * km / s,
        )
        out[irow] = _reference_rebin(
            sed._lam, one._fnu, 1.0 + one.redshift, sed._obslam
        )
    return out


def test_get_fnu_scalar_redshift_with_velocity_is_unchanged():
    """A single redshift and velocity should give exactly what they did."""
    z = 1.7
    for dtype in (np.float32, np.float64):
        for velocity in (600.0, -2500.0):
            sed = _per_row_sed(dtype=dtype)
            fnu = sed.get_fnu(Planck18, z, peculiar_velocity=velocity * km / s)

            # Repeat the conversion directly with the scaling kernel: the
            # wavelengths move to the observed redshift, with the distance
            # at the cosmological one rescaled to it
            z_obs = (1.0 + z) * (1.0 + velocity / c.to_value(km / s)) - 1.0
            luminosity_distance_cm = get_luminosity_distance(
                Planck18, z
            ).to_value(cm)
            luminosity_distance_cm *= (1.0 + z_obs) / (1.0 + z)
            conversion = (
                (1 * erg / s / Hz).to_value(nJy * cm**2)
                * (1.0 + z_obs)
                / (4 * np.pi * luminosity_distance_cm**2)
            )
            expected = np.empty_like(sed._lnu)
            obslam = np.empty_like(sed._lam)
            obsnu = np.empty_like(sed._nu)
            compute_fnu(
                sed._lnu,
                sed._lam,
                sed._nu,
                1.0 + z_obs,
                conversion,
                1,
                expected,
                obslam,
                obsnu,
                dtype,
            )

            # Everything matches bit for bit and keeps the rest frame shape
            assert fnu.shape == sed._lnu.shape
            assert sed._fnu.dtype == dtype
            assert sed.redshift == z_obs
            np.testing.assert_array_equal(sed._fnu, expected)
            np.testing.assert_array_equal(sed._obslam, obslam)
            np.testing.assert_array_equal(sed._obsnu, obsnu)

    # One velocity per spectrum needs one redshift per spectrum
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, z, peculiar_velocity=np.ones(5) * km / s)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_get_fnu_array_velocity_matches_scalar_calls(dtype):
    """Each row should match its own single redshift and velocity call.

    Args:
        dtype (np.dtype):
            The dtype of the luminosities.
    """
    sed = _per_row_sed(nrows=6, dtype=dtype)
    z = np.array([3.1, 0.4, 5.9, 1.2, 0.4, 5.9])
    velocity = np.array([3000.0, -3000.0, 450.0, -80.0, 0.0, -3000.0])
    beta = velocity / c.to_value(km / s)
    fnu = sed.get_fnu(Planck18, z, peculiar_velocity=velocity * km / s)

    # The flux keeps its precision and the observed redshifts are stored,
    # as they are for a single redshift
    assert sed._fnu.dtype == dtype
    assert fnu.shape == (6, sed._obslam.size)
    z_obs = (1.0 + z) * (1.0 + beta) - 1.0
    np.testing.assert_allclose(sed.redshift, z_obs, rtol=1e-14)

    # Each row is the rebin of its own single redshift and velocity call
    # (to the 1e-6 of the array distances, or single precision)
    expected = _rebinned_scalar_velocity_fnu(sed, z, velocity, None)
    scale = expected.max(axis=1, keepdims=True)
    np.testing.assert_allclose(
        sed._fnu / scale, expected / scale, rtol=5e-6, atol=1e-12
    )

    # The frequency integral of each row is conserved to rounding: the
    # flux is divided by 1 + v / c and the frequencies by the whole shift
    if dtype == np.float64:
        factors = _row_flux_factors(z) / (1.0 + beta)
        for irow in range(6):
            np.testing.assert_allclose(
                _bin_integral(sed._obslam, sed._fnu[irow]),
                _bin_integral(sed._lam, sed._lnu[irow])
                * factors[irow]
                / (1.0 + z_obs[irow]),
                rtol=1e-12,
            )

    # Receding rows are fainter than they are at rest and approaching rows
    # brighter, by 1 + v / c in the flux density of a flat spectrum
    flat = Sed(sed.lam, np.ones((6, sed._lam.size)) * erg / s / Hz)
    flat.get_fnu(Planck18, z, z_range=(0.3, 6.0))
    at_rest = flat._fnu[:, 300].copy()
    flat.get_fnu(
        Planck18, z, peculiar_velocity=velocity * km / s, z_range=(0.3, 6.0)
    )
    np.testing.assert_allclose(
        flat._fnu[:, 300], at_rest / (1.0 + beta), rtol=1e-12
    )

    # One velocity for every row is the same as an array of it
    sed.get_fnu(Planck18, z, peculiar_velocity=np.full(6, 450.0) * km / s)
    array = sed._fnu.copy()
    sed.get_fnu(Planck18, z, peculiar_velocity=450.0 * km / s)
    np.testing.assert_array_equal(sed._fnu, array)

    # Other velocity units are converted
    sed.get_fnu(Planck18, z, peculiar_velocity=np.full(6, 4.5e5) * m / s)
    np.testing.assert_allclose(sed._fnu, array, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("with_igm", [False, True])
def test_get_fnu_array_zero_velocity_is_no_velocity(dtype, with_igm):
    """Velocities of zero should change nothing at all.

    Args:
        dtype (np.dtype):
            The dtype of the luminosities.
        with_igm (bool):
            Whether to attenuate the spectra with a tabulated IGM.
    """
    sed = _per_row_sed(dtype=dtype)
    z = np.array([3.1, 0.4, 5.9, 1.2, 4.82])
    igm = Inoue14().tabulate(sed.lam, z_max=7.0) if with_igm else None

    # Without a velocity
    sed.get_fnu(Planck18, z, igm=igm)
    fnu = sed._fnu.copy()
    obslam = sed._obslam.copy()
    obsnu = sed._obsnu.copy()

    # With an array of zeros and with a single zero
    for velocity in (np.zeros(5) * km / s, 0.0 * km / s):
        sed.get_fnu(Planck18, z, igm=igm, peculiar_velocity=velocity)
        np.testing.assert_array_equal(sed._fnu, fnu)
        np.testing.assert_array_equal(sed._obslam, obslam)
        np.testing.assert_array_equal(sed._obsnu, obsnu)
        np.testing.assert_array_equal(sed.redshift, z)


def test_get_fnu_array_velocity_shifts_the_igm_with_the_spectrum():
    """The IGM should act at the cosmological redshift of a moving row."""
    # A grid fine enough for the velocities to move the spectra by several
    # elements, with flat spectra so only the IGM gives them any shape
    lam = np.exp(np.arange(np.log(600.0), np.log(3000.0), 1.0 / 1000))
    nrows = 6
    sed = Sed(lam * angstrom, np.ones((nrows, lam.size)) * erg / s / Hz)
    z = np.array([3.1, 3.1, 5.9, 5.9, 2.0, 2.0])
    velocity = np.array([3000.0, -3000.0, 450.0, -450.0, 3000.0, 0.0])
    beta = velocity / c.to_value(km / s)
    igm = Inoue14().tabulate(sed.lam, z_max=7.0)
    sed.get_fnu(Planck18, z, igm=igm, peculiar_velocity=velocity * km / s)
    with_igm = sed._fnu.copy()
    sed.get_fnu(Planck18, z, peculiar_velocity=velocity * km / s)
    no_igm = sed._fnu.copy()

    # Each row is the rebin of the spectrum attenuated by its transmission
    # interpolated to the wavelengths it has in the cosmological frame
    factors = _row_flux_factors(z) / (1.0 + beta)
    transmission = igm.get_transmission_batch(z, sed.lam)
    for irow in range(nrows):
        shifted = np.interp(lam * (1.0 + beta[irow]), lam, transmission[irow])
        reference = _reference_rebin(
            lam,
            shifted * factors[irow],
            (1.0 + z[irow]) * (1.0 + beta[irow]),
            sed._obslam,
        )
        np.testing.assert_allclose(
            with_igm[irow],
            reference,
            rtol=1e-9,
            atol=1e-12 * no_igm[irow].max(),
        )

        # The Lyman alpha edge stays at the cosmological redshift: redward
        # of it (by more than the elements the interpolation and the rebin
        # spread it over) the row is untouched...
        lya = 1215.67 * (1.0 + z[irow])
        red = (sed._obslam > 1.003 * lya) & (no_igm[irow] > 0)
        assert red.any()
        np.testing.assert_array_equal(with_igm[irow][red], no_igm[irow][red])

        # ...and blueward of it the row is absorbed, although the
        # velocities move the spectra by more than this margin
        blue = (
            (sed._obslam < 0.997 * lya)
            & (sed._obslam > 0.95 * lya)
            & (no_igm[irow] > 0)
        )
        assert blue.any()
        assert np.all(with_igm[irow][blue] < 0.999 * no_igm[irow][blue])

    # Away from the Lyman series edges, which the interpolation softens by
    # an element, the rows match their own single redshift and velocity
    # calls (which compute the transmission exactly at the shifted
    # wavelengths) to 2e-3 of the unabsorbed flux
    expected = _rebinned_scalar_velocity_fnu(sed, z, velocity, igm)
    for irow in range(nrows):
        rest = sed._obslam / (1.0 + z[irow])
        smooth = ((rest > 1040.0) & (rest < 1205.0)) | (rest > 1225.0)
        smooth &= no_igm[irow] > 0
        assert smooth.sum() > 100
        np.testing.assert_allclose(
            with_igm[irow][smooth],
            expected[irow][smooth],
            rtol=5e-6,
            atol=2e-3 * no_igm[irow].max(),
        )


def test_get_fnu_array_velocity_moves_a_line_by_v_over_c():
    """The centroid of a line should move by 1 + v / c."""
    # A line in one element of a fine grid with no continuum
    lam = np.exp(np.arange(np.log(1000.0), np.log(9000.0), 1.0 / 1000))
    lnu = np.zeros((3, lam.size))
    lnu[:, 1500] = 1e30
    sed = Sed(lam * angstrom, lnu * erg / s / Hz)
    z = np.full(3, 2.0)
    velocity = np.array([0.0, 3000.0, -3000.0])
    beta = velocity / c.to_value(km / s)
    sed.get_fnu(Planck18, z, peculiar_velocity=velocity * km / s)

    # Get the flux weighted wavelength of each row
    weights = sed._fnu * -np.diff(get_inverse_lam_bin_edges(sed._obslam))
    centroids = (weights * sed._obslam).sum(axis=1) / weights.sum(axis=1)

    # At rest the line is at its redshifted wavelength, and the velocities
    # move it by 1 + v / c (to well within the element it is spread over)
    np.testing.assert_allclose(centroids[0], lam[1500] * 3.0, rtol=5e-4)
    np.testing.assert_allclose(centroids / centroids[0], 1.0 + beta, rtol=5e-4)

    # Its flux falls by (1 + v / c)^2 integrated over frequency
    np.testing.assert_allclose(
        weights.sum(axis=1) / weights[0].sum(),
        1.0 / (1.0 + beta) ** 2,
        rtol=1e-12,
    )


def test_get_fnu_array_velocity_widens_the_shared_grid():
    """The shared grid should hold the observed redshifts and lose nothing."""
    sed = _per_row_sed(nrows=4)
    z = np.array([0.5, 0.5, 3.0, 3.0])
    velocity = np.array([-3000.0, 3000.0, -3000.0, 3000.0])
    beta = velocity / c.to_value(km / s)
    z_obs = (1.0 + z) * (1.0 + beta) - 1.0
    factors = _row_flux_factors(z) / (1.0 + beta)

    def check_nothing_is_lost():
        """Check each row's frequency integral is all on the grid."""
        for irow in range(4):
            np.testing.assert_allclose(
                _bin_integral(sed._obslam, sed._fnu[irow]),
                _bin_integral(sed._lam, sed._lnu[irow])
                * factors[irow]
                / (1.0 + z_obs[irow]),
                rtol=1e-12,
            )

    # By default the grid runs between the bluest and reddest observed
    # wavelengths, which are beyond those of the cosmological redshifts
    sed.get_fnu(Planck18, z, peculiar_velocity=velocity * km / s)
    np.testing.assert_allclose(
        sed._obslam[0], sed._lam[0] * (1.0 + z_obs[0]), rtol=1e-14
    )
    assert sed._obslam[0] < sed._lam[0] * 1.5
    assert sed._obslam[-1] >= sed._lam[-1] * (1.0 + z_obs[3]) * (1 - 1e-14)
    assert sed._obslam[-1] > sed._lam[-1] * 4.0
    check_nothing_is_lost()

    # The end rows reach the ends of the grid (which can step up to an
    # element past the reddest wavelength)
    assert sed._fnu[0, 0] > 0
    assert sed._fnu[3, -2:].max() > 0

    # A z_range is in observed redshifts, so one holding only the
    # cosmological redshifts is too narrow
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(
            Planck18,
            z,
            peculiar_velocity=velocity * km / s,
            z_range=(0.5, 3.0),
        )

    # One padded for the velocities holds everything, and is the grid any
    # other call with it gets
    sed.get_fnu(
        Planck18, z, peculiar_velocity=velocity * km / s, z_range=(0.4, 3.1)
    )
    check_nothing_is_lost()
    obslam = sed._obslam.copy()
    sed.get_fnu(Planck18, z, z_range=(0.4, 3.1))
    np.testing.assert_array_equal(sed._obslam, obslam)

    # A nearby approaching source has a negative observed redshift, which
    # a z_range starting below zero holds
    near = _per_row_sed(nrows=2)
    z_near = np.array([0.001, 0.002])
    v_near = np.array([-3000.0, -3000.0])
    near.get_fnu(
        Planck18,
        z_near,
        peculiar_velocity=v_near * km / s,
        z_range=(-0.02, 0.01),
    )
    assert near.redshift.min() < 0
    np.testing.assert_allclose(
        near._obslam[0], near._lam[0] * (1.0 - 0.02), rtol=1e-14
    )
    assert np.all(np.isfinite(near._fnu)) and near._fnu.max() > 0


def test_get_fnu_array_velocity_keeps_order_blocks_and_threads():
    """The row order, blocks and threads should not change a row."""
    # More rows than fit in a single block of transmissions
    nrows = 600
    rng = np.random.default_rng(7)
    z = rng.uniform(0.3, 6.0, nrows)
    velocity = rng.uniform(-3000.0, 3000.0, nrows) * km / s
    z_range = (0.2, 6.2)
    for igm in (None, Inoue14().tabulate(_per_row_sed().lam, z_max=6.0)):
        sed64 = _per_row_sed(nrows=nrows, dtype=np.float64)
        sed32 = _per_row_sed(nrows=nrows, dtype=np.float32)
        kwargs = dict(igm=igm, z_range=z_range)
        sed64.get_fnu(Planck18, z, peculiar_velocity=velocity, **kwargs)
        sed32.get_fnu(Planck18, z, peculiar_velocity=velocity, **kwargs)
        fnu = sed64._fnu.copy()

        # Each flux inherits the precision of its luminosity
        assert sed64._fnu.dtype == np.float64
        assert sed32._fnu.dtype == np.float32
        scale = fnu.max(axis=1, keepdims=True)
        np.testing.assert_allclose(
            sed32._fnu / scale, fnu / scale, rtol=1e-5, atol=1e-6
        )

        # Starting part way through moves the block boundaries without
        # changing any row
        part = Sed(sed64.lam, sed64.lnu[100:])
        part.get_fnu(
            Planck18, z[100:], peculiar_velocity=velocity[100:], **kwargs
        )
        np.testing.assert_array_equal(part._fnu, fnu[100:])

        # Sorting the rows by redshift just reorders the result
        order = np.argsort(z)
        sorted_sed = Sed(sed64.lam, sed64.lnu[order])
        sorted_sed.get_fnu(
            Planck18, z[order], peculiar_velocity=velocity[order], **kwargs
        )
        np.testing.assert_array_equal(sorted_sed._fnu, fnu[order])

        # Threads don't change the answer
        for this_sed in (sed32, sed64):
            serial = this_sed._fnu.copy()
            this_sed.get_fnu(
                Planck18,
                z,
                peculiar_velocity=velocity,
                nthreads=4,
                **kwargs,
            )
            np.testing.assert_array_equal(this_sed._fnu, serial)

        # Extra leading axes are just more rows
        stacked = Sed(sed64.lam, sed64.lnu[:6].reshape(2, 3, -1))
        stacked.get_fnu(
            Planck18,
            z[:6].reshape(2, 3),
            peculiar_velocity=velocity[:6].reshape(2, 3),
            **kwargs,
        )
        assert stacked.redshift.shape == (2, 3)
        np.testing.assert_array_equal(stacked._fnu.reshape(6, -1), fnu[:6])


def test_get_fnu_array_velocity_rejects_bad_velocities():
    """Velocities which can't be applied should raise."""
    sed = _per_row_sed()
    z = np.array([3.1, 0.4, 5.9, 1.2, 4.82])
    velocity = np.full(5, 300.0) * km / s

    # The wrong number of velocities
    with pytest.raises(exceptions.InconsistentArguments):
        sed.get_fnu(Planck18, z, peculiar_velocity=velocity[:3])

    # Velocities must be finite and above -c
    for bad in (np.nan, np.inf, -3.0e5):
        this_velocity = velocity.copy()
        this_velocity[2] = bad * km / s
        with pytest.raises(exceptions.InconsistentArguments):
            sed.get_fnu(Planck18, z, peculiar_velocity=this_velocity)

    # They need units
    with pytest.raises(exceptions.MissingUnits):
        sed.get_fnu(Planck18, z, peculiar_velocity=np.full(5, 300.0))

    # Spectra which were Doppler shifted when they were generated can't be
    # shifted again, with one velocity or many...
    sed.vel_shifted = True
    for this_velocity in (velocity, velocity[0]):
        with pytest.raises(exceptions.InconsistentArguments):
            sed.get_fnu(Planck18, z, peculiar_velocity=this_velocity)

    # ...nor can anything made from them
    for derived in (sed + sed, sed.concat(sed), Sed(sed.lam, sed.lnu) + sed):
        assert derived.vel_shifted
        with pytest.raises(exceptions.InconsistentArguments):
            derived.get_fnu(
                Planck18,
                np.full(derived.lnu.shape[0], 2.0),
                peculiar_velocity=velocity[0],
            )

    # Without a velocity they are observed as normal
    sed.get_fnu(Planck18, z)


def test_compute_fnu_per_row_transmission_shifts():
    """The kernel should interpolate each row's transmission when shifted."""
    lam = np.geomspace(500.0, 5e4, 40)
    obslam = get_shared_observed_lam(lam, 1.0, 2.0)
    src = get_inverse_lam_bin_edges(lam)
    tgt = get_inverse_lam_bin_edges(obslam)
    lnu = np.random.default_rng(1).uniform(1.0, 2.0, (4, lam.size))
    transmission = np.random.default_rng(2).uniform(0.0, 1.0, lnu.shape)
    shifts = np.array([2.0, 2.5, 3.0, 2.2])
    ones = np.ones(4)
    args = (lnu, src, tgt, shifts, ones, 1)

    # Shifts of 1 leave the transmission where it is
    plain = np.empty((4, obslam.size))
    compute_fnu_per_row(*args, plain, None, transmission)
    out = np.empty((4, obslam.size))
    compute_fnu_per_row(*args, out, None, transmission, lam, ones)
    np.testing.assert_array_equal(out, plain)

    # Any other moves it, by several elements either way and off both ends
    # (where the end values are held, as np.interp holds them)
    tshifts = np.array([1.3, 0.7, 1.001, 200.0])
    compute_fnu_per_row(*args, out, None, transmission, lam, tshifts)
    shifted = np.empty_like(transmission)
    for irow in range(4):
        shifted[irow] = np.interp(lam * tshifts[irow], lam, transmission[irow])
    expected = np.empty((4, obslam.size))
    compute_fnu_per_row(lnu * shifted, *args[1:], expected)
    np.testing.assert_allclose(out, expected, rtol=1e-12)

    # The shifts need a transmission, the wavelengths and each other
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, None, lam, tshifts)
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission, lam)
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission, None, tshifts)

    # The wrong shape, dtype or type
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission, lam[:-1], tshifts)
    with pytest.raises(ValueError):
        compute_fnu_per_row(*args, out, None, transmission, lam, tshifts[:2])
    with pytest.raises(ValueError):
        compute_fnu_per_row(
            *args, out, None, transmission, lam.astype(np.float32), tshifts
        )
    with pytest.raises(TypeError):
        compute_fnu_per_row(
            *args, out, None, transmission, lam, tshifts.tolist()
        )
