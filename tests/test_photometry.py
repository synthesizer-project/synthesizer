"""Tests for PhotometryCollection array-based construction and lookup."""

import numpy as np
import pytest
from unyt import Hz, angstrom, c, erg, nJy, s, unyt_array

from synthesizer import exceptions
from synthesizer.emissions import Sed
from synthesizer.instruments import FilterCollection
from synthesizer.photometry import PhotometryCollection


def _make_filters(lam):
    """Create a simple FilterCollection for tests."""
    tophat_dict = {
        "f1": {"lam_eff": 2000 * angstrom, "lam_fwhm": 400 * angstrom},
        "f2": {"lam_eff": 3000 * angstrom, "lam_fwhm": 500 * angstrom},
        "f3": {"lam_eff": 4200 * angstrom, "lam_fwhm": 600 * angstrom},
    }
    return FilterCollection(tophat_dict=tophat_dict, new_lam=lam)


def test_photometry_collection_array_constructor_filter_first():
    """Array constructor should use filter-first layout."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)

    # Shape: (nfilters, nobj)
    arr = np.array([[1.0, 0.5], [2.0, 1.5], [3.0, 2.5]]) * erg / s / Hz
    pc = PhotometryCollection(
        filters,
        photometry=arr,
    )

    assert pc.shape == (3, 2)
    np.testing.assert_allclose(pc["f1"].value, [1.0, 0.5])
    np.testing.assert_allclose(pc["f3"].value, [3.0, 2.5])
    assert pc.photometry.shape == (3, 2)


def test_photometry_collection_requires_units_on_input_array():
    """Constructor should reject plain numpy arrays without units."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)

    arr = np.array([[1.0, 0.5], [2.0, 1.5], [3.0, 2.5]])
    with pytest.raises(exceptions.MissingUnits):
        PhotometryCollection(
            filters,
            photometry=arr,
        )


def test_photometry_collection_preserves_units_on_input_array():
    """Constructor should preserve units on input array."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)

    arr = np.array([[1.0, 0.5], [2.0, 1.5], [3.0, 2.5]]) * erg / s / Hz
    pc = PhotometryCollection(
        filters,
        photometry=arr,
    )

    assert pc.photometry is not None
    assert pc.photo_lnu is not None
    assert pc.photo_fnu is None

    assert pc.photometry.units.same_dimensions_as(erg / s / Hz)
    assert pc.photo_lnu.units.same_dimensions_as(erg / s / Hz)

    assert np.allclose(
        pc.photometry.to(erg / s / Hz).value,
        arr.to(erg / s / Hz).value,
    )

    arr = np.array([[1.0, 0.5], [2.0, 1.5], [3.0, 2.5]]) * nJy
    pc = PhotometryCollection(
        filters,
        photometry=arr,
    )

    assert pc.photometry is not None
    assert pc.photo_lnu is None
    assert pc.photo_fnu is not None
    assert pc.photometry.units.same_dimensions_as(nJy)
    assert pc.photo_fnu.units.same_dimensions_as(nJy)

    assert np.allclose(
        pc.photometry.to(nJy).value,
        arr.to(nJy).value,
    )


def test_photometry_collection_select_preserves_lookup():
    """Selecting filters should keep correct array-backed lookup."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)
    nu = (c / lam).to("Hz").value

    # Build realistic broadband values via batched filter application.
    spectrum = np.vstack(
        [
            np.ones(len(lam)),
            np.linspace(0.1, 1.0, len(lam)),
        ]
    )
    bb = filters.apply_filters(spectrum, nu=nu, integration_method="trapz")
    pc = PhotometryCollection(
        filters,
        photometry=bb * erg / s / Hz,
    )

    sub = pc.select("f2", "f3")
    assert sub.filter_codes == ["f2", "f3"]
    np.testing.assert_allclose(sub["f2"].value, pc["f2"].value)
    np.testing.assert_allclose(sub["f3"].value, pc["f3"].value)


def test_apply_filters_supports_float32_inputs_and_outputs():
    """Batched photometry should preserve a float32 precision family."""
    lam = np.linspace(1000, 5000, 500, dtype=np.float32) * angstrom
    filters = _make_filters(lam)
    nu = np.ascontiguousarray((c / lam).to("Hz").value, dtype=np.float32)
    spectra = np.ascontiguousarray(
        np.vstack(
            [
                np.ones(len(lam), dtype=np.float32),
                np.linspace(0.1, 1.0, len(lam), dtype=np.float32),
            ]
        ),
        dtype=np.float32,
    )

    photometry = filters.apply_filters(
        spectra,
        nu=nu,
        integration_method="trapz",
        out_dtype=np.float32,
    )

    assert photometry.dtype == np.float32


def test_apply_filters_supports_float64_output_from_float32_inputs():
    """Users should be able to request float64 output independently."""
    lam = np.linspace(1000, 5000, 500, dtype=np.float32) * angstrom
    filters = _make_filters(lam)
    nu = np.ascontiguousarray((c / lam).to("Hz").value, dtype=np.float32)
    spectra = np.ascontiguousarray(
        np.vstack(
            [
                np.ones(len(lam), dtype=np.float32),
                np.linspace(0.1, 1.0, len(lam), dtype=np.float32),
            ]
        ),
        dtype=np.float32,
    )

    photometry = filters.apply_filters(
        spectra,
        nu=nu,
        integration_method="trapz",
        out_dtype=np.float64,
    )

    assert photometry.dtype == np.float64


def test_apply_filters_precision_combinations_agree_with_float64_reference():
    """Photometry precision combinations should agree within tolerance."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)

    spectra64 = np.ascontiguousarray(
        np.vstack(
            [
                np.linspace(0.2, 1.4, len(lam), dtype=np.float64),
                0.5 + 0.3 * np.sin(np.linspace(0.0, 8.0, len(lam))),
                np.exp(-0.5 * np.linspace(-3.0, 3.0, len(lam)) ** 2),
            ]
        ),
        dtype=np.float64,
    )
    nu64 = np.ascontiguousarray((c / lam).to("Hz").value, dtype=np.float64)

    reference = filters.apply_filters(
        spectra64,
        nu=nu64,
        integration_method="trapz",
        out_dtype=np.float64,
    )

    spectra32 = np.ascontiguousarray(spectra64, dtype=np.float32)
    nu32 = np.ascontiguousarray(nu64, dtype=np.float32)

    float32_to_float32 = filters.apply_filters(
        spectra32,
        nu=nu32,
        integration_method="trapz",
        out_dtype=np.float32,
    )
    float32_to_float64 = filters.apply_filters(
        spectra32,
        nu=nu32,
        integration_method="trapz",
        out_dtype=np.float64,
    )
    float64_to_float32 = filters.apply_filters(
        spectra64,
        nu=nu64,
        integration_method="trapz",
        out_dtype=np.float32,
    )

    assert reference.dtype == np.float64
    assert float32_to_float32.dtype == np.float32
    assert float32_to_float64.dtype == np.float64
    assert float64_to_float32.dtype == np.float32

    np.testing.assert_allclose(
        float32_to_float32,
        reference,
        rtol=5e-5,
        atol=5e-7,
    )
    np.testing.assert_allclose(
        float32_to_float64,
        reference,
        rtol=5e-5,
        atol=5e-7,
    )
    np.testing.assert_allclose(
        float64_to_float32,
        reference,
        rtol=5e-6,
        atol=5e-8,
    )


def test_apply_filters_casts_lam_nu_to_input_dtype():
    """apply_filters should cast lam/nu to match the spectra dtype."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)
    nu = np.ascontiguousarray((c / lam).to("Hz").value, dtype=np.float64)
    spectra = np.ascontiguousarray(
        np.vstack(
            [
                np.ones(len(lam), dtype=np.float32),
                np.linspace(0.1, 1.0, len(lam), dtype=np.float32),
            ]
        ),
        dtype=np.float32,
    )

    # Should not raise: nu (float64) is cast to match spectra (float32)
    result = filters.apply_filters(
        spectra,
        nu=nu,
        integration_method="trapz",
        out_dtype=np.float32,
    )
    assert result.dtype == np.float32
    assert result.shape == (3, 2)


# The sample ranges with non-zero transmission in the filter edge tests, as
# (first, one past last) indices on a grid with _EDGE_NLAM samples
_EDGE_NLAM = 12
_EDGE_SUPPORTS = {
    "interior": (4, 7),
    "interior_odd_start": (3, 8),
    "touches_first": (0, 3),
    "touches_last": (_EDGE_NLAM - 3, _EDGE_NLAM),
    "whole_grid": (0, _EDGE_NLAM),
    "single": (5, 6),
    "single_first": (0, 1),
    "single_last": (_EDGE_NLAM - 1, _EDGE_NLAM),
}


def _make_edge_filters():
    """Create filters whose transmission is non-zero on known samples.

    Returns:
        tuple:
            The FilterCollection (one filter per entry of _EDGE_SUPPORTS),
            the wavelength grid (unyt_array, angstrom) and the frequency grid
            (unyt_array, Hz).
    """
    # Define a coarse grid so the intervals either side of a filter's
    # non-zero samples carry a large share of the integral
    lam_vals = np.linspace(1000.0, 2000.0, _EDGE_NLAM)
    lam = unyt_array(lam_vals, "angstrom")

    # The matching frequency grid (c is in m/s, hence the 1e10)
    nu = unyt_array(c.value * 1e10 / lam_vals, "Hz")

    # Build a transmission curve per support with a slope across it so the
    # curves aren't symmetric
    generic_dict = {}
    for name, (first, last) in _EDGE_SUPPORTS.items():
        transmission = np.zeros(_EDGE_NLAM)
        transmission[first:last] = np.linspace(0.4, 1.0, _EDGE_NLAM)[
            first:last
        ]
        generic_dict[f"generic/{name}"] = transmission

    return FilterCollection(generic_dict=generic_dict, new_lam=lam), lam, nu


def _whole_grid_integral(xs, ys, method):
    """Integrate over every sample of the grid along the final axis.

    Args:
        xs (np.ndarray):
            The integration grid.
        ys (np.ndarray):
            The integrand, with the grid on the final axis.
        method (str):
            Either "trapz" or "simps". The latter is the equal spacing
            Simpson's rule with a trapezium on a left over final interval,
            as used by the batched photometry kernel.

    Returns:
        np.ndarray:
            The integral, with shape ``ys.shape[:-1]``.
    """
    # The trapezium rule is exactly numpy's
    if method == "trapz":
        return np.trapezoid(ys, xs, axis=-1)

    # Sum Simpson's rule over each pair of intervals
    total = np.zeros(ys.shape[:-1])
    for k in range(0, xs.shape[0] - 2, 2):
        total += (
            (xs[k + 2] - xs[k])
            * (ys[..., k] + 4.0 * ys[..., k + 1] + ys[..., k + 2])
            / 6.0
        )

    # Finish an odd number of intervals with a trapezium
    if (xs.shape[0] - 1) % 2 != 0:
        total += 0.5 * (xs[-1] - xs[-2]) * (ys[..., -1] + ys[..., -2])

    return total


@pytest.mark.parametrize("shape", [(), (4,), (2, 3)])
@pytest.mark.parametrize("nthreads", [1, 2])
def test_apply_filters_matches_apply_filter_at_filter_edges(shape, nthreads):
    """Batched photometry should include the intervals at a filter's edges.

    The transmission rises from zero over the interval before a filter's
    first non-zero sample and falls to zero over the interval after its last.
    Both intervals belong in the integral, so the batched path must equal
    Filter.apply_filter and a plain trapezium over the whole grid.

    Args:
        shape (tuple):
            The leading shape of the spectra array.
        nthreads (int):
            The number of threads to integrate with.
    """
    filters, _, nu = _make_edge_filters()

    # Make spectra with structure on every sample so a dropped interval
    # changes the result
    rng = np.random.default_rng(42)
    spectra = rng.uniform(0.1, 100.0, shape + (_EDGE_NLAM,))

    # Apply every filter in a single batched call
    batched = filters.apply_filters(
        spectra,
        nu=nu.value,
        nthreads=nthreads,
        integration_method="trapz",
    )

    for i, code in enumerate(filters.filter_codes):
        # Compare to the same filter applied on its own
        single = filters.filters[code].apply_filter(
            spectra,
            nu=nu,
            integration_method="trapz",
        )
        np.testing.assert_allclose(batched[i], single, rtol=1e-12)

        # Compare to a plain trapezium over the whole grid
        weights = filters.filters[code].t / nu.value
        expected = np.trapezoid(spectra * weights, nu.value) / np.trapezoid(
            weights, nu.value
        )
        np.testing.assert_allclose(batched[i], expected, rtol=1e-12)


@pytest.mark.parametrize("method", ["trapz", "simps"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nthreads", [1, 2])
def test_apply_filters_equals_whole_grid_integral(method, dtype, nthreads):
    """Restricting to a filter's support should not change the integral.

    The batched kernel only visits the samples between each filter's start
    and end indices. For every method and precision this must give the same
    answer as integrating the same weights over every sample of the grid.

    Args:
        method (str):
            The integration method.
        dtype (type):
            The floating point precision of the spectra and grid.
        nthreads (int):
            The number of threads to integrate with.
    """
    filters, _, nu = _make_edge_filters()
    xs = np.ascontiguousarray(nu.value, dtype=dtype)

    # Make spectra with structure on every sample so a dropped interval
    # changes the result
    rng = np.random.default_rng(42)
    spectra = np.ascontiguousarray(
        rng.uniform(0.1, 100.0, (2, 3, _EDGE_NLAM)), dtype=dtype
    )

    # Apply every filter in a single batched call
    batched = filters.apply_filters(
        spectra,
        nu=xs,
        nthreads=nthreads,
        integration_method=method,
        out_dtype=np.float64,
    )

    # Get the weights the kernel integrated (in double precision so the
    # reference doesn't lose precision of its own)
    weights = filters._get_batched_weights(xs, space="nu", method=method)[0]
    weights = weights.astype(np.float64)
    xs = xs.astype(np.float64)
    spectra = spectra.astype(np.float64)

    # Float32 results carry single precision rounding
    rtol = 1e-12 if dtype == np.float64 else 1e-5

    for i in range(filters.nfilters):
        # A filter can lose all its transmission on a float32 grid, in which
        # case there is nothing to compare
        denominator = _whole_grid_integral(xs, weights[i], method)
        if denominator == 0:
            continue

        # Integrate the weighted spectra over every sample
        expected = (
            _whole_grid_integral(xs, spectra * weights[i], method)
            / denominator
        )
        np.testing.assert_allclose(batched[i], expected, rtol=rtol)


def test_get_photo_lnu_includes_filter_edges():
    """Sed photometry should include the intervals at a filter's edges.

    A spike on a filter's last non-zero sample contributes through the
    interval beyond that sample too, so Sed.get_photo_lnu must agree with
    Filter.apply_filter.
    """
    filters, lam, _ = _make_edge_filters()

    # A flat spectrum with a spike on the interior filter's last sample
    lnu = np.ones(_EDGE_NLAM)
    lnu[_EDGE_SUPPORTS["interior"][1] - 1] = 100.0
    sed = Sed(lam, unyt_array(lnu, "erg/s/Hz"))

    # Get the photometry through the collection and the filter on its own
    photo = sed.get_photo_lnu(filters)
    single = filters.filters["generic/interior"].apply_filter(
        sed.lnu, nu=sed.nu
    )

    np.testing.assert_allclose(
        photo["generic/interior"].value, single, rtol=1e-12
    )


def test_photometry_collection_addition():
    """Photometry collections with matching filters should add."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)

    first = PhotometryCollection(
        filters,
        photometry=np.array([1.0, 2.0, 3.0]) * erg / s / Hz,
    )
    second = PhotometryCollection(
        filters,
        photometry=np.array([0.5, 1.5, 2.5]) * erg / s / Hz,
    )

    total = first + second

    assert total.filter_codes == ["f1", "f2", "f3"]
    np.testing.assert_allclose(total.photometry.value, [1.5, 3.5, 5.5])


def test_photometry_collection_addition_requires_matching_filters():
    """Photometry collections with different filters should not add."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)
    other_filters = FilterCollection(
        tophat_dict={
            "f1": {"lam_eff": 2000 * angstrom, "lam_fwhm": 400 * angstrom},
            "f4": {"lam_eff": 3200 * angstrom, "lam_fwhm": 500 * angstrom},
            "f5": {"lam_eff": 4200 * angstrom, "lam_fwhm": 600 * angstrom},
        },
        new_lam=lam,
    )

    first = PhotometryCollection(
        filters,
        photometry=np.array([1.0, 2.0, 3.0]) * erg / s / Hz,
    )
    second = PhotometryCollection(
        other_filters,
        photometry=np.array([0.5, 1.5, 2.5]) * erg / s / Hz,
    )

    with pytest.raises(exceptions.InconsistentAddition):
        _ = first + second


def test_photometry_collection_sum():
    """Photometry collections should support Python sum()."""
    lam = np.linspace(1000, 5000, 500) * angstrom
    filters = _make_filters(lam)

    first = PhotometryCollection(
        filters,
        photometry=np.array([1.0, 2.0, 3.0]) * erg / s / Hz,
    )
    second = PhotometryCollection(
        filters,
        photometry=np.array([0.5, 1.5, 2.5]) * erg / s / Hz,
    )

    total = sum([first, second])

    np.testing.assert_allclose(total.photometry.value, [1.5, 3.5, 5.5])


class TestPhotometryThreading:
    """Test photometry generation with and without threading."""

    def test_threaded_particle_photometry_ngp(
        self,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test per-particle photometry with threading (NGP grid assignment).

        Serial and parallel execution should give identical results.
        """
        nebular_emission_model.set_per_particle(True)

        # Get spectra first
        random_part_stars.get_spectra(
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Create a simple filter collection (must match the spectra wavelength)
        lam = np.linspace(1000, 5000, 500) * angstrom
        filters = _make_filters(lam)

        # Compute photometry with 1 thread
        serial_photo = random_part_stars.get_particle_photo_lnu(
            filters,
            verbose=False,
            nthreads=1,
        )

        # Clear and recompute with multiple threads
        random_part_stars.clear_all_photometry()
        threaded_photo = random_part_stars.get_particle_photo_lnu(
            filters,
            verbose=False,
            nthreads=4,
        )

        # Verify results are identical (compare the nebular emission)
        assert np.allclose(
            serial_photo["nebular"].photometry,
            threaded_photo["nebular"].photometry,
            rtol=1e-10,
        ), "Serial and threaded particle photometry differ"

    def test_threaded_integrated_photometry_ngp(
        self,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test integrated photometry with threading (NGP grid assignment).

        Serial and parallel execution should give identical results.
        """
        nebular_emission_model.set_per_particle(False)

        # Get spectra first
        random_part_stars.get_spectra(
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Create a simple filter collection (must match the spectra wavelength)
        lam = np.linspace(1000, 5000, 500) * angstrom
        filters = _make_filters(lam)

        # Compute photometry with 1 thread
        serial_photo = random_part_stars.get_photo_lnu(
            filters,
            verbose=False,
            nthreads=1,
        )

        # Clear and recompute with multiple threads
        random_part_stars.clear_all_photometry()
        threaded_photo = random_part_stars.get_photo_lnu(
            filters,
            verbose=False,
            nthreads=4,
        )

        # Verify results are identical (compare the nebular emission)
        assert np.allclose(
            serial_photo["nebular"].photometry,
            threaded_photo["nebular"].photometry,
            rtol=1e-10,
        ), "Serial and threaded integrated photometry differ"

    def test_threaded_particle_photometry_cic(
        self,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test per-particle photometry with threading (CIC grid assignment).

        Serial and parallel execution should give identical results.
        """
        nebular_emission_model.set_per_particle(True)

        # Get spectra first
        random_part_stars.get_spectra(
            nebular_emission_model,
            grid_assignment_method="cic",
        )

        # Create a simple filter collection (must match the spectra wavelength)
        lam = np.linspace(1000, 5000, 500) * angstrom
        filters = _make_filters(lam)

        # Compute photometry with 1 thread
        serial_photo = random_part_stars.get_particle_photo_lnu(
            filters,
            verbose=False,
            nthreads=1,
        )

        # Clear and recompute with multiple threads
        random_part_stars.clear_all_photometry()
        threaded_photo = random_part_stars.get_particle_photo_lnu(
            filters,
            verbose=False,
            nthreads=4,
        )

        # Verify results are identical (compare the nebular emission)
        assert np.allclose(
            serial_photo["nebular"].photometry,
            threaded_photo["nebular"].photometry,
            rtol=1e-10,
        ), "Serial and threaded particle photometry differ (CIC)"

    def test_threaded_integrated_photometry_cic(
        self,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test integrated photometry with threading (CIC grid assignment).

        Serial and parallel execution should give identical results.
        """
        nebular_emission_model.set_per_particle(False)

        # Get spectra first
        random_part_stars.get_spectra(
            nebular_emission_model,
            grid_assignment_method="cic",
        )

        # Create a simple filter collection (must match the spectra wavelength)
        lam = np.linspace(1000, 5000, 500) * angstrom
        filters = _make_filters(lam)

        # Compute photometry with 1 thread
        serial_photo = random_part_stars.get_photo_lnu(
            filters,
            verbose=False,
            nthreads=1,
        )

        # Clear and recompute with multiple threads
        random_part_stars.clear_all_photometry()
        threaded_photo = random_part_stars.get_photo_lnu(
            filters,
            verbose=False,
            nthreads=4,
        )

        # Verify results are identical (compare the nebular emission)
        assert np.allclose(
            serial_photo["nebular"].photometry,
            threaded_photo["nebular"].photometry,
            rtol=1e-10,
        ), "Serial and threaded integrated photometry differ (CIC)"
