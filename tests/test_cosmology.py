"""A test suite for the cosmology module."""

import gc
import sys
import threading
import weakref

import numpy as np
from astropy.cosmology import (
    WMAP9,
    FlatLambdaCDM,
    Flatw0waCDM,
    Flatw0wzCDM,
    FlatwCDM,
    FlatwpwaCDM,
    Planck18,
    w0waCDM,
    w0wzCDM,
    wCDM,
    wpwaCDM,
)
from unyt import Mpc, unyt_array, unyt_quantity

from synthesizer.cosmology import (
    _DISTANCE_GRID_STEP,
    _cached_angular_diameter_distance,
    _cached_luminosity_distance,
    _distance_grids,
    _get_cosmo_key,
    get_angular_diameter_distance,
    get_luminosity_distance,
)


class TestCosmologyDistanceFunctions:
    """Tests for cosmology distance calculation functions."""

    def test_get_luminosity_distance_scalar(self):
        """Test luminosity distance calculation for scalar redshift."""
        redshift = 1.0
        result = get_luminosity_distance(Planck18, redshift)

        # Compare with direct astropy calculation
        expected = Planck18.luminosity_distance(redshift).to("Mpc").value * Mpc

        assert isinstance(result, type(expected)), (
            f"Expected unyt_quantity but got {type(result)}"
        )
        assert result.units == Mpc, (
            f"Expected Mpc units but got {result.units}"
        )
        assert np.isclose(result.value, expected.value), (
            f"Expected {expected.value} but got {result.value}"
        )

    def test_get_luminosity_distance_multiple_redshifts(self):
        """Test luminosity distance calculation for multiple redshifts."""
        redshifts = [0.1, 0.5, 1.0, 2.0]

        for z in redshifts:
            result = get_luminosity_distance(Planck18, z)
            expected = Planck18.luminosity_distance(z).to("Mpc").value * Mpc

            assert np.isclose(result.value, expected.value), (
                f"For z={z}, expected {expected.value} but got {result.value}"
            )

    def test_get_angular_diameter_distance_scalar(self):
        """Test angular diameter distance calculation for scalar redshift."""
        redshift = 1.0
        result = get_angular_diameter_distance(Planck18, redshift)

        # Compare with direct astropy calculation
        expected = (
            Planck18.angular_diameter_distance(redshift).to("Mpc").value * Mpc
        )

        assert isinstance(result, type(expected)), (
            f"Expected unyt_quantity but got {type(result)}"
        )
        assert result.units == Mpc, (
            f"Expected Mpc units but got {result.units}"
        )
        assert np.isclose(result.value, expected.value), (
            f"Expected {expected.value} but got {result.value}"
        )

    def test_get_angular_diameter_distance_multiple_redshifts(self):
        """Test angular diameter distance for multiple redshifts."""
        redshifts = [0.1, 0.5, 1.0, 2.0]

        for z in redshifts:
            result = get_angular_diameter_distance(Planck18, z)
            expected = (
                Planck18.angular_diameter_distance(z).to("Mpc").value * Mpc
            )

            assert np.isclose(result.value, expected.value), (
                f"For z={z}, expected {expected.value} but got {result.value}"
            )

    def test_distance_relationship(self):
        """Test lum and ang diameter distances have correct relationship."""
        redshift = 1.0

        lum_dist = get_luminosity_distance(Planck18, redshift)
        ang_dist = get_angular_diameter_distance(Planck18, redshift)

        # For a flat universe: D_L = D_A * (1 + z)^2
        expected_ratio = (1 + redshift) ** 2
        actual_ratio = lum_dist.value / ang_dist.value

        assert np.isclose(actual_ratio, expected_ratio, rtol=1e-10), (
            f"Expected D_L/D_A = {expected_ratio} but got {actual_ratio}"
        )

    def test_zero_redshift(self):
        """Test distance calculations at zero redshift."""
        redshift = 0.0

        lum_dist = get_luminosity_distance(Planck18, redshift)
        ang_dist = get_angular_diameter_distance(Planck18, redshift)

        # At z=0, both distances should be very small (effectively zero)
        assert lum_dist.value < 1e-10, (
            f"Expected ~0 luminosity distance at z=0 but got {lum_dist.value}"
        )
        assert ang_dist.value < 1e-10, (
            "Expected ~0 angular diameter distance at z=0 but got "
            f"{ang_dist.value}"
        )
        assert np.isclose(lum_dist.value, ang_dist.value), (
            "At z=0, luminosity and angular diameter distances should be equal"
        )

    def test_caching_behavior(self):
        """Test that caching works correctly for repeated calls."""
        redshift = 1.0

        # First call
        result1 = get_luminosity_distance(Planck18, redshift)
        # Second call with same parameters should return cached result
        result2 = get_luminosity_distance(Planck18, redshift)

        assert np.isclose(result1.value, result2.value), (
            "Cached result should match original calculation"
        )

        # Same test for angular diameter distance
        result3 = get_angular_diameter_distance(Planck18, redshift)
        result4 = get_angular_diameter_distance(Planck18, redshift)

        assert np.isclose(result3.value, result4.value), (
            "Cached result should match original calculation"
        )

    def test_different_cosmologies(self):
        """Test that functions work with different cosmology objects."""
        redshift = 1.0

        # Test with different cosmology
        result_planck = get_luminosity_distance(Planck18, redshift)
        result_wmap = get_luminosity_distance(WMAP9, redshift)

        # Results should be different for different cosmologies
        assert not np.isclose(
            result_planck.value, result_wmap.value, rtol=1e-3
        ), "Different cosmologies should give different distance results"

        # But both should have correct units
        assert result_planck.units == Mpc
        assert result_wmap.units == Mpc

    def test_comprehensive_cosmology_support(self):
        """Test cosmology caching supports all major cosmology classes."""
        redshift = 1.0

        # Test a comprehensive set of cosmology models
        cosmologies = [
            # Basic ΛCDM models
            FlatLambdaCDM(H0=70, Om0=0.3),
            # Constant w models
            wCDM(H0=70, Om0=0.3, Ode0=0.7, w0=-1.1),
            FlatwCDM(H0=70, Om0=0.3, w0=-1.1),
            # Time-varying w models
            w0waCDM(H0=70, Om0=0.3, Ode0=0.7, w0=-1.0, wa=0.1),
            Flatw0waCDM(H0=70, Om0=0.3, w0=-1.0, wa=0.1),
            # Pivot redshift models
            wpwaCDM(H0=70, Om0=0.3, Ode0=0.7, wp=-1.0, wa=0.1, zp=0.5),
            FlatwpwaCDM(H0=70, Om0=0.3, wp=-1.0, wa=0.1, zp=0.5),
            # Redshift derivative models
            w0wzCDM(H0=70, Om0=0.3, Ode0=0.7, w0=-1.0, wz=0.1),
            Flatw0wzCDM(H0=70, Om0=0.3, w0=-1.0, wz=0.1),
        ]

        # Test both distance functions with each cosmology
        for cosmo in cosmologies:
            lum_dist = get_luminosity_distance(cosmo, redshift)
            ang_dist = get_angular_diameter_distance(cosmo, redshift)

            # Basic sanity checks
            assert lum_dist.units == Mpc, (
                "Luminosity distance should have Mpc units for "
                f"{cosmo.__class__.__name__}"
            )
            assert ang_dist.units == Mpc, (
                "Angular diameter distance should have Mpc units for "
                f"{cosmo.__class__.__name__}"
            )
            assert lum_dist.value > 0, (
                "Luminosity distance should be positive for "
                f"{cosmo.__class__.__name__}"
            )
            assert ang_dist.value > 0, (
                "Angular diameter distance should be positive for "
                f"{cosmo.__class__.__name__}"
            )

            # Test caching by calling again
            lum_dist_cached = get_luminosity_distance(cosmo, redshift)
            ang_dist_cached = get_angular_diameter_distance(cosmo, redshift)

            assert np.isclose(lum_dist.value, lum_dist_cached.value), (
                f"Cached luminosity distance should match for "
                f"{cosmo.__class__.__name__}"
            )
            assert np.isclose(ang_dist.value, ang_dist_cached.value), (
                f"Cached angular diameter distance should match for "
                f"{cosmo.__class__.__name__}"
            )

    def test_high_redshift(self):
        """Test distance calculations at high redshift."""
        redshift = 10.0

        lum_dist = get_luminosity_distance(Planck18, redshift)
        ang_dist = get_angular_diameter_distance(Planck18, redshift)

        # At high redshift, luminosity distance should be much larger than
        # angular diameter distance
        assert lum_dist.value > ang_dist.value, (
            "At high z, luminosity distance should exceed angular diameter"
            " distance"
        )

        # Both should be positive and reasonable values
        assert lum_dist.value > 0, "Luminosity distance should be positive"
        assert ang_dist.value > 0, (
            "Angular diameter distance should be positive"
        )
        assert lum_dist.value < 1e6, (
            "Luminosity distance should be reasonable (< 1 Gpc)"
        )

    def test_cache_miss_does_not_pin_caller(self):
        """A cache miss must not leave cycles holding the caller's locals.

        Reconstructing an astropy cosmology leaves reference cycles that hold
        the calling frames alive, which in the Pipeline kept whole galaxies
        resident until the garbage collector ran.
        """

        class Payload:
            pass

        # Built out here, since constructing one pins the constructing frame
        cosmo = FlatLambdaCDM(H0=71, Om0=0.29)

        def caller(redshift):
            payload = Payload()  # noqa: F841 (held in this frame's locals)
            get_luminosity_distance(cosmo, redshift)
            get_angular_diameter_distance(cosmo, redshift)
            return weakref.ref(payload)

        gc.collect()
        gc.disable()
        try:
            ref = caller(3.14159)
            assert ref() is None, "A distance cache miss pinned the caller"
        finally:
            gc.enable()

    def test_array_redshift_matches_scalar(self):
        """Test an array of redshifts against one scalar call per element.

        The array is large enough to be interpolated on the redshift grid, is
        unsorted, and includes the two ends of its range. Both a flat
        cosmology and one with massive neutrinos are tested.
        """
        # An unsorted array spanning a wide range, with more elements than
        # the interpolation grid has nodes
        rng = np.random.default_rng(42)
        redshifts = rng.uniform(1e-4, 12.0, 6000)
        redshifts[10] = redshifts.min() / 2
        redshifts[20] = 15.0

        # The elements to compare with scalar calls: the two ends and a
        # sample of the rest
        inds = np.concatenate(
            (
                [np.argmin(redshifts), np.argmax(redshifts)],
                np.arange(0, redshifts.size, 40),
            )
        )

        for cosmo in (FlatLambdaCDM(H0=70, Om0=0.3), Planck18):
            for func in (
                get_luminosity_distance,
                get_angular_diameter_distance,
            ):
                result = func(cosmo, redshifts)

                # We should get an array of distances in Mpc
                assert isinstance(result, unyt_array), (
                    f"Expected unyt_array but got {type(result)}"
                )
                assert result.units == Mpc, (
                    f"Expected Mpc units but got {result.units}"
                )
                assert result.shape == redshifts.shape, (
                    f"Expected shape {redshifts.shape} but got {result.shape}"
                )

                # Each element should match its scalar call
                expected = np.array(
                    [func(cosmo, float(z)).value for z in redshifts[inds]]
                )
                assert np.allclose(
                    result.value[inds], expected, rtol=1e-6, atol=0
                ), (
                    f"{func.__name__} with an array differs from the scalar "
                    f"calls for {cosmo.name}"
                )

    def test_array_redshift_small_array(self):
        """Test an array too small to be worth interpolating.

        These are computed directly, so agree with the scalar calls to
        rounding. Also tests a list, a 2D array, single precision and a
        redshift of zero.
        """
        redshifts = [[3.0, 0.0, 1.5], [0.1, 7.0, 1.5]]

        for func in (get_luminosity_distance, get_angular_diameter_distance):
            for zs in (redshifts, np.array(redshifts, dtype=np.float32)):
                result = func(Planck18, zs)

                # The shape should be preserved
                assert result.shape == (2, 3), (
                    f"Expected shape (2, 3) but got {result.shape}"
                )
                assert result.units == Mpc, (
                    f"Expected Mpc units but got {result.units}"
                )

                # Each element should match its scalar call (made in double
                # precision, as the array is computed)
                expected = np.array(
                    [
                        [func(Planck18, float(z)).value for z in row]
                        for row in zs
                    ]
                )
                assert np.allclose(
                    result.value, expected, rtol=1e-12, atol=0
                ), f"{func.__name__} with a small array differs from scalar"

    def test_array_redshift_equal_values_and_zero(self):
        """Test arrays of equal redshifts and a large array holding zero."""
        for func in (get_luminosity_distance, get_angular_diameter_distance):
            # An array of equal redshifts should all match the scalar call
            result = func(Planck18, np.full(5000, 2.5))
            expected = func(Planck18, 2.5).value
            assert np.allclose(result.value, expected, rtol=1e-6, atol=0), (
                f"{func.__name__} with equal redshifts differs from scalar"
            )

            # A large array starting at zero puts a grid node at z = 0
            redshifts = np.linspace(0.0, 6.0, 8000)
            result = func(Planck18, redshifts)
            assert result.value[0] == 0.0, (
                f"Expected no distance at z=0 but got {result.value[0]}"
            )
            assert np.all(np.isfinite(result.value)), (
                f"{func.__name__} gave non-finite distances"
            )
            expected = np.array(
                [func(Planck18, float(z)).value for z in redshifts[::200]]
            )
            assert np.allclose(
                result.value[::200], expected, rtol=1e-6, atol=0
            ), f"{func.__name__} from z=0 differs from the scalar calls"

    def test_scalar_redshift_unchanged_by_array_support(self):
        """Test scalar calls are bit-identical and still use the cache.

        Also tests that an array call leaves the scalar caches alone.
        """
        cosmo = FlatLambdaCDM(H0=69, Om0=0.31, Tcmb0=2.725)
        redshift = 2.71828

        for func, cached, exact in (
            (
                get_luminosity_distance,
                _cached_luminosity_distance,
                cosmo.luminosity_distance,
            ),
            (
                get_angular_diameter_distance,
                _cached_angular_diameter_distance,
                cosmo.angular_diameter_distance,
            ),
        ):
            # The first call is a cache miss
            before = cached.cache_info()
            result = func(cosmo, redshift)
            after_first = cached.cache_info()
            assert after_first.misses == before.misses + 1, (
                "The first scalar call should miss the cache"
            )

            # A scalar result is exactly astropy's, as a quantity
            assert isinstance(result, unyt_quantity), (
                f"Expected unyt_quantity but got {type(result)}"
            )
            assert result.value == exact(redshift).to("Mpc").value, (
                "The scalar distance is not bit-identical to astropy's"
            )

            # The second call is a cache hit
            func(cosmo, redshift)
            after_second = cached.cache_info()
            assert after_second.hits == after_first.hits + 1, (
                "The second scalar call should hit the cache"
            )
            assert after_second.misses == after_first.misses, (
                "The second scalar call should not miss the cache"
            )

            # An array call doesn't touch the cache
            func(cosmo, np.array([redshift, 1.0]))
            assert cached.cache_info() == after_second, (
                "An array call should not use the scalar cache"
            )

    def test_array_redshift_grid_is_cached(self):
        """Test the interpolation grid is reused, extended and per cosmology.

        A call with redshifts inside the range of an earlier call must reuse
        that call's grid untouched, a wider range must extend it keeping the
        nodes it had, and another cosmology must get its own grid.
        """
        cosmo = FlatLambdaCDM(H0=68, Om0=0.32, Tcmb0=2.725)
        key = _get_cosmo_key(cosmo)
        rng = np.random.default_rng(7)

        # The first call builds the grid
        wide = rng.uniform(0.5, 4.0, 5000)
        lum_wide = get_luminosity_distance(cosmo, wide)
        first, grid_x, grid_dist = _distance_grids[key]

        # The grid must be read-only since it is shared
        assert not grid_x.flags.writeable and not grid_dist.flags.writeable, (
            "The cached grid should be read-only"
        )

        # The other distance, and a range inside the first, reuse the grid
        get_angular_diameter_distance(cosmo, wide)
        inside = rng.uniform(1.0, 3.0, 5000)
        lum_inside = get_luminosity_distance(cosmo, inside)
        assert _distance_grids[key][1] is grid_x, (
            "A call inside the cached range should reuse the grid"
        )
        assert _distance_grids[key][2] is grid_dist, (
            "A call inside the cached range should reuse the grid"
        )

        # Results from the reused grid are still right
        for zs, result in ((wide, lum_wide), (inside, lum_inside)):
            expected = cosmo.luminosity_distance(zs).value
            assert np.allclose(result.value, expected, rtol=1e-6, atol=0), (
                "Distances from the cached grid differ from astropy's"
            )

        # A wider range extends the grid at both ends, keeping the old nodes
        wider = rng.uniform(0.1, 6.0, 9000)
        lum_wider = get_luminosity_distance(cosmo, wider)
        new_first, new_x, new_dist = _distance_grids[key]
        offset = first - new_first
        assert offset > 0 and new_x.size > grid_x.size + offset, (
            "A wider range should extend the grid at both ends"
        )
        assert np.array_equal(
            new_dist[offset : offset + grid_dist.size], grid_dist
        ), "Extending the grid should keep the nodes it had"
        assert np.allclose(
            lum_wider.value,
            cosmo.luminosity_distance(wider).value,
            rtol=1e-6,
            atol=0,
        ), "Distances from the extended grid differ from astropy's"

        # A different cosmology gets its own grid and leaves this one alone
        other = FlatLambdaCDM(H0=72, Om0=0.28, Tcmb0=2.725)
        lum_other = get_luminosity_distance(other, inside)
        assert _distance_grids[_get_cosmo_key(other)][2] is not new_dist, (
            "A different cosmology should not reuse the grid"
        )
        assert _distance_grids[key][2] is new_dist, (
            "Another cosmology's call should not change this grid"
        )
        assert np.allclose(
            lum_other.value,
            other.luminosity_distance(inside).value,
            rtol=1e-6,
            atol=0,
        ), "Distances for the second cosmology differ from astropy's"

    def test_array_redshift_grid_is_thread_safe(self):
        """Test threads sharing and extending one cosmology's grid.

        Several threads call both array distance helpers at once on the same
        cosmology, some on the same range of redshifts and some on ranges
        that keep widening, so the cached grid is read while it is being
        extended. Every result must match astropy's, no thread may raise and
        the grid left behind must be whole and correct.
        """
        cosmo = FlatLambdaCDM(H0=67, Om0=0.33, Tcmb0=2.725)
        nthreads = 6
        nrounds = 8
        errors = []
        requested = []
        barrier = threading.Barrier(nthreads)

        def worker(ithread):
            """Call the array distance helpers on a sequence of ranges.

            Even threads repeat one range and odd threads widen theirs each
            round, at both ends.

            Args:
                ithread (int): The index of this thread.
            """
            try:
                rng = np.random.default_rng(ithread)

                # Start every thread at the same time
                barrier.wait()

                for iround in range(nrounds):
                    # Define this round's range of redshifts
                    if ithread % 2 == 0:
                        lo, hi = 1.0, 2.0
                    else:
                        lo = 1.0 / (1 + iround + ithread)
                        hi = 2.0 + 0.3 * iround + 0.1 * ithread
                    zs = rng.uniform(lo, hi, 4000)
                    requested.append((zs.min(), zs.max()))

                    # Both distances must match astropy's
                    for func, exact in (
                        (get_luminosity_distance, cosmo.luminosity_distance),
                        (
                            get_angular_diameter_distance,
                            cosmo.angular_diameter_distance,
                        ),
                    ):
                        result = func(cosmo, zs)

                        # Check a sample, to keep astropy's share of the
                        # time small
                        if not np.allclose(
                            result.value[::20],
                            exact(zs[::20]).value,
                            rtol=1e-6,
                            atol=0,
                        ):
                            errors.append(
                                f"Thread {ithread} round {iround}: "
                                f"{func.__name__} differs from astropy"
                            )
            except Exception as e:  # noqa: BLE001 (reported by the test)
                errors.append(f"Thread {ithread} raised {e!r}")

        # Switch between threads as often as possible to provoke any race
        # (this matters when the GIL is enabled)
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [
                threading.Thread(target=worker, args=(i,))
                for i in range(nthreads)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(interval)

        assert len(errors) == 0, "\n".join(errors)

        # The grid left behind must be whole: every node in its place with
        # the right value
        first, grid_x, grid_dist = _distance_grids[_get_cosmo_key(cosmo)]
        assert grid_x.size == grid_dist.size, (
            "The grid's nodes and values have different sizes"
        )
        assert np.array_equal(
            grid_x,
            np.arange(first, first + grid_x.size) * _DISTANCE_GRID_STEP,
        ), "The grid's nodes are not where they should be"
        grid_z = np.expm1(grid_x)
        assert np.allclose(
            grid_dist * grid_z,
            cosmo.comoving_transverse_distance(grid_z).value,
            rtol=1e-12,
            atol=0,
        ), "The grid's values are wrong"

        # And it must cover every redshift any thread asked for, none of the
        # nodes a thread added may have been lost
        assert grid_z[0] <= min(lo for lo, _ in requested), (
            "The grid doesn't reach the lowest redshift requested"
        )
        assert grid_z[-1] >= max(hi for _, hi in requested), (
            "The grid doesn't reach the highest redshift requested"
        )
