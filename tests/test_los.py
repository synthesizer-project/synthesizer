"""Test the LOS column density calculations."""

import numpy as np
import pytest
from synthesizer.extensions.timers import (
    get_operation_names,
    get_operation_timings,
    reset_timings,
)
from unyt import Mpc, Msun, Myr, pc, unyt_array

from synthesizer import check_atomic_timing
from synthesizer.exceptions import InconsistentArguments
from synthesizer.imaging.image import Image
from synthesizer.kernel_functions import Kernel
from synthesizer.particle import Galaxy, Gas, Stars
from synthesizer.units import unyt_to_ndview


@pytest.fixture
def one_star():
    """Single star at z=1 Mpc, zero xy."""
    star = Stars(
        initial_masses=np.array([1.0]) * Msun,
        ages=np.array([1.0]) * Myr,
        metallicities=np.array([0.02]),
        redshift=0.0,
        tau_v=np.array([0.0]),
        coordinates=np.array([[0.0, 0.0, 1.0]]) * Mpc,
    )
    star.smoothing_lengths = np.array([1.0]) * Mpc
    return star


@pytest.fixture
def one_gas_front():
    """Single gas in front of star."""
    return Gas(
        masses=np.array([1e6]) * Msun,
        metallicities=np.array([0.01]),
        redshift=0.0,
        coordinates=np.array([[0.0, 0.0, 0.0]]) * Mpc,
        dust_to_metal_ratio=1.0,
        smoothing_lengths=np.array([1.0]) * Mpc,
    )


@pytest.fixture
def one_gas_behind():
    """Single gas behind star: z=2 Mpc."""
    return Gas(
        masses=np.array([1e6]) * Msun,
        metallicities=np.array([0.01]),
        redshift=0.0,
        coordinates=np.array([[0.0, 0.0, 2.0]]) * Mpc,
        dust_to_metal_ratio=1.0,
        smoothing_lengths=np.array([1.0]) * Mpc,
    )


class TestLOSColumnDensity:
    """Test the line of sight column density calculations."""

    _UNIFORM_W0 = 1.0 / ((4.0 / 3.0) * np.pi)
    _UNIFORM_PROJECTED_CENTRE = 3.0 / (2.0 * np.pi)

    @staticmethod
    def _kernel(name="uniform", binsize=32, **kwargs):
        """Construct a Kernel instance for LOS tests."""
        return Kernel(name=name, binsize=binsize, **kwargs)

    @staticmethod
    def _evaluate_kernel_direct(kernel_name, r):
        """Evaluate a kernel directly without using lookup tables."""
        r = np.asarray(r)
        values = np.zeros_like(r, dtype=np.float64)

        if kernel_name == "uniform":
            values[r < 1.0] = 1.0 / ((4.0 / 3.0) * np.pi)
            return values

        if kernel_name == "sph_anarchy":
            mask = r <= 1.0
            rm = 1.0 - r[mask]
            values[mask] = (
                (21.0 / (2.0 * np.pi)) * rm**4 * (1.0 + 4.0 * r[mask])
            )
            return values

        if kernel_name == "gadget_2":
            inner = r < 0.5
            outer = (r >= 0.5) & (r < 1.0)
            values[inner] = (8.0 / np.pi) * (
                1.0 - 6.0 * r[inner] ** 2 + 6.0 * r[inner] ** 3
            )
            values[outer] = (16.0 / np.pi) * (1.0 - r[outer]) ** 3
            return values

        if kernel_name == "cubic":
            inner = r < 0.5
            outer = (r >= 0.5) & (r < 1.0)
            values[inner] = (
                2.546479089470
                + 15.278874536822 * (r[inner] - 1.0) * r[inner] ** 2
            )
            values[outer] = 5.092958178941 * (1.0 - r[outer]) ** 3
            return values

        if kernel_name == "quintic":
            inner = r < 0.333333333
            middle = (r >= 0.333333333) & (r < 0.666666667)
            outer = (r >= 0.666666667) & (r < 1.0)
            values[inner] = 27.0 * (
                6.4457752 * r[inner] ** 4 * (1.0 - r[inner])
                - 1.4323945 * r[inner] ** 2
                + 0.17507044
            )
            values[middle] = 27.0 * (
                3.2228876 * r[middle] ** 4 * (r[middle] - 3.0)
                + 10.7429587 * r[middle] ** 3
                - 5.01338071 * r[middle] ** 2
                + 0.5968310366 * r[middle]
                + 0.1352817016
            )
            values[outer] = (
                27.0
                * 0.64457752
                * (
                    -(r[outer] ** 5)
                    + 5.0 * r[outer] ** 4
                    - 10.0 * r[outer] ** 3
                    + 10.0 * r[outer] ** 2
                    - 5.0 * r[outer]
                    + 1.0
                )
            )
            return values

        raise ValueError(f"Unsupported kernel {kernel_name}")

    @staticmethod
    def _make_star(z=1.0, smoothing_length=1.0):
        """Create a single star particle for LOS tests."""
        star = Stars(
            initial_masses=np.array([1.0]) * Msun,
            ages=np.array([1.0]) * Myr,
            metallicities=np.array([0.02]),
            redshift=0.0,
            tau_v=np.array([0.0]),
            coordinates=np.array([[0.0, 0.0, z]]) * Mpc,
        )
        star.smoothing_lengths = np.array([smoothing_length]) * Mpc
        return star

    @staticmethod
    def _make_gas(z=0.0, smoothing_length=1.0):
        """Create a single gas particle for LOS tests."""
        return Gas(
            masses=np.array([1e6]) * Msun,
            metallicities=np.array([0.01]),
            redshift=0.0,
            coordinates=np.array([[0.0, 0.0, z]]) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([smoothing_length]) * Mpc,
        )

    @classmethod
    def _uniform_overlap_reference(
        cls,
        star_position,
        star_smoothing_length,
        gas_position,
        gas_smoothing_length,
        gas_dust_mass,
        nsample=90,
    ):
        """Compute a high-resolution reference for the uniform kernel."""
        mids = np.linspace(-1.0 + 1.0 / nsample, 1.0 - 1.0 / nsample, nsample)
        qx, qy, qz = np.meshgrid(mids, mids, mids, indexing="ij")
        mask = qx * qx + qy * qy + qz * qz < 1.0

        qx = qx[mask]
        qy = qy[mask]
        qz = qz[mask]

        x = star_position[0] + star_smoothing_length * qx
        y = star_position[1] + star_smoothing_length * qy
        z = star_position[2] + star_smoothing_length * qz

        dx = gas_position[0] - x
        dy = gas_position[1] - y
        projected_q2 = (dx * dx + dy * dy) / (gas_smoothing_length**2)
        inside = projected_q2 < 1.0

        values = np.zeros_like(x)
        if np.any(inside):
            z_extent = np.sqrt(1.0 - projected_q2[inside])
            z_upper = (z[inside] - gas_position[2]) / gas_smoothing_length
            upper = np.minimum(z_extent, z_upper)
            foreground_length = np.maximum(0.0, upper + z_extent)
            values[inside] = (
                gas_dust_mass
                / (gas_smoothing_length**2)
                * cls._UNIFORM_W0
                * foreground_length
            )

        return values.mean()

    @classmethod
    def _direct_overlap_reference(
        cls,
        kernel_name,
        star_position,
        star_smoothing_length,
        gas_position,
        gas_smoothing_length,
        gas_dust_mass,
        nsample=18,
        nz=1025,
    ):
        """Compute a direct numerical overlap reference."""
        mids = np.linspace(-1.0 + 1.0 / nsample, 1.0 - 1.0 / nsample, nsample)
        qx, qy, qz = np.meshgrid(mids, mids, mids, indexing="ij")
        qr = np.sqrt(qx * qx + qy * qy + qz * qz)
        mask = qr < 1.0

        qx = qx[mask]
        qy = qy[mask]
        qz = qz[mask]
        qr = qr[mask]

        weights = cls._evaluate_kernel_direct(kernel_name, qr)

        x = star_position[0] + star_smoothing_length * qx
        y = star_position[1] + star_smoothing_length * qy
        z = star_position[2] + star_smoothing_length * qz

        dx = gas_position[0] - x
        dy = gas_position[1] - y
        projected_q = np.sqrt(dx * dx + dy * dy) / gas_smoothing_length

        values = np.zeros_like(weights)
        inside = projected_q < 1.0
        if np.any(inside):
            zeta = np.linspace(-1.0, 1.0, nz)
            radius = np.sqrt(
                projected_q[inside, None] ** 2 + zeta[None, :] ** 2
            )
            integrand = cls._evaluate_kernel_direct(kernel_name, radius)
            z_upper = (z[inside] - gas_position[2]) / gas_smoothing_length
            integrand = np.where(
                zeta[None, :] <= z_upper[:, None], integrand, 0.0
            )
            values[inside] = (
                gas_dust_mass
                / (gas_smoothing_length**2)
                * np.trapezoid(integrand, zeta, axis=1)
            )

        return np.sum(weights * values) / np.sum(weights)

    def _assert_uniform_overlap_matches_reference(
        self,
        star_position,
        gas_position,
        star_smoothing_length=1.0,
        gas_smoothing_length=1.0,
        rtol=7e-3,
        expect_non_zero=True,
    ):
        """Assert the smoothed LOS result matches an independent reference."""
        star = self._make_star(
            z=star_position[2],
            smoothing_length=star_smoothing_length,
        )
        star.coordinates = np.array([star_position]) * Mpc

        gas = self._make_gas(
            z=gas_position[2],
            smoothing_length=gas_smoothing_length,
        )
        gas.coordinates = np.array([gas_position]) * Mpc

        galaxy = Galaxy(
            stars=star,
            gas=gas,
            redshift=0.0,
            centre=None,
        )
        kernel = Kernel(name="uniform", binsize=128)

        measured = galaxy.stars.get_los_column_density(
            galaxy.gas,
            "dust_masses",
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )[0]
        reference = self._uniform_overlap_reference(
            np.array(star_position),
            star_smoothing_length,
            np.array(gas_position),
            gas_smoothing_length,
            gas.dust_masses[0].value,
        )

        if expect_non_zero:
            assert measured > 0.0
            assert reference > 0.0
        else:
            assert np.isclose(measured, 0.0)
            assert np.isclose(reference, 0.0)

        assert np.isclose(measured, reference, rtol=rtol, atol=0.0), (
            f"Expected {reference:.8e}, got {measured:.8e} for star "
            f"at {star_position} and gas at {gas_position}."
        )

    def _assert_direct_overlap_matches_reference(
        self,
        kernel_name,
        star_position,
        gas_position,
        star_smoothing_length=1.0,
        gas_smoothing_length=1.0,
        rtol=2e-2,
    ):
        """Assert the smoothed overlap matches a direct numerical reference."""
        star = self._make_star(
            z=star_position[2],
            smoothing_length=star_smoothing_length,
        )
        star.coordinates = np.array([star_position]) * Mpc

        gas = self._make_gas(
            z=gas_position[2],
            smoothing_length=gas_smoothing_length,
        )
        gas.coordinates = np.array([gas_position]) * Mpc

        measured = star.get_los_column_density(
            gas,
            "dust_masses",
            kernel=Kernel(name=kernel_name, binsize=128),
            as_points=False,
            force_loop=1,
            min_count=10,
        )[0]
        reference = self._direct_overlap_reference(
            kernel_name,
            np.array(star_position),
            star_smoothing_length,
            np.array(gas_position),
            gas_smoothing_length,
            gas.dust_masses[0].value,
        )

        assert measured > 0.0
        assert reference > 0.0
        assert np.isclose(measured, reference, rtol=rtol, atol=0.0), (
            f"Expected {reference:.8e}, got {measured:.8e} for kernel "
            f"{kernel_name}, star at {star_position}, and gas at "
            f"{gas_position}."
        )

    def test_column_density_in_front(self, one_star, one_gas_front):
        """Test Gas particle in front column density and tau_v."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )
        kernel = self._kernel()
        tau = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            force_loop=1,
            min_count=10,
        )
        expected = np.array(
            [2.0 * 1e4 * self._UNIFORM_PROJECTED_CENTRE / 1e12]
        )
        assert np.allclose(tau, expected)
        assert np.allclose(one_star.tau_v, expected)

    def test_column_density_returns_units_and_stores_attr(
        self, one_star, one_gas_front
    ):
        """LOS column density keeps the correct surface-density units."""
        col_den = one_star.get_los_column_density(
            one_gas_front,
            "masses",
            self._kernel(),
            column_density_attr="sigmalos_mass",
            force_loop=1,
            min_count=10,
        )

        expected_units = (
            one_gas_front.masses.units / one_gas_front.coordinates.units**2
        )

        assert isinstance(col_den, unyt_array)
        assert col_den.units == expected_units
        assert one_star.sigmalos_mass.units == expected_units
        assert col_den is one_star.sigmalos_mass

    @pytest.mark.parametrize(
        "as_points", [True, False], ids=["point", "smooth"]
    )
    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    def test_multiple_column_densities_match_scalar_calls(
        self, one_star, one_gas_front, as_points, force_loop
    ):
        """Multiple properties share one traversal without changing values."""
        one_gas_front.mass_lengths = one_gas_front.masses * Mpc
        kernel = self._kernel()
        kwargs = {
            "as_points": as_points,
            "force_loop": force_loop,
            "min_count": 1,
        }

        expected_mass = one_star.get_los_column_density(
            one_gas_front, "masses", kernel, **kwargs
        )
        expected_mass_length = one_star.get_los_column_density(
            one_gas_front, "mass_lengths", kernel, **kwargs
        )
        measured = one_star.get_los_column_density(
            one_gas_front,
            ["masses", "mass_lengths"],
            kernel,
            column_density_attr=["sigmalos_mass", "sigmalos_mass_length"],
            **kwargs,
        )

        assert isinstance(measured, tuple)
        assert len(measured) == 2
        assert measured[0].units == expected_mass.units
        assert measured[1].units == expected_mass_length.units
        np.testing.assert_allclose(measured[0], expected_mass)
        np.testing.assert_allclose(measured[1], expected_mass_length)
        assert one_star.sigmalos_mass is measured[0]
        assert one_star.sigmalos_mass_length is measured[1]

    def test_multiple_column_density_attrs_must_match(
        self, one_star, one_gas_front
    ):
        """Multiple properties require matching output names."""
        with pytest.raises(InconsistentArguments, match="must match"):
            one_star.get_los_column_density(
                one_gas_front,
                ["masses", "dust_masses"],
                self._kernel(),
                column_density_attr="sigmalos",
            )

        with pytest.raises(InconsistentArguments, match="at least one"):
            one_star.get_los_column_density(
                one_gas_front,
                [],
                self._kernel(),
            )

    def test_multiple_column_densities_empty_source(self, one_star):
        """Empty sources return one unitful result per property."""
        empty_gas = Gas(
            masses=np.array([]) * Msun,
            metallicities=np.array([]),
            redshift=0.0,
            coordinates=np.empty((0, 3)) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([]) * Mpc,
        )

        results = one_star.get_los_column_density(
            empty_gas,
            ["masses", "dust_masses"],
            self._kernel(),
        )

        assert len(results) == 2
        for result in results:
            assert result.shape == (one_star.nparticles,)
            assert np.all(result == 0.0)
            assert hasattr(result, "units")

    @pytest.mark.skipif(
        not check_atomic_timing(),
        reason="LOS phase timings require an ATOMIC_TIMING build.",
    )
    @pytest.mark.parametrize(
        "as_points", [True, False], ids=["point", "smooth"]
    )
    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    def test_column_density_phase_timers(
        self, one_star, one_gas_front, as_points, force_loop
    ):
        """LOS calls expose one balanced entry for each executed phase."""
        reset_timings()
        one_star.get_los_column_density(
            one_gas_front,
            ["masses", "dust_masses"],
            self._kernel(),
            as_points=as_points,
            force_loop=force_loop,
            min_count=1,
        )

        mode = "point" if as_points else "smoothed"
        path = "loop" if force_loop else "tree_query"
        expected = {
            "Particles.get_los_column_density.prepare_inputs": "Python",
            "Particles.get_los_column_density.compute": "Python",
            "Particles.get_los_column_density.attach_units": "Python",
            f"column_density.{mode}.{path}": "C",
            f"column_density.{mode}.pack_output": "C",
        }
        if not force_loop:
            expected[f"column_density.{mode}.tree_cleanup"] = "C"
            expected["construct_cell_tree"] = "C"

        names = set(get_operation_names())
        assert expected.keys() <= names
        for operation, source in expected.items():
            _, count, measured_source = get_operation_timings(operation)
            assert count == 1
            assert measured_source == source

    def test_column_density_zero_particle_returns_unitful_array(
        self, one_gas_front
    ):
        """Zero-particle LOS returns still carry the right units."""
        empty_stars = Stars(
            initial_masses=np.array([]) * Msun,
            ages=np.array([]) * Myr,
            metallicities=np.array([]),
            redshift=0.0,
            tau_v=np.array([]),
            coordinates=np.empty((0, 3)) * Mpc,
            smoothing_lengths=np.array([]) * Mpc,
        )

        col_den = empty_stars.get_los_column_density(
            one_gas_front,
            "masses",
            self._kernel(),
            column_density_attr="sigmalos_mass",
            force_loop=1,
            min_count=10,
        )

        expected_units = (
            one_gas_front.masses.units / one_gas_front.coordinates.units**2
        )

        assert isinstance(col_den, unyt_array)
        assert col_den.units == expected_units
        assert col_den.size == 0
        assert empty_stars.sigmalos_mass.units == expected_units

    def test_column_density_zero_particle_mask_returns_masked_shape(
        self, one_gas_front
    ):
        """Zero-particle early returns respect the masked output shape."""
        empty_stars = Stars(
            initial_masses=np.array([]) * Msun,
            ages=np.array([]) * Myr,
            metallicities=np.array([]),
            redshift=0.0,
            tau_v=np.array([]),
            coordinates=np.empty((0, 3)) * Mpc,
            smoothing_lengths=np.array([]) * Mpc,
        )

        col_den = empty_stars.get_los_column_density(
            one_gas_front,
            "masses",
            self._kernel(),
            mask=np.array([], dtype=bool),
            column_density_attr="sigmalos_mass",
            force_loop=1,
            min_count=10,
        )

        assert col_den.shape == (0,)
        assert empty_stars.sigmalos_mass.shape == (0,)

    def test_column_density_empty_source_returns_unitful_array(self, one_star):
        """Empty source particles still yield a unitful zero array."""
        empty_gas = Gas(
            masses=np.array([]) * Msun,
            metallicities=np.array([]),
            redshift=0.0,
            coordinates=np.empty((0, 3)) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([]) * Mpc,
        )

        col_den = one_star.get_los_column_density(
            empty_gas,
            "masses",
            self._kernel(),
            column_density_attr="sigmalos_mass",
            force_loop=1,
            min_count=10,
        )

        expected_units = (
            empty_gas.masses.units / empty_gas.coordinates.units**2
        )

        assert isinstance(col_den, unyt_array)
        assert col_den.units == expected_units
        assert np.allclose(col_den.value, np.zeros(one_star.nparticles))
        assert one_star.sigmalos_mass.units == expected_units

    def test_column_density_empty_source_mask_returns_masked_shape(
        self, one_star
    ):
        """Empty source early returns match the number of masked targets."""
        empty_gas = Gas(
            masses=np.array([]) * Msun,
            metallicities=np.array([]),
            redshift=0.0,
            coordinates=np.empty((0, 3)) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([]) * Mpc,
        )
        mask = np.array([True])

        col_den = one_star.get_los_column_density(
            empty_gas,
            "masses",
            self._kernel(),
            mask=mask,
            column_density_attr="sigmalos_mass",
            force_loop=1,
            min_count=10,
        )

        assert col_den.shape == (mask.sum(),)
        assert one_star.sigmalos_mass.shape == (mask.sum(),)

    def test_column_density_missing_attr_raises_consistent_error(
        self, one_star
    ):
        """Missing density attributes should raise the LOS validation error."""
        bad_gas = Gas(
            masses=np.array([1e6]) * Msun,
            metallicities=np.array([0.01]),
            redshift=0.0,
            coordinates=np.array([[0.0, 0.0, 0.0]]) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([1.0]) * Mpc,
        )
        bad_gas.masses = None

        with pytest.raises(InconsistentArguments):
            one_star.get_los_column_density(
                bad_gas,
                "masses",
                self._kernel(),
                force_loop=1,
                min_count=10,
            )

    def test_column_density_unitless_attr_raises_consistent_error(
        self, one_star
    ):
        """Unitless density attributes should fail before unit access."""
        bad_gas = Gas(
            masses=np.array([1e6]) * Msun,
            metallicities=np.array([0.01]),
            redshift=0.0,
            coordinates=np.array([[0.0, 0.0, 0.0]]) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([1.0]) * Mpc,
        )
        bad_gas.unitless_density = np.array([1.0])

        with pytest.raises(InconsistentArguments, match="unitless_density"):
            one_star.get_los_column_density(
                bad_gas,
                "unitless_density",
                self._kernel(),
                force_loop=1,
                min_count=10,
            )

    def test_tau_v_unit_conversion_uses_surface_density_units(
        self, one_star, one_gas_front
    ):
        """Tau_v conversion uses unit conversion rather than raw relabeling."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )

        los_dustsds = one_star.get_los_column_density(
            one_gas_front,
            "dust_masses",
            self._kernel(),
            force_loop=1,
            min_count=10,
        )

        expected_units = (
            one_gas_front.dust_masses.units
            / one_gas_front.coordinates.units**2
        )

        assert los_dustsds.units == expected_units
        assert np.allclose(
            unyt_to_ndview(los_dustsds.copy(), Msun / pc**2),
            [1e-8 * self._UNIFORM_PROJECTED_CENTRE],
        )

        tau = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=self._kernel(),
            force_loop=1,
            min_count=10,
        )

        assert np.allclose(
            tau,
            np.array([2e-8 * self._UNIFORM_PROJECTED_CENTRE]),
        )
        assert not hasattr(tau, "units")
        assert not hasattr(one_star.tau_v, "units")

    def test_column_density_behind_zero(self, one_star, one_gas_behind):
        """Test Gas particle behind column density."""
        gal = Galaxy(
            stars=one_star, gas=one_gas_behind, redshift=0.0, centre=None
        )
        tau = gal.get_stellar_los_tau_v(
            kappa=5.0,
            kernel=self._kernel(),
            force_loop=1,
            min_count=10,
        )
        assert np.allclose(tau, 0.0)
        assert np.allclose(one_star.tau_v, 0.0)

    def test_column_density_as_points_default(self, one_star, one_gas_front):
        """Test the default point-particle LOS path remains unchanged."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )
        kernel = self._kernel()

        tau_default = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            force_loop=1,
            min_count=10,
        )
        tau_explicit = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=True,
            force_loop=1,
            min_count=10,
        )

        assert np.allclose(tau_default, tau_explicit)

    def test_column_density_point_los_requires_kernel_object(
        self, one_star, one_gas_front
    ):
        """Point LOS should reject raw projected-kernel arrays."""
        with pytest.raises(InconsistentArguments, match="Kernel instance"):
            one_star.get_los_column_density(
                one_gas_front,
                "dust_masses",
                np.array([1.0]),
                force_loop=1,
                min_count=10,
            )

    def test_column_density_smoothed_input_changes_result(
        self, one_star, one_gas_front
    ):
        """Test the smoothed-input LOS path differs from point-particle LOS."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )
        kernel = Kernel(name="uniform", binsize=32)

        tau_points = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=True,
            force_loop=1,
            min_count=10,
        )
        tau_smoothed = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )

        assert np.all(np.isfinite(tau_smoothed))
        assert np.all(tau_smoothed > 0.0)
        assert not np.allclose(tau_points, tau_smoothed, rtol=1e-3, atol=0.0)

    def test_column_density_accepts_kernel_object(
        self, one_star, one_gas_front
    ):
        """Test the point-particle LOS path accepts Kernel instances."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )
        kernel = Kernel(name="uniform", binsize=8)

        tau_default = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            force_loop=1,
            min_count=10,
        )
        tau_explicit = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=True,
            force_loop=1,
            min_count=10,
        )

        assert np.allclose(tau_default, tau_explicit)

    def test_column_density_smoothed_input_requires_smoothing_lengths(
        self, one_gas_front
    ):
        """Test smoothed-input LOS requires input smoothing lengths."""
        star = Stars(
            initial_masses=np.array([1.0]) * Msun,
            ages=np.array([1.0]) * Myr,
            metallicities=np.array([0.02]),
            redshift=0.0,
            tau_v=np.array([0.0]),
            coordinates=np.array([[0.0, 0.0, 1.0]]) * Mpc,
        )
        gal = Galaxy(
            stars=star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )

        with pytest.raises(InconsistentArguments):
            gal.get_stellar_los_tau_v(
                kappa=2.0,
                kernel=Kernel(name="uniform", binsize=8),
                as_points=False,
                force_loop=1,
                min_count=10,
            )

    def test_column_density_smoothed_input_requires_kernel_object(
        self, one_star, one_gas_front
    ):
        """Test smoothed-input LOS requires a kernel object."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )

        with pytest.raises(InconsistentArguments):
            gal.get_stellar_los_tau_v(
                kappa=2.0,
                kernel=np.array([1.0]),
                as_points=False,
                force_loop=1,
                min_count=10,
            )

    def test_column_density_smoothed_input_front_non_zero(
        self, one_star, one_gas_front
    ):
        """Test the staged smoothed-input LOS path gives a finite result."""
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )

        tau = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=Kernel(name="uniform", binsize=32),
            as_points=False,
            force_loop=1,
            min_count=10,
        )

        assert np.all(np.isfinite(tau))
        assert np.all(tau > 0.0)

    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    @pytest.mark.parametrize("threshold", [1.0, 0.5])
    def test_truncated_point_los_conserves_mass(self, force_loop, threshold):
        """Test a truncated kernel still holds all of a particle's mass.

        A grid of stars far behind a single gas particle should, summed over
        their cells, recover the gas mass whether or not the kernel is
        truncated (the truncation is renormalised).

        Args:
            force_loop (int):
                Whether to force the loop rather than the tree.
            threshold (float):
                The truncation radius as a fraction of the support radius.
        """
        # Put a grid of stars (cell centres) far behind the gas particle,
        # covering the whole support
        ncell, half = 100, 1.0
        edges = np.linspace(-half, half, ncell + 1)
        centres = 0.5 * (edges[1:] + edges[:-1])
        xx, yy = np.meshgrid(centres, centres, indexing="ij")
        coords = np.column_stack(
            [xx.ravel(), yy.ravel(), np.full(xx.size, 10.0)]
        )
        nstars = coords.shape[0]
        stars = Stars(
            initial_masses=unyt_array(np.ones(nstars), "Msun"),
            ages=unyt_array(np.full(nstars, 10.0), "Myr"),
            metallicities=np.full(nstars, 0.01),
            redshift=0.0,
            coordinates=unyt_array(coords, "Mpc"),
        )

        # A single gas particle with a 1 Mpc support radius
        gas = Gas(
            masses=unyt_array([1e6], "Msun"),
            metallicities=np.array([0.01]),
            redshift=0.0,
            coordinates=unyt_array(np.zeros((1, 3)), "Mpc"),
            smoothing_lengths=unyt_array([1.0], "Mpc"),
            dust_to_metal_ratio=0.3,
        )

        # Get the columns and integrate them over the cells
        col = stars.get_los_column_density(
            gas,
            "masses",
            Kernel(name="cubic", binsize=2000),
            threshold=threshold,
            force_loop=force_loop,
            min_count=1,
        )
        cell_area = (edges[1] - edges[0]) ** 2
        total = np.sum(col.value) * cell_area

        # The mass should be conserved and nothing beyond the cut
        b = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2)
        assert np.all(col.value[b >= threshold] == 0.0)
        np.testing.assert_allclose(total, 1e6, rtol=1e-2)

    def test_truncated_point_los_matches_imaging(self):
        """Test LOS truncation matches imaging's kernel_threshold truncation.

        A star far behind a gas particle should see the same surface density
        as the smoothed image of that gas particle at the star's position,
        both truncated at the same fraction of the support and renormalised.
        """
        # One gas particle at the origin with a 1 Mpc support radius
        kernel = Kernel(name="cubic", binsize=2000)
        thresh = 0.5
        gas = Gas(
            masses=unyt_array([1e6], "Msun"),
            metallicities=np.array([0.01]),
            redshift=0.0,
            coordinates=unyt_array(np.zeros((1, 3)), "Mpc"),
            smoothing_lengths=unyt_array([1.0], "Mpc"),
            dust_to_metal_ratio=0.3,
        )

        # Image it with the same truncation
        res, fov = 0.01, 2.5
        img = Image(resolution=res * Mpc, fov=fov * Mpc)
        img.generate_img_smoothed(
            unyt_array([1e6], "Msun"),
            coordinates=unyt_array(np.zeros((1, 3)), "Mpc"),
            smoothing_lengths=unyt_array([1.0], "Mpc"),
            kernel=kernel,
            kernel_threshold=thresh,
        )

        # Put stars far behind at the centres of a few pixels inside the cut
        ipix = np.array([135, 145, 155])
        jpix = 125
        x = -fov / 2 + (ipix + 0.5) * res
        y = -fov / 2 + (jpix + 0.5) * res
        coords = np.column_stack(
            [x, np.full(x.size, y), np.full(x.size, 10.0)]
        )
        stars = Stars(
            initial_masses=unyt_array(np.ones(x.size), "Msun"),
            ages=unyt_array(np.full(x.size, 10.0), "Myr"),
            metallicities=np.full(x.size, 0.01),
            redshift=0.0,
            coordinates=unyt_array(coords, "Mpc"),
        )
        col = stars.get_los_column_density(
            gas, "masses", kernel, threshold=thresh, force_loop=1
        )

        # The image's surface density should match the LOS column
        np.testing.assert_allclose(
            img.arr[ipix, jpix] / res**2, col.value, rtol=1e-2
        )

    def test_column_density_smoothed_input_rejects_truncation(
        self, one_star, one_gas_front
    ):
        """Test smoothed-input LOS refuses a truncated kernel.

        The overlap table is built for the full kernel, so only threshold=1
        is supported on this path.

        Args:
            one_star (Stars):
                A single star.
            one_gas_front (Gas):
                A single gas particle in front of the star.
        """
        gal = Galaxy(
            stars=one_star,
            gas=one_gas_front,
            redshift=0.0,
            centre=None,
        )

        # The full kernel is fine
        tau_full = gal.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=Kernel(name="uniform", binsize=32),
            as_points=False,
            threshold=1.0,
            force_loop=1,
            min_count=10,
        )
        assert np.all(np.isfinite(tau_full))

        # A truncated kernel should be refused
        with pytest.raises(InconsistentArguments):
            gal.get_stellar_los_tau_v(
                kappa=2.0,
                kernel=Kernel(name="uniform", binsize=32),
                as_points=False,
                threshold=0.5,
                force_loop=1,
                min_count=10,
            )

    def test_column_density_smoothed_input_tree_matches_force_loop(self):
        """Test the smoothed-input tree path matches the loop reference."""
        rng = np.random.default_rng(42)
        nstars = 4
        ngas = 24

        stars = Stars(
            initial_masses=np.ones(nstars) * Msun,
            ages=np.ones(nstars) * Myr,
            metallicities=np.full(nstars, 0.02),
            redshift=0.0,
            tau_v=np.zeros(nstars),
            coordinates=rng.normal(0.0, 0.25, size=(nstars, 3)) * Mpc,
        )
        stars.smoothing_lengths = np.full(nstars, 0.3) * Mpc

        gas = Gas(
            masses=np.full(ngas, 1e6) * Msun,
            metallicities=np.full(ngas, 0.01),
            redshift=0.0,
            coordinates=rng.normal(0.0, 0.3, size=(ngas, 3)) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.full(ngas, 0.25) * Mpc,
        )

        galaxy = Galaxy(
            stars=stars,
            gas=gas,
            redshift=0.0,
            centre=None,
        )
        kernel = Kernel(name="uniform", binsize=32)

        tau_loop = galaxy.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )
        tau_tree = galaxy.get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=0,
            min_count=4,
        )

        assert np.allclose(tau_tree, tau_loop, rtol=2e-2, atol=0.0)

    def test_column_density_smoothed_input_front_saturates(self):
        """Test fully front contributors give the same smoothed result."""
        kernel = Kernel(name="uniform", binsize=32)
        tau_front_far = Galaxy(
            stars=self._make_star(),
            gas=self._make_gas(z=-3.0),
            redshift=0.0,
            centre=None,
        ).get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )
        tau_front_edge = Galaxy(
            stars=self._make_star(),
            gas=self._make_gas(z=-2.0),
            redshift=0.0,
            centre=None,
        ).get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )

        assert np.allclose(tau_front_far, tau_front_edge, rtol=1e-3, atol=0.0)

    def test_column_density_smoothed_input_behind_zero(self):
        """Test fully behind contributors give zero smoothed attenuation."""
        tau = Galaxy(
            stars=self._make_star(),
            gas=self._make_gas(z=3.0),
            redshift=0.0,
            centre=None,
        ).get_stellar_los_tau_v(
            kappa=2.0,
            kernel=Kernel(name="uniform", binsize=32),
            as_points=False,
            force_loop=1,
            min_count=10,
        )

        assert np.allclose(tau, 0.0)

    def test_column_density_smoothed_input_straddling_is_intermediate(self):
        """Test straddling contributors interpolate between front and back."""
        kernel = Kernel(name="uniform", binsize=32)
        tau_front = Galaxy(
            stars=self._make_star(),
            gas=self._make_gas(z=-3.0),
            redshift=0.0,
            centre=None,
        ).get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )
        tau_straddle = Galaxy(
            stars=self._make_star(),
            gas=self._make_gas(z=0.0),
            redshift=0.0,
            centre=None,
        ).get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )
        tau_back = Galaxy(
            stars=self._make_star(),
            gas=self._make_gas(z=2.5),
            redshift=0.0,
            centre=None,
        ).get_stellar_los_tau_v(
            kappa=2.0,
            kernel=kernel,
            as_points=False,
            force_loop=1,
            min_count=10,
        )

        assert np.all(tau_front > tau_straddle)
        assert np.all(tau_straddle > tau_back)
        assert np.all(tau_back > 0.0)

    def test_uniform_overlap_matches_reference_fully_front(self):
        """Test a fully front uniform-kernel overlap against a reference."""
        self._assert_uniform_overlap_matches_reference(
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.0, 0.0, -1.0),
        )

    def test_uniform_overlap_matches_reference_fully_front_offset(self):
        """Test an offset fully front overlap against a reference."""
        self._assert_uniform_overlap_matches_reference(
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.6, 0.0, -1.0),
        )

    def test_uniform_overlap_matches_reference_straddling(self):
        """Test a straddling uniform-kernel overlap against a reference."""
        self._assert_uniform_overlap_matches_reference(
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.0, 0.0, 0.5),
        )

    def test_uniform_overlap_matches_reference_straddling_offset(self):
        """Test an offset straddling overlap against a reference."""
        self._assert_uniform_overlap_matches_reference(
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.6, 0.0, 0.5),
        )

    def test_uniform_overlap_matches_reference_no_projected_overlap(self):
        """Test a non-overlapping projected geometry against a reference."""
        self._assert_uniform_overlap_matches_reference(
            star_position=(0.0, 0.0, 1.0),
            gas_position=(2.5, 0.0, -1.0),
            expect_non_zero=False,
        )

    def test_uniform_overlap_matches_reference_different_smoothing_lengths(
        self,
    ):
        """Test different smoothing lengths against a reference."""
        self._assert_uniform_overlap_matches_reference(
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.3, 0.0, 0.4),
            star_smoothing_length=0.6,
            gas_smoothing_length=1.2,
        )

    @pytest.mark.parametrize(
        ("label", "star_position", "gas_position", "expect_non_zero"),
        [
            (
                "input wholly in front",
                (0.0, 0.0, 5.15),
                (0.45, 0.0, 3.2),
                True,
            ),
            (
                "input wholly behind",
                (0.0, 0.0, 1.15),
                (0.45, 0.0, 3.2),
                False,
            ),
            (
                "z overlap, source in front",
                (0.0, 0.0, 3.75),
                (0.45, 0.0, 3.2),
                True,
            ),
            (
                "z overlap, source behind",
                (0.0, 0.0, 2.65),
                (0.45, 0.0, 3.2),
                True,
            ),
        ],
        ids=[
            "wholly-front",
            "wholly-behind",
            "overlap-source-front",
            "overlap-source-behind",
        ],
    )
    def test_uniform_overlap_matches_reference_example_geometries(
        self,
        label,
        star_position,
        gas_position,
        expect_non_zero,
    ):
        """Match the four overlap geometries used in the example figure."""
        del label
        self._assert_uniform_overlap_matches_reference(
            star_position=star_position,
            gas_position=gas_position,
            star_smoothing_length=0.8,
            gas_smoothing_length=1.0,
            expect_non_zero=expect_non_zero,
        )

    @pytest.mark.parametrize(
        "kernel_name",
        ["uniform", "sph_anarchy", "gadget_2", "cubic", "quintic"],
    )
    def test_direct_overlap_matches_reference_all_kernels(self, kernel_name):
        """Test the overlap table against a direct reference."""
        self._assert_direct_overlap_matches_reference(
            kernel_name=kernel_name,
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.35, 0.0, 0.4),
            star_smoothing_length=0.7,
            gas_smoothing_length=1.1,
        )

    @pytest.mark.parametrize(
        "kernel_name",
        ["uniform", "sph_anarchy", "gadget_2", "cubic", "quintic"],
    )
    def test_direct_overlap_matches_reference_fully_front_all_kernels(
        self,
        kernel_name,
    ):
        """Test fully front overlap saturation against a direct reference."""
        self._assert_direct_overlap_matches_reference(
            kernel_name=kernel_name,
            star_position=(0.0, 0.0, 1.0),
            gas_position=(0.2, 0.0, -1.4),
            star_smoothing_length=0.8,
            gas_smoothing_length=1.0,
        )

    def test_missing_components(self, one_star, one_gas_front):
        """Raises when stars or gas missing."""
        gal_no_gas = Galaxy(
            stars=one_star, gas=None, redshift=0.0, centre=None
        )
        with pytest.raises(InconsistentArguments):
            gal_no_gas.get_stellar_los_tau_v(kappa=1.0, kernel=self._kernel())

        gal_no_star = Galaxy(
            stars=None, gas=one_gas_front, redshift=0.0, centre=None
        )
        with pytest.raises(InconsistentArguments):
            gal_no_star.get_stellar_los_tau_v(kappa=1.0, kernel=self._kernel())

    def test_column_density_inside_source_kernel_is_partial(self):
        """A star inside a foreground gas kernel sees a partial column."""
        star = Stars(
            initial_masses=np.array([1.0]) * Msun,
            ages=np.array([1.0]) * Myr,
            metallicities=np.array([0.02]),
            redshift=0.0,
            tau_v=np.array([0.0]),
            coordinates=np.array([[0.0, 0.0, 0.5]]) * Mpc,
        )
        star.smoothing_lengths = np.array([1.0]) * Mpc

        gas = Gas(
            masses=np.array([1e6]) * Msun,
            metallicities=np.array([0.01]),
            redshift=0.0,
            coordinates=np.array([[0.0, 0.0, 0.0]]) * Mpc,
            dust_to_metal_ratio=1.0,
            smoothing_lengths=np.array([1.0]) * Mpc,
        )

        full_star = Stars(
            initial_masses=np.array([1.0]) * Msun,
            ages=np.array([1.0]) * Myr,
            metallicities=np.array([0.02]),
            redshift=0.0,
            tau_v=np.array([0.0]),
            coordinates=np.array([[0.0, 0.0, 2.0]]) * Mpc,
        )
        full_star.smoothing_lengths = np.array([1.0]) * Mpc

        partial = star.get_los_column_density(
            gas,
            "dust_masses",
            self._kernel(),
            force_loop=1,
            min_count=10,
        )
        full = full_star.get_los_column_density(
            gas,
            "dust_masses",
            self._kernel(),
            force_loop=1,
            min_count=10,
        )

        assert partial[0] > 0.0
        assert partial[0] < full[0]

    def test_point_los_respects_truncated_q_and_z_bins(
        self, one_star, one_gas_front
    ):
        """Point LOS should use the dedicated truncated-table dimensions."""
        coarse = self._kernel(
            binsize=32,
            truncated_q_binsize=8,
            truncated_z_binsize=17,
        )
        fine = self._kernel(
            binsize=32,
            truncated_q_binsize=64,
            truncated_z_binsize=257,
        )

        coarse_tau = one_star.get_los_column_density(
            one_gas_front,
            "dust_masses",
            coarse,
            force_loop=1,
            min_count=10,
        )
        fine_tau = one_star.get_los_column_density(
            one_gas_front,
            "dust_masses",
            fine,
            force_loop=1,
            min_count=10,
        )

        assert np.all(np.isfinite(coarse_tau))
        assert np.all(np.isfinite(fine_tau))
        assert np.all(coarse_tau > 0.0)
        assert np.all(fine_tau > 0.0)

    def test_overlap_kernel_respects_configurable_grid_parameters(self):
        """Overlap-kernel grids should follow per-instance settings."""
        kernel = self._kernel(
            binsize=32,
            overlap_q_binsize=7,
            overlap_u_binsize=9,
            overlap_eta_binsize=5,
            overlap_eta_min=0.25,
            overlap_eta_max=4.0,
            overlap_build_ndim=6,
        )

        overlap_kernel, q_grid, u_grid, eta_grid = kernel.get_overlap_kernel()

        assert kernel.overlap_q_binsize == 7
        assert kernel.overlap_u_binsize == 9
        assert kernel.overlap_eta_binsize == 5
        assert kernel.overlap_eta_min == 0.25
        assert kernel.overlap_eta_max == 4.0
        assert kernel.overlap_build_ndim == 6

        assert overlap_kernel.shape == (8, 10, 6)
        assert q_grid.shape == (8,)
        assert u_grid.shape == (10,)
        assert eta_grid.shape == (6,)
        assert np.isclose(q_grid[0], 0.0)
        assert np.isclose(q_grid[-1], 1.0)
        assert np.isclose(u_grid[0], -1.0)
        assert np.isclose(u_grid[-1], 1.0)
        assert np.isclose(eta_grid[0], 0.25)
        assert np.isclose(eta_grid[-1], 4.0)

    def test_smoothed_los_respects_overlap_table_parameters(
        self, one_star, one_gas_front
    ):
        """Smoothed LOS should use the overlap-table settings on Kernel."""
        coarse = self._kernel(
            binsize=32,
            overlap_q_binsize=4,
            overlap_u_binsize=6,
            overlap_eta_binsize=3,
            overlap_eta_min=0.5,
            overlap_eta_max=2.0,
            overlap_build_ndim=4,
        )
        fine = self._kernel(
            binsize=32,
            overlap_q_binsize=24,
            overlap_u_binsize=40,
            overlap_eta_binsize=12,
            overlap_eta_min=0.125,
            overlap_eta_max=8.0,
            overlap_build_ndim=14,
        )

        coarse_tau = one_star.get_los_column_density(
            one_gas_front,
            "dust_masses",
            coarse,
            as_points=False,
            force_loop=1,
            min_count=10,
        )
        fine_tau = one_star.get_los_column_density(
            one_gas_front,
            "dust_masses",
            fine,
            as_points=False,
            force_loop=1,
            min_count=10,
        )

        assert np.all(np.isfinite(coarse_tau))
        assert np.all(np.isfinite(fine_tau))
        assert np.all(coarse_tau > 0.0)
        assert np.all(fine_tau > 0.0)
        assert not np.allclose(coarse_tau, fine_tau, rtol=1e-3, atol=0.0)


class TestColumnDensityAccumulationPrecision:
    """Regression tests for double-precision accumulation in the LOS sums.

    The C extension sums the contribution of every source (gas) particle
    along each line of sight. With realistic gas neighbour counts (1e5-1e6
    for a single star in a cosmological zoom-in) summing those
    contributions directly in float32 accumulates O(sqrt(N)) relative
    rounding error. The extension accumulates internally in double and
    only casts down to the requested output precision once at the end, so
    a float32 in/out calculation should stay within a few float32 ULPs of
    the float64 reference regardless of how many source particles are
    summed. These tests build enough source particles that the old
    accumulate-in-``Real`` behaviour would have failed the tolerance below
    by two to three orders of magnitude.
    """

    @staticmethod
    def _build_inputs(npart_j, rng, dtype):
        """Build a single-star, many-gas-particle LOS setup at ``dtype``."""
        kernel_obj = Kernel(name="uniform", binsize=32)
        proj_kernel = np.ascontiguousarray(
            kernel_obj.get_kernel(), dtype=dtype
        )
        trunc_kernel = np.ascontiguousarray(
            kernel_obj.get_truncated_los_kernel()[0], dtype=dtype
        )

        pos_i = np.ascontiguousarray([[0.0, 0.0, 2.0]], dtype=dtype)
        pos_j = np.ascontiguousarray(
            np.column_stack(
                [
                    rng.uniform(-0.05, 0.05, npart_j),
                    rng.uniform(-0.05, 0.05, npart_j),
                    rng.uniform(0.0, 1.9, npart_j),
                ]
            ),
            dtype=dtype,
        )
        smls = np.ascontiguousarray(np.full(npart_j, 0.2), dtype=dtype)
        surf_den_vals = np.ascontiguousarray(
            np.full(npart_j, 1.0), dtype=dtype
        )

        return proj_kernel, trunc_kernel, pos_i, pos_j, smls, surf_den_vals

    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    def test_column_density_float32_matches_float64_at_scale(self, force_loop):
        """A large-N float32 LOS sum should match the float64 reference."""
        from synthesizer.extensions.column_density import (
            compute_column_density,
        )

        rng = np.random.default_rng(0)
        npart_j = 1_000_000

        (
            proj_kernel64,
            trunc_kernel64,
            pos_i64,
            pos_j64,
            smls64,
            surf_den_vals64,
        ) = self._build_inputs(npart_j, rng, np.float64)

        kdim = proj_kernel64.size
        trunc_qdim, zdim = trunc_kernel64.shape

        args64 = (
            proj_kernel64,
            trunc_kernel64,
            pos_i64,
            pos_j64,
            smls64,
            (surf_den_vals64,),
            1,
            npart_j,
            kdim,
            trunc_qdim,
            zdim,
            1.0,
            force_loop,
            8,
            1,
        )
        result64 = compute_column_density(*args64)

        args32 = tuple(
            arg.astype(np.float32)
            if isinstance(arg, np.ndarray)
            else tuple(value.astype(np.float32) for value in arg)
            if isinstance(arg, tuple)
            else arg
            for arg in args64
        )
        result32 = compute_column_density(*args32)

        assert result32.dtype == np.float32
        assert np.all(result64 > 0.0)
        np.testing.assert_allclose(result32, result64, rtol=1e-5, atol=0.0)

    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    def test_column_density_smoothed_float32_matches_float64_at_scale(
        self, force_loop
    ):
        """A large-N float32 smoothed LOS sum should match float64."""
        from synthesizer.extensions.column_density import (
            compute_column_density_smoothed,
        )

        rng = np.random.default_rng(1)
        npart_j = 500_000

        kernel_obj = Kernel(name="uniform", binsize=32)
        overlap64, q_grid64, u_grid64, eta_grid64 = (
            kernel_obj.get_overlap_kernel()
        )
        overlap64 = np.ascontiguousarray(overlap64, dtype=np.float64)
        q_grid64 = np.ascontiguousarray(q_grid64, dtype=np.float64)
        u_grid64 = np.ascontiguousarray(u_grid64, dtype=np.float64)
        eta_grid64 = np.ascontiguousarray(eta_grid64, dtype=np.float64)

        (_, _, pos_i64, pos_j64, smls64, surf_den_vals64) = self._build_inputs(
            npart_j, rng, np.float64
        )
        input_smls64 = np.ascontiguousarray([0.1], dtype=np.float64)

        qdim, udim, etadim = q_grid64.size, u_grid64.size, eta_grid64.size

        args64 = (
            overlap64,
            q_grid64,
            u_grid64,
            eta_grid64,
            pos_i64,
            input_smls64,
            pos_j64,
            smls64,
            (surf_den_vals64,),
            1,
            npart_j,
            qdim,
            udim,
            etadim,
            1.0,
            force_loop,
            8,
            1,
        )
        result64 = compute_column_density_smoothed(*args64)

        args32 = tuple(
            arg.astype(np.float32)
            if isinstance(arg, np.ndarray)
            else tuple(value.astype(np.float32) for value in arg)
            if isinstance(arg, tuple)
            else arg
            for arg in args64
        )
        result32 = compute_column_density_smoothed(*args32)

        assert result32.dtype == np.float32
        assert np.all(result64 > 0.0)
        np.testing.assert_allclose(result32, result64, rtol=1e-5, atol=0.0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    def test_column_density_threaded_matches_serial(self, dtype, force_loop):
        """Thread-local double buffers must preserve every target result."""
        from synthesizer.extensions.column_density import (
            compute_column_density,
        )

        inputs = list(
            self._build_inputs(2_000, np.random.default_rng(2), dtype)
        )
        inputs[2] = np.ascontiguousarray(
            np.column_stack(
                [
                    np.linspace(-0.03, 0.03, 7),
                    np.linspace(0.03, -0.03, 7),
                    np.full(7, 2.0),
                ]
            ),
            dtype=dtype,
        )
        proj_kernel, trunc_kernel, pos_i, pos_j, smls, values = inputs
        args = (
            proj_kernel,
            trunc_kernel,
            pos_i,
            pos_j,
            smls,
            (values,),
            pos_i.shape[0],
            pos_j.shape[0],
            proj_kernel.size,
            trunc_kernel.shape[0],
            trunc_kernel.shape[1],
            1.0,
            force_loop,
            8,
        )

        serial = compute_column_density(*args, 1)
        threaded = compute_column_density(*args, 4)

        assert threaded.dtype == dtype
        np.testing.assert_allclose(threaded, serial, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
    def test_smoothed_column_density_threaded_matches_serial(
        self, dtype, force_loop
    ):
        """Threaded smoothed LOS chunks must match serial accumulation."""
        from synthesizer.extensions.column_density import (
            compute_column_density_smoothed,
        )

        kernel_obj = Kernel(name="uniform", binsize=32)
        overlap, q_grid, u_grid, eta_grid = (
            np.ascontiguousarray(arr, dtype=dtype)
            for arr in kernel_obj.get_overlap_kernel()
        )
        inputs = list(
            self._build_inputs(1_000, np.random.default_rng(3), dtype)
        )
        pos_i = np.ascontiguousarray(
            np.column_stack(
                [
                    np.linspace(-0.03, 0.03, 7),
                    np.linspace(0.03, -0.03, 7),
                    np.full(7, 2.0),
                ]
            ),
            dtype=dtype,
        )
        _, _, _, pos_j, smls, values = inputs
        input_smls = np.ascontiguousarray(np.full(7, 0.1), dtype=dtype)
        args = (
            overlap,
            q_grid,
            u_grid,
            eta_grid,
            pos_i,
            input_smls,
            pos_j,
            smls,
            (values,),
            pos_i.shape[0],
            pos_j.shape[0],
            q_grid.size,
            u_grid.size,
            eta_grid.size,
            1.0,
            force_loop,
            8,
        )

        serial = compute_column_density_smoothed(*args, 1)
        threaded = compute_column_density_smoothed(*args, 4)

        assert threaded.dtype == dtype
        np.testing.assert_allclose(threaded, serial, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
def test_column_density_supports_independent_dtypes(force_loop):
    """Kernel, particle, value, and output precision can differ."""
    from synthesizer.extensions.column_density import compute_column_density

    kernel_obj = Kernel(name="uniform", binsize=16)
    kernel = np.ascontiguousarray(kernel_obj.get_kernel(), dtype=np.float32)
    truncated = np.ascontiguousarray(
        kernel_obj.get_truncated_los_kernel()[0], dtype=np.float32
    )
    pos_i = np.ascontiguousarray([[0.0, 0.0, 2.0]], dtype=np.float64)
    pos_j = np.ascontiguousarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 1.0]], dtype=np.float64
    )
    smls = np.ascontiguousarray([0.5, 0.5], dtype=np.float64)
    values = np.ascontiguousarray([2.0, 3.0], dtype=np.float32)

    result = compute_column_density(
        kernel,
        truncated,
        pos_i,
        pos_j,
        smls,
        (values,),
        1,
        2,
        kernel.size,
        truncated.shape[0],
        truncated.shape[1],
        1.0,
        force_loop,
        1,
        1,
        np.float64,
    )

    assert result.dtype == np.float64
    assert result[0, 0] > 0.0


def test_column_density_respects_output_dtype(one_star, one_gas_front):
    """Public LOS API forwards independent output precision."""
    result = one_star.get_los_column_density(
        one_gas_front,
        "masses",
        Kernel(name="uniform", binsize=16),
        out_dtype=np.float32,
    )

    assert result.dtype == np.float32


@pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
def test_smoothed_column_density_supports_independent_dtypes(force_loop):
    """Smoothed LOS dispatch also separates all precision groups."""
    from synthesizer.extensions.column_density import (
        compute_column_density_smoothed,
    )

    kernel_obj = Kernel(
        name="uniform",
        binsize=16,
        overlap_q_binsize=8,
        overlap_u_binsize=8,
        overlap_eta_binsize=8,
        overlap_build_ndim=4,
    )
    overlap_arrays = tuple(
        np.ascontiguousarray(array, dtype=np.float32)
        for array in kernel_obj.get_overlap_kernel()
    )
    overlap, q_grid, u_grid, eta_grid = overlap_arrays
    pos_i = np.ascontiguousarray([[0.0, 0.0, 2.0]], dtype=np.float64)
    input_smls = np.ascontiguousarray([0.25], dtype=np.float64)
    pos_j = np.ascontiguousarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 1.0]], dtype=np.float64
    )
    smls = np.ascontiguousarray([0.5, 0.5], dtype=np.float64)
    values = np.ascontiguousarray([2.0, 3.0], dtype=np.float32)

    result = compute_column_density_smoothed(
        overlap,
        q_grid,
        u_grid,
        eta_grid,
        pos_i,
        input_smls,
        pos_j,
        smls,
        (values,),
        1,
        2,
        q_grid.size,
        u_grid.size,
        eta_grid.size,
        1.0,
        force_loop,
        1,
        1,
        np.float64,
    )

    assert result.dtype == np.float64
    assert result[0, 0] > 0.0


@pytest.mark.parametrize("as_points", [True, False], ids=["points", "smooth"])
@pytest.mark.parametrize(
    "star_dtype, gas_dtype",
    [
        (np.float32, np.float32),
        (np.float32, np.float64),
        (np.float64, np.float32),
    ],
    ids=["f32-f32", "f32stars-f64gas", "f64stars-f32gas"],
)
def test_column_density_mixed_collection_precision(
    as_points, star_dtype, gas_dtype
):
    """Stars and gas may each use their own precision via the public API.

    This also covers dust masses derived from a scalar dust-to-metal ratio,
    which must keep the gas precision.
    """

    def column_density(star_dtype, gas_dtype):
        star = Stars(
            initial_masses=unyt_array(
                np.array([1.0], dtype=star_dtype), "Msun"
            ),
            ages=unyt_array(np.array([1.0], dtype=star_dtype), "Myr"),
            metallicities=np.array([0.02], dtype=star_dtype),
            redshift=0.0,
            coordinates=unyt_array(
                np.array([[0.0, 0.0, 1.0]], dtype=star_dtype), "Mpc"
            ),
            smoothing_lengths=unyt_array(
                np.array([0.5], dtype=star_dtype), "Mpc"
            ),
        )
        gas = Gas(
            masses=unyt_array(np.array([1e6, 2e6], dtype=gas_dtype), "Msun"),
            metallicities=np.array([0.01, 0.01], dtype=gas_dtype),
            redshift=0.0,
            coordinates=unyt_array(
                np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.5]], dtype=gas_dtype),
                "Mpc",
            ),
            smoothing_lengths=unyt_array(
                np.array([1.0, 1.0], dtype=gas_dtype), "Mpc"
            ),
            dust_to_metal_ratio=0.3,
        )
        assert gas.dust_masses.dtype == gas_dtype
        kernel = Kernel(
            name="uniform",
            binsize=64,
            overlap_q_binsize=8,
            overlap_u_binsize=8,
            overlap_eta_binsize=8,
            overlap_build_ndim=4,
            dtype=star_dtype,
        )
        return star.get_los_column_density(
            gas,
            "dust_masses",
            kernel,
            as_points=as_points,
            out_dtype=np.float32,
        )

    result = column_density(star_dtype, gas_dtype)
    reference = column_density(np.float64, np.float64)

    assert result.dtype == np.float32
    assert np.all(reference.value > 0)
    np.testing.assert_allclose(result.value, reference.value, rtol=1e-5)


def test_column_density_dtype_error_names_attributes(one_star, one_gas_front):
    """A mismatched density attribute is named in the dtype error."""
    one_gas_front.dust_masses = unyt_array(
        one_gas_front.dust_masses.value.astype(np.float32), "Msun"
    )

    with pytest.raises(TypeError, match="dust_masses of the absorbing"):
        one_star.get_los_column_density(
            one_gas_front,
            ["masses", "dust_masses"],
            Kernel(name="uniform", binsize=16),
        )
