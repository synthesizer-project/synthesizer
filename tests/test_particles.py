"""Tests for the Particles base class and its methods."""

import numpy as np
import pytest
from astropy.cosmology import Planck18
from unyt import Hz, Mpc, Msun, angstrom, erg, km, kpc, rad, s, unyt_array

from synthesizer import exceptions
from synthesizer.conversions import spatial_to_angular_at_z
from synthesizer.cosmology import (
    get_angular_diameter_distance,
    get_luminosity_distance,
)
from synthesizer.emissions import LineCollection
from synthesizer.particle.gas import Gas
from synthesizer.particle.particles import CoordinateGenerator, Particles
from synthesizer.units import Quantity


class TestParticlesInitialization:
    """Tests for initializing the Particles base class."""

    def test_init_assigns_all_attributes(self):
        """Particles assign all provided attributes."""
        coords = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]) * Mpc
        vels = np.array([[0.0, 10.0, 0.0], [20.0, 0.0, 0.0]]) * (km / s)
        masses = np.array([1.0e10, 2.0e10]) * Msun
        redshift = 0.5
        soft = 0.01 * Mpc
        centre = np.zeros(3) * Mpc

        sp = Particles(
            coordinates=coords,
            velocities=vels,
            masses=masses,
            redshift=redshift,
            softening_lengths=soft,
            nparticles=2,
            centre=centre,
        )

        assert sp.nparticles == 2
        np.testing.assert_allclose(sp.coordinates, coords)
        np.testing.assert_allclose(sp.velocities, vels)
        np.testing.assert_allclose(sp.masses, masses)
        assert sp.redshift == redshift
        np.testing.assert_allclose(sp.softening_lengths, soft)
        np.testing.assert_allclose(sp.centre, centre)
        assert sp.particle_spectra == {}
        assert sp.particle_lines == {}
        assert sp.particle_photo_lnu == {}
        assert sp.particle_photo_fnu == {}
        assert sp.radii is None


class TestParticlesCentreAndRadii:
    """Tests for centre-of-mass, radii computations, and aperture mask."""

    @pytest.fixture
    def simple_parts(self):
        """Create a simple Particles instance with two particles."""
        coords = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]) * Mpc
        vels = np.zeros((2, 3)) * (km / s)
        masses = np.array([1.0e10, 2.0e10]) * Msun
        centre = np.zeros(3) * Mpc
        return Particles(
            coordinates=coords,
            velocities=vels,
            masses=masses,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=2,
            centre=centre,
        )

    def test_calculate_centre_of_mass(self, simple_parts):
        """Compute correct mass-weighted centre."""
        sp = simple_parts
        sp.calculate_centre_of_mass()
        # calculate_centre_of_mass sets attribute 'center'
        expected = np.array([1 / 3, 4 / 3, 0.0])
        np.testing.assert_allclose(sp.center, expected)

    def test_get_radii_success(self, simple_parts):
        """get_radii should return distance norms and store to sp.radii."""
        sp = simple_parts
        radii = sp.get_radii()
        np.testing.assert_allclose(radii.to_value(Mpc), [1.0, 2.0])
        np.testing.assert_allclose(sp.radii.to_value(Mpc), [1.0, 2.0])

    def test_get_radii_without_centre_raises(self, simple_parts):
        """get_radii should raise if centre is None."""
        sp = simple_parts
        sp.centre = None
        with pytest.raises(exceptions.InconsistentArguments):
            sp.get_radii()

    def test__aperture_mask_behavior(self, simple_parts):
        """_aperture_mask selects correct particles within given radius."""
        sp = simple_parts
        mask = sp._aperture_mask(1.5 * Mpc)
        assert mask.tolist() == [True, False]

    def test__aperture_mask_without_centre(self, simple_parts):
        """_aperture_mask should error if centre is not set."""
        sp = simple_parts
        sp.centre = None
        with pytest.raises(ValueError):
            sp._aperture_mask(1.0 * Mpc)


class TestParticlesRadiusCalculations:
    """Tests for internal _get_radius and radius convenience methods."""

    @pytest.fixture
    def parts(self):
        """Create a Particles instance with three particles and radii."""
        sp = Particles(
            coordinates=np.zeros((3, 3)) * Mpc,
            velocities=np.zeros((3, 3)) * (km / s),
            masses=np.ones(3) * Msun,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=3,
            centre=np.zeros(3) * Mpc,
        )
        sp.radii = np.array([1.0, 2.0, 4.0]) * Mpc
        return sp

    @pytest.mark.parametrize(
        "nparticles,weights,frac,expected",
        [
            (0, np.array([]), 0.5, 0.0),
            (1, np.array([5.0]), 0.3, 0.3),
            (2, np.array([1.0, 1.0]), 0.0, 0.0),
            (2, np.array([1.0, 1.0]), 1.0, 2.0),
            (2, np.array([0.0, 0.0]), 0.5, 0.0),
        ],
    )
    def test__get_radius_special_cases(
        self, nparticles, weights, frac, expected
    ):
        """Handle edge cases for zero particles, zero weights, and frac=0/1."""
        sp = Particles(
            coordinates=np.zeros((nparticles, 3)) * Mpc,
            velocities=np.zeros((nparticles, 3)) * (km / s),
            masses=np.ones(nparticles) * Msun,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=nparticles,
            centre=np.zeros(3) * Mpc,
        )
        sp.radii = (
            np.array([1.0, 2.0] + [0.0] * max(0, nparticles - 2))[:nparticles]
            * Mpc
        )
        r = sp._get_radius(weights, frac)
        assert pytest.approx(expected) == r.to_value(Mpc)

    def test__get_radius_interpolation(self, parts):
        """Interpolate correctly for intermediate frac values."""
        sp = parts
        weights = np.array([1.0, 2.0, 1.0])
        r = sp._get_radius(weights, 0.5)
        # interpolation yields 1.5
        assert pytest.approx(1.5) == r.to_value(Mpc)

    def test_get_half_mass_radius(self, parts):
        """get_half_mass_radius should return correct half-mass radius."""
        r = parts.get_half_mass_radius()
        assert pytest.approx(1.5) == r.to_value(Mpc)


class TestParticlesPhotometry:
    """Tests for photometry luminosity and flux getters."""

    @pytest.fixture
    def phot_parts(self):
        """Create a Particles instance with dummy spectra."""
        sp = Particles(
            coordinates=np.zeros((1, 3)) * Mpc,
            velocities=np.zeros((1, 3)) * (km / s),
            masses=np.ones(1) * Msun,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=1,
            centre=np.zeros(3) * Mpc,
        )

        class DummySpec:
            def __init__(self):
                self.called_lnu = False
                self.called_fnu = False

            def get_photo_lnu(
                self, filters, verbose, nthreads, out_dtype=None
            ):
                self.called_lnu = True
                return {"F": unyt_array([1.0], "erg/s/Hz")}

            def get_photo_fnu(
                self, filters, verbose, nthreads, out_dtype=None
            ):
                self.called_fnu = True
                return {"F": unyt_array([2.0], "erg/s/cm**2/Hz")}

        sp.particle_spectra["D"] = DummySpec()
        return sp

    def test_get_particle_photo_lnu_and_property(self, phot_parts):
        """Test particle photometry luminosity calculation."""
        sp = phot_parts
        out = sp.get_particle_photo_lnu(
            filters=None, verbose=False, nthreads=1
        )
        assert "D" in out
        assert "D" in sp.particle_photo_lnu
        assert str(out["D"]["F"].units) == "erg/(Hz*s)"

    def test_get_particle_photo_fnu_and_property(self, phot_parts):
        """Test particle photometry flux calculation."""
        sp = phot_parts
        out = sp.get_particle_photo_fnu(
            filters=None, verbose=False, nthreads=1
        )
        assert "D" in out
        assert "D" in sp.particle_photo_fnu
        assert str(out["D"]["F"].units) == "erg/(Hz*cm**2*s)"


class SmoothedParticles(Particles):
    """A Particles child with smoothing lengths, as Stars/Gas/BlackHoles."""

    smoothing_lengths = Quantity("spatial")


class TestParticlesProjection:
    """Tests for projected angular coordinates and smoothing lengths."""

    @pytest.fixture
    def simple_parts(self):
        """Create a simple Particles instance with two particles."""
        coords = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]) * Mpc
        sp = SmoothedParticles(
            coordinates=coords,
            velocities=np.zeros((2, 3)) * (km / s),
            masses=np.ones(2) * Msun,
            redshift=0.0,
            softening_lengths=0.01 * Mpc,
            nparticles=2,
            centre=np.zeros(3) * Mpc,
        )
        # set smoothing lengths for test
        sp.smoothing_lengths = np.array([0.5, 1.0]) * Mpc

        # mock luminosity distance
        def fake_ld(cosmo):
            return np.array([10.0, 10.0]) * Mpc

        sp.get_luminosity_distance = fake_ld
        sp.get_angular_diameter_distance = fake_ld
        return sp

    def test_get_projected_angular_coordinates_requires_input(
        self, simple_parts
    ):
        """Require cosmo or los_dists."""
        sp = simple_parts
        with pytest.raises(exceptions.InconsistentArguments):
            sp.get_projected_angular_coordinates()

    def test_get_projected_angular_coordinates_los(self, simple_parts):
        """get_projected_angular_coordinates returns correct arctan values."""
        sp = simple_parts
        los = np.array([10.0, 10.0]) * Mpc
        ang = sp.get_projected_angular_coordinates(los_dists=los)
        assert ang.shape == (2, 3)
        assert pytest.approx(np.arctan2(1.0, 10.0)) == ang[0, 0].to_value(rad)

    def test_get_projected_angular_smoothing_lengths(self, simple_parts):
        """Returns correct shape and units."""
        sp = simple_parts
        los = np.array([10.0, 20.0]) * Mpc
        sml = sp.get_projected_angular_smoothing_lengths(los_dists=los)
        assert sml.shape == (2,)
        assert sml.units == rad
        expected = np.arctan2(np.array([0.5, 1.0]), np.array([10.0, 20.0]))
        assert np.all(expected > 0)
        np.testing.assert_allclose(sml.to_value(rad), expected)

    def test_get_projected_angular_imaging_props(self, simple_parts):
        """Combine coords and smoothing lengths."""
        sp = simple_parts
        coords, smls = sp.get_projected_angular_imaging_props(cosmo=None)
        assert coords.shape[0] == smls.shape[0]
        assert coords.units == rad and smls.units == rad


class TestParticlesRotation:
    """Tests for rotation methods including edge-on and face-on."""

    @pytest.fixture
    def simple_parts(self):
        """Create a simple Particles instance with one particle."""
        coords = np.array([[1.0, 0.0, 0.0]]) * Mpc
        vels = np.array([[0.0, 1.0, 0.0]]) * (km / s)
        return Particles(
            coordinates=coords,
            velocities=vels,
            masses=np.ones(1) * Msun,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=1,
            centre=np.zeros(3) * Mpc,
        )

    def test_rotate_particles_inplace_and_copy(self, simple_parts):
        """rotate_particles should modify in-place."""
        sp = simple_parts
        before = sp.coordinates.copy()
        sp.rotate_particles(phi=0 * rad, theta=0 * rad, inplace=True)
        np.testing.assert_allclose(sp.coordinates, before)
        new = sp.rotate_particles(phi=0 * rad, theta=0 * rad, inplace=False)
        assert new is not sp

    def test_rotate_edge_on_and_face_on(self, simple_parts):
        """rotate_edge_on and rotate_face_on should return Particles."""
        sp = simple_parts
        edge = sp.rotate_edge_on(inplace=False)
        face = sp.rotate_face_on(inplace=False)
        assert isinstance(edge, Particles)
        assert isinstance(face, Particles)


class TestParticlesAngularMomentum:
    """Tests for angular momentum property and its error conditions."""

    @pytest.fixture
    def simple_parts(self):
        """Create a simple Particles instance with one particle."""
        coords = np.array([[1.0, 0.0, 0.0]]) * Mpc
        vels = np.array([[0.0, 1.0, 0.0]]) * (km / s)
        return Particles(
            coordinates=coords,
            velocities=vels,
            masses=np.ones(1) * Msun,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=1,
            centre=np.zeros(3) * Mpc,
        )

    def test_angular_momentum_correctness(self, simple_parts):
        """angular_momentum should compute r x v * m correctly."""
        sp = simple_parts
        manual = (
            np.cross(
                sp.coordinates.to_value(Mpc), sp.velocities.to_value(km / s)
            )
            * sp.masses.to_value(Msun)[:, None]
        )
        expected = np.sum(manual, axis=0)
        out = sp.angular_momentum.to_value("Mpc*Msun*km/s")
        assert np.allclose(out, expected)

    @pytest.mark.parametrize("attr", ["coordinates", "velocities", "masses"])
    def test_angular_momentum_missing_attr_raises(self, simple_parts, attr):
        """angular_momentum should raise if a required attribute is None."""
        sp = simple_parts
        setattr(sp, attr, None)
        with pytest.raises(exceptions.InconsistentArguments):
            _ = sp.angular_momentum


class TestParticlesMasking:
    """Tests for the get_mask method with various operations and errors."""

    @pytest.fixture
    def simple_parts(self):
        """Create a simple Particles instance with three particles."""
        coords = np.zeros((3, 3)) * Mpc
        vels = np.zeros((3, 3)) * (km / s)
        masses = unyt_array([1, 2, 3], "Msun")
        sp = Particles(
            coordinates=coords,
            velocities=vels,
            masses=masses,
            redshift=0.1,
            softening_lengths=0.01 * Mpc,
            nparticles=3,
            centre=np.zeros(3) * Mpc,
        )
        sp.dummy = np.array([5.0, 10.0, 15.0])
        return sp

    def test_get_mask_basic_operations(self, simple_parts):
        """get_mask should return correct boolean masks for operations."""
        sp = simple_parts
        m1 = sp.get_mask("dummy", 10.0, ">=")
        assert m1.tolist() == [False, True, True]
        m2 = sp.get_mask("dummy", 10.0, ">", mask=m1)
        assert m2.tolist() == [False, False, True]

    def test_get_mask_none_attribute_raises(self, simple_parts):
        """get_mask should raise if attribute is None."""
        sp = simple_parts
        sp.dummy = None
        with pytest.raises(exceptions.MissingMaskAttribute):
            sp.get_mask("dummy", 1.0, "<")

    def test_get_mask_inconsistent_units_raises(self, simple_parts):
        """get_mask should error if only one of attr/thresh has units."""
        sp = simple_parts
        # attr has units, thresh none
        with pytest.raises(exceptions.InconsistentArguments):
            sp.get_mask("masses", 1.0, "==")
        # thresh has units, attr none
        with pytest.raises(exceptions.InconsistentArguments):
            sp.get_mask("dummy", 1.0 * Mpc, "==")

    def test_get_mask_invalid_op_raises(self, simple_parts):
        """get_mask should raise for invalid comparison operator."""
        sp = simple_parts
        with pytest.raises(exceptions.InconsistentArguments):
            sp.get_mask("dummy", 5.0, "invalid")

    def test_get_mask_scalar_unitful_attribute_preserves_units(
        self, simple_parts
    ):
        """Scalar unitful mask attributes preserve units when expanded."""
        sp = simple_parts
        sp.dummy = 5.0 * Msun

        mask = sp.get_mask("dummy", 4.0 * Msun, ">")
        assert mask.tolist() == [True, True, True]


class TestWeightedAttributes:
    """Tests for weighted attribute and luminosity/flux weighting."""

    def test_get_weighted_attr_array_and_string(self, unit_mass_stars):
        """Check both array and attribute-string weights."""
        w_arr = unit_mass_stars.current_masses.to_value(Msun)
        out1 = unit_mass_stars.get_weighted_attr("coordinates", w_arr, axis=0)
        out2 = unit_mass_stars.get_weighted_attr(
            "coordinates", "current_masses", axis=0
        )
        assert out1 == pytest.approx(out2)

    def test_lum_and_flux_weighted_attr(self, unit_emission_stars):
        """Check get_lum_weighted_attr and get_flux_weighted_attr equal."""
        stars = unit_emission_stars
        z = stars.coordinates.to_value("Mpc")[:, 2]
        expected = np.average(z, weights=np.ones_like(z))
        assert stars.get_lum_weighted_attr(
            "coordinates", "FAKE", "fake", axis=0
        ) == pytest.approx(expected)
        assert stars.get_flux_weighted_attr(
            "coordinates", "FAKE", "fake", axis=0
        ) == pytest.approx(expected)


class TestCoordinateGenerator:
    """Tests for the CoordinateGenerator utility methods."""

    def test_generate_3D_gaussian_shape(self):
        """generate_3D_gaussian should produce (n,3) array."""
        pts = CoordinateGenerator.generate_3D_gaussian(5)
        assert pts.shape == (5, 3)

    def test_generate_2D_Sersic_unimplemented(self):
        """generate_2D_Sersic should raise UnimplementedFunctionality."""
        with pytest.raises(exceptions.UnimplementedFunctionality):
            CoordinateGenerator.generate_2D_Sersic(10)

    def test_generate_3D_spline_unimplemented(self):
        """generate_3D_spline should raise UnimplementedFunctionality."""
        with pytest.raises(exceptions.UnimplementedFunctionality):
            CoordinateGenerator.generate_3D_spline(5, kernel_func=lambda x: x)


class TestParticlesRedshift:
    """Tests for a single redshift and one redshift per particle."""

    @staticmethod
    def make_parts(redshift, nparticles=4):
        """Create a particle component (Gas) with the given redshift/s.

        Args:
            redshift (float/array-like, float): The redshift/s to attach.
            nparticles (int): The number of particles to make.

        Returns:
            Gas: The particles.
        """
        rng = np.random.default_rng(12)
        return Gas(
            masses=unyt_array(np.ones(nparticles), "Msun"),
            metallicities=np.full(nparticles, 0.01),
            redshift=redshift,
            coordinates=unyt_array(rng.uniform(-1, 1, (nparticles, 3)), "Mpc"),
            smoothing_lengths=unyt_array(
                np.linspace(0.1, 0.4, nparticles), "Mpc"
            ),
            centre=unyt_array(np.zeros(3), "Mpc"),
        )

    def test_scalar_redshift_stored_as_given(self):
        """Test a single redshift (or None) is stored untouched."""
        for redshift in (0.0, 1.5, np.float32(2.0), None):
            sp = self.make_parts(redshift)
            assert sp.redshift is redshift, (
                f"A single redshift was changed: {redshift} -> {sp.redshift}"
            )

    def test_array_redshift_stored(self):
        """Test arrays (and lists) of redshifts are stored as arrays."""
        # An array is stored as it is, not copied
        redshifts = np.array([0.5, 3.0, 1.0, 2.0])
        sp = self.make_parts(redshifts)
        assert sp.redshift is redshifts, "The redshift array was copied"

        # A list is converted
        sp = self.make_parts([0.5, 3.0, 1.0, 2.0])
        assert isinstance(sp.redshift, np.ndarray), (
            f"Expected an array but got {type(sp.redshift)}"
        )
        assert np.array_equal(sp.redshift, redshifts), (
            "The redshifts from a list are wrong"
        )

        # A component with no particles can have an empty array
        sp = self.make_parts(np.array([]), nparticles=0)
        assert sp.redshift.shape == (0,), "Expected an empty redshift array"

    def test_bad_array_redshifts_raise(self):
        """Test wrong shapes and non-positive or non-finite values raise."""
        bad_redshifts = (
            np.array([1.0, 2.0, 3.0]),  # too few
            np.array([1.0, 2.0, 3.0, 4.0, 5.0]),  # too many
            np.ones((4, 1)),  # wrong shape
            np.array([1.0, 0.0, 3.0, 4.0]),  # contains zero
            np.array([1.0, -0.1, 3.0, 4.0]),  # contains a negative
            np.array([1.0, np.nan, 3.0, 4.0]),  # contains a NaN
            np.array([np.nan, 2.0, 3.0, 4.0]),  # starts with a NaN
            np.array([1.0, 2.0, np.inf, 4.0]),  # contains an infinity
        )
        for redshifts in bad_redshifts:
            with pytest.raises(exceptions.InconsistentArguments):
                self.make_parts(redshifts)

    def test_redshift_assignment_is_validated(self):
        """Test assigning a redshift is checked like one given at creation."""
        sp = self.make_parts(1.0)

        # Bad arrays must raise and leave the redshift as it was
        bad_redshifts = (
            np.array([1.0, 2.0, 3.0]),  # wrong length
            np.array([1.0, 0.0, 3.0, 4.0]),  # contains zero
            np.array([1.0, -0.1, 3.0, 4.0]),  # contains a negative
            np.array([1.0, np.nan, 3.0, 4.0]),  # contains a NaN
        )
        for redshifts in bad_redshifts:
            with pytest.raises(exceptions.InconsistentArguments):
                sp.redshift = redshifts
            assert sp.redshift == 1.0, "A rejected redshift was stored"

        # A valid array is stored as it is: not copied, same dtype
        redshifts = np.array([0.5, 3.0, 1.0, 2.0], dtype=np.float32)
        sp.redshift = redshifts
        assert sp.redshift is redshifts, "The redshift array was copied"

        # A single redshift (including 0) and None are stored untouched
        for redshift in (2.5, 0.0, None):
            sp.redshift = redshift
            assert sp.redshift is redshift, (
                f"A single redshift was changed: {redshift} -> {sp.redshift}"
            )

        # The redshift must still be found by anything walking the
        # component's attributes
        assert "redshift" in vars(sp), (
            "The redshift is no longer an instance attribute"
        )

    def test_distances_per_particle(self):
        """Test the distances of each particle match the scalar results."""
        redshifts = np.array([0.5, 3.0, 1.0, 2.0])
        sp = self.make_parts(redshifts)

        for method, func in (
            ("get_luminosity_distance", get_luminosity_distance),
            ("get_angular_diameter_distance", get_angular_diameter_distance),
        ):
            # One redshift per particle gives one distance per particle
            dists = getattr(sp, method)(Planck18)
            assert dists.shape == (4,), (
                f"Expected 4 distances but got shape {dists.shape}"
            )
            assert dists.units == kpc, f"Expected kpc but got {dists.units}"
            for i, z in enumerate(redshifts):
                # A single redshift must give exactly what it did before
                scalar = getattr(self.make_parts(float(z)), method)(Planck18)
                expected = func(Planck18, float(z)).to("kpc")
                assert scalar == expected and scalar.units == kpc, (
                    f"{method} changed for a single redshift"
                )

                # And the array must agree with it
                assert np.isclose(dists[i].value, scalar.value, rtol=1e-6), (
                    f"{method} of particle {i} differs from the scalar result"
                )

    def test_projected_angular_props_per_particle(self):
        """Test angular coordinates use each particle's own distance."""
        redshifts = np.array([0.5, 3.0, 1.0, 2.0])
        sp = self.make_parts(redshifts)
        coords, smls = sp.get_projected_angular_imaging_props(Planck18)

        for i, z in enumerate(redshifts):
            # The same particles all at this particle's redshift
            single = self.make_parts(float(z))
            exp_coords, exp_smls = single.get_projected_angular_imaging_props(
                Planck18
            )
            assert np.allclose(
                coords[i].value, exp_coords[i].value, rtol=1e-6, atol=0
            ), f"Angular coordinates of particle {i} are wrong"
            assert np.isclose(smls[i].value, exp_smls[i].value, rtol=1e-6), (
                f"Angular smoothing length of particle {i} is wrong"
            )

    def test_split_carries_redshifts(self):
        """Test splitting a component slices its redshifts with it."""
        redshifts = np.array([0.5, 3.0, 1.0, 2.0, 4.0])
        children = self.make_parts(redshifts, nparticles=5).split(2)

        assert [child.nparticles for child in children] == [2, 2, 1], (
            "The component was not split as expected"
        )
        assert np.array_equal(
            np.concatenate([child.redshift for child in children]), redshifts
        ), "The children's redshifts are not the parent's"

        # A single redshift is passed to every child untouched
        for child in self.make_parts(1.5, nparticles=5).split(2):
            assert child.redshift == 1.5 and np.ndim(child.redshift) == 0, (
                "A single redshift was changed by splitting"
            )

    def test_add_gas_with_array_redshifts(self):
        """Test adding Gas objects when either has per particle redshifts."""

        def make_gas(redshift, n):
            """Create a Gas object with n particles.

            Args:
                redshift (float/np.ndarray of float): The redshift/s.
                n (int): The number of particles.

            Returns:
                Gas: The gas.
            """
            return Gas(
                masses=unyt_array(np.ones(n), "Msun"),
                metallicities=np.full(n, 0.01),
                redshift=redshift,
                coordinates=unyt_array(np.zeros((n, 3)), "Mpc"),
            )

        # Two arrays are concatenated in order
        gas = make_gas(np.array([1.0, 2.0]), 2) + make_gas(np.array([3.0]), 1)
        assert np.array_equal(gas.redshift, [1.0, 2.0, 3.0]), (
            f"Unexpected combined redshifts: {gas.redshift}"
        )

        # A single redshift is repeated for its particles
        gas = make_gas(np.array([1.0, 2.0]), 2) + make_gas(0.5, 3)
        assert np.array_equal(gas.redshift, [1.0, 2.0, 0.5, 0.5, 0.5]), (
            f"Unexpected combined redshifts: {gas.redshift}"
        )

        # Two equal single redshifts stay a single redshift
        gas = make_gas(0.5, 2) + make_gas(0.5, 3)
        assert gas.redshift == 0.5 and np.ndim(gas.redshift) == 0, (
            "Adding two single redshifts should keep a single redshift"
        )

        # No redshift can't be combined with an array of them
        with pytest.raises(exceptions.InconsistentAddition):
            make_gas(np.array([1.0, 2.0]), 2) + make_gas(None, 3)

    def test_observed_frame_rejects_array_redshifts(self):
        """Test the observer frame methods refuse an array of redshifts.

        These don't support one redshift per line or coordinate yet, and
        must say so rather than fail obscurely or compute something wrong.
        """
        redshifts = np.array([1.0, 2.0])

        # Observed lines
        lines = LineCollection(
            line_ids=["H 1 6562.80A", "N 2 6583.45A"],
            lam=np.array([6562.8, 6583.45]) * angstrom,
            lum=np.array([1e40, 1e39]) * erg / s,
            cont=np.array([1e38, 1e37]) * erg / s / Hz,
        )
        with pytest.raises(exceptions.UnimplementedFunctionality):
            lines.get_flux(Planck18, redshifts)

        # Spatial to angular conversions
        with pytest.raises(exceptions.UnimplementedFunctionality):
            spatial_to_angular_at_z(
                unyt_array([1.0, 2.0], "kpc"), Planck18, redshifts
            )


class TestParticlesLosVelocities:
    """Tests for the line of sight velocities of particles."""

    @staticmethod
    def make_parts(velocities):
        """Create a particle component (Gas) with three particles.

        Args:
            velocities (unyt_array of float): The velocities to attach (or
                None).

        Returns:
            Gas: The particles, at (3, 0, 4), (0, 2, 0) and (1, 1, 1) Mpc.
        """
        return Gas(
            masses=unyt_array(np.ones(3), "Msun"),
            metallicities=np.full(3, 0.01),
            redshift=1.0,
            coordinates=unyt_array(
                [[3.0, 0.0, 4.0], [0.0, 2.0, 0.0], [1.0, 1.0, 1.0]], "Mpc"
            ),
            velocities=velocities,
            dust_to_metal_ratio=0.3,
        )

    def test_z_axis_without_an_observer(self):
        """Test the line of sight defaults to the z axis."""
        parts = self.make_parts(
            unyt_array(
                [[10.0, 0.0, 20.0], [5.0, -7.0, 3.0], [1.0, 2.0, -3.0]],
                "km/s",
            )
        )
        los = parts.get_los_velocities()

        # The z components, in the units of the velocities, without a copy
        assert los.units == parts.velocities.units
        np.testing.assert_array_equal(los.value, [20.0, 3.0, -3.0])
        assert np.shares_memory(los, parts._velocities)

    def test_radial_from_an_observer(self):
        """Test the line of sight runs from an observer to each particle."""
        parts = self.make_parts(
            unyt_array(
                [[10.0, 0.0, 20.0], [5.0, -7.0, 3.0], [1.0, 2.0, -3.0]],
                "km/s",
            )
        )

        # From the origin: (10 * 3 + 20 * 4) / 5, -7 along y, and nothing
        # along the diagonal
        los = parts.get_los_velocities(observer=unyt_array(np.zeros(3), "Mpc"))
        assert los.units == parts.velocities.units
        assert los.shape == (3,)
        np.testing.assert_allclose(los.value, [22.0, -7.0, 0.0], atol=1e-14)

        # From (3, 0, -1) Mpc, given in other units, the first particle is
        # along the z axis and the last along (-2, 1, 2) / 3
        observer = unyt_array([3000.0, 0.0, -1000.0], "kpc")
        los = parts.get_los_velocities(observer=observer)
        expected = [
            20.0,
            (5.0 * -3.0 + -7.0 * 2.0 + 3.0 * 1.0) / np.sqrt(14.0),
            (1.0 * -2.0 + 2.0 * 1.0 + -3.0 * 2.0) / 3.0,
        ]
        np.testing.assert_allclose(los.value, expected, rtol=1e-14)

        # A receding particle is positive and an approaching one negative
        away = self.make_parts(parts.coordinates.value * km / s)
        los = away.get_los_velocities(observer=unyt_array(np.zeros(3), "Mpc"))
        np.testing.assert_allclose(
            los.value, np.linalg.norm(parts.coordinates.value, axis=1)
        )
        towards = self.make_parts(-parts.coordinates.value * km / s)
        los = towards.get_los_velocities(
            observer=unyt_array(np.zeros(3), "Mpc")
        )
        assert np.all(los.value < 0)

    def test_undefined_lines_of_sight_raise(self):
        """Test missing velocities and particles at the observer raise."""
        velocities = unyt_array(np.ones((3, 3)), "km/s")
        parts = self.make_parts(velocities)

        # A particle at the observer has no direction
        with pytest.raises(exceptions.InconsistentArguments):
            parts.get_los_velocities(
                observer=unyt_array([0.0, 2.0, 0.0], "Mpc")
            )

        # The observer is one position, with units
        with pytest.raises(exceptions.InconsistentArguments):
            parts.get_los_velocities(observer=unyt_array(np.zeros(2), "Mpc"))
        with pytest.raises(exceptions.MissingUnits):
            parts.get_los_velocities(observer=np.zeros(3))

        # No velocities at all
        parts = self.make_parts(None)
        for observer in (None, unyt_array(np.zeros(3), "Mpc")):
            with pytest.raises(exceptions.InconsistentArguments):
                parts.get_los_velocities(observer=observer)
