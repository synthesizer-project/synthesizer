"""Test suite for synthesizer.parametric.morphology module.

This module provides end-to-end and unit tests for the following classes:

- MorphologyBase
- PointSource
- Gaussian2D
- Gaussian2DAnnuli
- Sersic2D
- Sersic2DAnnuli

Includes comprehensive tests comparing against astropy counterparts.
"""

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from astropy.modeling import models as astropy_models
from unyt import Msun, angstrom, kpc, mas, unyt_array, unyt_quantity, yr

from synthesizer import exceptions
from synthesizer.emission_models import IncidentEmission
from synthesizer.emissions import Sed
from synthesizer.imaging import Image, ImageCollection, SpectralCube
from synthesizer.instruments import FilterCollection, Instrument
from synthesizer.parametric import Stars
from synthesizer.parametric.morphology import (
    Annuli,
    Gaussian2D,
    Gaussian2DAnnuli,
    PerPopulation,
    PointSource,
    Sersic2D,
    Sersic2DAnnuli,
)
from synthesizer.photometry import PhotometryCollection

RESOLUTION = 0.1 * kpc  # Resolution for grid sampling
NPIX = (50, 50)  # Number of pixels in x and y
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)  # Cosmology for point source conversions
REDSHIFT = 0.5  # Redshift for cosmology-dependent tests


@pytest.fixture
def grid_coords():
    """Generate coordinate grids for tests.

    Returns:
        tuple: Meshgrid arrays (xx, yy) with units matching RESOLUTION.
    """
    x = unyt_array(np.linspace(-5, 5, NPIX[0]), RESOLUTION.units)
    y = unyt_array(np.linspace(-5, 5, NPIX[1]), RESOLUTION.units)
    return np.meshgrid(x, y)


class TestMorphologyBase:
    """Tests for base functionality provided by MorphologyBase."""

    def test_str_contains_class_name(self):
        """__str__ should include the class name in its output."""
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=0)
        assert "Gaussian2D".upper() in str(gauss)

    def test_get_density_grid_normalization(self):
        """The grid holds the fraction of the light inside the image.

        Light outside the field of view is lost rather than renormalised
        into it, so a unit Gaussian on a 5 kpc wide image holds
        erf(2.5 / sqrt(2))^2 of its light.
        """
        from scipy.special import erf

        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=0)
        grid = gauss.get_density_grid(RESOLUTION, NPIX)
        expected = erf(2.5 / np.sqrt(2)) ** 2
        assert pytest.approx(expected, rel=1e-5) == grid.sum()


class TestPointSource:
    """Tests for the PointSource morphology class."""

    def test_center_pixel_and_normalization(self):
        """Ensure PointSource places density in center pixel and normalizes."""
        ps = PointSource(
            offset=unyt_array([0, 0], kpc), cosmo=COSMO, redshift=REDSHIFT
        )
        grid = ps.get_density_grid(RESOLUTION, NPIX)
        assert np.count_nonzero(grid) == 1
        assert pytest.approx(1.0, rel=1e-6) == grid.sum()

    def test_offset_lands_in_its_pixel(self):
        """The sampled point source lands in the same pixel as the image.

        The coordinate grids have x along the first axis, so the offset's
        pixel must be found along the same axes.
        """
        ps = PointSource(offset=unyt_array([1.03, -2.02], kpc))
        xx, yy = ps._get_coordinate_grids(RESOLUTION, NPIX)
        grid, _ = ps.compute_density_grid(xx, yy)
        np.testing.assert_array_equal(
            np.argwhere(grid),
            np.argwhere(ps.get_density_grid(RESOLUTION, NPIX)),
        )
        i, j = np.argwhere(grid)[0]
        res = float(RESOLUTION.ndview)
        assert pytest.approx(1.03, abs=res) == float(xx[i, j].ndview)
        assert pytest.approx(-2.02, abs=res) == float(yy[i, j].ndview)

    def test_offset_without_units_raises(self):
        """Initializing PointSource without units raises TypeError."""
        with pytest.raises(exceptions.MissingUnits):
            PointSource(offset=[1, 1])

    def test_mismatched_grid_units_raises(self):
        """Using resolution in mas raises InconsistentArguments."""
        ps = PointSource(offset=unyt_array([1, 1], kpc))
        factor = COSMO.kpc_proper_per_arcmin(REDSHIFT).to("kpc/mas").value
        res_mas = (RESOLUTION.to("kpc").value * factor) * mas
        with pytest.raises(exceptions.InconsistentArguments):
            ps.get_density_grid(res_mas, NPIX)


class TestGaussian2D:
    """Tests for the Gaussian2D morphology class."""

    def test_unit_mismatch_in_compute(self, grid_coords):
        """Test incompatible units to compute_density_grid."""
        xx, yy = grid_coords
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=0)
        with pytest.raises(exceptions.InconsistentUnits):
            gauss.compute_density_grid(xx, yy.value * mas)

    def test_get_density_grid_shape(self):
        """get_density_grid should return an array of shape NPIX."""
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=0)
        grid = gauss.get_density_grid(RESOLUTION, NPIX)
        assert grid.shape == NPIX


class TestGaussian2DAnnuli:
    """Tests for the Gaussian2DAnnuli morphology class."""

    def test_annulus_normalised_to_itself(self):
        """A single annulus should be normalised over its own pixels."""
        radii = unyt_array([1.0, 2.0], kpc)
        ga_ann = Gaussian2DAnnuli(
            0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, radii=radii, rho=0
        )
        shell0 = ga_ann.get_density_grid(RESOLUTION, NPIX, annulus=0)
        assert np.isclose(shell0.sum(), 1.0)

    def test_outside_annulus_zero(self):
        """Pixels wholly outside the specified annulus should be zero."""
        radii = unyt_array([0.5, 1.5], kpc)
        ga_ann = Gaussian2DAnnuli(
            0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, radii=radii, rho=0
        )
        shell1 = ga_ann.get_density_grid(RESOLUTION, NPIX, annulus=1)
        half = RESOLUTION.value / 2
        x = RESOLUTION.value * (np.arange(NPIX[0]) - (NPIX[0] - 1) / 2)
        y = RESOLUTION.value * (np.arange(NPIX[1]) - (NPIX[1] - 1) / 2)
        xx, yy = np.abs(np.meshgrid(x, y))
        nearest = np.hypot(
            np.clip(xx - half, 0, None), np.clip(yy - half, 0, None)
        )
        furthest = np.hypot(xx + half, yy + half)
        # Annulus 1 is everything beyond 1.5 kpc
        assert np.all(shell1[furthest <= 1.5] == 0)
        assert np.all(shell1[nearest >= 1.5] > 0)

    def test_invalid_annulus_index_raises(self):
        """Requesting an out-of-range annulus index should raise ValueError."""
        radii = unyt_array([1.0, 2.0], kpc)
        ga_ann = Gaussian2DAnnuli(
            0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, radii=radii, rho=0
        )
        with pytest.raises(exceptions.InconsistentArguments):
            ga_ann.get_density_grid(RESOLUTION, NPIX, annulus=5)


class TestSersic2D:
    """Tests for the Sersic2D morphology class."""

    def test_shape_and_normalization(self):
        """get_density_grid should return normalized grid of correct shape."""
        s2 = Sersic2D(
            r_eff=3 * kpc,
            amplitude=1,
            sersic_index=1,
            x_0=0 * kpc,
            y_0=0 * kpc,
            theta=0,
            ellipticity=0,
            cosmo=COSMO,
            redshift=REDSHIFT,
        )
        grid = s2.get_density_grid(RESOLUTION, NPIX)
        assert grid.shape == NPIX
        assert grid.sum() < 1.0

        # An image much wider than the profile holds all of its light
        wide = s2.get_density_grid(1 * kpc, NPIX)
        assert pytest.approx(1.0, rel=1e-4) == wide.sum()

    def test_compute_density_grid_shape(self, grid_coords):
        """Ensure compute_density_grid returns correct shape."""
        xx, yy = grid_coords
        s2 = Sersic2D(
            r_eff=3 * kpc,
            amplitude=1,
            sersic_index=1,
            x_0=0 * kpc,
            y_0=0 * kpc,
            theta=0,
            ellipticity=0,
        )
        out, _ = s2.compute_density_grid(xx, yy)
        assert out.shape == xx.shape


class TestSersic2DAnnuli:
    """Tests for the Sersic2DAnnuli morphology class."""

    def test_annulus_normalised_to_itself(self):
        """A single annulus should be normalised over its own pixels."""
        radii = unyt_array([1.0, 2.0, 3.0], kpc)
        s_ann = Sersic2DAnnuli(
            r_eff=3 * kpc,
            radii=radii,
            amplitude=1,
            sersic_index=1,
            x_0=0 * kpc,
            y_0=0 * kpc,
            theta=0,
            ellipticity=0,
            cosmo=COSMO,
            redshift=REDSHIFT,
        )
        s = Sersic2D(
            r_eff=3 * kpc,
            amplitude=1,
            sersic_index=1,
            x_0=0 * kpc,
            y_0=0 * kpc,
            theta=0,
            ellipticity=0,
            cosmo=COSMO,
            redshift=REDSHIFT,
        )
        full = s.get_density_grid(RESOLUTION, NPIX)
        shell1 = s_ann.get_density_grid(RESOLUTION, NPIX, annulus=1)
        assert np.isclose(shell1.sum(), 1.0)
        assert np.count_nonzero(shell1) < np.count_nonzero(full)

    def test_invalid_annulus_index_raises(self):
        """Negative annulus index should raise ValueError."""
        radii = unyt_array([1.0, 2.0], kpc)
        s_ann = Sersic2DAnnuli(
            r_eff=3 * kpc,
            radii=radii,
            amplitude=1,
            sersic_index=1,
            x_0=0 * kpc,
            y_0=0 * kpc,
            theta=0,
            ellipticity=0,
            cosmo=COSMO,
            redshift=REDSHIFT,
        )
        with pytest.raises(exceptions.InconsistentArguments):
            s_ann.get_density_grid(RESOLUTION, NPIX, annulus=-1)


class TestAstropyCompatibility:
    """Test compatibility with astropy.modeling counterparts."""

    def test_gaussian2d_vs_astropy(self, grid_coords):
        """Compare Gaussian2D results with astropy counterpart."""
        xx, yy = grid_coords

        # Test parameters (in value form for astropy)
        x_mean = 0.5
        y_mean = -0.3
        x_stddev = 1.2
        y_stddev = 0.8

        # Synthesizer Gaussian2D (with units)
        synth_gauss = Gaussian2D(
            x_mean * kpc, y_mean * kpc, x_stddev * kpc, y_stddev * kpc, rho=0
        )
        synth_density, synth_norm = synth_gauss.compute_density_grid(xx, yy)

        # Astropy Gaussian2D (without units)
        astropy_gauss = astropy_models.Gaussian2D(
            amplitude=1,
            x_mean=x_mean,
            y_mean=y_mean,
            x_stddev=x_stddev,
            y_stddev=y_stddev,
        )
        astropy_density = astropy_gauss(xx.value, yy.value)

        # Normalize astropy result to match synthesizer
        astropy_norm = np.sum(astropy_density)
        astropy_density_normalized = astropy_density / astropy_norm
        synth_density_normalized = synth_density / synth_norm

        # Compare normalized results (should be very close)
        np.testing.assert_allclose(
            synth_density_normalized,
            astropy_density_normalized,
            rtol=1e-10,
            err_msg="Synthesizer Gaussian2D differs from astropy counterpart",
        )

    def test_sersic2d_vs_astropy(self, grid_coords):
        """Compare Sersic2D results with astropy.modeling.models.Sersic2D."""
        xx, yy = grid_coords

        # Test parameters
        amplitude = 1.5
        r_eff = 2.0
        n = 2.0
        x_0 = 0.2
        y_0 = -0.1
        ellip = 0.3
        theta = np.pi / 6

        # Synthesizer Sersic2D
        synth_sersic = Sersic2D(
            r_eff=r_eff * kpc,
            amplitude=amplitude,
            sersic_index=n,
            x_0=x_0 * kpc,
            y_0=y_0 * kpc,
            theta=theta,
            ellipticity=ellip,
        )
        synth_density, synth_norm = synth_sersic.compute_density_grid(xx, yy)

        # Astropy Sersic2D
        astropy_sersic = astropy_models.Sersic2D(
            amplitude=amplitude,
            r_eff=r_eff,
            n=n,
            x_0=x_0,
            y_0=y_0,
            ellip=ellip,
            theta=theta,
        )
        astropy_density = astropy_sersic(xx.value, yy.value)

        # Normalize both for comparison
        astropy_norm = np.sum(astropy_density)
        astropy_density_normalized = astropy_density / astropy_norm
        synth_density_normalized = synth_density / synth_norm

        # Compare normalized results
        np.testing.assert_allclose(
            synth_density_normalized,
            astropy_density_normalized,
            rtol=1e-10,
            err_msg="Synthesizer Sersic2D differs from astropy counterpart",
        )

    def test_sersic2d_special_cases_vs_astropy(self, grid_coords):
        """Test special Sersic index cases against astropy."""
        xx, yy = grid_coords

        # Test n=1 (exponential profile)
        for n in [0.5, 1.0, 2.0, 4.0, 8.0]:
            synth_sersic = Sersic2D(
                r_eff=1.5 * kpc,
                amplitude=1.0,
                sersic_index=n,
                x_0=0 * kpc,
                y_0=0 * kpc,
                theta=0,
                ellipticity=0,
            )
            synth_density, synth_norm = synth_sersic.compute_density_grid(
                xx, yy
            )

            astropy_sersic = astropy_models.Sersic2D(
                amplitude=1.0,
                r_eff=1.5,
                n=n,
                x_0=0,
                y_0=0,
                ellip=0,
                theta=0,
            )
            astropy_density = astropy_sersic(xx.value, yy.value)

            # Normalize and compare
            astropy_norm = np.sum(astropy_density)
            np.testing.assert_allclose(
                synth_density / synth_norm,
                astropy_density / astropy_norm,
                rtol=1e-10,
                err_msg=f"Sersic profiles differ for n={n}",
            )


class TestParameterValidation:
    """Test parameter validation for all morphology classes."""

    def test_gaussian2d_parameter_validation(self):
        """Test parameter validation for Gaussian2D."""
        # Valid parameters
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=0)
        assert gauss.x_mean == 0 * kpc
        assert gauss.y_mean == 0 * kpc
        assert gauss.stddev_x == 1 * kpc
        assert gauss.stddev_y == 1 * kpc
        assert gauss.rho == 0

        # Test correlation coefficient bounds
        gauss_corr = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=0.5)
        assert gauss_corr.rho == 0.5

        # Test negative correlation
        gauss_neg_corr = Gaussian2D(
            0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, rho=-0.8
        )
        assert gauss_neg_corr.rho == -0.8

    def test_sersic2d_parameter_validation(self):
        """Test parameter validation for Sersic2D."""
        # Valid parameters
        sersic = Sersic2D(
            r_eff=2 * kpc,
            amplitude=1.5,
            sersic_index=4.0,
            x_0=0.5 * kpc,
            y_0=-0.3 * kpc,
            theta=np.pi / 4,
            ellipticity=0.7,
        )
        assert sersic.r_eff == 2 * kpc
        assert sersic.amplitude == 1.5
        assert sersic.sersic_index == 4.0
        assert sersic.x_0 == 0.5 * kpc
        assert sersic.y_0 == -0.3 * kpc
        assert sersic.theta == np.pi / 4
        assert sersic.ellipticity == 0.7

        # Test fractional Sersic indices
        sersic_frac = Sersic2D(r_eff=1 * kpc, sersic_index=1.5)
        assert sersic_frac.sersic_index == 1.5

    def test_point_source_parameter_validation(self):
        """Test parameter validation for PointSource."""
        # Test with kpc offset
        ps_kpc = PointSource(offset=unyt_array([1.0, -0.5], kpc))
        assert np.allclose(ps_kpc.offset_kpc.value, [1.0, -0.5])

        # Test with mas offset
        ps_mas = PointSource(offset=unyt_array([100, -50], mas))
        assert np.allclose(ps_mas.offset_mas.value, [100, -50])

        # Test zero offset
        ps_zero = PointSource(offset=unyt_array([0, 0], kpc))
        assert np.allclose(ps_zero.offset_kpc.value, [0, 0])

    def test_annuli_parameter_validation(self):
        """Test parameter validation for annuli classes."""
        radii = unyt_array([0.5, 1.5, 3.0], kpc)

        # Gaussian2DAnnuli
        gauss_ann = Gaussian2DAnnuli(
            0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, radii=radii
        )
        assert len(gauss_ann.radii) == len(radii) + 1  # +1 for infinity
        assert gauss_ann.n_annuli == len(radii)

        # Sersic2DAnnuli
        sersic_ann = Sersic2DAnnuli(
            r_eff=2 * kpc, radii=radii, x_0=0 * kpc, y_0=0 * kpc
        )
        assert len(sersic_ann.radii) == len(radii) + 1
        assert sersic_ann.n_annuli == len(radii)


class TestEdgeCases:
    """Test edge cases and extreme parameter values."""

    def test_zero_standard_deviation_gaussian(self):
        """Test Gaussian2D behavior with very small standard deviations."""
        # Small but reasonable standard deviations (very small ones lead to
        # numerical issues with extremely narrow peaks)
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 0.01 * kpc, 0.01 * kpc, rho=0)
        xx = unyt_array(np.linspace(-1, 1, 50), kpc)
        yy = unyt_array(np.linspace(-1, 1, 50), kpc)
        xx_grid, yy_grid = np.meshgrid(xx, yy)

        density, norm = gauss.compute_density_grid(xx_grid, yy_grid)
        assert np.isfinite(density).all(), "Density should be finite"
        assert norm > 0, "Normalization should be positive"

    def test_extreme_sersic_indices(self, grid_coords):
        """Test Sersic2D with extreme Sersic indices."""
        xx, yy = grid_coords

        # Very small Sersic index
        sersic_small = Sersic2D(r_eff=1 * kpc, sersic_index=0.1)
        density_small, norm_small = sersic_small.compute_density_grid(xx, yy)
        assert np.isfinite(density_small).all()
        assert norm_small > 0

        # Large Sersic index
        sersic_large = Sersic2D(r_eff=1 * kpc, sersic_index=10.0)
        density_large, norm_large = sersic_large.compute_density_grid(xx, yy)
        assert np.isfinite(density_large).all()
        assert norm_large > 0

    def test_high_ellipticity_sersic(self, grid_coords):
        """Test Sersic2D with high ellipticity."""
        xx, yy = grid_coords

        # High ellipticity (but not 1.0 to avoid division issues)
        sersic_ellip = Sersic2D(
            r_eff=1 * kpc, sersic_index=2.0, ellipticity=0.99
        )
        density, norm = sersic_ellip.compute_density_grid(xx, yy)
        assert np.isfinite(density).all()
        assert norm > 0

    def test_large_offsets(self, grid_coords):
        """Test morphologies with large coordinate offsets."""
        xx, yy = grid_coords

        # Gaussian with large offset
        gauss_offset = Gaussian2D(10 * kpc, -8 * kpc, 1 * kpc, 1 * kpc, rho=0)
        density, norm = gauss_offset.compute_density_grid(xx, yy)
        assert np.isfinite(density).all()

        # Sersic with large offset
        sersic_offset = Sersic2D(r_eff=1 * kpc, x_0=15 * kpc, y_0=-12 * kpc)
        density, norm = sersic_offset.compute_density_grid(xx, yy)
        assert np.isfinite(density).all()


class TestUnitCompatibility:
    """Test unit compatibility and conversions."""

    def test_mixed_unit_errors(self):
        """Test that mixed units raise appropriate errors."""
        # Gaussian2D with mismatched units should raise during computation
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc)

        xx_kpc = unyt_array(np.linspace(-5, 5, 10), kpc)
        yy_mas = unyt_array(np.linspace(-5, 5, 10), mas)
        xx_grid, yy_grid = np.meshgrid(xx_kpc, yy_mas)

        with pytest.raises(exceptions.InconsistentUnits):
            gauss.compute_density_grid(xx_grid, yy_grid)

    def test_sersic_unit_mismatch_errors(self):
        """Test Sersic2D unit mismatch errors."""
        # Create Sersic with kpc units
        sersic = Sersic2D(r_eff=1 * kpc, x_0=0 * kpc, y_0=0 * kpc)

        # Try to use with mas coordinate grids
        xx_mas = unyt_array(np.linspace(-100, 100, 10), mas)
        yy_mas = unyt_array(np.linspace(-100, 100, 10), mas)
        xx_grid, yy_grid = np.meshgrid(xx_mas, yy_mas)

        with pytest.raises(exceptions.InconsistentUnits):
            sersic.compute_density_grid(xx_grid, yy_grid)

    def test_point_source_unit_consistency(self):
        """Test PointSource unit consistency requirements."""
        # PointSource with kpc offset should work with kpc grids
        ps_kpc = PointSource(offset=unyt_array([0, 0], kpc))
        xx_kpc = unyt_array(np.linspace(-2, 2, 10), kpc)
        yy_kpc = unyt_array(np.linspace(-2, 2, 10), kpc)
        xx_grid, yy_grid = np.meshgrid(xx_kpc, yy_kpc)

        density, norm = ps_kpc.compute_density_grid(xx_grid, yy_grid)
        assert np.count_nonzero(density) == 1
        assert norm == 1.0

    def test_cosmology_unit_conversions(self):
        """Test cosmology-dependent unit conversions."""
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        redshift = 1.0

        # PointSource with cosmology should handle both kpc and mas
        ps = PointSource(
            offset=unyt_array([1, 0], kpc), cosmo=cosmo, redshift=redshift
        )

        # Should have both kpc and mas offsets after cosmology conversion
        assert ps.offset_kpc is not None
        assert ps.offset_mas is not None

        # Test Sersic with cosmology
        sersic = Sersic2D(r_eff=2 * kpc, cosmo=cosmo, redshift=redshift)

        # Should have both kpc and mas effective radii
        assert sersic.r_eff_kpc is not None
        assert sersic.r_eff_mas is not None


class TestNormalization:
    """Test normalization properties across all morphologies."""

    def test_gaussian_normalization_invariance(self):
        """Test that Gaussian normalization is independent of parameters."""
        test_params = [
            (0, 0, 1, 1, 0),
            (2, -1, 0.5, 2, 0.3),
            (-1, 3, 3, 0.2, -0.7),
        ]

        for x_mean, y_mean, sx, sy, rho in test_params:
            gauss = Gaussian2D(
                x_mean * kpc, y_mean * kpc, sx * kpc, sy * kpc, rho=rho
            )
            # An image much wider than the profile holds all of its light
            grid = gauss.get_density_grid(1 * kpc, NPIX)
            assert pytest.approx(1.0, rel=1e-4) == grid.sum()

    def test_sersic_normalization_invariance(self):
        """Test that Sersic normalization is independent of parameters."""
        test_params = [
            (1, 1, 0, 0, 0, 0),
            (2, 4, 1, -1, 0.5, np.pi / 4),
            (0.5, 8, -2, 2, 0.8, np.pi / 2),
        ]

        for r_eff, n, x0, y0, ellip, theta in test_params:
            sersic = Sersic2D(
                r_eff=r_eff * kpc,
                sersic_index=n,
                x_0=x0 * kpc,
                y_0=y0 * kpc,
                ellipticity=ellip,
                theta=theta,
            )
            # An image much wider than the profile holds all of its light,
            # however cuspy the profile is
            grid = sersic.get_density_grid(5 * kpc, (400, 400))
            assert pytest.approx(1.0, rel=1e-4) == grid.sum()

    def test_annuli_normalization_consistency(self):
        """Test that every annulus, including the last, is normalised."""
        radii = unyt_array([0.5, 1.0, 2.0], kpc)

        # Gaussian annuli
        gauss_ann = Gaussian2DAnnuli(
            0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc, radii=radii
        )

        # Each annulus is normalised over its own pixels
        for i in range(gauss_ann.n_annuli):
            ann_grid = gauss_ann.get_density_grid(RESOLUTION, NPIX, annulus=i)
            assert np.isclose(ann_grid.sum(), 1.0)


class TestParameterRecovery:
    """Test that input parameters can be recovered from morphology objects."""

    def test_gaussian2d_parameter_recovery(self):
        """Test that Gaussian2D input parameters are stored and recoverable."""
        # Define test parameters
        x_mean = 1.5 * kpc
        y_mean = -0.8 * kpc
        stddev_x = 2.3 * kpc
        stddev_y = 1.1 * kpc
        rho = 0.6

        # Create Gaussian2D
        gauss = Gaussian2D(x_mean, y_mean, stddev_x, stddev_y, rho=rho)

        # Verify all parameters are recoverable
        assert gauss.x_mean == x_mean
        assert gauss.y_mean == y_mean
        assert gauss.stddev_x == stddev_x
        assert gauss.stddev_y == stddev_y
        assert gauss.rho == rho

    def test_sersic2d_parameter_recovery(self):
        """Test that Sersic2D input parameters are stored and recoverable."""
        # Define test parameters
        r_eff = 3.7 * kpc
        amplitude = 2.5
        sersic_index = 2.8
        x_0 = 0.9 * kpc
        y_0 = -1.2 * kpc
        theta = np.pi / 3
        ellipticity = 0.4

        # Create Sersic2D
        sersic = Sersic2D(
            r_eff=r_eff,
            amplitude=amplitude,
            sersic_index=sersic_index,
            x_0=x_0,
            y_0=y_0,
            theta=theta,
            ellipticity=ellipticity,
        )

        # Verify all parameters are recoverable
        assert sersic.r_eff == r_eff
        assert sersic.amplitude == amplitude
        assert sersic.sersic_index == sersic_index
        assert sersic.x_0 == x_0
        assert sersic.y_0 == y_0
        assert sersic.theta == theta
        assert sersic.ellipticity == ellipticity

    def test_point_source_parameter_recovery(self):
        """Test PointSource input parameters are stored and recoverable."""
        # Test with kpc offset
        offset_kpc = unyt_array([2.1, -1.7], kpc)
        ps_kpc = PointSource(offset=offset_kpc)

        assert np.allclose(ps_kpc.offset_kpc.value, offset_kpc.value)
        assert ps_kpc.offset_kpc.units == offset_kpc.units

        # Test with mas offset
        offset_mas = unyt_array([150, -200], mas)
        ps_mas = PointSource(offset=offset_mas)

        assert np.allclose(ps_mas.offset_mas.value, offset_mas.value)
        assert ps_mas.offset_mas.units == offset_mas.units

    def test_sersic2d_cosmology_parameter_recovery(self):
        """Test Sersic2D parameter recovery with cosmology conversions."""
        cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        redshift = 1.5
        r_eff = 2.0 * kpc

        # Create Sersic with cosmology
        sersic = Sersic2D(r_eff=r_eff, cosmo=cosmo, redshift=redshift)

        # Original parameters should be recoverable
        assert sersic.r_eff == r_eff
        assert sersic.cosmo == cosmo
        assert sersic.redshift == redshift

        # Both kpc and mas versions should be available
        assert sersic.r_eff_kpc is not None
        assert sersic.r_eff_mas is not None
        assert sersic.r_eff_kpc == r_eff  # Original was in kpc

    def test_annuli_parameter_recovery(self):
        """Test that annuli morphology parameters are recoverable."""
        radii = unyt_array([0.5, 1.5, 3.0], kpc)

        # Gaussian2DAnnuli
        gauss_ann = Gaussian2DAnnuli(
            1 * kpc, -0.5 * kpc, 0.8 * kpc, 1.2 * kpc, radii=radii, rho=0.3
        )

        # Parent class parameters should be recoverable
        assert gauss_ann.x_mean == 1 * kpc
        assert gauss_ann.y_mean == -0.5 * kpc
        assert gauss_ann.stddev_x == 0.8 * kpc
        assert gauss_ann.stddev_y == 1.2 * kpc
        assert gauss_ann.rho == 0.3

        # Annuli-specific parameters (note: radii gets infinity appended)
        assert np.allclose(gauss_ann.radii[:-1].value, radii.value)
        assert gauss_ann.radii[:-1].units == radii.units
        assert gauss_ann.n_annuli == len(radii)

        # Sersic2DAnnuli
        sersic_ann = Sersic2DAnnuli(
            r_eff=2.5 * kpc,
            radii=radii,
            amplitude=1.8,
            sersic_index=3.2,
            x_0=0.3 * kpc,
            y_0=-0.7 * kpc,
            theta=np.pi / 6,
            ellipticity=0.6,
        )

        # Parent class parameters should be recoverable
        assert sersic_ann.r_eff == 2.5 * kpc
        assert sersic_ann.amplitude == 1.8
        assert sersic_ann.sersic_index == 3.2
        assert sersic_ann.x_0 == 0.3 * kpc
        assert sersic_ann.y_0 == -0.7 * kpc
        assert sersic_ann.theta == np.pi / 6
        assert sersic_ann.ellipticity == 0.6

        # Annuli-specific parameters
        assert np.allclose(sersic_ann.radii[:-1].value, radii.value)
        assert sersic_ann.radii[:-1].units == radii.units
        assert sersic_ann.n_annuli == len(radii)


class TestProfileFitting:
    """Test parameter recovery through profile fitting."""

    def test_sersic_parameter_fitting_recovery(self, grid_coords):
        """Test Sersic parameters can be recovered by fitting the profile."""
        from scipy.optimize import curve_fit

        xx, yy = grid_coords

        # Known input parameters (use simpler values for robust fitting)
        true_amplitude = 1.0
        true_r_eff = 1.5  # kpc
        true_n = 1.0  # exponential profile
        true_x_0 = 0.2  # kpc - smaller offset
        true_y_0 = -0.1  # kpc - smaller offset
        true_ellip = 0.2  # lower ellipticity
        true_theta = np.pi / 8  # smaller rotation

        # Create Sersic profile with known parameters
        sersic = Sersic2D(
            r_eff=true_r_eff * kpc,
            amplitude=true_amplitude,
            sersic_index=true_n,
            x_0=true_x_0 * kpc,
            y_0=true_y_0 * kpc,
            theta=true_theta,
            ellipticity=true_ellip,
        )

        # Generate density grid
        density, _ = sersic.compute_density_grid(xx, yy)

        # Define fitting function that matches Sersic2D implementation
        def sersic_model(coords, amplitude, r_eff, n, x_0, y_0, ellip, theta):
            x, y = coords
            # Apply coordinate transformation (same as in Sersic2D)
            a = (x - x_0) * np.cos(theta) + (y - y_0) * np.sin(theta)
            b = -(x - x_0) * np.sin(theta) + (y - y_0) * np.cos(theta)

            # Compute elliptical radius
            radius = np.sqrt(a**2 + (b / (1 - ellip)) ** 2)

            # Sersic profile (same formula as in compute_density_grid)
            import scipy.special

            b_n = scipy.special.gammaincinv(2 * n, 0.5)
            profile = amplitude * np.exp(
                -b_n * ((radius / r_eff) ** (1.0 / n) - 1.0)
            )
            return profile

        # Prepare data for fitting
        coords = (xx.value.ravel(), yy.value.ravel())
        data = density.ravel()

        # Initial guess (slightly perturbed from true values)
        p0 = [
            true_amplitude * 1.1,
            true_r_eff * 0.9,
            true_n * 1.05,
            true_x_0 * 1.2,
            true_y_0 * 0.8,
            true_ellip * 1.1,
            true_theta * 0.95,
        ]

        # Fit the profile
        popt, _ = curve_fit(sersic_model, coords, data, p0=p0, maxfev=2000)

        (
            fit_amplitude,
            fit_r_eff,
            fit_n,
            fit_x_0,
            fit_y_0,
            fit_ellip,
            fit_theta,
        ) = popt

        # Check parameter recovery (allow tolerance for numerical fitting)
        assert abs(fit_amplitude - true_amplitude) < 0.1, (
            f"Amplitude: expected {true_amplitude}, got {fit_amplitude}"
        )
        assert abs(fit_r_eff - true_r_eff) < 0.2, (
            f"r_eff: expected {true_r_eff}, got {fit_r_eff}"
        )
        assert abs(fit_n - true_n) < 0.2, (
            f"Sersic index: expected {true_n}, got {fit_n}"
        )
        assert abs(fit_x_0 - true_x_0) < 0.2, (
            f"x_0: expected {true_x_0}, got {fit_x_0}"
        )
        assert abs(fit_y_0 - true_y_0) < 0.2, (
            f"y_0: expected {true_y_0}, got {fit_y_0}"
        )
        assert abs(fit_ellip - true_ellip) < 0.1, (
            f"Ellipticity: expected {true_ellip}, got {fit_ellip}"
        )
        assert abs(fit_theta - true_theta) < 0.2, (
            f"Theta: expected {true_theta}, got {fit_theta}"
        )

    def test_gaussian_parameter_fitting_recovery(self, grid_coords):
        """Test Gaussian parameters can be recovered by fitting the profile."""
        from scipy.optimize import curve_fit

        xx, yy = grid_coords

        # Known input parameters (use simpler values for robust fitting)
        true_x_mean = 0.3  # kpc - smaller offset
        true_y_mean = -0.2  # kpc - smaller offset
        true_stddev_x = 1.2  # kpc
        true_stddev_y = 1.0  # kpc
        true_rho = 0.2  # lower correlation

        # Create Gaussian profile with known parameters
        gauss = Gaussian2D(
            true_x_mean * kpc,
            true_y_mean * kpc,
            true_stddev_x * kpc,
            true_stddev_y * kpc,
            rho=true_rho,
        )

        # Generate density grid
        density, _ = gauss.compute_density_grid(xx, yy)

        # Define fitting function that matches Gaussian2D implementation
        def gaussian_model(coords, x_mean, y_mean, stddev_x, stddev_y, rho):
            x, y = coords

            # Covariance matrix (same as in Gaussian2D)
            cov_mat = np.array(
                [
                    [stddev_x**2, rho * stddev_x * stddev_y],
                    [rho * stddev_x * stddev_y, stddev_y**2],
                ]
            )

            # Invert covariance matrix
            inv_cov = np.linalg.inv(cov_mat)
            det_cov = np.linalg.det(cov_mat)

            # Position deviations
            dx = x - x_mean
            dy = y - y_mean

            # Coefficient
            coeff = 1 / (2 * np.pi * np.sqrt(det_cov))

            # Exponent calculation
            exp_term = (
                dx**2 * inv_cov[0, 0]
                + 2 * dx * dy * inv_cov[0, 1]
                + dy**2 * inv_cov[1, 1]
            )

            return coeff * np.exp(-0.5 * exp_term)

        # Prepare data for fitting
        coords = (xx.value.ravel(), yy.value.ravel())
        data = density.ravel()

        # Initial guess (slightly perturbed from true values)
        p0 = [
            true_x_mean * 1.1,
            true_y_mean * 0.9,
            true_stddev_x * 1.05,
            true_stddev_y * 0.95,
            true_rho * 1.1,
        ]

        # Fit the profile
        popt, _ = curve_fit(gaussian_model, coords, data, p0=p0, maxfev=2000)

        fit_x_mean, fit_y_mean, fit_stddev_x, fit_stddev_y, fit_rho = popt

        # Check parameter recovery
        assert abs(fit_x_mean - true_x_mean) < 0.1, (
            f"x_mean: expected {true_x_mean}, got {fit_x_mean}"
        )
        assert abs(fit_y_mean - true_y_mean) < 0.1, (
            f"y_mean: expected {true_y_mean}, got {fit_y_mean}"
        )
        assert abs(fit_stddev_x - true_stddev_x) < 0.1, (
            f"stddev_x: expected {true_stddev_x}, got {fit_stddev_x}"
        )
        assert abs(fit_stddev_y - true_stddev_y) < 0.1, (
            f"stddev_y: expected {true_stddev_y}, got {fit_stddev_y}"
        )
        assert abs(fit_rho - true_rho) < 0.1, (
            f"rho: expected {true_rho}, got {fit_rho}"
        )

    def test_simple_sersic_cases_fitting(self, grid_coords):
        """Test parameter recovery for simple Sersic cases (centered)."""
        from scipy.optimize import curve_fit

        xx, yy = grid_coords

        # Test simple cases that should fit reliably
        test_cases = [
            {"r_eff": 1.5, "n": 1.0, "amp": 1.0},  # Exponential
            {"r_eff": 2.0, "n": 4.0, "amp": 1.0},  # de Vaucouleurs
        ]

        for case in test_cases:
            true_r_eff = case["r_eff"]
            true_n = case["n"]
            true_amp = case["amp"]

            # Create simple centered Sersic profile
            sersic = Sersic2D(
                r_eff=true_r_eff * kpc,
                amplitude=true_amp,
                sersic_index=true_n,
                x_0=0 * kpc,
                y_0=0 * kpc,
                theta=0,
                ellipticity=0,
            )

            density, _ = sersic.compute_density_grid(xx, yy)

            # Simple 3-parameter model for centered, circular profiles
            def simple_sersic(coords, amplitude, r_eff, n):
                x, y = coords
                radius = np.sqrt(x**2 + y**2)
                import scipy.special

                b_n = scipy.special.gammaincinv(2 * n, 0.5)
                return amplitude * np.exp(
                    -b_n * ((radius / r_eff) ** (1.0 / n) - 1.0)
                )

            coords = (xx.value.ravel(), yy.value.ravel())
            data = density.ravel()

            # Use better initial guess for simple cases
            p0 = [true_amp, true_r_eff, true_n]

            popt, _ = curve_fit(
                simple_sersic, coords, data, p0=p0, maxfev=1000
            )
            fit_amp, fit_r_eff, fit_n = popt

            # Stricter tolerance for simple cases
            assert abs(fit_amp - true_amp) < 0.05, (
                f"Case {case}: Amplitude exp {true_amp}, got {fit_amp}"
            )
            assert abs(fit_r_eff - true_r_eff) < 0.1, (
                f"Case {case}: r_eff exp {true_r_eff}, got {fit_r_eff}"
            )
            assert abs(fit_n - true_n) < 0.1, (
                f"Case {case}: Sersic index expected {true_n}, got {fit_n}"
            )


class TestAnnuliFixes:
    """Tests for annulus construction, indexing and selection."""

    def test_sersic_annuli_default_centre(self):
        """Test Sersic2DAnnuli can be created with its default centre."""
        s_ann = Sersic2DAnnuli(r_eff=2 * kpc, radii=unyt_array([1.0], kpc))
        assert s_ann.x_0 == 0 * kpc and s_ann.y_0 == 0 * kpc

    def test_last_annulus_is_valid(self):
        """Test the outermost annulus (out to infinity) can be requested."""
        s_ann = Sersic2DAnnuli(r_eff=2 * kpc, radii=unyt_array([1.0], kpc))
        grid = s_ann.get_density_grid(
            RESOLUTION, NPIX, annulus=s_ann.n_annuli - 1
        )
        assert np.isclose(grid.sum(), 1.0)
        with pytest.raises(exceptions.InconsistentArguments):
            s_ann.get_density_grid(RESOLUTION, NPIX, annulus=s_ann.n_annuli)

    def test_infinite_last_radius_not_duplicated(self):
        """Test an explicit infinite last radius is not appended again."""
        radii = unyt_array([1.0, np.inf], kpc)
        s_ann = Sersic2DAnnuli(r_eff=2 * kpc, radii=radii)
        assert s_ann.n_annuli == 1

    def test_annulus_from_instantiation(self):
        """Test the annulus given at instantiation is used by default."""
        radii = unyt_array([1.0, 2.0], kpc)
        s_ann = Sersic2DAnnuli(r_eff=2 * kpc, radii=radii, annulus=1)
        assert np.array_equal(
            s_ann.get_density_grid(RESOLUTION, NPIX),
            s_ann.get_density_grid(RESOLUTION, NPIX, annulus=1),
        )

    def test_missing_annulus_raises(self):
        """Test a density grid without any annulus index raises."""
        s_ann = Sersic2DAnnuli(r_eff=2 * kpc, radii=unyt_array([1.0], kpc))
        with pytest.raises(exceptions.InconsistentArguments):
            s_ann.get_density_grid(RESOLUTION, NPIX)

    def test_annulus_imaging(self, test_grid):
        """Test a Stars with an annulus morphology can be imaged.

        The annulus image should carry the full luminosity of the Stars.
        """
        filters = FilterCollection(
            tophat_dict={
                "f1": {"lam_eff": 2000 * angstrom, "lam_fwhm": 400 * angstrom}
            },
            new_lam=test_grid.lam,
        )
        stars = Stars(
            test_grid.log10ages,
            test_grid.metallicities,
            sf_hist=1e7 * yr,
            metal_dist=0.01,
            initial_mass=1e9 * Msun,
            morphology=Sersic2DAnnuli(
                r_eff=2 * kpc,
                radii=unyt_array([1.0, 3.0], kpc),
                annulus=1,
            ),
        )
        stars.get_spectra(IncidentEmission(test_grid, label="int"))
        stars.get_photo_lnu(filters)
        imgs = stars.get_images_luminosity(
            "int",
            fov=20 * kpc,
            instrument=Instrument(
                "img", filters=filters, resolution=0.1 * kpc
            ),
        )
        assert np.isclose(
            imgs["f1"].arr.sum(), stars.photo_lnu["int"]["f1"].value
        )


class TestPixelGrid:
    """Tests for the pixel grid the density grids are evaluated on."""

    @staticmethod
    def _gaussian():
        """Return a centred circular Gaussian with a 1 kpc width."""
        return Gaussian2D(
            x_mean=0 * kpc,
            y_mean=0 * kpc,
            stddev_x=1 * kpc,
            stddev_y=1 * kpc,
        )

    def test_peak_on_centre_pixel(self):
        """Test a centred profile peaks on the centre pixel for odd npix."""
        grid = self._gaussian().get_density_grid(RESOLUTION, (51, 51))
        assert np.unravel_index(np.argmax(grid), grid.shape) == (25, 25)

    def test_pixel_spacing_matches_resolution(self):
        """Test the profile width in pixels matches the resolution.

        The variance of the density grid about the centre, using pixel
        centres spaced by the resolution, should recover the input width.
        """
        npix = 101
        grid = self._gaussian().get_density_grid(RESOLUTION, (npix, npix))
        x = RESOLUTION.value * (np.arange(npix) - (npix - 1) / 2)
        var = np.sum(grid.sum(axis=0) * x**2) / grid.sum()
        assert np.isclose(var, 1.0, rtol=5e-3)


class TestPopulationMorphologies:
    """Tests for morphologies describing several populations."""

    def test_annuli_are_normalised_separately(self):
        """Each annulus inside the image holds exactly its own signal."""
        annuli = Annuli(
            Sersic2D(r_eff=2 * kpc), unyt_array([0.0, 1.0, 3.0, np.inf], kpc)
        )
        for index in range(annuli.npop):
            signals = np.zeros(annuli.npop)
            signals[index] = 5.0
            grid = annuli.get_weighted_density_grid(
                0.5 * kpc, (100, 100), signals
            )
            # Exact for the annuli inside the image, the outer annulus takes
            # the rest of the integrated light
            np.testing.assert_allclose(grid.sum(), 5.0, rtol=1e-4)

    def test_annuli_lose_light_outside_the_image(self):
        """An annulus crossing the image edge loses the light beyond it."""
        annuli = Annuli(
            Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc),
            unyt_array([0.0, 1.0, np.inf], kpc),
        )
        grid = annuli.get_weighted_density_grid(
            RESOLUTION, NPIX, np.array([0.0, 1.0])
        )
        # The outer annulus holds exp(-1/2) of the light, of which the part
        # inside the 5 kpc wide image is erf(2.5 / sqrt(2))^2 - (1 - exp(-1/2))
        from scipy.special import erf

        inside = erf(2.5 / np.sqrt(2)) ** 2 - (1 - np.exp(-0.5))
        np.testing.assert_allclose(
            grid.sum(), inside / np.exp(-0.5), rtol=1e-3
        )

    def test_annuli_keep_trailing_axes(self):
        """A spectrum per annulus gives a cube holding every spectrum."""
        annuli = Annuli(
            Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc),
            unyt_array([0.0, 1.0, np.inf], kpc),
        )
        spectra = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        cube = annuli.get_weighted_density_grid(
            RESOLUTION, (200, 200), spectra
        )
        assert cube.shape == (200, 200, 3)
        np.testing.assert_allclose(
            cube.sum(axis=(0, 1)), spectra.sum(axis=0), rtol=1e-5
        )

    def test_annuli_need_a_radius(self):
        """A profile without a radius can't be split into annuli."""
        with pytest.raises(exceptions.InconsistentArguments):
            Annuli(
                PointSource(offset=unyt_array([0.0, 0.0], kpc)),
                unyt_array([0.0, 1.0], kpc),
            )

    def test_per_population_lookup_and_nesting(self):
        """PerPopulation flattens nesting and finds each population."""
        bulge = Sersic2D(r_eff=1 * kpc, sersic_index=4)
        annuli = Annuli(
            Sersic2D(r_eff=3 * kpc), unyt_array([0.0, 1.0, 2.0], kpc)
        )
        morph = PerPopulation([PerPopulation([bulge]), annuli])
        assert morph.npop == 3
        assert morph.get_population_morphology(0) is bulge
        single = morph.get_population_morphology(2)
        assert single.npop == 1
        np.testing.assert_allclose(single.radii.value, [1.0, 2.0])

    def test_population_index_wraps_and_is_checked(self):
        """Negative indices count from the end, bad indices are rejected."""
        bulge = Sersic2D(r_eff=1 * kpc, sersic_index=4)
        annuli = Annuli(
            Sersic2D(r_eff=3 * kpc), unyt_array([0.0, 1.0, 2.0, 4.0], kpc)
        )
        morph = PerPopulation([annuli, bulge])

        # The last population of each
        assert morph.get_population_morphology(-1) is bulge
        np.testing.assert_allclose(
            annuli.get_population_morphology(-1).radii.value, [2.0, 4.0]
        )

        # Populations that don't exist
        for index in (-5, 4):
            with pytest.raises(exceptions.InconsistentArguments):
                morph.get_population_morphology(index)
        for index in (-4, 3):
            with pytest.raises(exceptions.InconsistentArguments):
                annuli.get_population_morphology(index)

    def test_population_morphology_needs_signals(self):
        """A morphology of several populations has no single density grid."""
        morph = PerPopulation(
            [Sersic2D(r_eff=1 * kpc), Sersic2D(r_eff=2 * kpc)]
        )
        with pytest.raises(exceptions.InconsistentArguments):
            morph.get_density_grid(RESOLUTION, NPIX)


class TestPixelIntegration:
    """Tests for integrating profiles over pixels without renormalising."""

    @staticmethod
    def _exact_gaussian(sx, sy, x0, y0, res, npix):
        """Return the exact pixel integrals of an axis aligned Gaussian.

        Args:
            sx (float): The standard deviation along x.
            sy (float): The standard deviation along y.
            x0 (float): The x coordinate of the centre.
            y0 (float): The y coordinate of the centre.
            res (float): The pixel size.
            npix (int): The number of pixels along each axis.

        Returns:
            np.ndarray: The fraction of the Gaussian in each pixel.
        """
        from scipy.special import erf

        # The integral separates into an error function along each axis
        edges = res * (np.arange(npix + 1) - npix / 2)
        px = np.diff(0.5 * (1 + erf((edges - x0) / (np.sqrt(2) * sx))))
        py = np.diff(0.5 * (1 + erf((edges - y0) / (np.sqrt(2) * sy))))
        return np.outer(px, py)

    @pytest.mark.parametrize(
        "sx, sy, x0, y0",
        [
            (1.0, 1.0, 0.0, 0.0),  # resolved
            (0.5, 2.0, 0.33, -0.71),  # resolved, elliptical and offset
            (0.2, 0.1, 0.05, 0.0),  # a few pixels across
            (0.05, 0.05, 0.013, 0.021),  # unresolved
        ],
    )
    def test_gaussian_pixel_integrals(self, sx, sy, x0, y0):
        """Each pixel holds the Gaussian's integral over it.

        Args:
            sx (float): The standard deviation along x (in kpc).
            sy (float): The standard deviation along y (in kpc).
            x0 (float): The x coordinate of the centre (in kpc).
            y0 (float): The y coordinate of the centre (in kpc).
        """
        gauss = Gaussian2D(x0 * kpc, y0 * kpc, sx * kpc, sy * kpc)
        grid = gauss.get_density_grid(RESOLUTION, (51, 51))
        exact = self._exact_gaussian(sx, sy, x0, y0, RESOLUTION.value, 51)
        np.testing.assert_allclose(
            grid, exact, rtol=0, atol=5e-4 * exact.max()
        )

    def test_gaussian_radius_follows_contours(self):
        """An elliptical Gaussian's radius is constant on its contours."""
        gauss = Gaussian2D(
            0.2 * kpc, -0.1 * kpc, 1.5 * kpc, 0.5 * kpc, rho=0.4
        )
        xx, yy = gauss._get_coordinate_grids(RESOLUTION, NPIX)
        density, _ = gauss.compute_density_grid(xx, yy)
        sigma_major = np.sqrt(
            np.max(np.linalg.eigvalsh(gauss._get_covariance()))
        )
        radius = gauss.get_radius(xx, yy).ndview
        peak = 1 / (
            2 * np.pi * np.sqrt(np.linalg.det(gauss._get_covariance()))
        )
        np.testing.assert_allclose(
            density / peak, np.exp(-0.5 * (radius / sigma_major) ** 2)
        )

    def test_point_source_pixel(self):
        """A point source lands in the pixel containing it (x comes first)."""
        point = PointSource(offset=np.array([1.04, -0.23]) * kpc)
        grid = point.get_density_grid(RESOLUTION, NPIX)
        assert grid.sum() == 1.0
        assert grid[35, 22] == 1.0  # x = 1.04 is pixel 35, y = -0.23 is 22

    def test_axis_order_matches_particle_images(self):
        """Parametric and particle images share an axis order.

        A point source and a particle at the same position should land in
        the same pixel of an (npix_x, npix_y) image.
        """
        # Image a point source off centre in a non-square image
        position = np.array([1.04, -0.23, 0.0])
        point = PointSource(offset=position[:2] * kpc)
        parametric = Image(resolution=RESOLUTION, fov=(6, 4) * kpc)
        parametric.generate_img_smoothed(
            unyt_quantity(1.0, units="Msun"), morphology=point
        )

        # And a particle at the same position
        particle = Image(resolution=RESOLUTION, fov=(6, 4) * kpc)
        particle.generate_img_hist(
            unyt_array([1.0], "Msun"),
            coordinates=unyt_array(position[None, :], kpc),
        )

        # Both should be x first and light up the same pixel
        assert parametric.arr.shape == (60, 40)
        assert particle.arr.shape == (60, 40)
        np.testing.assert_array_equal(parametric.arr, particle.arr)

    def test_point_source_outside_image(self):
        """A point source outside the image contributes no light."""
        point = PointSource(offset=np.array([10.0, 0.0]) * kpc)
        assert point.get_density_grid(RESOLUTION, NPIX).sum() == 0.0

    def test_annuli_sum_to_profile(self):
        """Annuli given their share of the light rebuild the profile."""
        profile = Sersic2D(r_eff=1 * kpc, sersic_index=4, ellipticity=0.3)
        radii = unyt_array([0.0, 0.25, 0.7, 1.5, np.inf], kpc)
        annuli = Annuli(profile, radii)
        shares = np.diff(profile.get_enclosed_fraction(radii))
        grid = annuli.get_weighted_density_grid(RESOLUTION, NPIX, shares)
        whole = profile.get_density_grid(RESOLUTION, NPIX)
        np.testing.assert_allclose(grid, whole, rtol=1e-3)


class TestImagingExtension:
    """Tests for the parametric imaging extension."""

    @staticmethod
    def _brute_force(profile, resolution, npix, nsample=201):
        """Integrate a profile over each pixel by dense sampling.

        Args:
            profile (MorphologyBase): The profile, which must have a total.
            resolution (unyt_quantity): The pixel size.
            npix (tuple of int): The number of pixels in each dimension.
            nsample (int): The number of samples per pixel along each axis.

        Returns:
            np.ndarray: The fraction of the profile's light in each pixel.
        """
        # Average the profile over a dense grid of samples in each pixel
        steps = (np.arange(nsample) + 0.5) / nsample - 0.5
        total = 0.0
        for dy in steps:
            xx, yy = profile._get_coordinate_grids(
                resolution, npix, offset=(0.0, dy)
            )
            row = 0.0
            for dx in steps:
                values, _ = profile.compute_density_grid(
                    xx + dx * resolution, yy
                )
                row = row + np.asarray(values)
            total = total + row

        # Normalise by the profile's total over the whole plane
        area = resolution.value**2
        return total / nsample**2 * area / profile.get_total(resolution.units)

    def test_narrow_elongated_gaussian(self):
        """A Gaussian narrower than a pixel is integrated accurately."""
        gauss = Gaussian2D(2 * kpc, -1 * kpc, 0.5 * kpc, 2 * kpc, rho=0.3)
        grid = gauss.get_density_grid(1 * kpc, (30, 30))
        expected = self._brute_force(gauss, 1 * kpc, (30, 30), nsample=101)
        np.testing.assert_allclose(
            grid, expected, rtol=0, atol=2e-4 * expected.max()
        )

    def test_sersic_away_from_the_centre(self):
        """Sersic pixels away from the cusp match dense sampling."""
        sersic = Sersic2D(
            r_eff=1 * kpc,
            sersic_index=3,
            x_0=0.2 * kpc,
            y_0=-0.1 * kpc,
            ellipticity=0.4,
            theta=0.5,
        )
        res, npix = 0.2 * kpc, (40, 40)
        grid = sersic.get_density_grid(res, npix)
        expected = self._brute_force(sersic, res, npix, nsample=51)
        xx, yy = sersic._get_coordinate_grids(res, npix)
        far = sersic.get_radius(xx, yy).ndview > 1.0
        np.testing.assert_allclose(grid[far], expected[far], rtol=1e-3)

    def test_threads_agree(self):
        """The images don't depend on the number of threads."""
        sersic = Sersic2D(r_eff=1 * kpc, sersic_index=4, ellipticity=0.3)
        one = sersic.get_density_grid(0.05 * kpc, (120, 100))
        many = sersic.get_density_grid(0.05 * kpc, (120, 100), nthreads=4)
        np.testing.assert_allclose(one, many, rtol=1e-12)

    def test_threads_agree_for_populations(self):
        """Many populations image the same in serial and in parallel.

        This must hold for every kind of profile at either precision.
        """
        # Give each kind of profile its own signal in each of two images
        morph = PerPopulation(
            [
                Sersic2D(r_eff=1 * kpc, sersic_index=2.5, ellipticity=0.4),
                Gaussian2D(0.2 * kpc, -0.3 * kpc, 0.5 * kpc, 0.2 * kpc, 0.3),
                PointSource(offset=unyt_array([0.4, 0.1], kpc)),
            ]
        )
        signals = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

        # The serial and parallel flavours do the same sums in the same
        # order, so they should agree to rounding (at either precision)
        for dtype in (np.float32, np.float64):
            one, many = (
                morph.get_weighted_density_grid(
                    0.05 * kpc,
                    (60, 50),
                    signals.astype(dtype),
                    nthreads=nthreads,
                )
                for nthreads in (1, 4)
            )
            np.testing.assert_allclose(
                one, many, rtol=1e-5 if dtype == np.float32 else 1e-12
            )

    def test_image_from_morphology(self):
        """An Image can be made straight from a morphology and a signal.

        This must hold for a single population and for several, each with
        their own signal.
        """
        # A single population's image is its density grid times its signal
        sersic = Sersic2D(r_eff=1 * kpc, sersic_index=2, ellipticity=0.3)
        img = Image(resolution=0.1 * kpc, fov=(4, 3) * kpc)
        img.generate_img_smoothed(
            unyt_quantity(2.0, units="Msun"), morphology=sersic
        )
        np.testing.assert_allclose(
            img.arr,
            2.0 * sersic.get_density_grid(img.resolution, img.npix),
            rtol=1e-12,
        )
        assert str(img.units) == "Msun"

        # Several populations each spread their own signal
        morph = PerPopulation(
            [sersic, Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 2 * kpc)]
        )
        signal = unyt_array([2.0, 3.0], Msun)
        img = Image(resolution=0.1 * kpc, fov=(4, 3) * kpc)
        img.generate_img_smoothed(signal, morphology=morph)
        np.testing.assert_allclose(
            img.arr,
            morph.get_weighted_density_grid(
                img.resolution, img.npix, signal.ndview
            ),
            rtol=1e-12,
        )

        # We need a signal for each population
        with pytest.raises(exceptions.InconsistentArguments):
            img.generate_img_smoothed(
                unyt_quantity(2.0, units="Msun"), morphology=morph
            )

    def test_image_normalised_by_population_property(self):
        """A parametric image can be normalised by a second property.

        Weighting each population's signal by a property and dividing the
        property's own image back out leaves the signal where one population
        dominates.
        """
        # Give two well separated populations a different signal each
        morph = PerPopulation(
            [
                Gaussian2D(-3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
                Gaussian2D(3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
            ]
        )
        signal = unyt_array([2.0, 5.0], yr)
        mass = unyt_array([1.0, 10.0], "Msun")
        img = Image(resolution=0.1 * kpc, fov=(10, 4) * kpc)
        img.generate_img_smoothed(signal, morphology=morph, normalisation=mass)

        # Each population's own signal comes back at its centre
        nx, ny = img.arr.shape
        np.testing.assert_allclose(img.arr[20, ny // 2], 2.0, rtol=1e-6)
        np.testing.assert_allclose(img.arr[nx - 20, ny // 2], 5.0, rtol=1e-6)

    def test_image_normalised_by_a_single_value(self):
        """A single normalisation applies to every population.

        Normalising by the same value everywhere leaves the image of the
        signal itself.
        """
        # Two populations with a signal each
        morph = PerPopulation(
            [
                Gaussian2D(-3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
                Gaussian2D(3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
            ]
        )
        signal = unyt_array([2.0, 5.0], yr)
        img = Image(resolution=0.1 * kpc, fov=(10, 4) * kpc)
        img.generate_img_smoothed(
            signal, morphology=morph, normalisation=unyt_quantity(3.0, "Msun")
        )

        # Each population's own signal comes back at its centre
        nx, ny = img.arr.shape
        np.testing.assert_allclose(img.arr[20, ny // 2], 2.0, rtol=1e-6)
        np.testing.assert_allclose(img.arr[nx - 20, ny // 2], 5.0, rtol=1e-6)

    def test_large_single_precision_normalised_image(self):
        """A normalised single precision image doesn't overflow.

        The signal weighted by the normalisation is far beyond single
        precision, but the normalised image itself is not.
        """
        # A large single precision signal and a large normalisation
        morph = Gaussian2D(0 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc)
        signal = unyt_array(np.array([1e30], dtype=np.float32), "erg/s/Hz")
        img = Image(resolution=0.1 * kpc, fov=4 * kpc)
        img.generate_img_smoothed(
            signal, morphology=morph, normalisation=unyt_quantity(1e10, "Msun")
        )

        # The signal comes back at the centre
        nx, ny = img.arr.shape
        assert np.all(np.isfinite(img.arr))
        np.testing.assert_allclose(img.arr[nx // 2, ny // 2], 1e30, rtol=1e-5)

    def test_tiny_gaussian_annulus_keeps_its_light(self):
        """A Gaussian annulus far smaller than its scale isn't dropped.

        The fraction of the light within a tiny radius rounds to zero if
        taken as one minus the light beyond it.
        """
        # A tiny inner annulus holding all the signal
        morph = Annuli(
            Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc),
            unyt_array([0, 1e-9, np.inf], "kpc"),
        )
        img = Image(resolution=0.1 * kpc, fov=4 * kpc)
        img.generate_img_smoothed(unyt_array([1.0, 0.0], yr), morphology=morph)

        # All of its light lands in the image
        np.testing.assert_allclose(np.sum(img.arr), 1.0, rtol=1e-6)

    def test_images_normalised_by_population_property(self):
        """An ImageCollection can be normalised by a property per filter.

        Each filter's image should match the image of its own photometry
        normalised on its own.
        """
        filters = FilterCollection(
            tophat_dict={
                "a": {"lam_min": 1000 * angstrom, "lam_max": 2000 * angstrom},
                "b": {"lam_min": 3000 * angstrom, "lam_max": 4000 * angstrom},
            },
            new_lam=np.linspace(500, 5000, 100) * angstrom,
        )
        photometry = PhotometryCollection(
            filters, unyt_array([[2.0, 5.0], [3.0, 7.0]], "erg/s/Hz")
        )
        morph = PerPopulation(
            [
                Gaussian2D(-3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
                Gaussian2D(3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
            ]
        )
        normalisations = {
            "a": unyt_array([1.0, 10.0], "Msun"),
            "b": unyt_array([4.0, 2.0], "Msun"),
        }
        imgs = ImageCollection(resolution=0.1 * kpc, fov=(10, 4) * kpc)
        imgs.generate_imgs_smoothed(
            photometry, morphology=morph, normalisations=normalisations
        )
        for ind, code in enumerate(("a", "b")):
            img = Image(resolution=0.1 * kpc, fov=(10, 4) * kpc)
            img.generate_img_smoothed(
                photometry.photometry[ind],
                morphology=morph,
                normalisation=normalisations[code],
            )
            np.testing.assert_allclose(imgs[code].arr, img.arr, rtol=1e-12)

    def test_unknown_profile_can_not_be_imaged(self):
        """Imaging a profile the extension doesn't know says so.

        A child changing the profile itself (here by overriding
        compute_density_grid) no longer has a profile the extension knows.
        """

        class Custom(Sersic2D):
            """A Sersic profile the extension won't image."""

            def compute_density_grid(self, x, y):
                """Compute the density grid.

                Args:
                    x (unyt_array): x values on a 2D grid.
                    y (unyt_array): y values on a 2D grid.

                Returns:
                    tuple: The density grid and its normalisation.
                """
                return super().compute_density_grid(x, y)

        # On its own or alongside a profile the extension does know
        img = Image(resolution=0.1 * kpc, fov=(4, 3) * kpc)
        custom = Custom(r_eff=1 * kpc)
        with pytest.raises(exceptions.UnimplementedFunctionality):
            img.generate_img_smoothed(
                unyt_quantity(1.0, units="Msun"), morphology=custom
            )
        with pytest.raises(exceptions.UnimplementedFunctionality):
            img.generate_img_smoothed(
                unyt_array([1.0, 2.0], "Msun"),
                morphology=PerPopulation([Sersic2D(r_eff=1 * kpc), custom]),
            )

    def test_images_from_morphology(self):
        """An ImageCollection can be made straight from a morphology.

        Each filter's image should be the image of its own photometry.
        """
        # Give a population some photometry in two top hat filters
        filters = FilterCollection(
            tophat_dict={
                "a": {"lam_min": 1000 * angstrom, "lam_max": 2000 * angstrom},
                "b": {"lam_min": 3000 * angstrom, "lam_max": 4000 * angstrom},
            },
            new_lam=np.linspace(500, 5000, 100) * angstrom,
        )
        photometry = PhotometryCollection(
            filters, unyt_array([2.0, 3.0], "erg/s/Hz")
        )
        sersic = Sersic2D(r_eff=1 * kpc, sersic_index=2, ellipticity=0.3)
        imgs = ImageCollection(resolution=0.1 * kpc, fov=(4, 3) * kpc)
        imgs.generate_imgs_smoothed(photometry, morphology=sersic)

        # Each image is the density grid times its filter's photometry
        grid = sersic.get_density_grid(imgs.resolution, imgs.npix)
        for code, value in zip(photometry.filter_codes, (2.0, 3.0)):
            np.testing.assert_allclose(
                imgs[code].arr, value * grid, rtol=1e-12
            )

    def test_cube_from_morphology(self):
        """A SpectralCube can be made straight from a morphology.

        Each population's spectrum should be spread over its own profile.
        """
        # Give two populations a different spectrum each
        lam = np.linspace(1000, 2000, 5) * angstrom
        lnu = unyt_array(np.array([np.ones(5), np.arange(5.0)]), "erg/s/Hz")
        morph = PerPopulation(
            [
                Sersic2D(r_eff=1 * kpc, sersic_index=2, ellipticity=0.3),
                Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 2 * kpc),
            ]
        )
        cube = SpectralCube(resolution=0.1 * kpc, lam=lam, fov=(4, 3) * kpc)
        cube.generate_data_cube_smoothed(
            Sed(lam, lnu=lnu), morphology=morph, quantity="lnu"
        )

        # The cube is each population's density grid times its spectrum
        np.testing.assert_allclose(
            cube.arr,
            morph.get_weighted_density_grid(
                cube.resolution, cube.npix, lnu.ndview
            ),
            rtol=1e-12,
        )

    def test_integer_signals(self):
        """Integer signals and normalisations are imaged like floats."""
        morph = PerPopulation(
            [
                Gaussian2D(-3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
                Gaussian2D(3 * kpc, 0 * kpc, 0.3 * kpc, 0.3 * kpc),
            ]
        )

        # A single image with an integer signal and normalisation
        img = Image(resolution=0.1 * kpc, fov=(10, 4) * kpc)
        img.generate_img_smoothed(
            unyt_array([2, 5], yr),
            morphology=morph,
            normalisation=unyt_array([1, 10], "Msun"),
        )
        nx, ny = img.arr.shape
        np.testing.assert_allclose(img.arr[20, ny // 2], 2.0, rtol=1e-6)
        np.testing.assert_allclose(img.arr[nx - 20, ny // 2], 5.0, rtol=1e-6)

    def test_point_source_outside_the_image_warns(self):
        """A point source beyond the field of view is lost with a warning."""
        ps = PointSource(offset=unyt_array([100.0, 0.0], kpc))
        with pytest.warns(RuntimeWarning, match="no light to image"):
            grid = ps.get_density_grid(RESOLUTION, NPIX)
        assert np.all(grid == 0)

    def test_annuli_radii_converted_with_the_profile_cosmology(self):
        """Physical annulus radii can be imaged at an angular resolution.

        The radii are converted with the profile's cosmology and redshift,
        giving the same image as angular radii.
        """
        sersic = Sersic2D(
            r_eff=150 * mas,
            x_0=0 * mas,
            y_0=0 * mas,
            cosmo=COSMO,
            redshift=REDSHIFT,
        )
        radii = unyt_array([0.0, 1.0, np.inf], kpc)
        kpc_per_mas = COSMO.kpc_proper_per_arcmin(REDSHIFT).to("kpc/mas")
        radii_mas = unyt_array([0.0, 1.0 / kpc_per_mas.value, np.inf], mas)
        signals = np.array([1.0, 2.0])
        np.testing.assert_allclose(
            Annuli(sersic, radii).get_weighted_density_grid(
                20 * mas, NPIX, signals
            ),
            Annuli(sersic, radii_mas).get_weighted_density_grid(
                20 * mas, NPIX, signals
            ),
            rtol=1e-10,
        )

    def test_cube_rejects_spectra_for_other_populations(self):
        """A single annulus doesn't swallow the spectra of other populations.

        Only spectra sharing a single profile are summed, a population
        morphology needs a spectrum per population.
        """
        lam = np.linspace(1000, 2000, 5) * angstrom
        lnu = unyt_array(np.ones((5, 5)), "erg/s/Hz")
        annulus = Annuli(Sersic2D(r_eff=1 * kpc), unyt_array([0.0, 1.0], kpc))
        cube = SpectralCube(resolution=0.1 * kpc, lam=lam, fov=(4, 3) * kpc)
        with pytest.raises(exceptions.InconsistentArguments):
            cube.generate_data_cube_smoothed(
                Sed(lam, lnu=lnu), morphology=annulus, quantity="lnu"
            )

    def test_shared_profiles_are_imaged_once(self):
        """Populations sharing a profile image as one with their summed signal.

        Each population has a signal in two images, so the trailing axes
        must be summed too.
        """
        bulge = Sersic2D(r_eff=1 * kpc, sersic_index=4)
        disk = Sersic2D(r_eff=3 * kpc, ellipticity=0.5)
        shared = PerPopulation([bulge, disk, bulge, bulge])
        merged = PerPopulation([bulge, disk])
        signals = np.arange(8.0).reshape(4, 2)
        np.testing.assert_allclose(
            shared.get_weighted_density_grid(RESOLUTION, NPIX, signals),
            merged.get_weighted_density_grid(
                RESOLUTION,
                NPIX,
                np.array([signals[[0, 2, 3]].sum(axis=0), signals[1]]),
            ),
            rtol=1e-12,
        )

    def test_signal_precision_sets_image_precision(self):
        """Float32 signals give float32 images."""
        annuli = Annuli(
            Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc),
            unyt_array([0.0, 1.0, np.inf], kpc),
        )
        signals = np.ones((2, 3), dtype=np.float32)
        cube = annuli.get_weighted_density_grid(RESOLUTION, NPIX, signals)
        assert cube.dtype == np.float32
        assert cube.shape == (NPIX[0], NPIX[1], 3)

    def test_empty_image(self):
        """An image with no pixels is empty."""
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc)
        assert gauss.get_density_grid(RESOLUTION, (0, 0)).size == 0

    def test_child_profile_is_not_imaged_as_its_parent(self):
        """A child overriding the profile is sampled, not sent to C++."""

        class Truncated(Sersic2D):
            """A Sersic profile with nothing beyond 1 kpc."""

            def compute_density_grid(self, x, y):
                """Compute the truncated density grid.

                Args:
                    x (unyt_array): x values on a 2D grid.
                    y (unyt_array): y values on a 2D grid.

                Returns:
                    tuple: The density grid and its normalisation.
                """
                grid, norm = super().compute_density_grid(x, y)
                return np.where(self.get_radius(x, y) < 1 * kpc, grid, 0), norm

        profile = Truncated(r_eff=1 * kpc, sersic_index=1)
        grid = profile.get_density_grid(RESOLUTION, NPIX)

        # Nothing beyond the truncation (allowing for the pixel size), and
        # normalised to the light there is rather than the parent's total
        xx, yy = profile._get_coordinate_grids(RESOLUTION, NPIX)
        outside = profile.get_radius(xx, yy) > 1 * kpc + 2 * RESOLUTION
        assert np.all(grid[outside] == 0)
        np.testing.assert_allclose(grid.sum(), 1.0)

    def test_nothing_in_the_field_of_view(self):
        """An annulus with no light in the image warns and is empty."""
        with pytest.warns(FutureWarning):
            annulus = Sersic2DAnnuli(
                r_eff=1 * kpc,
                radii=unyt_array([0.0, 1.0, 2.0, 500.0], kpc),
                annulus=3,
            )
        with pytest.warns(RuntimeWarning, match="no light to image"):
            grid = annulus.get_density_grid(RESOLUTION, NPIX)
        assert np.all(grid == 0)

    def test_signal_count_must_match_populations(self):
        """Signals for the wrong number of populations are rejected."""
        annuli = Annuli(
            Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc),
            unyt_array([0.0, 1.0, np.inf], kpc),
        )
        with pytest.raises(exceptions.InconsistentArguments):
            annuli.get_weighted_density_grid(RESOLUTION, NPIX, np.ones(3))

    def test_far_annuli_keep_their_light(self):
        """An annulus far out in the profile still gets its light.

        The fraction of a Gaussian within 30 sigma rounds to one, so the
        light of an annulus out there has to come from the fractions beyond
        its edges. Further out still the profile underflows to nothing, and
        the annulus is dropped with a warning.
        """
        gauss = Gaussian2D(0 * kpc, 0 * kpc, 1 * kpc, 1 * kpc)

        # An annulus the profile still has (a tiny amount of) light in
        annuli = Annuli(gauss, unyt_array([0.0, 30.0, 45.0], kpc))
        grids = annuli.get_weighted_density_grid(
            1 * kpc, (100, 100), np.eye(2)
        )
        np.testing.assert_allclose(grids.sum(axis=(0, 1)), 1.0, rtol=1e-3)

        # An annulus holding a tiny fraction of a resolved profile, whose
        # pixels away from its edge must still be integrated accurately
        wide = Gaussian2D(0 * kpc, 0 * kpc, 2 * kpc, 2 * kpc)
        annuli = Annuli(wide, unyt_array([0.0, 12.0, np.inf], kpc))
        grids = annuli.get_weighted_density_grid(
            1 * kpc, (200, 200), np.eye(2)
        )
        np.testing.assert_allclose(grids.sum(axis=(0, 1)), 1.0, rtol=1e-3)

        # An annulus the profile has no light in at all
        annuli = Annuli(gauss, unyt_array([0.0, 45.0, 60.0], kpc))
        with pytest.warns(RuntimeWarning, match="no light to image"):
            grids = annuli.get_weighted_density_grid(
                1 * kpc, (130, 130), np.eye(2)
            )
        assert np.all(grids[..., 1] == 0)

    def test_single_population_density_grid(self):
        """Only a morphology of one population has its own density grid."""
        # One annulus is just the profile's light within it
        annuli = Annuli(
            Sersic2D(r_eff=1 * kpc), unyt_array([0.0, 1.0, np.inf], kpc)
        )
        grid = annuli.get_population_morphology(0).get_density_grid(
            RESOLUTION, NPIX
        )
        np.testing.assert_allclose(
            grid,
            annuli.get_weighted_density_grid(
                RESOLUTION, NPIX, np.array([1.0, 0.0])
            ),
            rtol=1e-12,
        )

        # With two we need to know how much each emits
        with pytest.raises(exceptions.InconsistentArguments):
            annuli.get_density_grid(RESOLUTION, NPIX)

    def test_sampled_populations_need_a_signal_each(self):
        """Sampled population morphologies reject the wrong signal count.

        A profile the extension doesn't know is sampled in Python, which
        must check the signals just as the extension does.
        """

        class Custom(Sersic2D):
            """A Sersic profile the extension won't image."""

            def compute_density_grid(self, x, y):
                """Compute the density grid.

                Args:
                    x (unyt_array): x values on a 2D grid.
                    y (unyt_array): y values on a 2D grid.

                Returns:
                    tuple: The density grid and its normalisation.
                """
                return super().compute_density_grid(x, y)

        # Too many and too few signals for two populations
        custom = Custom(r_eff=1 * kpc)
        morph = PerPopulation([custom, Sersic2D(r_eff=1 * kpc)])
        for nsignal in (1, 3):
            with pytest.raises(exceptions.InconsistentArguments):
                morph.get_weighted_density_grid(
                    RESOLUTION, NPIX, np.ones(nsignal)
                )

        # And the same for annuli of the profile
        annuli = Annuli(custom, unyt_array([0.0, 1.0, np.inf], kpc))
        with pytest.raises(exceptions.InconsistentArguments):
            annuli.get_weighted_density_grid(RESOLUTION, NPIX, np.ones(3))

    def test_incompatible_resolution_units(self):
        """A resolution the profile can't convert to is rejected."""
        sersic = Sersic2D(
            r_eff=1 * kpc, cosmo=FlatLambdaCDM(H0=70, Om0=0.3), redshift=1.0
        )
        with pytest.raises(exceptions.InconsistentUnits):
            sersic.get_density_grid(50 * mas, NPIX)
        annuli = Annuli(
            Sersic2D(r_eff=50 * mas, x_0=0 * mas, y_0=0 * mas),
            unyt_array([0.0, 1.0, np.inf], kpc),
        )
        with pytest.raises(exceptions.InconsistentUnits):
            annuli.get_weighted_density_grid(50 * mas, NPIX, np.ones(2))
