"""Tests for the LineCollection class in the emissions.line module."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.cosmology import Planck18 as cosmo
from unyt import (
    Hz,
    Myr,
    angstrom,
    c,
    cm,
    erg,
    eV,
    h,
    pc,
    s,
    yr,
)

from synthesizer.conversions import flux_to_luminosity, standard_to_vacuum
from synthesizer.emission_models import IncidentEmission
from synthesizer.emission_models.attenuation import PowerLaw
from synthesizer.emission_models.transformers.dust_attenuation import (
    AttenuationLaw,
)
from synthesizer.emissions import LineCollection
from synthesizer.emissions.line_ratios import ratios
from synthesizer.emissions.utils import O2, O3, Hb, O3b, O3r
from synthesizer.units import Units


class NoTauDustCurve(AttenuationLaw):
    """Simple attenuation law that does not require tau_v."""

    def __init__(self, transmission=0.5):
        """Initialise the fixed-transmission test dust curve."""
        AttenuationLaw.__init__(
            self,
            description="test attenuation law without tau_v",
            required_params=(),
            require_tau_v=False,
        )
        self.transmission = transmission

    def get_transmission(self, tau_v=None, lam=None, **dust_curve_kwargs):
        """Return a constant transmission independent of tau_v."""
        return np.full(np.atleast_1d(lam).shape, self.transmission)


class TestLineCollectionInitialization:
    """Test LineCollection initialization and basic properties."""

    def test_initialization(self, simple_line_collection):
        """Test that the LineCollection initializes correctly."""
        lines = simple_line_collection

        assert lines.nlines == 2
        assert np.array_equal(
            lines.line_ids, np.array(["O III 5007 A", "H 1 6563 A"])
        )
        assert lines.lam.units == angstrom
        assert lines.luminosity.units == Units().luminosity
        assert lines.continuum.units == Units().luminosity_density_frequency

    def test_basic_properties(self, simple_line_collection):
        """Test basic properties of the LineCollection."""
        lines = simple_line_collection

        # Test elements property
        assert "O" in lines.elements
        assert "H" in lines.elements

        # Test vacuum wavelengths
        vacuum_wavelengths = standard_to_vacuum(lines.lam)
        assert np.allclose(lines.vacuum_wavelengths, vacuum_wavelengths)

        # Test frequency
        nu = (c / lines.lam).to(Hz)
        assert np.allclose(lines.nu, nu)

        # Test energy
        energy = (h * c / lines.lam).to(eV)
        assert np.allclose(lines.energy, energy)

        # Test continuum_llam and equivalent_width
        assert hasattr(lines, "continuum_llam")
        assert hasattr(lines, "equivalent_width")


class TestLineCollectionOperations:
    """Test LineCollection operations."""

    def test_indexing(self, simple_line_collection):
        """Test accessing individual lines by index."""
        lines = simple_line_collection

        # Test accessing by line ID
        oiii_line = lines["O III 5007 A"]
        assert oiii_line.nlines == 1
        assert oiii_line.line_ids[0] == "O III 5007 A"
        assert oiii_line.lam.value == 5007

        # Test accessing by list of line IDs
        subset = lines[["O III 5007 A", "H 1 6563 A"]]
        assert subset.nlines == 2

        # Test accessing non-existent line
        with pytest.raises(Exception):
            lines["non_existent_line"]

    def test_scaling(self, simple_line_collection):
        """Test scaling the line collection."""
        # Scale by unitless scalar
        scaled_lines = simple_line_collection.scale(2.0)
        assert np.allclose(
            scaled_lines.luminosity.value,
            simple_line_collection.luminosity.value * 2.0,
        ), (
            f"{scaled_lines.luminosity.value} !="
            f" {simple_line_collection.luminosity.value * 2.0}"
        )
        assert np.allclose(
            scaled_lines.continuum.value,
            simple_line_collection.continuum.value * 2.0,
        ), (
            f"{scaled_lines.continuum.value} !="
            f" {simple_line_collection.continuum.value * 2.0}"
        )

        # Scale with scalar with units
        lum_units = simple_line_collection.luminosity.units
        cont_units = simple_line_collection.continuum.units
        scaled_lines = simple_line_collection.scale(2.0 * lum_units)
        assert np.allclose(
            scaled_lines.luminosity.value,
            simple_line_collection.luminosity.value * 2.0,
        ), (
            f"{scaled_lines.luminosity.value} !="
            f" {simple_line_collection.luminosity.value * 2.0}"
        )
        expected_cont = (
            simple_line_collection.continuum.value
            * (2.0 * lum_units / simple_line_collection.nu)
            .to(cont_units)
            .value
        )
        assert np.allclose(scaled_lines.continuum.value, expected_cont), (
            f"{scaled_lines.continuum.value} != {expected_cont}"
        )
        assert scaled_lines.luminosity.units == lum_units, (
            f"{scaled_lines.luminosity.units} != {lum_units}"
        )

        # Scale with scalar continuum units
        scaled_lines = simple_line_collection.scale(2.0 * cont_units)
        expected_lum = (
            simple_line_collection.luminosity.value
            * (2.0 * cont_units * simple_line_collection.nu)
            .to(lum_units)
            .value
        )
        expected_cont = simple_line_collection.continuum.value * 2.0
        assert np.allclose(
            scaled_lines.luminosity.value,
            expected_lum,
        ), (
            f"Scaled luminosity doesn't match "
            f"{scaled_lines.luminosity.value} !="
            f" {expected_lum}"
        )
        assert np.allclose(
            scaled_lines.continuum.value,
            expected_cont,
        ), (
            f"Scaled continuum doesn't match "
            f"{scaled_lines.continuum.value} !="
            f" {expected_cont}"
        )

        # Test inplace scaling
        original_lum = simple_line_collection.luminosity.copy()
        simple_line_collection.scale(3.0, inplace=True)
        assert np.allclose(
            simple_line_collection.luminosity.value,
            original_lum.value * 3.0,
        ), (
            f"{simple_line_collection.luminosity.value} !="
            f" {original_lum.value * 3.0}"
        )

    def test_scaling_multidim(self, multi_dimension_line_collection):
        """Test scaling the line collection with multiple dimensions."""
        lines = multi_dimension_line_collection

        # Scale by unitless scalar
        scaled_lines = lines.scale(2.0)
        assert np.allclose(
            scaled_lines.luminosity.value,
            lines.luminosity.value * 2.0,
        ), (
            "Scaled luminosity doesn't match "
            f"{scaled_lines.luminosity.value} !="
            f" {lines.luminosity.value * 2.0}"
        )
        assert np.allclose(
            scaled_lines.continuum.value,
            lines.continuum.value * 2.0,
        ), (
            "Scaled continuum doesn't match "
            f"{scaled_lines.continuum.value} !="
            f" {lines.continuum.value * 2.0}"
        )

        # Scale with scalar with units
        lum_units = lines.luminosity.units
        cont_units = lines.continuum.units
        scaled_lines = lines.scale(2.0 * lum_units)
        assert np.allclose(
            scaled_lines.luminosity.value,
            lines.luminosity.value * 2.0,
        ), (
            "Scaled luminosity doesn't match "
            f"{scaled_lines.luminosity.value} !="
            f" {lines.luminosity.value * 2.0}"
        )
        expected_cont = (
            lines.continuum.value
            * (2.0 * lum_units / lines.nu).to(cont_units).value
        )
        assert np.allclose(scaled_lines.continuum.value, expected_cont), (
            "Scaled continuum doesn't match "
            f"{scaled_lines.continuum.value} != {expected_cont}"
        )
        assert scaled_lines.luminosity.units == lum_units, (
            f"{scaled_lines.luminosity.units} != {lum_units}"
        )

        # Scale with scalar continuum units
        scaled_lines = lines.scale(2.0 * cont_units)
        expected_lum = (
            lines.luminosity.value
            * (2.0 * cont_units * lines.nu).to(lum_units).value
        )
        expected_cont = lines.continuum.value * 2.0
        assert np.allclose(
            scaled_lines.luminosity.value,
            expected_lum,
        ), (
            "Scaled luminosity doesn't match "
            f"{scaled_lines.luminosity.value} !="
            f" {expected_lum}"
        )
        assert np.allclose(
            scaled_lines.continuum.value,
            expected_cont,
        ), (
            "Scaled continuum doesn't match "
            f"{scaled_lines.continuum.value} !="
            f" {expected_cont}"
        )

    def test_scaling_multidim_threaded(self, multi_dimension_line_collection):
        """Test threaded scaling for a multidimensional line collection."""
        lines = multi_dimension_line_collection
        scaling = np.array([2.0, 3.0])

        scaled_lines = lines.scale(scaling, nthreads=2)

        np.testing.assert_allclose(
            scaled_lines.luminosity.value,
            lines.luminosity.value * scaling[:, None],
        )
        np.testing.assert_allclose(
            scaled_lines.continuum.value,
            lines.continuum.value * scaling[:, None],
        )

    def test_scaling_multidim_accepts_list_masks(
        self, multi_dimension_line_collection
    ):
        """List masks should behave the same as ndarray masks."""
        lines = multi_dimension_line_collection
        scaling = np.array([2.0, 3.0])
        mask = [True, False]
        lam_mask = [True, False, True]

        scaled_lines = lines.scale(
            scaling,
            mask=mask,
            lam_mask=lam_mask,
            nthreads=2,
        )

        expected_lum = lines.luminosity.value.copy()
        expected_cont = lines.continuum.value.copy()
        expected_lum[np.ix_(mask, lam_mask)] *= scaling[mask][:, None]
        expected_cont[np.ix_(mask, lam_mask)] *= scaling[mask][:, None]

        np.testing.assert_allclose(scaled_lines.luminosity.value, expected_lum)
        np.testing.assert_allclose(scaled_lines.continuum.value, expected_cont)

    def test_addition(self, simple_line_collection):
        """Test adding line collections."""
        lines = simple_line_collection

        # Add the same collection to itself
        sum_lines = lines + lines
        assert sum_lines.nlines == lines.nlines
        assert np.allclose(
            sum_lines.luminosity.value, lines.luminosity.value * 2
        )
        assert np.allclose(
            sum_lines.continuum.value, lines.continuum.value * 2
        )

        # Test adding incompatible collections
        other_lines = LineCollection(
            line_ids=["N II 6584 A", "S II 6716 A"],
            lam=np.array([6584, 6716]) * angstrom,
            lum=np.array([1e40, 1e39]) * erg / s,
            cont=np.array([1e38, 1e37]) * erg / s / Hz,
        )

        with pytest.raises(Exception):
            lines + other_lines

    def test_addition_preserves_observed_fluxes(self, simple_line_collection):
        """Observed-frame quantities should survive line addition."""
        lines = simple_line_collection
        other_lines = LineCollection(
            line_ids=lines.line_ids,
            lam=lines.lam,
            lum=lines.luminosity,
            cont=lines.continuum,
        )

        lines.get_flux0()
        other_lines.get_flux0()

        sum_lines = lines + other_lines

        assert np.allclose(sum_lines.flux.value, 2.0 * lines.flux.value)
        assert np.allclose(
            sum_lines.continuum_flux.value,
            2.0 * lines.continuum_flux.value,
        )
        assert np.allclose(sum_lines.obslam.value, lines.obslam.value)

    def test_multiplication(self, simple_line_collection):
        """Test multiplying line collections."""
        lines = simple_line_collection

        # Test left multiplication
        scaled_lines = 2.0 * lines
        assert np.allclose(
            scaled_lines.luminosity.value, lines.luminosity.value * 2.0
        )

        # Test right multiplication
        scaled_lines = lines * 3.0
        assert np.allclose(
            scaled_lines.luminosity.value, lines.luminosity.value * 3.0
        )

    def test_iteration(self, simple_line_collection):
        """Test iteration over line collection."""
        lines = simple_line_collection

        # Iterate and collect individual lines
        collected_lines = []
        for line in lines:
            collected_lines.append(line)

        assert len(collected_lines) == lines.nlines
        assert all(
            isinstance(line, LineCollection) for line in collected_lines
        )

    def test_keys(self, simple_line_collection):
        """Test the dict-like keys() method."""
        assert list(simple_line_collection.keys()) == [
            "O III 5007 A",
            "H 1 6563 A",
        ]

    def test_items(self, simple_line_collection):
        """Test the dict-like items() method."""
        items = list(simple_line_collection.items())
        assert [line_id for line_id, _ in items] == [
            "O III 5007 A",
            "H 1 6563 A",
        ]
        for line_id, line in items:
            assert isinstance(line, LineCollection)
            assert line.line_ids[0] == line_id

    def test_contains(self, simple_line_collection):
        """Test the dict-like __contains__ method."""
        assert "O III 5007 A" in simple_line_collection
        assert "not a line" not in simple_line_collection


class TestLineCollectionFlux:
    """Test flux calculation methods."""

    def test_get_flux0(self, simple_line_collection):
        """Test get_flux0 method that calculates rest frame fluxes."""
        lines = simple_line_collection

        flux = lines.get_flux0()
        assert flux.units == erg / s / cm**2
        assert lines.obslam is not None
        assert lines.flux is not None
        assert lines.continuum_flux is not None

        # Check the flux calculation
        expected_flux = lines.luminosity / (4 * np.pi * (10 * pc) ** 2)
        assert np.allclose(flux, expected_flux)

    def test_get_flux0_preserves_float32(self, simple_line_collection):
        """Rest-frame fluxes should inherit float32 luminosity precision."""
        lines = simple_line_collection
        lines.luminosity = (lines.luminosity * 1e-10).astype(np.float32)
        lines.continuum = (lines.continuum * 1e-10).astype(np.float32)

        flux = lines.get_flux0()

        assert flux.dtype == np.float32
        assert lines.continuum_flux.dtype == np.float32

    def test_get_flux_honours_and_validates_out_dtype(
        self, simple_line_collection
    ):
        """Observed line fluxes should narrow only to supported dtypes."""
        lines = simple_line_collection

        flux = lines.get_flux(cosmo, 1.0, out_dtype=np.float32)

        assert flux.dtype == np.float32
        assert lines.continuum_flux.dtype == np.float32
        with pytest.raises(ValueError, match="Unsupported output dtype"):
            lines.get_flux(cosmo, 1.0, out_dtype=np.int32)

    @pytest.mark.parametrize("z", [0.1, 1.0, 2.0])
    def test_get_flux(self, simple_line_collection, z, test_grid):
        """Test get_flux method with different redshifts."""
        lines = simple_line_collection

        flux = lines.get_flux(cosmo, z)
        assert flux.units == erg / s / cm**2

        # Check observed wavelength is correctly redshifted
        assert np.allclose(lines.obslam, lines.lam * (1 + z))

    def test_get_flux_with_igm(self, simple_line_collection, test_grid):
        """Test get_flux method with IGM attenuation."""
        # Skip if IGM module is not available
        pytest.importorskip("synthesizer.emission_models.transformers.igm")

        from synthesizer.emission_models.transformers.igm import Inoue14

        lines = simple_line_collection
        z = 3.0  # High enough redshift to see IGM effects

        # Get flux with and without IGM
        flux_no_igm = lines.get_flux(cosmo, z)
        flux_with_igm = lines.get_flux(cosmo, z, igm=Inoue14)

        # IGM should reduce the flux
        assert np.all(flux_with_igm <= flux_no_igm)


class TestLineRatiosAndDiagrams:
    """Test line ratio and diagram functionality."""

    def test_ratio_and_diagram_metadata_is_lazy(self, line_ratio_collection):
        """Ratio and diagram discovery should be deferred until needed."""
        lines = line_ratio_collection

        assert lines._line2index is None
        assert lines._available_ratios is None
        assert lines._available_diagrams is None

        line2index = lines.line2index
        ratios = lines.available_ratios
        diagrams = lines.available_diagrams

        assert line2index[lines.line_ids[0]] == 0
        assert isinstance(ratios, list)
        assert isinstance(diagrams, list)
        assert lines._line2index is line2index
        assert lines._available_ratios is ratios
        assert lines._available_diagrams is diagrams

        with pytest.raises(TypeError):
            line2index[lines.line_ids[0]] = 99

    def test_available_ratios(self, line_ratio_collection):
        """Test that available ratios are correctly identified."""
        lines = line_ratio_collection

        # The collection should have some available ratios
        assert len(lines.available_ratios) > 0

        # Check specific ratios
        if "R23" in ratios:
            assert "R23" in lines.available_ratios
        if "O3Hb" in ratios:
            assert "O3Hb" in lines.available_ratios

    def test_get_ratio(self, line_ratio_collection):
        """Test getting line ratios."""
        lines = line_ratio_collection

        # Get a ratio if one is available
        if len(lines.available_ratios) > 0:
            ratio_id = lines.available_ratios[0]
            ratio = lines.get_ratio(ratio_id)
            assert isinstance(ratio, float)

        # Test custom ratio
        if "O III 5007 A" in lines.line_ids and "H 1 4861 A" in lines.line_ids:
            ratio = lines.get_ratio(["O III 5007 A", "H 1 4861 A"])
            expected = float(
                lines["O III 5007 A"].luminosity
                / lines["H 1 4861 A"].luminosity
            )
            assert ratio == expected

    def test_available_diagrams(self, line_ratio_collection):
        """Test that available diagrams are correctly identified."""
        lines = line_ratio_collection

        # The collection should have some available diagrams
        assert hasattr(lines, "available_diagrams")

    def test_get_diagram(self, line_ratio_collection):
        """Test getting line diagrams."""
        lines = line_ratio_collection

        # Get a diagram if one is available
        if len(lines.available_diagrams) > 0:
            diagram_id = lines.available_diagrams[0]
            diagram = lines.get_diagram(diagram_id)
            assert isinstance(diagram, tuple)
            assert len(diagram) == 2
            assert all(isinstance(value, float) for value in diagram)


class TestLineCollectionManipulation:
    """Test advanced line collection manipulation methods."""

    def test_sum(self, multi_dimension_line_collection):
        """Test summing lines across dimensions."""
        lines = multi_dimension_line_collection

        # Sum all dimensions except the last
        summed_lines = lines.sum()
        assert summed_lines.nlines == lines.nlines
        assert summed_lines.luminosity.shape[-1] == lines.luminosity.shape[-1]
        assert len(summed_lines.luminosity.shape) == 1

        # Sum specific axis
        if lines.ndim > 1:
            axis_summed = lines.sum(axis=0)
            assert axis_summed.nlines == lines.nlines
            assert axis_summed.luminosity.shape != lines.luminosity.shape

    def test_concat(self, simple_line_collection):
        """Test concatenating line collections."""
        lines = simple_line_collection

        # Create a similar collection
        other_lines = LineCollection(
            line_ids=lines.line_ids,
            lam=lines.lam,
            lum=lines.luminosity * 2,
            cont=lines.continuum * 2,
        )

        # Concatenate them
        concat_lines = lines.concat(other_lines)

        assert concat_lines.nlines == lines.nlines
        assert concat_lines.nlines == concat_lines.luminosity.shape[-1]
        assert concat_lines.luminosity.shape[0] == 2

    def test_extend(self, simple_line_collection):
        """Test extending line collections."""
        lines1 = simple_line_collection["O III 5007 A"]
        lines2 = simple_line_collection["H 1 6563 A"]

        # Extend the collection
        extended_lines = lines1.extend(lines2)

        assert extended_lines.nlines == lines1.nlines + lines2.nlines
        assert (
            extended_lines.luminosity.shape[-1]
            == lines1.luminosity.shape[-1] + lines2.luminosity.shape[-1]
        )
        assert np.allclose(
            extended_lines.luminosity,
            simple_line_collection.luminosity,
        )
        assert np.all(
            extended_lines.line_ids == simple_line_collection.line_ids
        )

    def test_apply_attenuation(self, simple_line_collection):
        """Test applying dust attenuation."""
        lines = simple_line_collection

        # Create a simple power law dust curve
        dust_curve = PowerLaw(slope=-0.7)

        # Apply attenuation
        tau_v = 1.0
        attenuated_lines = lines.apply_attenuation(tau_v, dust_curve)

        # Attenuated lines should have lower luminosity
        assert np.all(attenuated_lines.luminosity < lines.luminosity)

    def test_apply_attenuation_without_tau_v(self, simple_line_collection):
        """Test attenuation with a law that does not require tau_v."""
        lines = simple_line_collection
        dust_curve = NoTauDustCurve(transmission=0.25)

        attenuated_lines = lines.apply_attenuation(dust_curve=dust_curve)

        assert np.allclose(
            attenuated_lines.luminosity,
            lines.luminosity * 0.25,
        )
        assert np.allclose(
            attenuated_lines.continuum,
            lines.continuum * 0.25,
        )

    def test_apply_attenuation_multidim_uses_separable_row_kernel(
        self, multi_dimension_line_collection
    ):
        """Row-wise attenuation should match direct broadcasting."""
        lines = multi_dimension_line_collection
        tau_v = np.array([0.1, 0.2])
        mask = np.array([True, False])
        dust_curve = PowerLaw(slope=-0.7)

        attenuated = lines.apply_attenuation(
            tau_v=tau_v,
            dust_curve=dust_curve,
            mask=mask,
            nthreads=2,
        )

        transmission = dust_curve.get_transmission(tau_v, lines.lam)
        expected_lum = lines.luminosity.value.copy()
        expected_cont = lines.continuum.value.copy()
        expected_lum[mask] *= transmission[mask]
        expected_cont[mask] *= transmission[mask]

        np.testing.assert_allclose(attenuated.luminosity.value, expected_lum)
        np.testing.assert_allclose(attenuated.continuum.value, expected_cont)

    def test_get_blended_lines(self, line_ratio_collection):
        """Test blending lines based on wavelength bins."""
        lines = line_ratio_collection

        # Create wavelength bins
        bins = np.array([4000, 5000, 7000]) * angstrom

        # Blend lines
        blended_lines = lines.get_blended_lines(bins)

        # Should have fewer lines than the original
        assert blended_lines.nlines <= lines.nlines

        # Test with invalid bins
        with pytest.raises(Exception):
            lines.get_blended_lines(np.array([5000]) * angstrom)


class TestLineCollectionVisualization:
    """Test visualization methods."""

    def test_plot_lines(self, simple_line_collection):
        """Test plot_lines method."""
        lines = simple_line_collection

        # Create a plot
        fig, ax = lines.plot_lines(show=False)

        # Check that the plot was created
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)

        # Test with subset
        fig, ax = lines.plot_lines(
            subset=["O III 5007 A"],
            show=False,
        )
        assert isinstance(fig, plt.Figure)

        # Test with limits
        fig, ax = lines.plot_lines(
            xlimits=(4000, 7000),
            ylimits=(1e38, 1e41),
            show=False,
        )
        assert isinstance(fig, plt.Figure)

        # Clean up
        plt.close(fig)


class TestLineCollectionGenerationMethods:
    """Test line generation with different methods."""

    def test_integrated_generation_ngp(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of intergrated line emission."""
        # Compute the lines using both integrated and per particle methods
        nebular_emission_model.set_per_particle(False)
        intregrated_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        random_part_stars.clear_all_emissions()
        nebular_emission_model.set_per_particle(True)
        per_particle_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        per_particle_lines = per_particle_lines.sum()

        # Ensure the luminosities match
        assert np.allclose(
            intregrated_lines.luminosity.value,
            per_particle_lines.luminosity.value,
        ), (
            "The integrated and summed per particles "
            "line luminosities do not match."
            f"{intregrated_lines.luminosity.value} != "
            f"{per_particle_lines.luminosity.value}"
        )

        # Ensure the continuum luminosities match
        assert np.allclose(
            intregrated_lines.continuum.value,
            per_particle_lines.continuum.value,
        ), (
            "The integrated and summed per particles "
            "continuum luminosities do not match."
            f"{intregrated_lines.continuum.value} != "
            f"{per_particle_lines.continuum.value}"
        )

    def test_masked_integrated_generation_ngp(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of intergrated line emission with a mask."""
        # Add a mask to the emission model
        nebular_emission_model.add_mask(
            attr="ages",
            op=">=",
            thresh=5 * Myr,
            set_all=True,
        )

        # Compute the lines using both the integrated and per
        # particle machinery
        nebular_emission_model.set_per_particle(False)
        integrated_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        random_part_stars.clear_all_emissions()
        nebular_emission_model.set_per_particle(True)
        per_particle_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        per_particle_lines = per_particle_lines.sum()

        # Ensure the luminosities match
        assert np.allclose(
            integrated_lines.luminosity.value,
            per_particle_lines.luminosity.value,
        ), (
            "The integrated and summed per particle "
            "line luminosities do not match."
            f"{integrated_lines.luminosity.value} != "
            f"{per_particle_lines.luminosity.value}"
        )

        # Ensure the continuum luminosities match
        assert np.allclose(
            integrated_lines.continuum.value,
            per_particle_lines.continuum.value,
        ), (
            "The integrated and summed per particle "
            "continuum luminosities do not match."
            f"{integrated_lines.continuum.value} != "
            f"{per_particle_lines.continuum.value}"
        )

    def test_integrated_generation_cic(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of intergrated line emission."""
        # Compute the lines using both integrated and per particle methods
        nebular_emission_model.set_per_particle(False)
        intregrated_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
        )
        random_part_stars.clear_all_emissions()
        nebular_emission_model.set_per_particle(True)
        per_particle_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
        )
        per_particle_lines = per_particle_lines.sum()

        # Ensure the luminosities match
        assert np.allclose(
            intregrated_lines.luminosity.value,
            per_particle_lines.luminosity.value,
        ), (
            "The integrated and summed per particles "
            "line luminosities do not match."
            f"{intregrated_lines.luminosity.value} != "
            f"{per_particle_lines.luminosity.value}"
        )

        # Ensure the continuum luminosities match
        assert np.allclose(
            intregrated_lines.continuum.value,
            per_particle_lines.continuum.value,
        ), (
            "The integrated and summed per particles "
            "continuum luminosities do not match."
            f"{intregrated_lines.continuum.value} != "
            f"{per_particle_lines.continuum.value}"
        )

    def test_masked_integrated_generation_cic(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of intergrated line emission with a mask."""
        # Add a mask to the emission model
        nebular_emission_model.add_mask(
            attr="ages",
            op=">=",
            thresh=5 * Myr,
            set_all=True,
        )

        # Compute the lines using both the integrated and per
        # particle machinery
        nebular_emission_model.set_per_particle(False)
        integrated_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
        )
        random_part_stars.clear_all_emissions()
        nebular_emission_model.set_per_particle(True)
        per_particle_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
        )
        per_particle_lines = per_particle_lines.sum()

        # Ensure the luminosities match
        assert np.allclose(
            integrated_lines.luminosity.value,
            per_particle_lines.luminosity.value,
        ), (
            "The integrated and summed per particle "
            "line luminosities do not match."
            f"{integrated_lines.luminosity.value} != "
            f"{per_particle_lines.luminosity.value}"
        )

        # Ensure the continuum luminosities match
        assert np.allclose(
            integrated_lines.continuum.value,
            per_particle_lines.continuum.value,
        ), (
            "The integrated and summed per particle "
            "continuum luminosities do not match."
            f"{integrated_lines.continuum.value} != "
            f"{per_particle_lines.continuum.value}"
        )

    def test_pacman_lines(
        self,
        test_grid,
        particle_stars_B,
        pacman_emission_model,
        bimodal_pacman_emission_model,
    ):
        """Test the generation of PACMAN lines."""
        # Set the fixed tau_vs
        particle_stars_B.tau_v = 0.1
        particle_stars_B.tau_v_birth = 0.3
        particle_stars_B.tau_v_ism = 0.1

        # Generate the PACMAN lines
        pacman_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            pacman_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Generate the bimodal PACMAN lines
        bimodal_pacman_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            bimodal_pacman_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure that the two PACMAN lines are different to validate that the
        # age pivot is working in the bimodal PACMAN model
        assert not np.allclose(
            pacman_lines._luminosity,
            bimodal_pacman_lines._luminosity,
        ), "The PACMAN and bimodal PACMAN lines are the same."
        assert np.allclose(
            pacman_lines._luminosity.shape,
            bimodal_pacman_lines._luminosity.shape,
        ), "The PACMAN and bimodal PACMAN lines have different shapes."
        assert not np.allclose(
            pacman_lines._continuum,
            bimodal_pacman_lines._continuum,
        ), "The PACMAN and bimodal PACMAN continuum are the same."


class TestLineCollectionGenerationThreaded:
    """Test line generation with and without threading."""

    def test_threaded_generation_ngp_per_particle(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of lines with and without threading."""
        nebular_emission_model.set_per_particle(True)

        # Compute the lines using both the integrated and
        # per particle machinery
        serial_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
            nthreads=1,
        )
        random_part_stars.clear_all_emissions()
        threaded_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
            nthreads=4,
        )

        # Ensure that the integrated lines are the same
        assert np.allclose(
            serial_lines._luminosity, threaded_lines._luminosity
        ), "The serial and threaded lines are not the same."
        assert np.allclose(
            serial_lines._continuum, threaded_lines._continuum
        ), "The serial and threaded continuum are not the same."

    def test_threaded_generation_ngp_integrated(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of lines with and without threading."""
        nebular_emission_model.set_per_particle(False)

        # Compute the lines using both the integrated and
        # per particle machinery
        serial_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
            nthreads=1,
        )
        random_part_stars.clear_all_emissions()
        threaded_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
            nthreads=4,
        )

        # Ensure that the integrated lines are the same
        assert np.allclose(
            serial_lines._luminosity, threaded_lines._luminosity
        ), "The serial and threaded lines are not the same."
        assert np.allclose(
            serial_lines._continuum, threaded_lines._continuum
        ), "The serial and threaded continuum are not the same."

    def test_threaded_generation_cic_per_particle(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of lines with and without threading."""
        nebular_emission_model.set_per_particle(True)

        # Compute the lines using both the integrated and
        # per particle machinery
        serial_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
            nthreads=1,
        )
        random_part_stars.clear_all_emissions()
        threaded_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
            nthreads=4,
        )

        # Ensure that the integrated lines are the same
        assert np.allclose(
            serial_lines._luminosity, threaded_lines._luminosity
        ), "The serial and threaded lines are not the same."
        assert np.allclose(
            serial_lines._continuum, threaded_lines._continuum
        ), "The serial and threaded continuum are not the same."

    def test_threaded_generation_cic_integrated(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test the generation of lines with and without threading."""
        nebular_emission_model.set_per_particle(False)

        # Compute the lines using both the integrated and
        # per particle machinery
        serial_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
            nthreads=1,
        )
        random_part_stars.clear_all_emissions()
        threaded_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
            nthreads=4,
        )

        # Ensure that the integrated lines are the same
        assert np.allclose(
            serial_lines._luminosity, threaded_lines._luminosity
        ), "The serial and threaded lines are not the same."
        assert np.allclose(
            serial_lines._continuum, threaded_lines._continuum
        ), "The serial and threaded continuum are not the same."


class TestLineCollectionWeights:
    """Test the storage and reuse of grid weights."""

    def test_reusing_weights_ngp(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test reusing weights to calculate lines for the same grid."""
        # Compute the lines the first time
        first_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure we have the weights
        assert hasattr(random_part_stars, "_grid_weights"), (
            "The grid weights are not stored."
        )
        assert "test_grid" in random_part_stars._grid_weights["ngp"], (
            "The grid weights are not stored."
        )

        # Compute the lines the second time which will reuse the weights
        random_part_stars.clear_all_emissions()
        second_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure that the integrated lines are different
        assert np.allclose(
            first_lines._luminosity,
            second_lines._luminosity,
        ), "The first and second lines are not the same."
        assert np.allclose(
            first_lines._continuum,
            second_lines._continuum,
        ), "The first and second continuum are not the same."

    def test_reusing_weights_cic(
        self,
        test_grid,
        nebular_emission_model,
        random_part_stars,
    ):
        """Test reusing weights to calculate lines for the same grid."""
        # Compute the lines the first time
        first_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
        )

        # Ensure we have the weights
        assert hasattr(random_part_stars, "_grid_weights"), (
            "The grid weights are not stored."
        )
        assert "test_grid" in random_part_stars._grid_weights["cic"], (
            "The grid weights are not stored."
        )

        # Compute the lines the second time which will reuse the weights
        random_part_stars.clear_all_emissions()
        second_lines = random_part_stars.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="cic",
        )

        # Ensure that the integrated lines are different
        assert np.allclose(
            first_lines._luminosity,
            second_lines._luminosity,
        ), "The first and second lines are not the same."
        assert np.allclose(
            first_lines._continuum,
            second_lines._continuum,
        ), "The first and second continuum are not the same."


class TestLineCollectionGenerationMasked:
    """Test line generation with masks."""

    def test_masked_int_lines(
        self,
        test_grid,
        particle_stars_B,
        reprocessed_emission_model,
    ):
        """Test the effect of masking during integrated line generation."""
        # Generate lines without masking
        unmasked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Generate lines with masking
        reprocessed_emission_model.add_mask(
            attr="ages",
            op=">",
            thresh=5.5 * Myr,
            set_all=True,
        )
        mask = particle_stars_B.get_mask(
            attr="ages",
            thresh=5.5 * Myr,
            op=">",
        )

        assert np.any(mask), f"The mask is empty (defined in yr): {mask}"
        assert False in mask, f"The mask is all True: {mask}"

        masked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure that the masked lines are different
        assert not np.allclose(
            unmasked_lines._luminosity,
            masked_lines._luminosity,
        ), "The masked and unmasked integrated lines are the same."
        assert not np.allclose(
            unmasked_lines._continuum,
            masked_lines._continuum,
        ), "The masked and unmasked continuum are the same."

        # Ensure the masked lines are less than the unmasked lines
        assert np.sum(masked_lines._luminosity) < np.sum(
            unmasked_lines._luminosity
        ), (
            "The masked integrated lines is not less than "
            "the unmasked integrated lines."
        )
        assert np.sum(masked_lines._continuum) < np.sum(
            unmasked_lines._continuum
        ), "The masked continuum is not less than the unmasked continuum"

    def test_masked_int_lines_diff_units(
        self,
        test_grid,
        particle_stars_B,
        reprocessed_emission_model,
    ):
        """Test applying masks with different units."""
        # Generate lines without masking
        unmasked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Generate lines with masking
        reprocessed_emission_model.add_mask(
            attr="ages",
            op=">",
            thresh=10**6 * 5.5 * yr,
            set_all=True,
        )
        mask = particle_stars_B.get_mask(
            attr="ages",
            thresh=10**6 * 5.5 * yr,
            op=">",
        )

        assert np.any(mask), f"The mask is empty (defined in yr): {mask}"
        assert False in mask, f"The mask is all True: {mask}"

        masked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure that the masked lines are different
        assert not np.allclose(
            unmasked_lines._luminosity,
            masked_lines._luminosity,
        ), "The masked and unmasked integrated lines are the same."
        assert not np.allclose(
            unmasked_lines._continuum,
            masked_lines._continuum,
        ), "The masked and unmasked continuum are the same."

        # Ensure the masked lines are less than the unmasked lines
        assert np.sum(masked_lines._luminosity) < np.sum(
            unmasked_lines._luminosity
        ), (
            "The masked integrated lines is not less than "
            "the unmasked integrated lines."
        )
        assert np.sum(masked_lines._continuum) < np.sum(
            unmasked_lines._continuum
        ), "The masked continuum is not less than the unmasked continuum"

        # Clear the masks define a new mask in different units
        reprocessed_emission_model.clear_masks()
        reprocessed_emission_model.add_mask(
            attr="ages",
            op=">",
            thresh=5.5 * Myr,
            set_all=True,
        )
        new_mask = particle_stars_B.get_mask(
            attr="ages",
            thresh=5.5 * Myr,
            op=">",
        )

        assert np.any(new_mask), (
            f"The mask is empty (defined in yr): {new_mask}"
        )
        assert False in new_mask, f"The mask is all True: {new_mask}"
        assert np.all(mask == new_mask), (
            "The masks with different units are not the same."
        )

        dif_units_masked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure the masks with diffferent units have produced the same result
        assert np.allclose(
            masked_lines._luminosity,
            dif_units_masked_lines._luminosity,
        ), "The masked lines with different units are not the same."
        assert np.allclose(
            masked_lines._continuum,
            dif_units_masked_lines._continuum,
        ), "The masked continuum with different units are not the same."

    def test_masked_part_lines(
        self,
        test_grid,
        particle_stars_B,
        reprocessed_emission_model,
    ):
        """Test the effect of masking during per particle line generation."""
        reprocessed_emission_model.set_per_particle(True)

        # Generate lines without masking
        unmasked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Generate lines with masking
        reprocessed_emission_model.add_mask(
            attr="ages",
            op=">",
            thresh=5.5 * Myr,
            set_all=True,
        )
        mask = particle_stars_B.get_mask(
            attr="ages",
            thresh=5.5 * Myr,
            op=">",
        )

        assert np.any(mask), f"The mask is empty (defined in Myr): {mask}"
        assert False in mask, f"The mask is all True: {mask}"

        masked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            reprocessed_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure that the masked lines are different
        assert not np.allclose(
            unmasked_lines._luminosity,
            masked_lines._luminosity,
        ), "The masked and unmasked integrated lines are the same."
        assert not np.allclose(
            unmasked_lines._continuum,
            masked_lines._continuum,
        ), "The masked and unmasked continuum are the same."

        # Ensure the masked lines are less than the unmasked lines
        assert np.sum(masked_lines._luminosity) < np.sum(
            unmasked_lines._luminosity
        ), (
            "The masked per particle lines are not less than "
            "the unmasked per particle lines."
        )
        assert np.sum(masked_lines._continuum) < np.sum(
            unmasked_lines._continuum
        ), "The masked continuum is not less than the unmasked continuum"

    def test_masked_combination(
        self,
        test_grid,
        particle_stars_B,
        nebular_emission_model,
    ):
        """Test that the combination of two masked lines is correct."""
        # Get the lines without any masks
        unmasked_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Add a mask to the emission model
        nebular_emission_model.add_mask(
            attr="ages",
            op=">=",
            thresh=5.5 * Myr,
            set_all=True,
        )
        mask = particle_stars_B.get_mask(
            attr="ages",
            thresh=5.5 * Myr,
            op=">=",
        )
        assert np.any(mask), f"The mask is empty (defined in Myr): {mask}"
        assert False in mask, f"The mask is all True: {mask}"

        # Generate the old masked lines
        old_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Ensure there is some emission
        assert np.sum(old_lines._luminosity) > 0, (
            "The old lines has no emission."
        )

        # And now swap the mask to a young mask
        nebular_emission_model.clear_masks(True)
        nebular_emission_model.add_mask(
            attr="ages",
            op="<",
            thresh=5.5 * Myr,
            set_all=True,
        )
        assert np.any(mask), f"The mask is empty (defined in Myr): {mask}"
        assert False in mask, f"The mask is all True: {mask}"

        # Generate the yound masked lines
        young_lines = particle_stars_B.get_lines(
            test_grid.available_lines,
            nebular_emission_model,
            grid_assignment_method="ngp",
        )
        particle_stars_B.clear_all_emissions()

        # Ensure there is some emission
        assert np.sum(young_lines._luminosity) > 0, (
            "The young lines has no emission."
        )

        # Combine the two masked lines
        combined_lines = old_lines + young_lines
        combined_array = old_lines._luminosity + young_lines._luminosity

        # Ensure that the masked lines are different
        assert not np.allclose(
            young_lines._luminosity,
            old_lines._luminosity,
        ), "The old and young integrated lines are the same."
        assert not np.allclose(
            young_lines._continuum,
            old_lines._continuum,
        ), "The old and young continuum are the same."

        # Ensure the arrays are the same
        assert np.allclose(
            combined_lines._luminosity,
            combined_array,
        ), "The combined and summed arrays are not the same."
        assert np.allclose(
            combined_lines._continuum,
            old_lines._continuum + young_lines._continuum,
        ), "The combined and summed continuum are not the same."

        # Ensure the combined lines are the same as the unmasked lines
        assert np.allclose(
            combined_lines._luminosity,
            unmasked_lines._luminosity,
        ), (
            "The combined and unmasked integrated lines are not the same "
            f"(combined={np.sum(combined_lines._luminosity)} vs"
            f" unmasked={np.sum(unmasked_lines._luminosity)})."
        )
        assert np.allclose(
            combined_lines._continuum,
            unmasked_lines._continuum,
        ), (
            "The combined and unmasked continuum are not the same "
            f"(combined={np.sum(combined_lines._continuum)} vs"
            f" unmasked={np.sum(unmasked_lines._continuum)})."
        )


class TestLineCollectionGenerationSubsets:
    """Test generating subsets of lines."""

    def test_singular_int_lines(
        self,
        random_part_stars,
        nebular_emission_model,
    ):
        """Test generating a singular line."""
        # Get the subset of lines
        subset_lines = random_part_stars.get_lines(
            [
                "H 1 6562.80A",
            ],
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure the subset has the correct number of lines
        assert subset_lines.nlines == 1, (
            "The subset has the wrong number of lines."
        )

        # Ensure the luminosity and continuum is an array of length 1
        assert subset_lines.luminosity.shape[-1] == 1, (
            "The luminosity is not an array of length 1."
        )
        assert subset_lines.continuum.shape[-1] == 1, (
            "The continuum is not an array of length 1."
        )

    def test_subset_int_lines(
        self,
        random_part_stars,
        nebular_emission_model,
    ):
        """Test generating a subset of lines."""
        # Get the subset of lines
        subset_lines = random_part_stars.get_lines(
            [
                "H 1 6562.80A",
                "O 3 4363.21A",
            ],
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure the subset has the correct number of lines
        assert subset_lines.nlines == 2, (
            "The subset has the wrong number of lines."
        )

        # Ensure the luminosity is an array of length 2
        assert subset_lines.luminosity.shape[-1] == 2, (
            "The luminosity is not an array of length 2."
        )

        # Ensure the continuum is an array of length 2
        assert subset_lines.continuum.shape[-1] == 2, (
            "The continuum is not an array of length 2."
        )

        # Ensure the lines are 1D (i.e. intrgrated)
        assert len(subset_lines.luminosity.shape) == 1, (
            "The luminosity is not 1D."
        )
        assert len(subset_lines.continuum.shape) == 1, (
            "The continuum is not 1D."
        )

    def test_singular_part_lines(
        self,
        random_part_stars,
        nebular_emission_model,
    ):
        """Test generating a singular line."""
        nebular_emission_model.set_per_particle(True)

        # Get the subset of lines
        subset_lines = random_part_stars.get_lines(
            [
                "H 1 6562.80A",
            ],
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure the subset has the correct number of lines
        assert subset_lines.nlines == 1, (
            "The subset has the wrong number of lines."
        )

        # Ensure the luminosity and continuum is an array of length 1
        assert subset_lines.luminosity.shape[-1] == 1, (
            "The luminosity is not an array of length 1."
        )
        assert subset_lines.continuum.shape[-1] == 1, (
            "The continuum is not an array of length 1."
        )

        # Ensure the lines are 2D (i.e. per particle)
        assert len(subset_lines.luminosity.shape) == 2, (
            "The luminosity is not 2D."
        )
        assert len(subset_lines.continuum.shape) == 2, (
            "The continuum is not 2D."
        )

    def test_subset_part_lines(
        self,
        random_part_stars,
        nebular_emission_model,
    ):
        """Test generating a subset of lines."""
        nebular_emission_model.set_per_particle(True)

        # Get the subset of lines
        subset_lines = random_part_stars.get_lines(
            [
                "H 1 6562.80A",
                "O 3 4363.21A",
            ],
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure the subset has the correct number of lines
        assert subset_lines.nlines == 2, (
            "The subset has the wrong number of lines."
        )

        # Ensure the luminosity is an array of length 2
        assert subset_lines.luminosity.shape[-1] == 2, (
            "The luminosity is not an array of length 2."
        )

        # Ensure the continuum is an array of length 2
        assert subset_lines.continuum.shape[-1] == 2, (
            "The continuum is not an array of length 2."
        )

        # Ensure the lines are 2D (i.e. per particle)
        assert len(subset_lines.luminosity.shape) == 2, (
            "The luminosity is not 2D."
        )
        assert len(subset_lines.continuum.shape) == 2, (
            "The continuum is not 2D."
        )

    def test_subset_with_composites(
        self,
        random_part_stars,
        nebular_emission_model,
    ):
        """Test generating a subset of lines with a composite line."""
        # Get the subset of lines with a mixture of composite and normal lines
        subset_lines = random_part_stars.get_lines(
            [O2, O3, Hb, O3b, O3r],
            nebular_emission_model,
            grid_assignment_method="ngp",
        )

        # Ensure the subset has the correct number of lines
        assert subset_lines.nlines == 5, (
            "The subset has the wrong number of lines."
        )

        # Ensure the luminosity is an array of length 5
        assert subset_lines.luminosity.shape[-1] == 5, (
            "The luminosity is not an array of length 5."
        )

        # Ensure the continuum is an array of length 5
        assert subset_lines.continuum.shape[-1] == 5, (
            "The continuum is not an array of length 5."
        )

    def test_particle_subset_is_contiguous(
        self,
        random_part_stars,
        test_grid,
    ):
        """Test a subset of per-particle lines gives contiguous arrays."""
        model = IncidentEmission(grid=test_grid, per_particle=True)
        random_part_stars.get_lines(test_grid.available_lines[:3], model)
        lines = random_part_stars.particle_lines[model.label]

        assert lines._luminosity.flags.c_contiguous
        assert lines._continuum.flags.c_contiguous

        # The extensions need contiguous arrays
        lines.scale(np.ones(random_part_stars.nparticles))


if __name__ == "__main__":
    pytest.main(["-xvs", __file__])


def _two_line_collection():
    """Build a small per-particle collection for the aliasing tests."""
    return LineCollection(
        line_ids=["H 1 6562.80A", "N 2 6583.45A"],
        lam=np.array([6562.8, 6583.45]) * angstrom,
        lum=np.ones((3, 2)) * erg / s,
        cont=np.ones((3, 2)) * erg / s / Hz,
    )


def test_blended_line_does_not_mutate_source():
    """Blending lines must not accumulate into the source collection.

    Attribute reads return views onto the stored arrays, so a blend that
    accumulated into its first selection would rewrite the first line.
    """
    lines = _two_line_collection()
    luminosity = lines._luminosity.copy()
    continuum = lines._continuum.copy()
    lines["H 1 6562.80A, N 2 6583.45A"]
    np.testing.assert_array_equal(lines._luminosity, luminosity)
    np.testing.assert_array_equal(lines._continuum, continuum)


@pytest.mark.parametrize("mask", [None, np.array([True, False, True])])
def test_generic_attenuation_does_not_mutate_source(mask):
    """The generic attenuation fallback must leave the source untouched.

    Overriding get_transmission skips the separable fast path, which is how a
    user-defined curve reaches the NumPy fallback.
    """

    class CustomCurve(PowerLaw):
        def get_transmission(self, tau_v, lam):
            return super().get_transmission(tau_v, lam)

    lines = _two_line_collection()
    luminosity = lines._luminosity.copy()
    continuum = lines._continuum.copy()
    attenuated = lines.apply_attenuation(
        tau_v=np.ones(3), dust_curve=CustomCurve(), mask=mask
    )
    np.testing.assert_array_equal(lines._luminosity, luminosity)
    np.testing.assert_array_equal(lines._continuum, continuum)
    assert np.all(attenuated._luminosity[0] < luminosity[0])


def test_blending_and_sed_keep_line_precision():
    """Blended lines and Seds made from lines keep the lines' precision."""
    lines = LineCollection(
        line_ids=["A 1000", "B 1001", "C 2000"],
        lam=np.array([1000.0, 1001.0, 2000.0], np.float32) * angstrom,
        lum=np.array([1e30, 2e30, 3e30], np.float32) * erg / s,
        cont=np.array([1e20, 1e20, 1e20], np.float32) * erg / s / Hz,
    )

    blended = lines.get_blended_lines(
        np.array([900.0, 1500.0, 2500.0]) * angstrom,
    )
    assert blended._lam.dtype == np.float32
    assert blended._luminosity.dtype == np.float32
    assert blended._continuum.dtype == np.float32
    np.testing.assert_allclose(
        blended.luminosity.to_value(erg / s),
        [3e30, 3e30],
        rtol=1e-6,
    )

    sed = lines.create_sed(np.linspace(500.0, 3000.0, 100) * angstrom)
    assert sed._lnu.dtype == np.float32


def test_blending_and_sed_of_integer_lines():
    """Integer lines are blended and turned into Seds at float64."""
    lines = LineCollection(
        line_ids=["A 5711", "B 5713"],
        lam=np.array([5711, 5713]) * angstrom,
        lum=np.array([1, 2]) * erg / s,
        cont=np.array([1, 1]) * erg / s / Hz,
    )

    # Blending the integer lines gives float64 means and sums
    blended = lines.get_blended_lines(np.array([5000.0, 6000.0]) * angstrom)
    assert blended._lam.dtype == np.float64
    assert blended._luminosity.dtype == np.float64
    np.testing.assert_allclose(blended.lam.to_value(angstrom), [5712.0])
    np.testing.assert_allclose(blended.luminosity.to_value(erg / s), [3.0])

    # The Sed isn't truncated to zero by an integer array
    sed = lines.create_sed(np.linspace(5000.0, 6000.0, 101) * angstrom)
    assert sed._lnu.dtype == np.float64
    assert np.any(sed._lnu > 0)


def _doublet_collection():
    """Build an [OIII] doublet sitting on a flat continuum.

    Returns:
        LineCollection:
            The two [OIII] lines with a continuum of 1e28 erg/s/Hz under
            each of them.
    """
    return LineCollection(
        line_ids=["O 3 4958.91A", "O 3 5006.84A"],
        lam=np.array([4958.91, 5006.84]) * angstrom,
        lum=np.array([1e40, 3e40]) * erg / s,
        cont=np.array([1e28, 1e28]) * erg / s / Hz,
    )


def test_get_flux_continuum_includes_redshift_factor():
    """The observed continuum is L_nu (1 + z) / (4 pi D_L^2).

    The continuum is a density per unit frequency, so unlike the integrated
    line flux it picks up a factor of 1 + z (as Sed.get_fnu applies).
    """
    lines = _doublet_collection()
    z = 5.0
    lines.get_flux(cosmo, z)

    # Work out the area of the sphere the light is spread over by hand
    lum_dist = cosmo.luminosity_distance(z).to("cm").value
    area = 4 * np.pi * lum_dist**2

    # The line flux has no redshift factor but the continuum does
    np.testing.assert_allclose(
        lines.flux.to_value(erg / s / cm**2),
        np.array([1e40, 3e40]) / area,
    )
    np.testing.assert_allclose(
        lines.continuum_flux.to_value(erg / s / cm**2 / Hz),
        1e28 * (1 + z) / area,
    )


def test_flux_to_luminosity_inverts_get_flux():
    """An integrated flux converts back to the luminosity it came from.

    L = 4 pi D_L^2 F for an integrated flux, with no factor of 1 + z.
    """
    lines = _doublet_collection()
    flux = lines.get_flux(cosmo, 5.0)

    # Converting the flux back should give us the luminosities we put in
    np.testing.assert_allclose(
        flux_to_luminosity(flux, cosmo, 5.0).to_value(erg / s),
        [1e40, 3e40],
    )


def test_composite_and_blended_lines_average_the_continuum():
    """Combining lines sums the luminosities but averages the continua.

    The continuum is a density underlying every line, so a doublet on a flat
    continuum must keep that continuum rather than doubling it.
    """
    lines = _doublet_collection()
    lines.get_flux(cosmo, 5.0)
    cont_flux = lines.continuum_flux.value[0]

    # The composite line keeps the continuum (rest and observed) and so its
    # equivalent width is the summed luminosity over that continuum
    doublet = lines["O 3 4958.91A, O 3 5006.84A"]
    np.testing.assert_allclose(doublet.luminosity.to_value(erg / s), [4e40])
    np.testing.assert_allclose(
        doublet.continuum.to_value(erg / s / Hz), [1e28]
    )
    np.testing.assert_allclose(doublet.continuum_flux.value, [cont_flux])
    lam_mean = 0.5 * (4958.91 + 5006.84)
    np.testing.assert_allclose(
        doublet.equivalent_width.to_value(angstrom),
        [4e40 / (1e28 * c.to_value(angstrom / s) / lam_mean**2)],
    )

    # Blending the lines into a single bin does the same
    blended = lines.get_blended_lines(np.array([4900.0, 5100.0]) * angstrom)
    np.testing.assert_allclose(blended.luminosity.to_value(erg / s), [4e40])
    np.testing.assert_allclose(
        blended.continuum.to_value(erg / s / Hz), [1e28]
    )
