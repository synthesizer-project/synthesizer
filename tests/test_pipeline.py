"""Tests for the pipeline module."""

import copy
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest
from astropy.cosmology import Planck18 as cosmo
from synthesizer.extensions.timers import reset_timings, tic, toc
from unyt import Hz, Mpc, Myr, angstrom, erg, kpc, s, unyt_array

from synthesizer import GRID_DIR, check_atomic_timing, exceptions
from synthesizer.base_galaxy import BaseGalaxy
from synthesizer.emission_models import PacmanEmission
from synthesizer.emission_models.transformers import PowerLaw
from synthesizer.emissions import Sed
from synthesizer.grid import Grid
from synthesizer.instruments import (
    FilterCollection,
    Instrument,
    IntegratedFieldUnit,
    SpectroscopicInstrument,
)
from synthesizer.particle.galaxy import Galaxy as ParticleGalaxy
from synthesizer.particle.stars import Stars
from synthesizer.pipeline.pipeline import Pipeline
from synthesizer.pipeline.pipeline_utils import (
    accumulate_pipeline_results_from_child,
    cached_split,
    clear_pipeline_outputs,
    combine_list_of_dicts,
    count_and_check_dict_recursive,
    discover_attr_paths_recursive,
    discover_dict_recursive,
    discover_dict_structure,
    get_buffered_nbytes,
    get_dataset_properties,
    get_full_memory,
    unify_dict_structure_across_ranks,
)
from synthesizer.units import Quantity
from synthesizer.utils.operation_timers import build_timing_analysis_rows


def make_test_imager(filter_codes=("F150W",), resolution=1.0 * kpc, **kwargs):
    """Create a minimal photometric imager for pipeline tests."""
    # Build a small synthetic filter collection matching the requested codes.
    filters = FilterCollection(
        generic_dict={
            filter_code: np.ones(1000) for filter_code in filter_codes
        },
        new_lam=np.linspace(4000, 8000, 1000) * angstrom,
    )

    # Construct a real imaging-capable instrument so utility tests do not rely
    # on removed generic factory shapes.
    return Instrument(
        kwargs.pop("label", "test_inst"),
        filters=filters,
        resolution=resolution,
        **kwargs,
    )


@pytest.fixture
def simple_class():
    """Create a simple class instance for testing."""

    class SimpleClass:
        quantity = Quantity("spatial")

        def __init__(self):
            self.public_attr = unyt_array([1, 2, 3], "erg/s")
            self._private_attr = "private"
            self.quantity = unyt_array([4, 5, 6], "Mpc")

        @property
        def property_attr(self):
            return unyt_array([7, 8, 9], "Msun")

    return SimpleClass()


@pytest.fixture
def nested_dict():
    """Create a nested dictionary for testing."""
    return {
        "level1": {
            "level2a": unyt_array([1, 2, 3], "erg/s"),
            "level2b": {
                "level3": unyt_array([4, 5, 6], "Msun"),
            },
        },
        "another_branch": unyt_array([7, 8, 9], "K"),
    }


class TestDiscoveryUtils:
    """Tests for the discovery utility functions."""

    def test_discover_attr_paths_recursive_dict(self, nested_dict):
        """Test discovering outputs recursively in a dictionary."""
        output_set = set()
        result = discover_attr_paths_recursive(
            nested_dict, prefix="", output_set=output_set
        )

        # Check that all paths are discovered
        assert "/level1/level2a" in result
        assert "/level1/level2b/level3" in result
        assert "/another_branch" in result
        assert len(result) == 3

    def test_discover_attr_paths_recursive_class(self, simple_class):
        """Test discovering outputs recursively in a class."""
        output_set = set()
        result = discover_attr_paths_recursive(
            simple_class, prefix="", output_set=output_set
        )

        # Check that public attributes are discovered but private ones aren't
        assert "/public_attr" in result
        assert "/property_attr" in result
        assert "/quantity" in result
        assert "/_private_attr" not in result

    def test_discover_attr_paths_recursive_none(self):
        """Test discovering outputs with None input."""
        output_set = set()
        result = discover_attr_paths_recursive(
            None, prefix="", output_set=output_set
        )

        # None should be skipped
        assert len(result) == 0

    def test_discover_attr_paths_recursive_simple_types(self):
        """Test discovering outputs with simple types that have no depth."""
        output_set = set()
        for value in ["string", True, False]:
            result = discover_attr_paths_recursive(
                value, prefix="", output_set=output_set
            )
            # Simple types should be skipped
            assert len(result) == 0

    def test_discover_attr_paths_recursive_array(self):
        """Test discovering outputs with arrays."""
        array = unyt_array([1, 2, 3], "erg/s")
        output_set = set()
        result = discover_attr_paths_recursive(
            array, prefix="/path", output_set=output_set
        )

        # Array should be added to the output set
        assert "/path" in result
        assert len(result) == 1

    def test_discover_dict_recursive(self, nested_dict):
        """Test discovering the structure of a nested dictionary."""
        output_set = set()
        result = discover_dict_recursive(
            nested_dict, prefix="", output_set=output_set
        )

        # Check paths in the result
        assert "level1/level2a" in result
        assert "level1/level2b/level3" in result
        assert "another_branch" in result
        assert len(result) == 3

    def test_discover_dict_structure(self, nested_dict):
        """Test discovering the overall structure of a dictionary."""
        result = discover_dict_structure(nested_dict)

        # Check paths in the result
        assert "level1/level2a" in result
        assert "level1/level2b/level3" in result
        assert "another_branch" in result
        assert len(result) == 3


class TestCountAndCheck:
    """Tests for the count_and_check_dict_recursive function.

    This is used liberally for reporting progress to the user, so it's
    important that it works as expected.
    """

    def test_count_and_check_dict_recursive_valid(self, nested_dict):
        """Test counting and checking a valid nested dictionary."""
        # Add shape to array-like values to simulate proper data
        for path, value in [
            (["level1", "level2a"], nested_dict["level1"]["level2a"]),
            (
                ["level1", "level2b", "level3"],
                nested_dict["level1"]["level2b"]["level3"],
            ),
            (["another_branch"], nested_dict["another_branch"]),
        ]:
            if hasattr(value, "shape") and not hasattr(value, "shape"):
                value.shape = (3,)

        count = count_and_check_dict_recursive(nested_dict)

        # Count should be the sum of array lengths
        assert count == 9  # Three arrays of length 3

    def test_count_and_check_dict_recursive_none(self):
        """Test that BadResult is raised when None is encountered."""
        test_dict = {"key": None}

        with pytest.raises(exceptions.BadResult) as excinfo:
            count_and_check_dict_recursive(test_dict)

        # Check error message
        assert "found a nonetype object" in str(excinfo.value).lower()
        assert (
            "all results should be numeric with associated units"
            in str(excinfo.value).lower()
        )

    def test_count_and_check_dict_recursive_no_units(self):
        """Test that BadResult is raised for an array without units."""
        test_dict = {"key": np.array([1, 2, 3])}

        with pytest.raises(exceptions.BadResult) as excinfo:
            count_and_check_dict_recursive(test_dict)

        # Check error message
        assert "without units" in str(excinfo.value).lower()
        assert (
            "all results should be numeric with associated units"
            in str(excinfo.value).lower()
        )

    def test_count_and_check_dict_recursive_non_array(self):
        """Test that BadResult is raised for a non-array value."""
        test_dict = {"key": 123}  # Not an array

        with pytest.raises(exceptions.BadResult) as excinfo:
            count_and_check_dict_recursive(test_dict)

        # Check error message
        assert "non-array object" in str(excinfo.value).lower()
        assert (
            "all results should be numeric with associated units"
            in str(excinfo.value).lower()
        )

    def test_count_and_check_dict_recursive_sed(self):
        """Test that Sed objects are counted as 1."""
        test_dict = {
            "line": Sed(
                lam=unyt_array([6563], "angstrom"),
                lnu=unyt_array([10], "erg/s/Hz"),
            )
        }

        count = count_and_check_dict_recursive(test_dict)
        assert count == 1

    def test_cached_split(self):
        """Test the cached split function."""
        result1 = cached_split("a/b/c")
        assert result1 == ["a", "b", "c"]

        # Get the result again, should use cache
        result2 = cached_split("a/b/c")
        assert result2 == ["a", "b", "c"]
        assert result1 is result2  # Same object due to caching


class TestCombineDicts:
    """Tests for the combine_list_of_dicts function."""

    def test_combine_list_of_dicts_simple(self):
        """Test combining a list of simple dictionaries."""
        dict1 = {"a": unyt_array([1, 2], "erg/s")}
        dict2 = {"a": unyt_array([2, 1], "erg/s")}

        result = combine_list_of_dicts([dict1, dict2])

        assert "a" in result
        np.testing.assert_array_equal(
            result["a"].value,
            [[1, 2], [2, 1]],
            err_msg="Dictionary list combination failed"
            f" {dict1} + {dict2} + {result['a']}",
        )
        assert str(result["a"].units) == "erg/s"

    def test_combine_list_of_dicts_nested(self):
        """Test combining a list of nested dictionaries."""
        dict1 = {"level1": {"level2": unyt_array([1, 2], "Msun")}}
        dict2 = {"level1": {"level2": unyt_array([3, 4], "Msun")}}

        result = combine_list_of_dicts([dict1, dict2])

        assert "level1" in result
        assert "level2" in result["level1"]
        np.testing.assert_array_equal(
            result["level1"]["level2"].value, [[1, 2], [3, 4]]
        )
        assert str(result["level1"]["level2"].units) == "Msun"

    def test_combine_list_of_dicts_missing_key(self):
        """Test that an error is raised when keys are missing."""
        dict1 = {"a": unyt_array([1], "erg/s")}
        dict2 = {"b": unyt_array([2], "erg/s")}

        with pytest.raises(ValueError) as excinfo:
            combine_list_of_dicts([dict1, dict2])

        assert "key" in str(excinfo.value).lower()
        assert "missing" in str(excinfo.value).lower()

    def test_unify_dict_structure_across_ranks(self):
        """Test unifying dictionary structure across MPI ranks."""
        # Create a mock MPI communicator
        comm = MagicMock()
        comm.rank = 0
        comm.gather.return_value = [{"path1", "path2"}, {"path1", "path3"}]
        comm.bcast.return_value = {"path1", "path2", "path3"}

        # Test data with only path1
        data = {"path1": unyt_array([1], "erg/s")}

        result = unify_dict_structure_across_ranks(data, comm)

        # Check that path2 and path3 were added
        assert "path1" in result
        assert "path2" in result
        assert "path3" in result

    def test_unify_dict_structure_across_ranks_non_dict(self):
        """Test that non-dict inputs are returned as-is."""
        comm = MagicMock()
        data = unyt_array([1, 2, 3], "erg/s")

        result = unify_dict_structure_across_ranks(data, comm)

        # Should return the input unchanged
        assert result is data


class TestGetDatasetProperties:
    """Tests for the get_dataset_properties function."""

    def test_get_dataset_properties(self):
        """Test getting dataset properties from a dictionary."""
        data = {
            "a": unyt_array([1, 2, 3], "erg/s"),
            "b": {
                "c": unyt_array([4, 5], "Msun"),
            },
        }

        # Create a mock MPI communicator
        comm = MagicMock()
        comm.rank = 0
        comm.gather.return_value = [{"a", "b/c"}]
        comm.bcast.return_value = {"a", "b/c"}

        shapes, dtypes, units, paths = get_dataset_properties(data, comm)

        # Check results
        assert shapes["a"] == (3,)
        assert shapes["b/c"] == (2,)
        assert str(dtypes["a"]) == str(np.array([1]).dtype)
        assert str(dtypes["b/c"]) == str(np.array([1]).dtype)
        assert units["a"] == "erg/s"
        assert units["b/c"] == "Msun"
        assert paths == {"a", "b/c"}

    def test_get_dataset_properties_non_dict(self):
        """Test get_dataset_properties with non-dict input."""
        data = unyt_array([1, 2, 3], "erg/s")
        comm = MagicMock()

        shapes, dtypes = get_dataset_properties(data, comm)

        assert shapes[""] == (3,)
        assert str(dtypes[""]) == str(np.array([1]).dtype)


class TestMemoryProfiling:
    """Tests for memory profiling utilities."""

    def test_get_full_memory_simple(self):
        """Test memory estimation for simple objects."""
        # Test with a simple list
        data = [1, 2, 3]
        mem = get_full_memory(data)
        assert mem > 0  # Should have some memory usage

        # Test with a dictionary
        data = {"a": 1, "b": 2}
        mem = get_full_memory(data)
        assert mem > 0

    def test_get_full_memory_changing_mapping(self):
        """Test a mapping changed by another thread is measured again."""

        class Changing(dict):
            """A dictionary which changes the first time it is looped over.

            Attributes:
                changed (bool): Whether the dictionary has changed yet.
            """

            changed = False

            def items(self):
                """Loop over the items, failing as a changed dict once.

                Yields:
                    tuple: Each key and value in the dictionary.

                Raises:
                    RuntimeError: The first time this is looped over.
                """
                if not self.changed:
                    self.changed = True
                    raise RuntimeError("dictionary changed size")
                yield from super().items()

        # The change should be retried rather than raised, and the retry
        # should measure everything a second (unchanged) measurement does
        data = Changing(a=np.zeros(10))
        first = get_full_memory(data)
        assert data.changed
        assert first == get_full_memory(data)

    def test_get_full_memory_numpy(self):
        """Test memory estimation for NumPy arrays."""
        # Small array
        data = np.array([1, 2, 3])
        mem_small = get_full_memory(data)

        # Larger array
        data_large = np.ones((100, 100))
        mem_large = get_full_memory(data_large)

        # Larger array should use more memory
        assert mem_large > mem_small

    def test_get_full_memory_nested(self):
        """Test memory estimation for nested structures."""
        data = {
            "arr": np.ones((10, 10)),
            "list": [1, 2, 3, {"nested": np.ones(5)}],
        }

        mem = get_full_memory(data)
        assert mem > 0

        # Test with a class
        class TestClass:
            def __init__(self):
                self.arr = np.ones(10)
                self.value = 42

        obj = TestClass()
        mem_obj = get_full_memory(obj)
        assert mem_obj > 0

    def test_get_full_memory_circular(self):
        """Test memory estimation with circular references."""
        data = {"self_ref": None}
        data["self_ref"] = data  # Create circular reference

        mem = get_full_memory(data)
        assert mem > 0  # Should still give a result without infinite recursion


class TestPipelineInit:
    """Tests for the Pipeline initialization."""

    def test_init_pipeline(self, nebular_emission_model, uvj_nircam_insts):
        """Test initializing the Pipeline with valid inputs."""
        pipeline = Pipeline(
            emission_model=nebular_emission_model,
            verbose=0,
        )

        assert pipeline.emission_model is nebular_emission_model
        assert pipeline.nthreads == 1  # Default value

    def test_init_pipeline_invalid_max_npart(self, nebular_emission_model):
        """Test invalid max_npart values are rejected."""
        with pytest.raises(ValueError, match="max_npart must be an int >= 1"):
            Pipeline(emission_model=nebular_emission_model, max_npart=0)

    def test_analysis_func_timing_registered(self, nebular_emission_model):
        """Analysis timings exist before any galaxy is processed."""
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        pipeline.add_analysis_func(lambda gal: 1.0, "Extra")

        # A rank without galaxies must still reduce this timing
        assert pipeline._op_timing["Extra"] == 0.0

    def test_analysis_func_error_names_key(self, nebular_emission_model):
        """Analysis errors name the function, whatever their signature."""

        # An error which can't be rebuilt from a single message
        class TwoArgError(Exception):
            def __init__(self, a, b):
                super().__init__(f"{a} {b}")

        def fail(gal):
            raise TwoArgError("real", "cause")

        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        pipeline.add_analysis_func(fail, "Broken")

        # The key and the original error should both reach the user
        with pytest.raises(RuntimeError, match="Broken: real cause") as exc:
            pipeline._run_extra_analysis(SimpleNamespace())
        assert isinstance(exc.value.__cause__, TwoArgError)


class TestPipelineTimingAnalysis:
    """Tests for Pipeline atomic timing analysis."""

    def setup_method(self):
        """Reset global atomic timings before each test."""
        reset_timings()

    @pytest.mark.skipif(
        not check_atomic_timing(),
        reason=(
            "ATOMIC_TIMING not enabled. Recompile with: "
            "ATOMIC_TIMING=1 pip install -e ."
        ),
    )
    def test_analyse_timings_writes_outputs(
        self,
        nebular_emission_model,
        tmp_path,
        capsys,
    ):
        """Analysis should write plots and summaries with overhead time."""
        pipeline = Pipeline(
            emission_model=nebular_emission_model,
            verbose=1,
        )

        time.sleep(0.002)
        tic("Test timing analysis op")
        time.sleep(0.002)
        toc("Test timing analysis op")

        pipeline.analyse_timings(tmp_path)

        assert (tmp_path / "timing_summary.csv").exists()
        assert (tmp_path / "timing_bar.png").exists()
        assert (tmp_path / "timing_pie.png").exists()

        summary = (tmp_path / "timing_summary.csv").read_text()
        assert "operation,seconds,fraction_percent,count,source" in summary
        assert "Test timing analysis op" in summary
        assert "Overhead" in summary
        assert "Total" in summary

        stdout = capsys.readouterr().out
        assert "Test timing analysis op" in stdout
        assert "Overhead" in stdout
        assert "Total" in stdout

    def test_build_timing_analysis_rows_adds_overhead_and_total(self):
        """Row builder should append Overhead and Total entries."""
        rows = build_timing_analysis_rows(
            {
                "Operation A": {
                    "seconds": 2.0,
                    "count": 2,
                    "source": "C",
                },
                "Operation B": {
                    "seconds": 1.0,
                    "count": 1,
                    "source": "Python",
                },
            },
            total_elapsed=4.5,
        )

        assert rows[0]["operation"] == "Operation A"
        assert rows[1]["operation"] == "Operation B"
        assert rows[-2]["operation"] == "Overhead"
        assert rows[-1]["operation"] == "Total"
        assert rows[-2]["seconds"] == pytest.approx(1.5)
        assert rows[-1]["seconds"] == pytest.approx(4.5)
        assert rows[-1]["fraction_percent"] == pytest.approx(100.0)


class TestPipelineNotReady:
    """Test that the Pipeline behaves as expected when things are missing."""

    def test_run_without_galaxies(self, base_pipeline):
        """Test that running the pipeline without galaxies."""
        with pytest.raises(exceptions.PipelineNotReady) as excinfo:
            base_pipeline.run()
        assert "galaxies" in str(excinfo.value).lower()

    def test_get_photometry_luminosities_without_filters(
        self,
        nebular_emission_model,
        spectroscopy_instruments,
    ):
        """Test get_photometry_luminosities with no filters errors."""
        # Create a pipeline with an instrument that cannot supply filters.
        pipeline = Pipeline(
            emission_model=nebular_emission_model,
            verbose=0,
        )
        with pytest.raises(exceptions.PipelineNotReady) as excinfo:
            pipeline.get_photometry_luminosities(spectroscopy_instruments)
        assert "cannot generate photometry " in str(excinfo.value).lower()

    def test_get_photometry_fluxes_without_cosmo(
        self,
        base_pipeline,
        uvj_nircam_insts,
        list_of_random_particle_galaxies,
    ):
        """Test erroring in get_photometry_fluxes without a cosmology.

        Test that calling get_photometry_fluxes without providing a cosmology
        (and with no prior call to get_observed_spectra) allows signalling
        but raises an error during run().
        """
        # Should not raise during signalling
        base_pipeline.get_photometry_fluxes(uvj_nircam_insts, cosmo=None)

        # Ensure non-zero redshift so missing cosmo triggers an error
        for gal in list_of_random_particle_galaxies:
            gal.redshift = 1.0
            if gal.stars is not None:
                gal.stars.redshift = 1.0
            if gal.gas is not None:
                gal.gas.redshift = 1.0
            if gal.black_holes is not None:
                gal.black_holes.redshift = 1.0

        base_pipeline.add_galaxies(list_of_random_particle_galaxies)

        # Should raise during run() when trying to get observed spectra
        with pytest.raises(
            exceptions.InconsistentArguments
        ):  # Missing required cosmo argument
            base_pipeline.run()

    def test_get_lines_rejects_uncovered_line_ids(self, base_pipeline):
        """Later get_lines calls must request a subset of the first call."""
        base_pipeline.get_lines(line_ids=["Ha"])
        base_pipeline.get_lines(line_ids=["H 1 6562.80A"], write=False)
        assert base_pipeline.io_buffers.line_ids == ["Ha"]
        with pytest.raises(exceptions.InconsistentArguments):
            base_pipeline.get_lines(line_ids=["Hb"])

    def test_get_observed_lines_without_line_ids(self, base_pipeline):
        """Test erroring in get_observed_lines without line IDs.

        Test that calling get_observed_lines without previously having
        line IDs (via get_lines) or without providing them directly raises
        PipelineNotReady.
        """
        dummy_cosmo = MagicMock()  # dummy cosmology
        with pytest.raises(exceptions.PipelineNotReady) as excinfo:
            base_pipeline.get_observed_lines(
                cosmo=dummy_cosmo, igm=MagicMock(), line_ids=None
            )
        assert "without line ids" in str(excinfo.value).lower()

    def test_get_images_luminosity_psfs_without_required_args(
        self,
        base_pipeline,
        nircam_instrument,
    ):
        """Test erroring in get_images_luminosity_psfs.

        Test that calling get_images_luminosity_psfs without required
        arguments (fov, img_type, kernel, kernel_threshold)
        when get_images_luminosity has not been called raises PipelineNotReady.
        """
        with pytest.raises(exceptions.InconsistentArguments) as excinfo:
            base_pipeline.get_images_luminosity(nircam_instrument, fov=None)
        assert "without a field of view" in str(excinfo.value).lower()

    def test_get_images_flux_psfs_without_required_args(
        self,
        base_pipeline,
        nircam_instrument,
    ):
        """Test erroring in get_images_flux_psfs.

        Test that calling get_images_flux_psfs without required arguments
        (fov, img_type, kernel, kernel_threshold)
        when get_images_flux has not been called raises PipelineNotReady.
        """
        with pytest.raises(exceptions.InconsistentArguments) as excinfo:
            base_pipeline.get_images_flux(
                nircam_instrument, fov=None, cosmo=None
            )
        assert "without a field of view" in str(excinfo.value).lower()

        with pytest.raises(exceptions.PipelineNotReady) as excinfo:
            base_pipeline.get_images_flux(
                nircam_instrument, fov=30 * kpc, cosmo=None
            )
        assert (
            "without an astropy.cosmology object" in str(excinfo.value).lower()
        )

    def test_run_with_no_operations(
        self, base_pipeline, list_of_random_particle_galaxies
    ):
        """Test running the pipeline with no operations.

        Test that running the pipeline without any get_* operations signalled
        (i.e. no operation flag is True) raises PipelineNotReady.
        """
        # Add dummy galaxies so that the run method proceeds past galaxy check.
        base_pipeline.add_galaxies(list_of_random_particle_galaxies)
        # None of the _do_* flags are set.
        with pytest.raises(exceptions.PipelineNotReady) as excinfo:
            base_pipeline.run()
        assert "without any operations signalled" in str(excinfo.value).lower()


class TestPipelineOperations:
    """Tests for the pipeline operations."""

    def test_pipeline_uses_a_single_igm(
        self, test_grid, nebular_emission_model
    ):
        """A Pipeline only accepts one IGM for all observed emissions."""
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        line_ids = test_grid.available_lines[:2]
        igm = MagicMock()

        # The first IGM is used, and passing it again (or None) is fine
        pipeline.get_observed_spectra(cosmo=cosmo, igm=igm)
        pipeline.get_observed_lines(cosmo=cosmo, igm=None, line_ids=line_ids)
        pipeline.get_observed_lines(cosmo=cosmo, igm=igm, line_ids=line_ids)
        assert pipeline._igm is igm

        # But a different IGM isn't
        with pytest.raises(exceptions.InconsistentArguments):
            pipeline.get_observed_lines(
                cosmo=cosmo, igm=MagicMock(), line_ids=line_ids
            )

    def test_pipeline_accepts_equivalent_igms(self, nebular_emission_model):
        """Equivalent built-in instances may share a Pipeline."""
        from synthesizer.emission_models.attenuation import (
            Asada25,
            Inoue14,
            Madau96,
        )

        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        first = Inoue14(scale_tau=2.0)
        pipeline.get_observed_spectra(cosmo=cosmo, igm=first)
        pipeline.get_photometry_fluxes(
            make_test_imager(), cosmo=cosmo, igm=Inoue14(scale_tau=2.0)
        )
        assert pipeline._igm is first

        for different in (Inoue14(scale_tau=3.0), Asada25()):
            with pytest.raises(exceptions.InconsistentArguments):
                pipeline._set_igm(different)

        for factory, difference in (
            (Asada25, Asada25(sigmoid_params=(1, 2, 3))),
            (Madau96, None),
        ):
            other = Pipeline(emission_model=nebular_emission_model, verbose=0)
            other._set_igm(factory())
            other._set_igm(factory())
            if difference is None:
                difference = Madau96()
                difference.coefficients[0] *= 2
            with pytest.raises(exceptions.InconsistentArguments):
                other._set_igm(difference)

    def test_base_galaxy_get_observed_spectra_passes_nthreads(self):
        """BaseGalaxy should forward nthreads to each Sed.get_fnu call."""
        igm = MagicMock()
        galaxy = SimpleNamespace(
            redshift=1.0,
            spectra={"total": MagicMock()},
            stars=SimpleNamespace(
                spectra={"stellar": MagicMock()},
                particle_spectra={"stellar_particles": MagicMock()},
            ),
            black_holes=SimpleNamespace(
                spectra={"bh": MagicMock()},
                particle_spectra={"bh_particles": MagicMock()},
            ),
        )

        BaseGalaxy.get_observed_spectra(
            galaxy,
            cosmo=cosmo,
            igm=igm,
            nthreads=7,
        )

        for sed in (
            galaxy.spectra["total"],
            galaxy.stars.spectra["stellar"],
            galaxy.stars.particle_spectra["stellar_particles"],
            galaxy.black_holes.spectra["bh"],
            galaxy.black_holes.particle_spectra["bh_particles"],
        ):
            sed.get_fnu.assert_called_once_with(
                cosmo=cosmo,
                z=1.0,
                igm=igm,
                nthreads=7,
                out_dtype=None,
                peculiar_velocity=None,
                emitter=galaxy,
            )

    def test_pipeline_get_observed_spectra_passes_pipeline_nthreads(
        self,
        nebular_emission_model,
    ):
        """Pipeline should forward its configured nthreads to galaxies."""
        pipeline = Pipeline(
            emission_model=nebular_emission_model,
            verbose=0,
        )
        pipeline.nthreads = 5
        galaxy = MagicMock()
        galaxy.spectra = {}
        galaxy.stars = None
        galaxy.black_holes = None

        pipeline.get_observed_spectra(
            cosmo=cosmo,
            igm=None,
            write=False,
            out_dtype=np.float32,
        )
        pipeline._get_observed_spectra(galaxy)

        galaxy.get_observed_spectra.assert_called_once_with(
            cosmo=cosmo,
            igm=None,
            nthreads=5,
            out_dtype=np.float32,
        )

    def test_run_bare_pipeline(
        self,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with a valid set of galaxies."""
        # Add dummy galaxies
        with pytest.raises(exceptions.PipelineNotReady) as excinfo:
            pipeline_with_galaxies.run()
        assert (
            "cannot run pipeline without any operations signalled"
            in str(excinfo.value).lower()
        )

    def test_run_pipeline_lnu_spectra(
        self,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with spectra."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_spectra()
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_lnu_spectra, (
            "Spectra not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.lnu_spectra
            )
            > 0
        ), "No spectra were calculated"

    def test_get_cosmic_sed_rejects_inverted_bounds(
        self, pipeline_with_galaxies
    ):
        """Cosmic SED signalling should reject inverted bounds."""
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="lower_bound cannot be greater than upper_bound",
        ):
            pipeline_with_galaxies.get_cosmic_sed(
                gal_attr="stellar_mass",
                lower_bound=2,
                upper_bound=1,
            )

    def test_get_observed_cosmic_sed_rejects_non_positive_volume(
        self,
        pipeline_with_galaxies,
    ):
        """Observed cosmic SED signalling should require positive volume."""
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="volume must be greater than 0 if provided",
        ):
            pipeline_with_galaxies.get_observed_cosmic_sed(
                cosmo=cosmo,
                volume=0 * Mpc**3,
            )

    def test_run_pipeline_fnu_spectra(
        self,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with spectra."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_observed_spectra(cosmo=cosmo)
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_fnu_spectra, (
            "Spectra not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.fnu_spectra
            )
            > 0
        ), "No spectra were calculated"

    def test_clean_outputs_converts_galaxy_fnu_spectra(
        self,
        pipeline_with_galaxies,
    ):
        """Galaxy fluxes are stacked in place, not under a stray key."""
        pipeline = pipeline_with_galaxies
        spec = unyt_array([1.0, 2.0], "erg/s/cm**2/Hz")
        pipeline.io_buffers.fnu_spectra["Galaxy"]["total"] = [spec, spec]

        pipeline._clean_outputs()

        assert set(pipeline.io_buffers.fnu_spectra) == {
            "Galaxy",
            "Stars",
            "BlackHole",
        }
        assert isinstance(
            pipeline.io_buffers.fnu_spectra["Galaxy"]["total"], unyt_array
        )
        assert pipeline.io_buffers.fnu_spectra["Galaxy"]["total"].shape == (
            2,
            2,
        )

    def test_run_pipeline_photometry_lums(
        self,
        pipeline_with_galaxies,
        uvj_nircam_insts,
    ):
        """Test running the pipeline with photometry."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_photometry_luminosities(uvj_nircam_insts)
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_luminosities, (
            "Luminosities not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.luminosities
            )
            > 0
        ), "No luminosities were calculated"

    def test_prepare_instruments_prewarms_filter_grids(
        self,
        pipeline_with_galaxies,
        uvj_nircam_insts,
    ):
        """Pipeline should prewarm instrument filters onto model grid."""
        pipeline_with_galaxies.get_photometry_luminosities(uvj_nircam_insts)

        assert not pipeline_with_galaxies._instruments_prepared
        pipeline_with_galaxies._prepare_instruments()
        assert pipeline_with_galaxies._instruments_prepared

        model_lam = pipeline_with_galaxies.emission_model.lam.value

        for inst in pipeline_with_galaxies.instruments:
            if not inst.can_do_photometry:
                continue

            np.testing.assert_allclose(inst.filters.lam.value, model_lam)
            for filt in inst.filters.filters.values():
                assert any(key[0] == "lam" for key in filt._integration_cache)
                have_nu_cache = any(
                    key[0] == "nu" for key in filt._integration_cache
                )
                assert have_nu_cache

    def test_run_pipeline_photometry_fluxes(
        self,
        pipeline_with_galaxies,
        uvj_nircam_insts,
    ):
        """Test running the pipeline with photometry."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_photometry_fluxes(
            uvj_nircam_insts, cosmo=cosmo
        )
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_fluxes, (
            "Fluxes not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.fluxes
            )
            > 0
        ), "No fluxes were calculated"

    def test_pipeline_spectroscopy_frames(self, base_pipeline):
        """Test the pipeline's rest and observer frame spectroscopy steps.

        The lnu and fnu operations must each fill their own galaxy
        dictionary, on the rest and observer frame grids respectively.
        """
        # A galaxy holding a spectrum observed at z=1, stored under the
        # emission model's label so the pipeline accepts it
        label = base_pipeline.emission_model.label
        z = 1.0
        lam = np.linspace(1000.0, 20000.0, 1000) * angstrom
        sed = Sed(lam, np.ones(lam.size) * erg / s / Hz)
        sed.get_fnu(cosmo, z)
        gal = ParticleGalaxy(redshift=z)
        gal.spectra[label] = sed

        # Request both kinds of spectroscopy with the same instrument
        inst = SpectroscopicInstrument(
            "spec",
            lam=np.linspace(4000.0, 8000.0, 100) * angstrom,
        )
        base_pipeline.get_spectroscopy_lnu(inst, labels=label)
        base_pipeline.get_spectroscopy_fnu(inst, labels=label, cosmo=cosmo)

        # Run the per-galaxy spectroscopy steps
        base_pipeline._get_spectroscopy_lnu(gal)
        base_pipeline._get_spectroscopy_fnu(gal)

        # Each operation filled its own dictionary on the right frame's
        # wavelengths, and was counted
        np.testing.assert_allclose(
            gal.spectroscopy_lnu["spec"][label].lam, inst.lam
        )
        np.testing.assert_allclose(
            gal.spectroscopy_fnu["spec"][label].obslam, inst.lam
        )
        assert base_pipeline._op_counts["Spectroscopy Lnu"] == 1
        assert base_pipeline._op_counts["Spectroscopy Fnu"] == 1

    def test_pipeline_writes_spectroscopy(
        self, pipeline_with_galaxies, tmp_path
    ):
        """Test the pipeline writes rest and observer frame spectroscopy.

        Each spectra type should be written for every galaxy on the
        instrument's wavelength grid, under the instrument's label.
        """
        # Request both kinds of spectroscopy and write them out
        inst = SpectroscopicInstrument(
            "spec",
            lam=np.linspace(4000.0, 8000.0, 100) * angstrom,
        )
        ngal = len(pipeline_with_galaxies.galaxies)
        pipeline_with_galaxies.get_spectroscopy_lnu(inst)
        pipeline_with_galaxies.get_spectroscopy_fnu(inst, cosmo=cosmo)
        pipeline_with_galaxies.run()
        output = tmp_path / "spectroscopy.hdf5"
        pipeline_with_galaxies.write(output)

        # Both frames are written with one spectrum per galaxy per type (this
        # emission model only produces stellar spectra), each in its own
        # frame's units
        with h5py.File(output) as hdf:
            for name, units in (
                ("SpectralLuminosityDensities", "erg/(Hz*s)"),
                ("SpectralFluxDensities", "nJy"),
            ):
                group = hdf[f"Galaxies/Stars/Spectroscopy/{name}/spec"]
                assert len(group) > 0
                for spec_type in group:
                    assert group[spec_type].shape == (ngal, inst.lam.size)
                    assert group[spec_type].attrs["Units"] == units

    def test_pipeline_writes_lsf_spectroscopy(
        self, pipeline_with_galaxies, tmp_path
    ):
        """Test the pipeline writes spectroscopy with an LSF applied.

        It should be written next to the spectroscopy without the LSF, only
        for instruments that have an LSF.
        """
        # Request both kinds of spectroscopy for an instrument with an LSF
        # and one without
        lam = np.linspace(4000.0, 8000.0, 100) * angstrom
        instruments = (
            SpectroscopicInstrument(
                "lsf", lam=lam, lsfs=np.tile([0.25, 0.5, 0.25], (100, 1))
            ),
            SpectroscopicInstrument("plain", lam=lam),
        )
        ngal = len(pipeline_with_galaxies.galaxies)
        for inst in instruments:
            pipeline_with_galaxies.get_spectroscopy_lnu(inst)
            pipeline_with_galaxies.get_spectroscopy_fnu(inst, cosmo=cosmo)
        pipeline_with_galaxies.run()
        output = tmp_path / "spectroscopy.hdf5"
        pipeline_with_galaxies.write(output)

        # Both instruments have spectroscopy without the LSF. Only the one
        # with an LSF has spectroscopy with it: one spectrum per galaxy per
        # type, differing from the spectrum without
        with h5py.File(output) as hdf:
            for name in (
                "SpectralLuminosityDensities",
                "SpectralFluxDensities",
            ):
                plain = hdf[f"Galaxies/Stars/Spectroscopy/{name}"]
                group = hdf[f"Galaxies/Stars/LSFSpectroscopy/{name}"]
                assert set(plain) == {"lsf", "plain"}
                assert set(group) == {"lsf"}
                assert len(group["lsf"]) > 0
                for spec_type in group["lsf"]:
                    spec = group["lsf"][spec_type][...]
                    assert spec.shape == (ngal, lam.size)
                    assert not np.allclose(spec, plain["lsf"][spec_type])

    def test_pipeline_writes_data_cubes(
        self,
        pipeline_with_galaxies_per_particle,
        tmp_path,
    ):
        """Test the pipeline writes rest and observer frame data cubes.

        Each spectra type should be written for every galaxy as a cube on
        the IFU's wavelength grid, under the IFU's label.
        """
        # Request both kinds of data cube and write them out
        ifu = IntegratedFieldUnit(
            label="ifu",
            lam=np.linspace(4000.0, 8000.0, 20) * angstrom,
            resolution=1 * kpc,
        )
        ngal = len(pipeline_with_galaxies_per_particle.galaxies)
        pipeline_with_galaxies_per_particle.get_data_cubes_lnu(
            ifu, fov=10 * kpc, cube_type="hist"
        )
        pipeline_with_galaxies_per_particle.get_data_cubes_fnu(
            ifu, fov=10 * kpc, cube_type="hist", cosmo=cosmo
        )
        pipeline_with_galaxies_per_particle.run()
        output = tmp_path / "data_cubes.hdf5"
        pipeline_with_galaxies_per_particle.write(output)

        # Both frames are written with one cube per galaxy per type (this
        # emission model only produces stellar spectra)
        with h5py.File(output) as hdf:
            for name in (
                "SpectralLuminosityDensities",
                "SpectralFluxDensities",
            ):
                group = hdf[f"Galaxies/Stars/DataCubes/{name}/ifu"]
                assert len(group) > 0
                for spec_type in group:
                    shape = group[spec_type].shape
                    assert shape[0] == ngal
                    assert shape[-1] == ifu.lam.size

    def test_run_pipeline_lines(
        self,
        test_grid,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with lines."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_lines(test_grid.available_lines)
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_lines, (
            "Lines not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.line_lums
            )
            > 0
        ), "No line luminosities were calculated"
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.line_cont_lums
            )
            > 0
        ), "No line continua were calculated"
        assert pipeline_with_galaxies.io_buffers.line_lams is not None, (
            "Line wavelengths not calculated"
        )
        assert pipeline_with_galaxies.io_buffers.line_ids is not None, (
            "Line IDs not included"
        )

    def test_run_pipeline_lines_flux(
        self,
        test_grid,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with lines."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_observed_lines(
            line_ids=test_grid.available_lines,
            cosmo=cosmo,
        )
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_flux_lines, (
            "Lines not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.line_fluxes
            )
            > 0
        ), "No line fluxes were calculated"
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.line_cont_fluxes
            )
            > 0
        ), "No line continua were calculated"
        assert pipeline_with_galaxies.io_buffers.line_obs_lams is not None, (
            "Line wavelengths not calculated"
        )

    def test_observed_line_wavelengths_per_galaxy(
        self,
        test_grid,
        nebular_emission_model,
        random_particle_galaxy,
        tmp_path,
    ):
        """Observed line wavelengths are written for each galaxy."""
        # Make two copies of the galaxy at different redshifts
        galaxies = []
        for redshift in (1.0, 3.0):
            gal = copy.deepcopy(random_particle_galaxy)
            gal.redshift = redshift
            for comp in (gal.stars, gal.gas, gal.black_holes):
                comp.redshift = redshift
            galaxies.append(gal)

        # Compute and write their observed lines
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        pipeline.add_galaxies(galaxies)
        pipeline.get_observed_lines(
            line_ids=test_grid.available_lines,
            cosmo=cosmo,
        )
        output = tmp_path / "observed_lines.hdf5"
        pipeline.write(output)

        # Each galaxy should have its own wavelengths, scaled by (1 + z)
        with h5py.File(output) as hdf:
            obslams = hdf["Galaxies/Lines/ObservedWavelengths"][...]

            # The line IDs and rest frame wavelengths should also be written
            # even though only observed lines were requested
            nids = hdf["Lines/IDs"].shape[0]
            nlams = hdf["Lines/Wavelengths"].shape[0]
        assert obslams.shape == (2, len(test_grid.available_lines))
        np.testing.assert_allclose(obslams[1] / obslams[0], 4.0 / 2.0)
        assert nids == nlams == len(test_grid.available_lines)

    @pytest.mark.parametrize("rank", [0, 1])
    def test_first_from_any_rank_gathers_to_root(
        self, nebular_emission_model, rank
    ):
        """Rank 0 gets a value held only by another rank."""
        # Pretend to be one rank of two where only rank 1 has the value
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        io_helper = pipeline.io_helper
        io_helper.is_parallel = True
        io_helper.rank = rank
        io_helper.comm = MagicMock()
        io_helper.comm.gather.return_value = [None, "lams"]

        # Only rank 0 receives the value, gathered rather than allgathered
        result = io_helper._first_from_any_rank("lams" if rank else None)
        assert result == ("lams" if rank == 0 else None)
        io_helper.comm.gather.assert_called_once()
        io_helper.comm.allgather.assert_not_called()

    def test_first_from_any_rank_without_mpi(self, nebular_emission_model):
        """Without MPI the rank's own value is returned."""
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        assert pipeline.io_helper._first_from_any_rank("lams") == "lams"

    def test_write_data_cubes_and_spectroscopy(
        self, kernel, pipeline_with_galaxies_per_particle, tmp_path
    ):
        """Data cubes and spectroscopy are written with a row per galaxy."""
        # Give the IFU a PSF so we also get processed cubes
        lam = np.logspace(3, 4, 10) * angstrom
        psf = np.ones((3, 3)) / 9
        ifu = IntegratedFieldUnit(
            label="IFU",
            lam=lam,
            resolution=1 * kpc,
            psfs=psf,
            psf_pixel_scale=1 * kpc,
        )
        spectrometer = SpectroscopicInstrument(label="Spec", lam=lam)

        # Request every flavour of data cube and spectroscopy
        pipeline = pipeline_with_galaxies_per_particle
        pipeline.get_data_cubes_lnu(ifu, kernel=kernel, fov=10 * kpc)
        pipeline.get_data_cubes_fnu(
            ifu, kernel=kernel, fov=10 * kpc, cosmo=cosmo
        )
        pipeline.get_spectroscopy_lnu(spectrometer)
        pipeline.get_spectroscopy_fnu(spectrometer, cosmo=cosmo)
        output = tmp_path / "ifu.hdf5"
        pipeline.write(output)

        # Each should have a row per galaxy sampled on the instrument's
        # wavelengths
        ngal = pipeline.n_galaxies_local
        with h5py.File(output) as hdf:
            for path in (
                "DataCubes/SpectralLuminosityDensities/IFU",
                "DataCubes/SpectralFluxDensities/IFU",
                "ProcessedDataCubes/SpectralLuminosityDensities/IFU",
                "ProcessedDataCubes/SpectralFluxDensities/IFU",
                "Spectroscopy/SpectralLuminosityDensities/Spec",
                "Spectroscopy/SpectralFluxDensities/Spec",
            ):
                group = hdf[f"Galaxies/Stars/{path}"]
                assert len(group) > 0
                for dset in group.values():
                    assert dset.shape[0] == ngal
                    assert dset.shape[-1] == len(lam)

    def test_run_pipeline_lines_luminosity_subset(
        self,
        test_grid,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with a subset of lines."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_lines(test_grid.available_lines[:10])
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_lines, (
            "Lines not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.line_lums
            )
            > 0
        ), "No line luminosities were calculated"
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.line_cont_lums
            )
            > 0
        ), "No line continua were calculated"
        assert pipeline_with_galaxies.io_buffers.line_lams is not None, (
            "Line wavelengths not calculated"
        )
        assert pipeline_with_galaxies.io_buffers.line_ids is not None, (
            "Line IDs not included"
        )
        assert np.all(
            pipeline_with_galaxies.io_buffers.line_ids
            == test_grid.available_lines[:10]
        ), "Line IDs do not match requested subset"

    def test_run_pipeline_images_luminosity(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test running the pipeline with images."""
        # Add dummy galaxies
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            nircam_instrument_no_psf,
            fov=100 * Mpc,
            kernel=kernel,
        )
        pipeline_with_galaxies_per_particle.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_images_lum, (
            "Images not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.images_lum
            )
            > 0
        ), "No images were calculated"

    def test_run_pipeline_images_flux(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test running the pipeline with images."""
        # Add dummy galaxies
        pipeline_with_galaxies_per_particle.get_images_flux(
            nircam_instrument_no_psf,
            fov=100 * Mpc,
            kernel=kernel,
            cosmo=cosmo,
        )
        pipeline_with_galaxies_per_particle.report_operations()
        pipeline_with_galaxies_per_particle.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_images_flux, (
            "Images not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.images_flux
            )
            > 0
        ), "No images were calculated"

    def test_run_pipeline_images_luminosity_psfs(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument,
    ):
        """Test running the pipeline with images."""
        # Add dummy galaxies
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            nircam_instrument,
            fov=100 * Mpc,
            kernel=kernel,
        )
        pipeline_with_galaxies_per_particle.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_images_lum_psf, (
            "Images not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.images_lum_psf
            )
            > 0
        ), "No images were calculated"
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.images_lum
            )
            > 0
        ), "Base images were removed"

    def test_run_pipeline_images_flux_psfs(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument,
    ):
        """Test running the pipeline with images."""
        # Add dummy galaxies
        pipeline_with_galaxies_per_particle.get_images_flux(
            nircam_instrument,
            fov=100 * Mpc,
            kernel=kernel,
            cosmo=cosmo,
        )
        pipeline_with_galaxies_per_particle.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_images_flux_psf, (
            "Images not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.images_flux_psf
            )
            > 0
        ), "No images were calculated"
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.images_flux
            )
            > 0
        ), "Base images were removed"

    def test_run_pipeline_line_maps_luminosity(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        test_grid,
        tmp_path,
    ):
        """Test running the pipeline with luminosity line maps."""
        from synthesizer.instruments import LineImager

        line_ids = list(test_grid.available_lines[:3])
        line_imager = LineImager(
            "test_line_imager", line_ids=line_ids, resolution=1 * Mpc
        )

        pipeline_with_galaxies_per_particle.get_spectra()
        pipeline_with_galaxies_per_particle.get_line_maps_luminosity(
            line_imager,
            line_ids=line_ids,
            fov=100 * Mpc,
            kernel=kernel,
            out_dtype=np.float32,
        )
        pipeline_with_galaxies_per_particle.run()

        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_line_maps_lum, (
            "Line maps not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.line_maps_lum
            )
            > 0
        ), "No line maps were calculated"
        line_map = (
            pipeline_with_galaxies_per_particle.io_buffers.line_maps_lum[
                "Stars"
            ]["test_line_imager"]["nebular"][line_ids[0]]
        )
        assert line_map.dtype == np.float32

        output = tmp_path / "line_maps_luminosity.hdf5"
        pipeline_with_galaxies_per_particle.write(output)
        with h5py.File(output) as hdf:
            assert "Galaxies/Stars/LineMaps/Luminosity" in hdf

    def test_run_pipeline_blended_line_maps(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        test_grid,
        tmp_path,
    ):
        """Test the pipeline can map a blended (comma separated) line."""
        from synthesizer.instruments import LineImager

        line_ids = [list(test_grid.available_lines[:2])]
        line_imager = LineImager(
            "test_line_imager", line_ids=line_ids, resolution=1 * Mpc
        )

        pipeline_with_galaxies_per_particle.get_spectra()
        pipeline_with_galaxies_per_particle.get_line_maps_luminosity(
            line_imager,
            line_ids=line_ids,
            fov=100 * Mpc,
            kernel=kernel,
            out_dtype=np.float32,
        )
        pipeline_with_galaxies_per_particle.run()

        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_line_maps_lum, (
            "Line maps not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.line_maps_lum
            )
            > 0
        ), "No line maps were calculated"
        line_map = (
            pipeline_with_galaxies_per_particle.io_buffers.line_maps_lum[
                "Stars"
            ]["test_line_imager"]["nebular"][", ".join(line_ids[0])]
        )
        assert line_map.dtype == np.float32

        output = tmp_path / "blended_line_maps.hdf5"
        pipeline_with_galaxies_per_particle.write(output)
        with h5py.File(output) as hdf:
            assert "Galaxies/Stars/LineMaps/Luminosity" in hdf

    def test_run_pipeline_line_maps_flux(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        test_grid,
        tmp_path,
    ):
        """Test running the pipeline with flux line maps."""
        from synthesizer.instruments import LineImager

        line_ids = list(test_grid.available_lines[:3])
        line_imager = LineImager(
            "test_line_imager_flux", line_ids=line_ids, resolution=1 * Mpc
        )

        pipeline_with_galaxies_per_particle.get_spectra()
        pipeline_with_galaxies_per_particle.get_observed_spectra(cosmo=cosmo)
        pipeline_with_galaxies_per_particle.get_line_maps_flux(
            line_imager,
            line_ids=line_ids,
            fov=100 * Mpc,
            kernel=kernel,
            cosmo=cosmo,
            out_dtype=np.float32,
        )
        pipeline_with_galaxies_per_particle.run()

        assert pipeline_with_galaxies_per_particle._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies_per_particle._write_line_maps_flux, (
            "Line maps not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies_per_particle.io_buffers.line_maps_flux
            )
            > 0
        ), "No flux line maps were calculated"
        line_map = (
            pipeline_with_galaxies_per_particle.io_buffers.line_maps_flux[
                "Stars"
            ]["test_line_imager_flux"]["nebular"][line_ids[0]]
        )
        assert line_map.dtype == np.float32

        output = tmp_path / "line_maps_flux.hdf5"
        pipeline_with_galaxies_per_particle.write(output)
        with h5py.File(output) as hdf:
            assert "Galaxies/Stars/LineMaps/Flux" in hdf

    def test_run_pipeline_sfzh(
        self,
        test_grid,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with SFZH."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_sfzh(
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_sfzh, (
            "SFZH not flagged for writing"
        )
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.sfzhs
            )
            > 0
        ), "No SFZH was calculated"

    def test_run_pipeline_sfh(
        self,
        test_grid,
        pipeline_with_galaxies,
    ):
        """Test running the pipeline with SFH."""
        # Add dummy galaxies
        pipeline_with_galaxies.get_sfh(log10ages=test_grid.log10ages)
        pipeline_with_galaxies.run()

        # Check that the pipeline has run
        assert pipeline_with_galaxies._analysis_complete, (
            "Pipeline did not run"
        )
        assert pipeline_with_galaxies._write_sfh, "SFH not flagged for writing"
        assert (
            count_and_check_dict_recursive(
                pipeline_with_galaxies.io_buffers.sfhs
            )
            > 0
        ), "No SFH was calculated"

    def test_write_sfzh_and_sfh_particle(
        self,
        test_grid,
        pipeline_with_galaxies,
        tmp_path,
    ):
        """Particle SFZHs and SFHs are written as per-galaxy mass grids."""
        pipeline_with_galaxies.get_sfzh(
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )
        pipeline_with_galaxies.get_sfh(log10ages=test_grid.log10ages)
        output = tmp_path / "sfzh.hdf5"
        pipeline_with_galaxies.write(output)

        nage, nmet = len(test_grid.log10ages), len(test_grid.metallicities)
        with h5py.File(output) as hdf:
            sfzh = hdf["Galaxies/Stars/SFZH"]
            sfh = hdf["Galaxies/Stars/SFH"]
            assert sfzh.shape == (3, nage, nmet)
            assert sfh.shape == (3, nage)
            assert sfzh.attrs["Units"] == "Msun"
            assert sfh.attrs["Units"] == "Msun"
            assert np.all(np.sum(sfzh[...], axis=(1, 2)) > 0)
            axes = hdf["Galaxies/Stars/SFZHAxes"]
            np.testing.assert_allclose(
                axes["Log10Ages"][...], test_grid.log10ages
            )
            np.testing.assert_allclose(
                axes["Metallicities"][...], test_grid.metallicities
            )
            np.testing.assert_allclose(
                hdf["Galaxies/Stars/SFHAxes/Log10Ages"][...],
                test_grid.log10ages,
            )

    def test_write_sfzh_and_sfh_parametric(
        self,
        nebular_emission_model,
        single_star_parametric,
        test_grid,
        tmp_path,
    ):
        """Parametric galaxies write the SFZH and SFH of their stars."""
        from synthesizer.parametric.galaxy import Galaxy as ParametricGalaxy

        galaxy = ParametricGalaxy(stars=single_star_parametric, redshift=1.0)
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        pipeline.add_galaxies([galaxy])
        pipeline.get_sfzh(
            log10ages=test_grid.log10ages,
            metallicities=test_grid.metallicities,
        )
        pipeline.get_sfh(log10ages=test_grid.log10ages)
        output = tmp_path / "sfzh.hdf5"
        pipeline.write(output)

        with h5py.File(output) as hdf:
            np.testing.assert_allclose(
                hdf["Galaxies/Stars/SFZH"][0], single_star_parametric.sfzh
            )
            np.testing.assert_allclose(
                hdf["Galaxies/Stars/SFH"][0], single_star_parametric.sfh
            )

    def test_write_lines_and_observed_lines(
        self, test_grid, pipeline_with_galaxies, tmp_path
    ):
        """Luminosity and flux lines can be written together."""
        pipeline_with_galaxies.get_lines(line_ids=test_grid.available_lines)
        pipeline_with_galaxies.get_observed_lines(
            cosmo=cosmo, line_ids=test_grid.available_lines
        )
        output = tmp_path / "lines.hdf5"
        pipeline_with_galaxies.write(output)

        # Each gets its own continuum, in its own units
        with h5py.File(output) as hdf:
            lines = hdf["Galaxies/Stars/Lines"]
            assert "Luminosity" in lines
            assert "Flux" in lines
            lum_cont = lines["Continuum"]
            flux_cont = lines["ContinuumFlux"]
            for spec_type in lum_cont:
                assert (
                    lum_cont[spec_type].attrs["Units"]
                    != flux_cont[spec_type].attrs["Units"]
                )


class TestPipelineNewFeatures:
    """Tests for new pipeline features."""

    def test_get_images_luminosity_with_cosmo(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test that cosmo parameter is properly passed."""
        # Add dummy galaxies with angular resolution
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            nircam_instrument_no_psf,
            fov=100 * Mpc,
            kernel=kernel,
            cosmo=cosmo,
        )

        # Check that cosmo was stored
        op_kwargs = None
        for (
            labels,
            kwargs,
        ) in pipeline_with_galaxies_per_particle._operation_kwargs.iter_all(
            "get_images_luminosity"
        ):
            if (
                pipeline_with_galaxies_per_particle.emission_model.saved_labels[
                    0
                ]
                in labels
            ):
                op_kwargs = kwargs
                break

        assert op_kwargs is not None
        assert op_kwargs["cosmo"] is cosmo, (
            "Cosmo parameter not stored correctly"
        )

        # Run the pipeline and ensure no errors
        pipeline_with_galaxies_per_particle.run()
        assert pipeline_with_galaxies_per_particle._analysis_complete

    def test_noise_unit_validation_luminosity_depth_wrong_units(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test that wrong depth units for luminosity images raise error."""
        from unyt import nJy

        from synthesizer.instruments import Instrument

        # Create instrument with wrong units (nJy instead of erg/s/Hz)
        bad_instrument = Instrument(
            "bad_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=nircam_instrument_no_psf.resolution,
            depth={"JWST/NIRCam.F090W": 1.0 * nJy},
            snrs={"JWST/NIRCam.F090W": 5.0},
        )

        # Should raise error when trying to get luminosity images
        with pytest.raises(exceptions.InconsistentArguments, match="erg"):
            pipeline_with_galaxies_per_particle.get_images_luminosity(
                bad_instrument,
                fov=100 * Mpc,
                kernel=kernel,
            )

    def test_noise_unit_validation_flux_depth_wrong_units(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test that wrong depth units for flux images raise error."""
        from unyt import Unit

        from synthesizer.instruments import Instrument

        # Create instrument with wrong units (erg/s/Hz instead of nJy)
        bad_instrument = Instrument(
            "bad_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=nircam_instrument_no_psf.resolution,
            depth={"JWST/NIRCam.F090W": 1.0 * Unit("erg/s/Hz")},
            snrs={"JWST/NIRCam.F090W": 5.0},
        )

        # Should raise error when trying to get flux images
        with pytest.raises(exceptions.InconsistentArguments, match="nJy"):
            pipeline_with_galaxies_per_particle.get_images_flux(
                bad_instrument,
                fov=100 * Mpc,
                kernel=kernel,
                cosmo=cosmo,
            )

    def test_noise_unit_validation_luminosity_noise_maps_wrong_units(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test wrong noise_maps units for luminosity images raise error."""
        from unyt import nJy

        from synthesizer.instruments import Instrument

        # Create a dummy noise map with wrong units
        noise_map = np.random.randn(100, 100) * nJy

        # Create instrument with wrong units (nJy instead of erg/s/Hz)
        bad_instrument = Instrument(
            "bad_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=nircam_instrument_no_psf.resolution,
            noise_maps={"JWST/NIRCam.F090W": noise_map},
        )

        # Should raise error when trying to get luminosity images
        with pytest.raises(exceptions.InconsistentArguments, match="erg"):
            pipeline_with_galaxies_per_particle.get_images_luminosity(
                bad_instrument,
                fov=100 * Mpc,
                kernel=kernel,
            )

    def test_noise_unit_validation_flux_noise_maps_wrong_units(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test that wrong noise_maps units for flux images raise error."""
        from unyt import Unit

        from synthesizer.instruments import Instrument

        # Create a dummy noise map with wrong units
        noise_map = np.random.randn(100, 100) * Unit("erg/s/Hz")

        # Create instrument with wrong units (erg/s/Hz instead of nJy)
        bad_instrument = Instrument(
            "bad_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=nircam_instrument_no_psf.resolution,
            noise_maps={"JWST/NIRCam.F090W": noise_map},
        )

        # Should raise error when trying to get flux images
        with pytest.raises(exceptions.InconsistentArguments, match="nJy"):
            pipeline_with_galaxies_per_particle.get_images_flux(
                bad_instrument,
                fov=100 * Mpc,
                kernel=kernel,
                cosmo=cosmo,
            )


class TestValidateNoiseUnitCompatibility:
    """Tests for the validate_noise_unit_compatibility utility function."""

    def test_validate_depth_units_correct_luminosity(self):
        """Test validation passes with correct depth units for luminosity."""
        from unyt import Unit

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with correct units
        inst = make_test_imager(
            depth=1.0 * Unit("erg/s/Hz"),
            snrs=5.0,
        )

        # Should not raise
        validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_depth_units_correct_flux(self):
        """Test validation passes with correct depth units for flux."""
        from unyt import nJy

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with correct units
        inst = make_test_imager(
            depth=1.0 * nJy,
            snrs=5.0,
        )

        # Should not raise
        validate_noise_unit_compatibility([inst], "nJy")

    def test_validate_noise_maps_units_correct(self):
        """Test validation passes with correct noise_maps units."""
        from unyt import Unit

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create noise map with correct units
        noise_map = np.random.randn(10, 10) * Unit("erg/s/Hz")

        # Create instrument with correct units
        inst = make_test_imager(
            noise_maps=noise_map,
        )

        # Should not raise
        validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_with_dict_depth(self, nircam_instrument_no_psf):
        """Test validation with dictionary depth values."""
        from unyt import Unit

        from synthesizer.instruments import Instrument
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with dict depth
        inst = Instrument(
            "test_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=1.0 * kpc,
            depth={
                "JWST/NIRCam.F090W": 1.0 * Unit("erg/s/Hz"),
                "JWST/NIRCam.F150W": 2.0 * Unit("erg/s/Hz"),
            },
            snrs={
                "JWST/NIRCam.F090W": 5.0,
                "JWST/NIRCam.F150W": 5.0,
            },
        )

        # Should not raise
        validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_with_dict_noise_maps(self, nircam_instrument_no_psf):
        """Test validation with dictionary noise_maps values."""
        from unyt import Unit

        from synthesizer.instruments import Instrument
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with dict noise_maps
        inst = Instrument(
            "test_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=1.0 * kpc,
            noise_maps={
                "JWST/NIRCam.F090W": np.random.randn(10, 10)
                * Unit("erg/s/Hz"),
                "JWST/NIRCam.F150W": np.random.randn(10, 10)
                * Unit("erg/s/Hz"),
            },
        )

        # Should not raise
        validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_with_dict_noise_source_maps(
        self, nircam_instrument_no_psf
    ):
        """Test validation with dictionary noise_source_maps values."""
        from unyt import Unit

        from synthesizer.instruments import Instrument
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        inst = Instrument(
            "test_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=1.0 * kpc,
            noise_source_maps={
                "JWST/NIRCam.F090W": np.random.randn(10, 10)
                * Unit("erg/s/Hz"),
                "JWST/NIRCam.F150W": np.random.randn(10, 10)
                * Unit("erg/s/Hz"),
            },
        )

        validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_noise_source_maps_wrong_units_luminosity(
        self, nircam_instrument_no_psf
    ):
        """Wrong source-map units raise for luminosity validation."""
        from unyt import nJy

        from synthesizer.instruments import Instrument
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        inst = Instrument(
            "test_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=1.0 * kpc,
            noise_source_maps={
                "JWST/NIRCam.F090W": np.random.randn(10, 10) * nJy,
            },
        )

        with pytest.raises(exceptions.InconsistentArguments, match="erg"):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_noise_source_maps_wrong_units_flux(
        self, nircam_instrument_no_psf
    ):
        """Wrong source-map units raise for flux validation."""
        from unyt import Unit

        from synthesizer.instruments import Instrument
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        inst = Instrument(
            "test_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=1.0 * kpc,
            noise_source_maps={
                "JWST/NIRCam.F090W": np.random.randn(10, 10)
                * Unit("erg/s/Hz"),
            },
        )

        with pytest.raises(exceptions.InconsistentArguments, match="nJy"):
            validate_noise_unit_compatibility([inst], "nJy")

    def test_validate_apparent_magnitude_depth_scalar(self):
        """Test validation passes with apparent magnitude depth (float)."""
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with apparent magnitude depth (plain float)
        inst = make_test_imager(
            depth=25.0,  # Apparent magnitude (dimensionless)
            snrs=5.0,
        )

        # Should not raise for both luminosity and flux
        validate_noise_unit_compatibility([inst], "erg/s/Hz")
        validate_noise_unit_compatibility([inst], "nJy")

    def test_validate_apparent_magnitude_depth_int(self):
        """Test validation passes with int apparent magnitude depth."""
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with int apparent magnitude depth
        inst = make_test_imager(
            depth=25,  # Integer apparent magnitude
            snrs=5.0,
        )

        # Should not raise for both luminosity and flux
        validate_noise_unit_compatibility([inst], "erg/s/Hz")
        validate_noise_unit_compatibility([inst], "nJy")

    def test_validate_apparent_magnitude_depth_dict(
        self, nircam_instrument_no_psf
    ):
        """Test validation with apparent magnitude depths (dict of floats)."""
        from synthesizer.instruments import Instrument
        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create instrument with apparent magnitude depths
        inst = Instrument(
            "test_inst",
            filters=nircam_instrument_no_psf.filters,
            resolution=1.0 * kpc,
            depth={
                "JWST/NIRCam.F090W": 27.5,  # Apparent magnitudes
                "JWST/NIRCam.F150W": 28.0,
            },
            snrs={
                "JWST/NIRCam.F090W": 5.0,
                "JWST/NIRCam.F150W": 5.0,
            },
        )

        # Should not raise for both luminosity and flux
        validate_noise_unit_compatibility([inst], "erg/s/Hz")
        validate_noise_unit_compatibility([inst], "nJy")

    def test_validate_invalid_depth_type_scalar(self):
        """Test validation fails with invalid depth type (scalar)."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create mock instrument with invalid depth type
        inst = MagicMock()
        inst.label = "test_inst"
        inst.can_do_noisy_imaging = True
        inst.depth = "invalid"  # String instead of float or unyt_quantity
        inst.noise_maps = None

        # Should raise error about invalid type
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="Depth must be a float.*or unyt_quantity",
        ):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_invalid_depth_type_dict(self, nircam_instrument_no_psf):
        """Test validation fails with invalid depth type in dict."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create mock instrument with invalid depth type in dict
        inst = MagicMock()
        inst.label = "test_inst"
        inst.can_do_noisy_imaging = True
        inst.depth = {"JWST/NIRCam.F090W": "invalid"}  # String value
        inst.noise_maps = None

        # Should raise error about invalid type
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="Depth must be a float.*or unyt_quantity",
        ):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_invalid_noise_map_type_scalar(self):
        """Test validation fails with invalid noise_map type (scalar)."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create mock instrument with invalid noise_map type
        inst = MagicMock()
        inst.label = "test_inst"
        inst.can_do_noisy_imaging = True
        inst.depth = None
        inst.noise_maps = "invalid"  # String instead of unyt_array

        # Should raise error about invalid type
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="Noise map must be a unyt_array",
        ):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_invalid_noise_map_type_dict(
        self, nircam_instrument_no_psf
    ):
        """Test validation fails with invalid noise_map type in dict."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create mock instrument with invalid noise_map type in dict
        inst = MagicMock()
        inst.label = "test_inst"
        inst.can_do_noisy_imaging = True
        inst.depth = None
        inst.noise_maps = {
            "JWST/NIRCam.F090W": "invalid"  # String instead of unyt_array
        }

        # Should raise error about invalid type
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="Noise map must be a unyt_array",
        ):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")


class TestPipelineUtilsEdgeCases:
    """Tests for edge cases in pipeline_utils to achieve 100% coverage."""

    def test_discover_attr_paths_with_property_error(self):
        """Test discover_attr_paths_recursive with property error."""
        from synthesizer.pipeline.pipeline_utils import (
            discover_attr_paths_recursive,
        )

        class BrokenProperty:
            @property
            def broken(self):
                raise RuntimeError("This property is broken")

        obj = BrokenProperty()
        output_set = set()
        # Should not raise, should skip the broken property
        result = discover_attr_paths_recursive(obj, output_set=output_set)
        assert isinstance(result, set)

    def test_discover_attr_paths_with_none_value(self):
        """Test discover_attr_paths_recursive with None values."""
        from synthesizer.pipeline.pipeline_utils import (
            discover_attr_paths_recursive,
        )

        class HasNone:
            def __init__(self):
                self.none_attr = None

        obj = HasNone()
        output_set = set()
        result = discover_attr_paths_recursive(obj, output_set=output_set)
        # None values should be skipped
        assert "" not in result

    def test_discover_attr_paths_with_none_object(self):
        """Test discover_attr_paths_recursive with None object."""
        from synthesizer.pipeline.pipeline_utils import (
            discover_attr_paths_recursive,
        )

        output_set = set()
        result = discover_attr_paths_recursive(None, output_set=output_set)
        assert result == output_set

    def test_combine_list_of_dicts_empty(self):
        """Test combine_list_of_dicts with empty list."""
        from synthesizer.pipeline.pipeline_utils import combine_list_of_dicts

        result = combine_list_of_dicts([])
        assert result == {}

    def test_unify_dict_structure_non_root_rank(self):
        """Test unify_dict_structure_across_ranks on non-root rank."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            unify_dict_structure_across_ranks,
        )

        # Mock MPI communicator
        comm = MagicMock()
        comm.rank = 1  # Non-root rank
        comm.gather.return_value = None
        comm.bcast.return_value = set()

        data = {"key": unyt_array([1, 2], "Msun")}
        result = unify_dict_structure_across_ranks(data, comm, root=0)
        assert result == data

    def test_unify_dict_structure_different_paths(self):
        """Test unify_dict_structure with different paths on ranks."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            unify_dict_structure_across_ranks,
        )

        # Mock MPI communicator simulating different structure
        comm = MagicMock()
        comm.rank = 0  # Root rank
        comm.gather.return_value = [{"a"}, {"a", "b"}]
        comm.bcast.return_value = {"a", "b"}

        data = {"a": unyt_array([1], "Msun")}
        # Should add missing keys
        result = unify_dict_structure_across_ranks(data, comm, root=0)
        assert "b" in result

    def test_get_dataset_properties_non_root_rank(self):
        """Test get_dataset_properties on non-root rank."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            get_dataset_properties,
        )

        # Mock MPI communicator
        comm = MagicMock()
        comm.rank = 1  # Non-root rank
        comm.gather.return_value = None
        comm.bcast.return_value = {"key"}

        data = {"key": unyt_array([1, 2], "Msun")}
        shapes, dtypes, units, paths = get_dataset_properties(
            data, comm, root=0
        )
        assert "key" in shapes

    def test_get_full_memory_with_slots(self):
        """Test get_full_memory with object that has __slots__."""
        from synthesizer.pipeline.pipeline_utils import get_full_memory

        class SlottedClass:
            __slots__ = ["value"]

            def __init__(self):
                self.value = 42

        obj = SlottedClass()
        size = get_full_memory(obj)
        assert size > 0

    def test_validate_noise_scalar_depth_wrong_units_with_mock(self):
        """Test validation with scalar depth (wrong units) using mock."""
        from unittest.mock import MagicMock

        from unyt import nJy

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create a mock instrument with can_do_noisy_imaging=True
        inst = MagicMock()
        inst.label = "mock_inst"
        inst.can_do_noisy_imaging = True
        inst.depth = 1.0 * nJy  # Wrong for luminosity (scalar)
        inst.noise_maps = None

        # Should raise with the "rest-frame or observed-frame" message
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="rest-frame or observed-frame",
        ):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_validate_noise_scalar_noise_maps_wrong_units_with_mock(self):
        """Test validation with scalar noise_maps (wrong units) using mock."""
        from unittest.mock import MagicMock

        from unyt import nJy

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create a mock instrument with can_do_noisy_imaging=True
        inst = MagicMock()
        inst.label = "mock_inst"
        inst.can_do_noisy_imaging = True
        inst.depth = None
        inst.noise_maps = np.random.randn(10, 10) * nJy  # Wrong (scalar)

        # Should raise with the "rest-frame or observed-frame" message
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="rest-frame or observed-frame",
        ):
            validate_noise_unit_compatibility([inst], "erg/s/Hz")

    def test_discover_attr_paths_none_branch(self):
        """Test the None branch in discover_attr_paths_recursive."""
        from synthesizer.pipeline.pipeline_utils import (
            discover_attr_paths_recursive,
        )

        # Call with None object to hit line 101
        output_set = set()
        result = discover_attr_paths_recursive(
            None, prefix="/test", output_set=output_set
        )
        # Should return the same set without modification
        assert result is output_set

    def test_unify_dict_structure_path_splitting(self):
        """Test path splitting in unify_dict_structure_across_ranks."""
        from unittest.mock import MagicMock

        from synthesizer.pipeline.pipeline_utils import (
            unify_dict_structure_across_ranks,
        )

        # Mock MPI communicator with different structure requiring path split
        comm = MagicMock()
        comm.rank = 0  # Root rank
        # Simulate paths that need splitting (nested paths with dict)
        comm.gather.return_value = [{"level1/data"}, {"level1/level2/data"}]
        comm.bcast.return_value = {"level1/data", "level1/level2/data"}

        # Data missing the nested structure
        data = {"level1": {"data": unyt_array([1], "Msun")}}

        # Should create nested structure via setdefault calls (line 308)
        result = unify_dict_structure_across_ranks(data, comm, root=0)

        # The function should have created the nested path
        assert "level1" in result
        assert "level2" in result["level1"]


class TestAngularCoordinates:
    """Tests for angular and cartesian coordinate handling with cosmo."""

    def test_angular_resolution_with_cosmo(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_filters,
    ):
        """Test that angular resolution works with cosmo parameter.

        This test verifies the fix for the issue where
        Pipeline.get_images_luminosity() wasn't passing the cosmo
        parameter to galaxy.get_images_luminosity(), causing errors
        when using angular resolution/FOV.
        """
        from unyt import arcsec

        # Create instrument with angular resolution
        angular_inst = Instrument(
            "JWST_Angular",
            filters=nircam_filters,
            resolution=0.1 * arcsec,  # Angular resolution
        )

        # Create pipeline with angular resolution and FOV
        # This would previously fail without cosmo parameter
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            angular_inst,
            fov=10 * arcsec,  # Angular FOV
            kernel=kernel,
            cosmo=cosmo,  # This is required for angular coordinates
        )

        # Verify cosmo is stored
        op_kwargs = None
        for (
            labels,
            kwargs,
        ) in pipeline_with_galaxies_per_particle._operation_kwargs.iter_all(
            "get_images_luminosity"
        ):
            if (
                pipeline_with_galaxies_per_particle.emission_model.saved_labels[
                    0
                ]
                in labels
            ):
                op_kwargs = kwargs
                break

        assert op_kwargs is not None
        assert op_kwargs["cosmo"] is cosmo, "Cosmo parameter not stored"

        # Run the pipeline - should complete without errors
        pipeline_with_galaxies_per_particle.run()

        # Verify pipeline completed successfully
        assert pipeline_with_galaxies_per_particle._analysis_complete

        # Verify images were created
        assert (
            len(pipeline_with_galaxies_per_particle.io_buffers.images_lum) > 0
        )

    def test_cartesian_resolution_without_cosmo(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_instrument_no_psf,
    ):
        """Test that cartesian resolution works without cosmo parameter.

        Cartesian coordinates (kpc, Mpc) should work without needing cosmo
        for luminosity images.
        """
        # Create pipeline with cartesian resolution and FOV
        # This should work without cosmo parameter for luminosity images
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            nircam_instrument_no_psf,
            fov=100
            * Mpc,  # Cartesian FOV matching instrument resolution units
            kernel=kernel,
            # No cosmo parameter needed for cartesian luminosity images
        )

        # Verify cosmo is None (not required)
        op_kwargs = None
        for (
            labels,
            kwargs,
        ) in pipeline_with_galaxies_per_particle._operation_kwargs.iter_all(
            "get_images_luminosity"
        ):
            if (
                pipeline_with_galaxies_per_particle.emission_model.saved_labels[
                    0
                ]
                in labels
            ):
                op_kwargs = kwargs
                break

        assert op_kwargs is not None
        assert op_kwargs["cosmo"] is None, (
            "Cosmo should be None for cartesian coordinates"
        )

        # Run the pipeline - should complete without errors
        pipeline_with_galaxies_per_particle.run()

        # Verify pipeline completed successfully
        assert pipeline_with_galaxies_per_particle._analysis_complete

        # Verify images were created
        assert (
            len(pipeline_with_galaxies_per_particle.io_buffers.images_lum) > 0
        )

    def test_angular_resolution_missing_cosmo_raises_error(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_filters,
    ):
        """Test that angular resolution without cosmo raises an error.

        This test verifies that using angular coordinates (arcsec, arcmin)
        without providing a cosmo parameter raises an appropriate error.
        """
        from unyt import arcsec

        # Create instrument with angular resolution
        angular_inst = Instrument(
            "JWST_Angular",
            filters=nircam_filters,
            resolution=0.1 * arcsec,  # Angular resolution
        )

        # Try to create pipeline with angular FOV but no cosmo
        # This should raise an error during run()
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            angular_inst,
            fov=10 * arcsec,  # Angular FOV requires cosmo
            kernel=kernel,
            # Deliberately omitting cosmo parameter
        )

        # Running the pipeline should raise an error about missing cosmo
        with pytest.raises(
            Exception
        ):  # Will be a specific error from galaxy method
            pipeline_with_galaxies_per_particle.run()

    def test_cosmo_parameter_passed_to_galaxy_method(
        self,
        kernel,
        pipeline_with_galaxies_per_particle,
        nircam_filters,
    ):
        """Test that cosmo parameter is passed through to galaxy method.

        This test verifies that the cosmo parameter stored in operation_kwargs
        matches what was provided, ensuring it will be passed correctly.
        """
        from unyt import arcsec

        # Create instrument with angular resolution
        angular_inst = Instrument(
            "JWST_Angular",
            filters=nircam_filters,
            resolution=0.1 * arcsec,  # Angular resolution
        )

        # Set up the pipeline call
        pipeline_with_galaxies_per_particle.get_images_luminosity(
            angular_inst,
            fov=10 * arcsec,
            kernel=kernel,
            cosmo=cosmo,
        )

        # Verify cosmo is stored correctly in operation_kwargs
        op_kwargs = None
        for (
            labels,
            kwargs,
        ) in pipeline_with_galaxies_per_particle._operation_kwargs.iter_all(
            "get_images_luminosity"
        ):
            if (
                pipeline_with_galaxies_per_particle.emission_model.saved_labels[
                    0
                ]
                in labels
            ):
                op_kwargs = kwargs
                break

        assert op_kwargs is not None
        stored_cosmo = op_kwargs["cosmo"]
        assert stored_cosmo is cosmo, "Cosmo parameter not stored correctly"

        # The cosmo parameter will be passed from operation_kwargs to
        # galaxy.get_images_luminosity() during run() - we've verified
        # it's stored correctly which is what this fix addressed


class TestOperationKwargsHandler:
    """Test suite for OperationKwargsHandler class."""

    def test_init_with_model_labels(self):
        """Test handler initialization with model labels."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])

        # Check allowed models are stored
        assert handler._allowed_models == {"model1", "model2"}

        # Check that _func_map exists
        assert isinstance(handler._func_map, dict)

        # Verify that adding creates the function structure
        handler.add("model1", "test_func", param=1)
        assert "test_func" in handler._func_map
        assert isinstance(handler._func_map["test_func"], dict)

    def test_check_model_label_valid(self):
        """Test _check_model_label with valid label."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1"])
        # Should not raise
        handler._check_model_label("model1")

    def test_check_model_label_invalid(self):
        """Test _check_model_label with invalid label."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1"])
        with pytest.raises(exceptions.InconsistentArguments):
            handler._check_model_label("invalid_model")

    def test_add_with_string_label(self):
        """Test adding kwargs with string label."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1"])
        handler.add("model1", "test_op", param1="value1", param2=42)

        results = list(handler.iter_all("test_op"))
        assert len(results) == 1
        labels, op_kwargs = results[0]
        assert "model1" in labels
        assert op_kwargs["param1"] == "value1"
        assert op_kwargs["param2"] == 42

    def test_add_with_none_label(self):
        """Test adding kwargs with None label (uses NO_MODEL_LABEL)."""
        from synthesizer.pipeline.pipeline_utils import (
            NO_MODEL_LABEL,
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler([NO_MODEL_LABEL])
        handler.add(None, "test_op", param="value")

        results = list(handler.iter_all("test_op"))
        assert len(results) == 1
        labels, op_kwargs = results[0]
        assert NO_MODEL_LABEL in labels
        assert op_kwargs["param"] == "value"

    def test_add_with_list_label(self):
        """Test adding kwargs with list of labels."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add(["model1", "model2"], "test_op", param="value")

        # Should have added to both
        results = list(handler.iter_all("test_op"))
        assert len(results) == 1
        labels, op_kwargs = results[0]
        assert "model1" in labels
        assert "model2" in labels
        assert op_kwargs["param"] == "value"

        # They reference the same OperationKwargs (structural dedup)
        # Note: we don't have multiple results to compare, just one with
        # multiple labels
        # The original test logic was comparing results1[0] and results2[0]
        # from iter_for calls
        # Here we just verify that one entry covers both labels.

    def test_add_with_tuple_label(self):
        """Test adding kwargs with tuple of labels."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add(("model1", "model2"), "test_op", param="value")

        results = list(handler.iter_all("test_op"))
        assert len(results) == 1
        labels, op_kwargs = results[0]
        assert "model1" in labels
        assert "model2" in labels
        assert op_kwargs["param"] == "value"

    def test_add_with_invalid_type(self):
        """Test adding kwargs with invalid label type raises error."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1"])
        # Invalid type (int) will raise TypeError when trying to iterate
        with pytest.raises(TypeError):
            handler.add(123, "test_op", param="value")

    def test_has_with_model_label(self):
        """Test has() with specific model_label."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add("model1", "test_op", param="value")

        assert handler.has("test_op", "model1") is True
        assert handler.has("test_op", "model2") is False
        assert handler.has("other_op", "model1") is False

    def test_has_without_model_label(self):
        """Test has() without model_label (searches all)."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add("model2", "test_op", param="value")

        assert handler.has("test_op") is True
        assert handler.has("other_op") is False

    def test_contains_dunder(self):
        """Test __contains__ dunder method."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1"])
        handler.add("model1", "test_op", param="value")

        assert "test_op" in handler
        assert "other_op" not in handler

    def test_getitem_iteration(self):
        """Test __getitem__ for iteration pattern."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add("model1", "test_op", param="value1")
        handler.add("model2", "test_op", param="value2")

        results = list(handler["test_op"])
        assert len(results) == 2

        found_model1 = False
        found_model2 = False
        for labels, op_kwargs in results:
            param = op_kwargs["param"]
            if "model1" in labels and param == "value1":
                found_model1 = True
            if "model2" in labels and param == "value2":
                found_model2 = True

        assert found_model1
        assert found_model2

    def test_iter_all_iteration(self):
        """Test iter_all() returns all OperationKwargs across labels."""
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add("model1", "test_op", param="value1")
        handler.add("model2", "test_op", param="value2")

        results = list(handler.iter_all("test_op"))
        assert len(results) == 2

        found_model1_val1 = False
        found_model2_val2 = False
        for labels, op_kwargs in results:
            param = op_kwargs["param"]
            if "model1" in labels and param == "value1":
                found_model1_val1 = True
            if "model2" in labels and param == "value2":
                found_model2_val2 = True

        assert found_model1_val1
        assert found_model2_val2

        # Should still be in handler (non-consuming)
        assert handler.has("test_op", "model1") is True
        assert handler.has("test_op", "model2") is True

    def test_mutation_persistence(self):
        """Test that kwargs use shared references, allowing mutations.

        OperationKwargsHandler stores dict references rather than copies,
        so modifications to retrieved kwargs will persist across multiple
        retrievals. This test verifies this shared-reference behavior.
        """
        from synthesizer.pipeline.pipeline_utils import (
            OperationKwargsHandler,
        )

        handler = OperationKwargsHandler(["model1", "model2"])
        handler.add(["model1", "model2"], "test_op", mutable_list=[])

        # Get from first model
        results1 = list(handler.iter_all("test_op"))
        labels, op_kwargs = results1[0]

        # Mutate the list in the kwargs
        op_kwargs["mutable_list"].append(1)

        # Since OperationKwargs stores the dict reference, the modification
        # persists when we retrieve the kwargs again (shared-reference
        # behavior)
        results2 = list(handler.iter_all("test_op"))
        labels2, op_kwargs2 = results2[0]
        assert op_kwargs2["mutable_list"] == [1]


class TestPipelineUtilsFunctions:
    """Test suite for pipeline_utils utility functions."""

    def test_discover_attr_paths_recursive_with_none(self):
        """Test discover_attr_paths_recursive with None object."""
        from synthesizer.pipeline.pipeline_utils import (
            discover_attr_paths_recursive,
        )

        # Test with None object and None output_set - should return None
        result = discover_attr_paths_recursive(None, output_set=None)

        assert result is None

    def test_validate_noise_unit_compatibility_with_float_depth(self):
        """Test validate_noise_unit_compatibility with plain float depth."""
        from unyt import Unit, kpc

        from synthesizer.pipeline.pipeline_utils import (
            validate_noise_unit_compatibility,
        )

        # Create an instrument with plain float depth (apparent magnitude)
        inst = make_test_imager(
            label="TestInstrument",
            filter_codes=("filter1",),
            resolution=0.1 * kpc,
            depth=25.0,  # Plain float - apparent magnitude
            snrs=5.0,
        )

        # Should not raise - float depths are valid for both types
        validate_noise_unit_compatibility([inst], Unit("erg/s/Hz"))
        validate_noise_unit_compatibility([inst], Unit("nJy"))


def _assert_nested_allclose(lhs, rhs, rtol=1e-8, atol=0.0):
    """Recursively compare nested pipeline outputs."""
    if isinstance(lhs, dict):
        assert set(lhs) == set(rhs)
        for key in lhs:
            _assert_nested_allclose(lhs[key], rhs[key], rtol=rtol, atol=atol)
        return

    if isinstance(lhs, (list, tuple)):
        assert len(lhs) == len(rhs)
        for left_item, right_item in zip(lhs, rhs):
            _assert_nested_allclose(
                left_item, right_item, rtol=rtol, atol=atol
            )
        return

    if hasattr(lhs, "sfzh") and hasattr(rhs, "sfzh"):
        np.testing.assert_allclose(lhs.sfzh, rhs.sfzh, rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            lhs.log10ages, rhs.log10ages, rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            lhs.metallicities, rhs.metallicities, rtol=rtol, atol=atol
        )
        return

    if hasattr(lhs, "units") and hasattr(rhs, "units"):
        assert str(lhs.units) == str(rhs.units)
        if getattr(getattr(lhs, "value", None), "dtype", None) is np.dtype(
            object
        ):
            assert len(lhs.value) == len(rhs.value)
            for left_item, right_item in zip(lhs.value, rhs.value):
                _assert_nested_allclose(
                    left_item, right_item, rtol=rtol, atol=atol
                )
            return
        np.testing.assert_allclose(lhs.value, rhs.value, rtol=rtol, atol=atol)
        return

    if isinstance(lhs, np.ndarray):
        np.testing.assert_allclose(lhs, rhs, rtol=rtol, atol=atol)
        return

    np.testing.assert_allclose(lhs, rhs, rtol=rtol, atol=atol)


class TestGalaxySplitting:
    """Regression tests for pipeline chunking and child accumulation."""

    @staticmethod
    def _total_particles(galaxy):
        """Count all particles attached to a galaxy."""
        return sum(
            getattr(component, "nparticles", 0)
            for component in (
                galaxy.stars,
                galaxy.gas,
                galaxy.black_holes,
            )
            if component is not None
        )

    @staticmethod
    def _make_pipeline(emission_model, galaxies, max_npart=None):
        """Construct a pipeline for the supplied galaxies."""
        pipeline = Pipeline(
            emission_model=emission_model,
            nthreads=1,
            verbose=0,
            max_npart=max_npart,
        )
        pipeline.add_galaxies(galaxies)
        return pipeline

    def test_split_matches_unsplit_lsf_spectroscopy(
        self,
        random_particle_galaxy,
        nebular_emission_model,
    ):
        """Spectroscopy with an LSF should be chunk-invariant."""
        split_threshold = max(2, random_particle_galaxy.stars.nparticles // 4)
        instrument = SpectroscopicInstrument(
            "lsf",
            lam=np.linspace(4000.0, 8000.0, 100) * angstrom,
            lsfs=np.tile([0.25, 0.5, 0.25], (100, 1)),
        )

        # Run the same galaxy whole and in chunks
        results = []
        for max_npart in (None, split_threshold):
            pipeline = self._make_pipeline(
                copy.deepcopy(nebular_emission_model),
                [copy.deepcopy(random_particle_galaxy)],
                max_npart=max_npart,
            )
            pipeline.get_spectroscopy_fnu(instrument, cosmo=cosmo)
            pipeline.run()
            results.append(
                pipeline.io_buffers.spectroscopy_lsf_fnu["Stars"]["lsf"]
            )

        # The chunks add up to the spectroscopy of the whole galaxy
        assert len(results[0]) > 0
        for spec_type, spec in results[0].items():
            np.testing.assert_allclose(results[1][spec_type], spec, rtol=1e-5)

    def test_processed_data_cubes_accumulate_and_clear(self):
        """Processed data cubes are summed onto the parent and cleared."""

        def make_galaxy(value):
            """Return a stand-in galaxy holding cubes on it and its stars.

            Args:
                value (float):
                    The value filling every cube.

            Returns:
                SimpleNamespace:
                    The stand-in galaxy.
            """
            # Hold a raw and processed cube on the galaxy and its stars
            cubes = {
                attr: {"IFU": {"total": np.full((2, 2, 3), value)}}
                for attr in (
                    "data_cubes_lnu",
                    "data_cubes_fnu",
                    "processed_data_cubes_lnu",
                    "processed_data_cubes_fnu",
                )
            }
            return SimpleNamespace(
                stars=SimpleNamespace(**copy.deepcopy(cubes)),
                gas=None,
                black_holes=None,
                **cubes,
            )

        # Accumulate two child chunks onto an empty parent
        parent = SimpleNamespace(
            stars=SimpleNamespace(), gas=None, black_holes=None
        )
        accumulate_pipeline_results_from_child(
            parent, make_galaxy(1.0), make_galaxy(2.0)
        )

        # The parent and its stars should hold the sum of the chunks
        for obj in (parent, parent.stars):
            for attr in (
                "data_cubes_lnu",
                "data_cubes_fnu",
                "processed_data_cubes_lnu",
                "processed_data_cubes_fnu",
            ):
                np.testing.assert_array_equal(
                    getattr(obj, attr)["IFU"]["total"], 3.0
                )

        # Clearing the outputs should leave nothing behind for a later run
        clear_pipeline_outputs(parent)
        for obj in (parent, parent.stars):
            assert obj.processed_data_cubes_lnu == {}
            assert obj.processed_data_cubes_fnu == {}

    def test_split_matches_unsplit_integrated_outputs(
        self,
        random_particle_galaxy,
        nebular_emission_model,
        test_grid,
    ):
        """Integrated additive pipeline outputs should be chunk-invariant."""
        unsplit_galaxy = copy.deepcopy(random_particle_galaxy)
        split_galaxy = copy.deepcopy(random_particle_galaxy)
        split_threshold = max(2, split_galaxy.stars.nparticles // 4)
        unsplit_galaxy.calculate_integrated_stellar_properties()
        split_galaxy.calculate_integrated_stellar_properties()

        split_children = split_galaxy.split(split_threshold)
        assert len(split_children) > 1

        unsplit_galaxy._cosmic_filter_test = 2.0
        split_galaxy._cosmic_filter_test = 2.0
        for child in split_children:
            child._cosmic_filter_test = 1.0

        lower_bound = 1.5

        unsplit_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            [unsplit_galaxy],
        )
        split_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            [split_galaxy],
            max_npart=split_threshold,
        )

        for pipeline in (unsplit_pipeline, split_pipeline):
            pipeline.get_spectra()
            pipeline.get_observed_spectra(cosmo=cosmo)
            pipeline.get_cosmic_sed(
                gal_attr="_cosmic_filter_test",
                lower_bound=lower_bound,
            )
            pipeline.get_observed_cosmic_sed(
                cosmo=cosmo,
                gal_attr="_cosmic_filter_test",
                lower_bound=lower_bound,
            )
            pipeline.get_sfzh(
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )
            pipeline.get_sfh(log10ages=test_grid.log10ages)
            pipeline.run()

        assert any(unsplit_pipeline.io_buffers.cosmic_lnus.values())
        assert any(unsplit_pipeline.io_buffers.cosmic_fnus.values())
        assert any(split_pipeline.io_buffers.cosmic_lnus.values())
        assert any(split_pipeline.io_buffers.cosmic_fnus.values())

        for attr in (
            "lnu_spectra",
            "fnu_spectra",
            "cosmic_lnus",
            "cosmic_fnus",
            "sfzhs",
            "sfhs",
        ):
            _assert_nested_allclose(
                getattr(unsplit_pipeline.io_buffers, attr),
                getattr(split_pipeline.io_buffers, attr),
            )

    def test_cosmic_sed_average_and_volume(
        self,
        random_particle_galaxy,
        nebular_emission_model,
    ):
        """Average and volume-normalised cosmic SEDs should match sums."""
        galaxies_sum = [
            copy.deepcopy(random_particle_galaxy),
            copy.deepcopy(random_particle_galaxy),
        ]
        galaxies_avg = [copy.deepcopy(gal) for gal in galaxies_sum]

        sum_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            galaxies_sum,
        )
        avg_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            galaxies_avg,
        )

        n_contributors = len(galaxies_sum)
        volume = 2 * Mpc**3

        sum_pipeline.get_cosmic_sed(label="sum")
        sum_pipeline.get_observed_cosmic_sed(cosmo=cosmo, label="sum")
        sum_pipeline.run()

        avg_pipeline.get_cosmic_sed(
            label="avg",
            average=True,
            volume=volume,
        )
        avg_pipeline.get_observed_cosmic_sed(
            cosmo=cosmo,
            label="avg",
            average=True,
            volume=volume,
        )
        avg_pipeline.run()

        assert any(sum_pipeline.io_buffers.cosmic_lnus.values())
        assert any(sum_pipeline.io_buffers.cosmic_fnus.values())
        assert any(avg_pipeline.io_buffers.cosmic_lnus.values())
        assert any(avg_pipeline.io_buffers.cosmic_fnus.values())

        for component in sum_pipeline.io_buffers.cosmic_lnus:
            if "sum" not in sum_pipeline.io_buffers.cosmic_lnus[component]:
                continue
            assert "avg" in avg_pipeline.io_buffers.cosmic_lnus[component]
            for model_label, spec in sum_pipeline.io_buffers.cosmic_lnus[
                component
            ]["sum"].items():
                expected = spec / n_contributors / volume
                _assert_nested_allclose(
                    avg_pipeline.io_buffers.cosmic_lnus[component]["avg"][
                        model_label
                    ],
                    expected,
                )

        for component in sum_pipeline.io_buffers.cosmic_fnus:
            if "sum" not in sum_pipeline.io_buffers.cosmic_fnus[component]:
                continue
            assert "avg" in avg_pipeline.io_buffers.cosmic_fnus[component]
            for model_label, spec in sum_pipeline.io_buffers.cosmic_fnus[
                component
            ]["sum"].items():
                expected = spec / n_contributors / volume
                _assert_nested_allclose(
                    avg_pipeline.io_buffers.cosmic_fnus[component]["avg"][
                        model_label
                    ],
                    expected,
                )

    def test_cosmic_sed_duplicate_average_requests_share_label(
        self,
        random_particle_galaxy,
        nebular_emission_model,
    ):
        """Duplicate average requests with one label should not re-average."""
        galaxies_sum = [
            copy.deepcopy(random_particle_galaxy),
            copy.deepcopy(random_particle_galaxy),
        ]
        galaxies_avg = [copy.deepcopy(gal) for gal in galaxies_sum]

        sum_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            galaxies_sum,
        )
        avg_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            galaxies_avg,
        )

        n_contributors = len(galaxies_sum)

        sum_pipeline.get_cosmic_sed(label="sum")
        sum_pipeline.get_observed_cosmic_sed(cosmo=cosmo, label="sum")
        sum_pipeline.run()

        avg_pipeline.get_cosmic_sed(label="dup", average=True)
        avg_pipeline.get_cosmic_sed(label="dup", average=True)
        avg_pipeline.get_observed_cosmic_sed(
            cosmo=cosmo,
            label="dup",
            average=True,
        )
        avg_pipeline.get_observed_cosmic_sed(
            cosmo=cosmo,
            label="dup",
            average=True,
        )
        avg_pipeline.run()

        for component in sum_pipeline.io_buffers.cosmic_lnus:
            if "sum" not in sum_pipeline.io_buffers.cosmic_lnus[component]:
                continue
            assert "dup" in avg_pipeline.io_buffers.cosmic_lnus[component]
            for model_label, spec in sum_pipeline.io_buffers.cosmic_lnus[
                component
            ]["sum"].items():
                expected = spec / n_contributors
                _assert_nested_allclose(
                    avg_pipeline.io_buffers.cosmic_lnus[component]["dup"][
                        model_label
                    ],
                    expected,
                )

        for component in sum_pipeline.io_buffers.cosmic_fnus:
            if "sum" not in sum_pipeline.io_buffers.cosmic_fnus[component]:
                continue
            assert "dup" in avg_pipeline.io_buffers.cosmic_fnus[component]
            for model_label, spec in sum_pipeline.io_buffers.cosmic_fnus[
                component
            ]["sum"].items():
                expected = spec / n_contributors
                _assert_nested_allclose(
                    avg_pipeline.io_buffers.cosmic_fnus[component]["dup"][
                        model_label
                    ],
                    expected,
                )

    def test_split_matches_unsplit_resolved_outputs(
        self,
        random_particle_galaxy,
        nebular_emission_model,
        nircam_instrument_no_psf,
        kernel,
    ):
        """Resolved additive outputs should be unchanged by chunking."""
        unsplit_galaxy = copy.deepcopy(random_particle_galaxy)
        split_galaxy = copy.deepcopy(random_particle_galaxy)
        split_threshold = max(2, split_galaxy.stars.nparticles // 4)

        assert len(split_galaxy.split(split_threshold)) > 1

        unsplit_model = copy.deepcopy(nebular_emission_model)
        split_model = copy.deepcopy(nebular_emission_model)
        unsplit_model.set_per_particle(True)
        split_model.set_per_particle(True)

        unsplit_pipeline = self._make_pipeline(unsplit_model, [unsplit_galaxy])
        split_pipeline = self._make_pipeline(
            split_model,
            [split_galaxy],
            max_npart=split_threshold,
        )

        for pipeline in (unsplit_pipeline, split_pipeline):
            pipeline.get_images_luminosity(
                nircam_instrument_no_psf,
                fov=100 * Mpc,
                kernel=kernel,
            )
            pipeline.get_images_flux(
                nircam_instrument_no_psf,
                fov=100 * Mpc,
                kernel=kernel,
                cosmo=cosmo,
            )
            pipeline.run()

        _assert_nested_allclose(
            unsplit_pipeline.io_buffers.images_lum,
            split_pipeline.io_buffers.images_lum,
            rtol=3e-6,
        )
        _assert_nested_allclose(
            unsplit_pipeline.io_buffers.images_flux,
            split_pipeline.io_buffers.images_flux,
            rtol=3e-6,
        )

    def test_split_matches_unsplit_line_maps(
        self,
        random_particle_galaxy,
        nebular_emission_model,
        test_grid,
        kernel,
    ):
        """Line maps should be unchanged by chunking.

        Args:
            random_particle_galaxy (Galaxy): The galaxy to run (copied).
            nebular_emission_model (EmissionModel): The model to run with.
            test_grid (Grid): The grid defining the available lines.
            kernel (np.ndarray): The smoothing kernel for the maps.
        """
        from synthesizer.instruments import LineImager

        # Map a single line, in chunks small enough to need several
        line_ids = list(test_grid.available_lines[:1])
        split_threshold = max(2, random_particle_galaxy.stars.nparticles // 4)

        # Run the same galaxy whole and in chunks
        pipelines = []
        for max_npart in (None, split_threshold):
            model = copy.deepcopy(nebular_emission_model)
            model.set_per_particle(True)
            pipeline = self._make_pipeline(
                model,
                [copy.deepcopy(random_particle_galaxy)],
                max_npart=max_npart,
            )
            line_imager = LineImager(
                "line_imager", line_ids=line_ids, resolution=1 * Mpc
            )
            pipeline.get_spectra()
            pipeline.get_line_maps_luminosity(
                line_imager,
                line_ids=line_ids,
                fov=100 * Mpc,
                kernel=kernel,
            )
            pipeline.get_line_maps_flux(
                line_imager,
                line_ids=line_ids,
                fov=100 * Mpc,
                kernel=kernel,
                cosmo=cosmo,
            )
            pipeline.run()
            pipelines.append(pipeline)

        # The chunks add up to the maps of the whole galaxy
        unsplit_pipeline, split_pipeline = pipelines
        assert (
            count_and_check_dict_recursive(
                unsplit_pipeline.io_buffers.line_maps_lum
            )
            > 0
        )
        _assert_nested_allclose(
            unsplit_pipeline.io_buffers.line_maps_lum,
            split_pipeline.io_buffers.line_maps_lum,
            rtol=3e-6,
        )
        _assert_nested_allclose(
            unsplit_pipeline.io_buffers.line_maps_flux,
            split_pipeline.io_buffers.line_maps_flux,
            rtol=3e-6,
        )

    def test_split_matches_unsplit_for_multiple_galaxies(
        self,
        random_particle_galaxy,
        nebular_emission_model,
        test_grid,
    ):
        """Packing multiple split galaxies should match the unsplit case."""
        unsplit_galaxies = [
            copy.deepcopy(random_particle_galaxy) for _ in range(3)
        ]
        split_galaxies = [
            copy.deepcopy(random_particle_galaxy) for _ in range(3)
        ]
        split_threshold = max(2, split_galaxies[0].stars.nparticles // 4)

        assert len(split_galaxies[0].split(split_threshold)) > 1

        unsplit_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            unsplit_galaxies,
        )
        split_pipeline = self._make_pipeline(
            copy.deepcopy(nebular_emission_model),
            split_galaxies,
            max_npart=split_threshold,
        )

        for pipeline in (unsplit_pipeline, split_pipeline):
            pipeline.get_spectra()
            pipeline.get_sfzh(
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )
            pipeline.get_sfh(log10ages=test_grid.log10ages)
            pipeline.run()

        for attr in ("lnu_spectra", "sfzhs", "sfhs"):
            _assert_nested_allclose(
                getattr(unsplit_pipeline.io_buffers, attr),
                getattr(split_pipeline.io_buffers, attr),
            )


REFERENCE_PATH = Path(GRID_DIR) / "golden_pipeline_reference.hdf5"


@pytest.fixture
def golden_reference():
    """Load the stored golden-pipeline reference arrays."""
    with h5py.File(REFERENCE_PATH, "r") as hdf:
        return {key: dataset[...] for key, dataset in hdf.items()}


def _build_golden_stars(dtype):
    """Build the fixed deterministic stellar population at ``dtype``.

    Mass is built via the ``unyt_array(data, "Msun")`` constructor rather
    than the more common ``data * Msun`` idiom: multiplying a float32 array
    by the ``Msun`` unit silently upcasts it to float64 (a unyt quirk
    specific to ``Msun``, traced back to its physical-constant-backed scale
    factor -- ``Mpc``, ``Myr`` and other units used elsewhere in this file
    do not do this). Using ``data * Msun`` here would make the "float32"
    pipeline below silently run its mass weighting in float64.
    """
    return Stars(
        initial_masses=unyt_array(
            np.array([1.0e6, 2.5e6, 1.2e6, 3.0e6, 0.8e6], dtype=dtype),
            "Msun",
        ),
        ages=np.array([3.0e6, 1.0e7, 5.0e7, 2.0e8, 1.0e9], dtype=dtype) * Myr,
        metallicities=np.array([0.001, 0.004, 0.01, 0.02, 0.03], dtype=dtype),
        redshift=5.0,
        coordinates=np.zeros((5, 3), dtype=dtype) * Mpc,
    )


def _run_golden_pipeline(test_grid, dtype, out_dtype):
    """Run the fixed golden pipeline and return (sed, fnu)."""
    stars = _build_golden_stars(dtype)
    model = PacmanEmission(
        test_grid,
        tau_v=0.5,
        dust_curve=PowerLaw(slope=-1.0),
        fesc=0.1,
        fesc_ly_alpha=0.5,
    )
    sed = stars.get_spectra(model, out_dtype=out_dtype)
    fnu = sed.get_fnu(cosmo, z=5.0, out_dtype=out_dtype)
    return sed, fnu


class TestGoldenPipelineRegression:
    """Pin the full stellar pipeline output against a stored reference.

    Unlike the rest of the suite -- which mostly checks individual pieces of
    physics against an analytic or quadrature reference -- these tests pin
    the output of the *whole* particle -> grid-weighted spectra -> combination
    -> dust attenuation -> integration -> observed-flux pipeline for a small,
    fixed stellar population against a stored reference. The reference values
    live in ``golden_pipeline_reference.hdf5`` in the configured grid
    directory and were generated by
    ``tests/data/create_golden_pipeline_reference.py``.

    Its job is to catch *accidental* numeric drift introduced anywhere along
    that pipeline -- exactly the kind of regression a large refactor (e.g. the
    precision templating of the C++ extensions) could introduce without any
    individual unit test noticing. If a change is expected to alter these
    numbers, regenerate the reference with the script above and explain why in
    the commit message; don't just loosen the tolerance.
    """

    def test_float64_pipeline_matches_golden_reference(
        self, test_grid, golden_reference
    ):
        """The float64 pipeline should exactly reproduce the reference."""
        sed, fnu = _run_golden_pipeline(
            test_grid, np.float64, out_dtype=np.float64
        )

        np.testing.assert_allclose(
            sed.lam.to("angstrom").value, golden_reference["lam"]
        )
        np.testing.assert_allclose(
            sed.lnu.to("erg/s/Hz").value,
            golden_reference["lnu"],
            rtol=1e-9,
            atol=0.0,
        )
        np.testing.assert_allclose(
            fnu.to("nJy").value,
            golden_reference["fnu"],
            rtol=1e-9,
            atol=0.0,
        )
        np.testing.assert_allclose(
            sed.bolometric_luminosity.to("erg/s").value,
            golden_reference["bolometric_luminosity"],
            rtol=1e-9,
            atol=0.0,
        )

    def test_float32_pipeline_matches_golden_reference(self, golden_reference):
        """The float32 pipeline should stay close to the float64 reference.

        This is the sharpest end-to-end check that the adaptive-precision
        work actually gets the right answer: running the identical physical
        setup entirely in float32 (particles, grid weighting, spectra
        combination, attenuation, integration, and the observed-flux
        conversion) should reproduce the float64 golden reference to within
        float32 rounding, not accumulate drift along the way.
        """
        # Particle and grid arrays must share a dtype family (Synthesizer
        # never casts behind the scenes), so load a float32 copy of the
        # grid to pair with the float32 particle data below.
        grid32 = Grid("test_grid.hdf5", use_precision=np.float32)

        sed, fnu = _run_golden_pipeline(
            grid32, np.float32, out_dtype=np.float32
        )

        assert sed._lnu.dtype == np.float32
        assert sed._fnu.dtype == np.float32

        np.testing.assert_allclose(
            sed.lnu.to("erg/s/Hz").value,
            golden_reference["lnu"],
            rtol=2e-3,
            atol=1e-3 * np.abs(golden_reference["lnu"]).max(),
        )
        np.testing.assert_allclose(
            fnu.to("nJy").value,
            golden_reference["fnu"],
            rtol=2e-3,
            atol=1e-3 * np.abs(golden_reference["fnu"]).max(),
        )
        # float32 Lsun overflows when converted to erg/s, so convert at
        # float64
        np.testing.assert_allclose(
            sed.bolometric_luminosity.astype(np.float64).to("erg/s").value,
            golden_reference["bolometric_luminosity"],
            rtol=1e-5,
        )


def test_combine_rank_files_virtual_with_empty_rank(tmp_path):
    """Ranks without rows (or datasets) must not break the virtual file."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Rank 0 has no galaxies: an empty placeholder for one dataset and
    # nothing at all for the other. Rank 1 holds all the rows. Neither rank
    # has rows for the final dataset.
    obslams = np.arange(10.0).reshape(2, 5)
    fluxes = np.arange(6.0).reshape(2, 3)
    with h5py.File(tmp_path / "out_0.hdf5", "w") as hdf:
        hdf.attrs["synthesizer_version"] = "test"
        dset = hdf.create_dataset("Galaxies/Lines/Flux/nebular", shape=(0,))
        dset.attrs["Units"] = "dimensionless"
        hdf.create_dataset("Galaxies/Empty", shape=(0, 5))
    with h5py.File(tmp_path / "out_1.hdf5", "w") as hdf:
        dset = hdf.create_dataset("Galaxies/Lines/Flux/nebular", data=fluxes)
        dset.attrs["Units"] = "erg/s/cm**2"
        dset = hdf.create_dataset(
            "Galaxies/Lines/ObservedWavelengths", data=obslams
        )
        dset.attrs["Units"] = "Å"
        hdf.create_dataset("Galaxies/Empty", shape=(0, 5))

    # Build the writer as rank 0 of 2 would have it after writing
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.rank, io.is_root = 2, 0, True
    io.num_galaxies, io.start, io.end = 2, 0, 0
    io.verbose, io._start_time = 0, time.perf_counter()
    gathered = iter([[0, 0], [0, 2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))

    io.combine_rank_files_virtual()

    # Both datasets should come entirely from rank 1
    with h5py.File(tmp_path / "out.hdf5", "r") as hdf:
        np.testing.assert_array_equal(
            hdf["Galaxies/Lines/ObservedWavelengths"][...], obslams
        )
        np.testing.assert_array_equal(
            hdf["Galaxies/Lines/Flux/nebular"][...], fluxes
        )
        assert hdf["Galaxies/Lines/Flux/nebular"].attrs["Units"] == (
            "erg/s/cm**2"
        )

        # A dataset without rows on any rank isn't written
        assert "Galaxies/Empty" not in hdf


def test_combine_rank_files_virtual_units_mismatch(tmp_path):
    """Ranks with different units for a dataset must raise an error."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Both ranks hold a row but with different units
    for rank, units in enumerate(("erg/s", "W")):
        with h5py.File(tmp_path / f"out_{rank}.hdf5", "w") as hdf:
            dset = hdf.create_dataset("Galaxies/Lum", data=np.ones((1, 3)))
            dset.attrs["Units"] = units

    # Build the writer as rank 0 of 2 would have it after writing
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.rank, io.is_root = 2, 0, True
    io.num_galaxies, io.start, io.end = 2, 0, 1
    io.verbose, io._start_time = 0, time.perf_counter()
    gathered = iter([[0, 1], [1, 2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))

    with pytest.raises(ValueError, match="units"):
        io.combine_rank_files_virtual()


def _rank0_writer(tmp_path, starts, ends):
    """Return a PipelineIO set up as rank 0 of 2 would be after writing."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.rank, io.is_root = 2, 0, True
    io.num_galaxies, io.start, io.end = ends[-1], starts[0], ends[0]
    io.verbose, io._start_time = 0, time.perf_counter()
    gathered = iter([starts, ends])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))
    return io


@pytest.mark.parametrize("virtual", [False, True])
def test_failed_combine_keeps_existing_output(tmp_path, virtual):
    """A failed combine must not leave misleading output behind.

    An existing copied file is kept untouched. An existing virtual file is
    removed, since it points at the rank files this run has overwritten.
    """
    # An existing, valid combined file from an earlier run
    with h5py.File(tmp_path / "out.hdf5", "w") as hdf:
        hdf.create_dataset("Galaxies/Lum", data=np.full((2, 3), 7.0))

    # Rank files which can't be combined (different units for the virtual
    # file, rows which don't fit the dataset rank 0 created for the copy)
    for rank, (units, ncols) in enumerate((("erg/s", 1), ("W", 3))):
        with h5py.File(tmp_path / f"out_{rank}.hdf5", "w") as hdf:
            dset = hdf.create_dataset(
                "Galaxies/Lum",
                data=np.ones((1, 3 if virtual else ncols)),
            )
            dset.attrs["Units"] = units if virtual else "erg/s"

    # Combining should fail
    io = _rank0_writer(tmp_path, [0, 1], [1, 2])
    with pytest.raises((ValueError, TypeError)):
        if virtual:
            io.combine_rank_files_virtual()
        else:
            io.combine_rank_files()

    # The earlier copied output survives (an earlier virtual file is gone)
    # and no temporary file is left behind
    if virtual:
        assert not (tmp_path / "out.hdf5").exists()
    else:
        with h5py.File(tmp_path / "out.hdf5", "r") as hdf:
            np.testing.assert_array_equal(hdf["Galaxies/Lum"][...], 7.0)
    assert not (tmp_path / "out.hdf5.tmp").exists()


def test_combine_replaces_existing_output(tmp_path):
    """A successful combine replaces an existing combined file."""
    # An existing combined file from an earlier run
    with h5py.File(tmp_path / "out.hdf5", "w") as hdf:
        hdf.create_dataset("Galaxies/Lum", data=np.full((2, 3), 7.0))

    # Rank files which combine cleanly
    for rank in range(2):
        with h5py.File(tmp_path / f"out_{rank}.hdf5", "w") as hdf:
            hdf.create_dataset("Galaxies/Lum", data=np.full((1, 3), rank))

    _rank0_writer(tmp_path, [0, 1], [1, 2]).combine_rank_files()

    # The new rows replace the old file
    with h5py.File(tmp_path / "out.hdf5", "r") as hdf:
        np.testing.assert_array_equal(
            hdf["Galaxies/Lum"][...], [[0, 0, 0], [1, 1, 1]]
        )
    assert not (tmp_path / "out.hdf5.tmp").exists()


def test_parametric_sfh_rebinned_onto_requested_ages(
    nebular_emission_model, single_star_parametric
):
    """A parametric SFH is rebinned onto other ages, like the SFZH."""
    from synthesizer.parametric.galaxy import Galaxy as ParametricGalaxy

    # Request ages offset from the stars' own
    ages = single_star_parametric.log10ages[1:-1] + 0.05
    pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
    pipeline.get_sfh(log10ages=ages)
    sfh = pipeline._get_sfh(ParametricGalaxy(stars=single_star_parametric))

    # It's on the requested ages, conserves the mass and is counted
    assert sfh.shape == ages.shape
    np.testing.assert_allclose(
        np.sum(sfh), np.sum(single_star_parametric.sfzh), rtol=1e-6
    )
    assert pipeline._op_counts["SFH"] == 1


def test_reused_galaxy_sfzh_and_sfh_follow_new_axes(
    nebular_emission_model, single_star_parametric, test_grid
):
    """A galaxy reused from an earlier run is recomputed on the new axes."""
    from synthesizer.parametric.galaxy import Galaxy as ParametricGalaxy

    galaxy = ParametricGalaxy(stars=single_star_parametric)

    # A first run on the stars' own axes caches a grid on the galaxy
    first = Pipeline(emission_model=nebular_emission_model, verbose=0)
    first.get_sfzh(
        log10ages=test_grid.log10ages, metallicities=test_grid.metallicities
    )
    first.get_sfh(log10ages=test_grid.log10ages)
    first._get_sfzh(galaxy)
    first._get_sfh(galaxy)

    # A second run on other axes must not reuse those grids
    ages = test_grid.log10ages[1:-1] + 0.05
    metals = test_grid.metallicities[1:-1]
    second = Pipeline(emission_model=nebular_emission_model, verbose=0)
    second.get_sfzh(log10ages=ages, metallicities=metals)
    second.get_sfh(log10ages=ages)
    assert second._get_sfzh(galaxy).shape == (len(ages), len(metals))
    assert second._get_sfh(galaxy).shape == ages.shape


def test_parametric_sfzh_and_sfh_out_dtype(
    nebular_emission_model, single_star_parametric, test_grid, tmp_path
):
    """The written SFZH and SFH honour the requested out_dtype."""
    from synthesizer.parametric.galaxy import Galaxy as ParametricGalaxy

    # Write both, asking for single precision
    pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
    pipeline.add_galaxies([ParametricGalaxy(stars=single_star_parametric)])
    pipeline.get_sfzh(
        log10ages=test_grid.log10ages,
        metallicities=test_grid.metallicities,
        out_dtype=np.float32,
    )
    pipeline.get_sfh(log10ages=test_grid.log10ages, out_dtype=np.float32)
    output = tmp_path / "sfzh.hdf5"
    pipeline.write(output)

    # The SFH matches the SFZH and both are single precision
    with h5py.File(output) as hdf:
        sfzh = hdf["Galaxies/Stars/SFZH"][0]
        sfh = hdf["Galaxies/Stars/SFH"][0]
    np.testing.assert_allclose(sfh, np.sum(sfzh, axis=1), rtol=1e-6)
    assert sfzh.dtype == sfh.dtype == np.float32


def test_combine_rank_files_virtual_shared_axes_with_empty_rank(tmp_path):
    """Ranks without rows (or datasets) must not break the virtual file."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Rank 0 has no galaxies: an empty placeholder for one dataset and
    # nothing at all for the other. Rank 1 holds all the rows.
    obslams = np.arange(10.0).reshape(2, 5)
    fluxes = np.arange(6.0).reshape(2, 3)
    with h5py.File(tmp_path / "out_0.hdf5", "w") as hdf:
        hdf.attrs["synthesizer_version"] = "test"
        dset = hdf.create_dataset("Galaxies/Lines/Flux/nebular", shape=(0,))
        dset.attrs["Units"] = "dimensionless"
        # These axes have three/four bins, not two galaxy rows. Rank 0
        # writes them even though it has no galaxies of its own.
        for name, values in (
            ("SFZHAxes/Log10Ages", [6.0, 7.0, 8.0]),
            ("SFZHAxes/Metallicities", [0.01, 0.02, 0.03, 0.04]),
            ("SFHAxes/Log10Ages", [6.0, 7.0, 8.0]),
        ):
            dset = hdf.create_dataset(f"Galaxies/Stars/{name}", data=values)
            dset.attrs["Units"] = "dimensionless"
    with h5py.File(tmp_path / "out_1.hdf5", "w") as hdf:
        dset = hdf.create_dataset("Galaxies/Lines/Flux/nebular", data=fluxes)
        dset.attrs["Units"] = "erg/s/cm**2"
        dset = hdf.create_dataset(
            "Galaxies/Lines/ObservedWavelengths", data=obslams
        )
        dset.attrs["Units"] = "Å"

    # Build the writer as rank 0 of 2 would have it after writing
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.rank, io.is_root = 2, 0, True
    io.num_galaxies, io.start, io.end = 2, 0, 0
    io.verbose, io._start_time = 0, time.perf_counter()
    gathered = iter([[0, 0], [0, 2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))

    io.combine_rank_files_virtual()

    with h5py.File(tmp_path / "out.hdf5", "r") as hdf:
        np.testing.assert_array_equal(
            hdf["Galaxies/Lines/ObservedWavelengths"][...], obslams
        )
        np.testing.assert_array_equal(
            hdf["Galaxies/Lines/Flux/nebular"][...], fluxes
        )
        assert hdf["Galaxies/Lines/Flux/nebular"].attrs["Units"] == (
            "erg/s/cm**2"
        )
        np.testing.assert_array_equal(
            hdf["Galaxies/Stars/SFZHAxes/Metallicities"],
            [0.01, 0.02, 0.03, 0.04],
        )
        for path in ("SFZHAxes/Log10Ages", "SFHAxes/Log10Ages"):
            dset = hdf[f"Galaxies/Stars/{path}"]
            np.testing.assert_array_equal(dset, [6.0, 7.0, 8.0])
            assert dset.attrs["Units"] == "dimensionless"
            assert not dset.is_virtual


def test_combine_rank_files_with_empty_rank(tmp_path):
    """Physical combination needs no placeholders for missing datasets."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Rank 0 has no galaxies; rank 1 has the only dataset. Neither file
    # needs an empty placeholder for that missing dataset.
    with h5py.File(tmp_path / "out_0.hdf5", "w") as hdf:
        hdf.create_group("Galaxies")
        for name, values in (
            ("SFZHAxes/Log10Ages", [6.0, 7.0, 8.0]),
            ("SFZHAxes/Metallicities", [0.01, 0.02, 0.03, 0.04]),
            ("SFHAxes/Log10Ages", [6.0, 7.0, 8.0]),
        ):
            dset = hdf.create_dataset(f"Galaxies/Stars/{name}", data=values)
            dset.attrs["Units"] = "dimensionless"
    with h5py.File(tmp_path / "out_1.hdf5", "w") as hdf:
        hdf.create_dataset("Galaxies/Mass", data=[1.0, 2.0])

    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.is_root, io.num_galaxies = 2, True, 2
    io.start, io.end = 0, 0
    io.verbose, io._start_time = 0, time.perf_counter()
    gathered = iter([[0, 0], [0, 2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))

    io.combine_rank_files()

    with h5py.File(tmp_path / "out.hdf5") as hdf:
        np.testing.assert_array_equal(hdf["Galaxies/Mass"], [1.0, 2.0])
        np.testing.assert_array_equal(
            hdf["Galaxies/Stars/SFZHAxes/Metallicities"],
            [0.01, 0.02, 0.03, 0.04],
        )
        for path in ("SFZHAxes/Log10Ages", "SFHAxes/Log10Ages"):
            dset = hdf[f"Galaxies/Stars/{path}"]
            np.testing.assert_array_equal(dset, [6.0, 7.0, 8.0])
            assert dset.attrs["Units"] == "dimensionless"


def test_combine_rank_files_with_empty_placeholder(tmp_path):
    """A zero-row placeholder on an empty rank doesn't set the shape."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Rank 0 has no galaxies so only holds a placeholder
    with h5py.File(tmp_path / "out_0.hdf5", "w") as hdf:
        hdf.create_dataset("Galaxies/Product", shape=(0,))
    with h5py.File(tmp_path / "out_1.hdf5", "w") as hdf:
        hdf.create_dataset("Galaxies/Product", data=np.ones((2, 3)))

    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.is_root, io.num_galaxies = 2, True, 2
    io.start, io.end = 0, 0
    io.verbose, io._start_time = 0, time.perf_counter()
    gathered = iter([[0, 0], [0, 2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))

    io.combine_rank_files()

    with h5py.File(tmp_path / "out.hdf5") as hdf:
        np.testing.assert_array_equal(hdf["Galaxies/Product"], np.ones((2, 3)))


def test_combine_rejects_sparse_rows(tmp_path):
    """Sparse rank data must not silently shift into other galaxy rows."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    with h5py.File(tmp_path / "out_0.hdf5", "w") as hdf:
        hdf.create_dataset("Galaxies/Product", data=[1.0])
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "out_0.hdf5")
    io.size, io.rank, io.is_root = 1, 0, True
    io.num_galaxies, io.start, io.end = 2, 0, 2
    io.verbose, io._start_time = 0, time.perf_counter()

    # Both the physical and virtual combinations must refuse
    gathered = iter([[0], [2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))
    with pytest.raises(ValueError, match="rows for 2 galaxies"):
        io.combine_rank_files()
    gathered = iter([[0], [2]])
    io.comm = SimpleNamespace(gather=lambda value, root=0: next(gathered))
    with pytest.raises(ValueError, match="rows for 2 galaxies"):
        io.combine_rank_files_virtual()


def _read_hdf5_datasets(path):
    """Return {path: (data, units)} for every dataset in an HDF5 file."""
    out = {}

    def _visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[name] = (obj[...], obj.attrs.get("Units"))

    with h5py.File(path, "r") as hdf:
        hdf.visititems(_visit)
    return out


class TestPipelineFlushing:
    """Flushing outputs to file while running should not change them."""

    NGAL = 5

    @pytest.fixture
    def make_galaxies(self, random_particle_galaxy):
        """Return a function making a fresh list of distinct galaxies."""

        def _make():
            # Start each run with fresh galaxies so our reference file and
            # each flushed file see the same inputs in the same order.
            galaxies = []
            for i in range(self.NGAL):
                gal = copy.deepcopy(random_particle_galaxy)
                gal.stars.initial_masses = gal.stars.initial_masses * (i + 1)
                galaxies.append(gal)
            return galaxies

        return _make

    @pytest.fixture
    def run_pipeline(
        self,
        make_galaxies,
        nebular_emission_model,
        nircam_instrument_no_psf,
        kernel,
        test_grid,
        tmp_path,
    ):
        """Return a function running the pipeline and returning its file."""

        def _run(
            name, before_write=None, before_run=None, galaxies=None, **kwargs
        ):
            # Exercise a mix of per-galaxy arrays, nested results and a
            # global cosmic SED: flushes should only empty the former.
            model = copy.deepcopy(nebular_emission_model)
            model.set_per_particle(True)
            outpath = tmp_path / name

            # Each run gets a fresh instrument: imaging converts the units
            # of its resolution in place, which a resumed run started from
            # scratch would never see
            instrument = copy.deepcopy(nircam_instrument_no_psf)
            pipeline = Pipeline(
                emission_model=model,
                nthreads=1,
                verbose=0,
                outpath=outpath,
                **kwargs,
            )
            pipeline.add_galaxies(
                make_galaxies() if galaxies is None else galaxies
            )
            pipeline.get_sfzh(
                log10ages=test_grid.log10ages,
                metallicities=test_grid.metallicities,
            )
            pipeline.get_sfh(log10ages=test_grid.log10ages)
            pipeline.get_spectra()
            pipeline.get_photometry_luminosities(instrument)
            pipeline.get_lines(line_ids=test_grid.available_lines)
            pipeline.get_observed_lines(
                line_ids=test_grid.available_lines,
                cosmo=cosmo,
            )
            pipeline.get_images_luminosity(
                instrument,
                fov=100 * Mpc,
                kernel=kernel,
            )
            pipeline.get_cosmic_sed(label="avg", average=True)
            pipeline.add_analysis_func(
                lambda gal: {"Mass": gal.stars.initial_masses.sum()},
                "StellarMass",
            )
            if before_run is not None:
                before_run(pipeline)
            pipeline.run()
            if before_write is not None:
                before_write(pipeline)
            pipeline.write()
            return outpath

        return _run

    def _assert_files_match(self, expected_path, path):
        # NOTE: only compare the outputs, the EmissionModel metadata stores
        # children from a set so their order varies between runs
        outputs = ("Galaxies/", "CosmicSED/", "Lines/")
        expected = {
            key: value
            for key, value in _read_hdf5_datasets(expected_path).items()
            if key.startswith(outputs)
        }
        found = {
            key: value
            for key, value in _read_hdf5_datasets(path).items()
            if key.startswith(outputs)
        }
        assert set(found) == set(expected)
        for key, (data, units) in expected.items():
            assert found[key][1] == units, key
            np.testing.assert_array_equal(found[key][0], data, err_msg=key)

    @pytest.mark.parametrize("flush_ngalaxies", [1, 2, 3])
    def test_flush_ngalaxies_matches_unflushed(
        self, run_pipeline, flush_ngalaxies
    ):
        """Flushing every N galaxies gives the same file as not flushing."""
        expected = run_pipeline("expected.hdf5")
        flushed = run_pipeline("flushed.hdf5", flush_ngalaxies=flush_ngalaxies)
        self._assert_files_match(expected, flushed)

        # Make sure we actually wrote every galaxy
        with h5py.File(flushed, "r") as hdf:
            assert hdf["Galaxies/StellarMass/Mass"].shape == (self.NGAL,)

    def test_late_product_matches_unflushed(
        self, make_galaxies, nebular_emission_model, tmp_path
    ):
        """A product first seen after a flush gives the unflushed file."""

        def _run(name, **kwargs):
            # Count the galaxies processed so far in this run
            ngal = [0]

            # An analysis function adding a spectra to the fourth galaxy
            # onwards (the analysis functions run before the outputs are
            # collected, so this is written like any other spectra)
            def add_late_spectra(gal):
                if ngal[0] >= 3:
                    spectra = gal.stars.spectra
                    spectra["late"] = next(iter(spectra.values()))
                ngal[0] += 1
                return 0.0

            # Run the pipeline and write the file
            outpath = tmp_path / name
            pipeline = Pipeline(
                emission_model=nebular_emission_model,
                nthreads=1,
                verbose=0,
                outpath=outpath,
                **kwargs,
            )
            pipeline.add_galaxies(make_galaxies())
            pipeline.get_spectra()
            pipeline.add_analysis_func(add_late_spectra, "Late")
            pipeline.run()
            pipeline.write()
            return outpath

        # Flushing every 2 galaxies means the new spectra first appears in
        # the second batch, after the first batch is already on disk
        expected = _run("expected.hdf5")
        flushed = _run("flushed.hdf5", flush_ngalaxies=2)
        self._assert_files_match(expected, flushed)

        # The galaxies without the spectra should have zeroed rows
        with h5py.File(flushed, "r") as hdf:
            late = hdf[
                "Galaxies/Stars/Spectra/SpectralLuminosityDensities/late"
            ]
            assert late.shape[0] == self.NGAL
            assert not np.any(late[:3])
            assert np.all(np.any(late[3:], axis=1))

    @pytest.mark.parametrize(
        "changed",
        [
            {"outer": {"value": 2, "extra": 3}},
            {"outer": {}},
            {"outer": 2},
        ],
    )
    def test_analysis_structure_must_match_across_flushes(
        self, nebular_emission_model, changed
    ):
        """Reject changed nested result keys after the first flush."""
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        pipeline.io_buffers.analysis_results = {
            "result": [{"outer": {"value": 1}}]
        }
        pipeline.io_buffers.combine_analysis_results()
        pipeline.io_buffers.analysis_results = {"result": [changed]}

        with pytest.raises(exceptions.BadResult, match="changed structure"):
            pipeline.io_buffers.combine_analysis_results()

    def test_analysis_structure_must_match_within_flush(
        self, nebular_emission_model
    ):
        """Reject extra nested keys within one batch before merging."""
        pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
        pipeline.io_buffers.analysis_results = {
            "result": [
                {"outer": {"value": 1}},
                {"outer": {"value": 2, "extra": 3}},
            ]
        }
        with pytest.raises(exceptions.BadResult, match="changed structure"):
            pipeline.io_buffers.combine_analysis_results()

    def test_flush_memory_matches_unflushed(self, run_pipeline, monkeypatch):
        """Flushing on a memory threshold flushes when it's reached."""
        # Measure the outputs held per galaxy without flushing
        nbytes = {}

        def _measure(pipeline):
            nbytes["per_gal"] = (
                get_buffered_nbytes(
                    [
                        getattr(pipeline.io_buffers, attr)
                        for attr in pipeline.io_buffers.GALAXY_OUTPUTS
                    ]
                    + [pipeline.io_buffers.analysis_results]
                )
                / self.NGAL
            )

        expected = run_pipeline("expected.hdf5", before_write=_measure)

        # Count the flushes made while running
        nflushes = []
        flush = Pipeline._flush_outputs

        def _counting_flush(pipeline):
            nflushes.append(pipeline.io_buffers.ngalaxies)
            assert pipeline.io_buffers.nbytes == get_buffered_nbytes(
                [
                    getattr(pipeline.io_buffers, attr)
                    for attr in pipeline.io_buffers.GALAXY_OUTPUTS
                ]
                + [pipeline.io_buffers.analysis_results]
            )
            flush(pipeline)
            assert pipeline.io_buffers.nbytes == 0

        monkeypatch.setattr(Pipeline, "_flush_outputs", _counting_flush)

        # A threshold of 2.5 galaxies worth of outputs should flush after
        # the third galaxy
        flushed = run_pipeline(
            "flushed.hdf5",
            flush_memory=2.5 * nbytes["per_gal"] / 1024**3,
        )
        assert nflushes == [3]
        self._assert_files_match(expected, flushed)

    def test_flushing_requires_outpath(self, nebular_emission_model):
        """Flushing without somewhere to flush to is an error."""
        with pytest.raises(exceptions.InconsistentArguments):
            Pipeline(emission_model=nebular_emission_model, flush_ngalaxies=1)
        with pytest.raises(exceptions.InconsistentArguments):
            Pipeline(emission_model=nebular_emission_model, flush_memory=1.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"flush_ngalaxies": 0},
            {"flush_ngalaxies": True},
            {"flush_ngalaxies": 2.0},
            {"flush_memory": -1.0},
            {"flush_memory": float("nan")},
            {"flush_memory": float("inf")},
        ],
    )
    def test_invalid_flush_thresholds(
        self, nebular_emission_model, tmp_path, kwargs
    ):
        """Non-positive or non-integer flush thresholds are rejected."""
        with pytest.raises(exceptions.InconsistentArguments):
            Pipeline(
                emission_model=nebular_emission_model,
                outpath=tmp_path / "out.hdf5",
                **kwargs,
            )

    def test_numpy_integer_flush_ngalaxies(
        self, nebular_emission_model, tmp_path
    ):
        """A numpy integer galaxy threshold is accepted."""
        pipeline = Pipeline(
            emission_model=nebular_emission_model,
            outpath=tmp_path / "out.hdf5",
            flush_ngalaxies=np.int64(2),
        )
        assert pipeline.io_buffers.flush_ngalaxies == 2

    def test_write_to_different_outpath(self, run_pipeline, tmp_path):
        """Writing somewhere other than the flushed file is an error."""
        with pytest.raises(exceptions.InconsistentArguments):
            run_pipeline(
                "out.hdf5",
                flush_ngalaxies=2,
                before_write=lambda p: p.write(tmp_path / "other.hdf5"),
            )

    def test_change_outpath_without_flushing(self, run_pipeline, tmp_path):
        """Without flushing, write can change the Pipeline's outpath."""
        run_pipeline(
            "out.hdf5",
            before_write=lambda p: p.write(tmp_path / "other.hdf5"),
        )
        assert (tmp_path / "other.hdf5").exists()

    def test_cannot_write_twice_when_flushing(self, run_pipeline):
        """Flushed outputs can't be written a second time."""
        with pytest.raises(exceptions.InconsistentArguments):
            run_pipeline(
                "out.hdf5",
                flush_ngalaxies=2,
                before_write=lambda p: p.write(),
            )

    def test_cannot_rerun_after_flushing(self, run_pipeline):
        """Rerunning cannot truncate a previously flushed output file."""

        def check(pipeline):
            with h5py.File(pipeline.io_helper.outpath) as hdf:
                expected = hdf["Galaxies/Stars/SFH"][...]
            with pytest.raises(exceptions.InconsistentArguments):
                pipeline.run()
            with h5py.File(pipeline.io_helper.outpath) as hdf:
                np.testing.assert_array_equal(
                    hdf["Galaxies/Stars/SFH"][...], expected
                )

        run_pipeline("out.hdf5", flush_ngalaxies=1, before_write=check)

    def test_retry_after_failed_write_without_flushing(
        self, run_pipeline, tmp_path
    ):
        """A failed write doesn't stop us writing somewhere else."""

        def fail_then_move(pipeline):
            with pytest.raises(OSError):
                pipeline.write(tmp_path / "missing" / "out.hdf5")
            pipeline.write(tmp_path / "other.hdf5")

        run_pipeline("out.hdf5", before_write=fail_then_move)
        assert (tmp_path / "other.hdf5").exists()

    def test_retry_failed_write_when_flushing(self, run_pipeline):
        """Retrying a failed final write doesn't duplicate any rows."""

        def fail_once(pipeline):
            # Fail after the global outputs have been written so the retry
            # has to cope with both those and the galaxy rows existing
            write_global = pipeline.io_helper.write_global_outputs

            def fail(requested):
                write_global(requested)
                raise OSError("Disk full")

            pipeline.io_helper.write_global_outputs = fail
            with pytest.raises(OSError):
                pipeline.write()
            pipeline.io_helper.write_global_outputs = write_global

        expected = run_pipeline("expected.hdf5")
        retried = run_pipeline(
            "retried.hdf5", flush_ngalaxies=2, before_write=fail_once
        )
        self._assert_files_match(expected, retried)

    def test_refused_write_keeps_flushed_path(self, run_pipeline, tmp_path):
        """Refusing a second write leaves the writer on the flushed file."""
        filepaths = []

        def write_twice(pipeline):
            pipeline.write()
            with pytest.raises(exceptions.InconsistentArguments):
                pipeline.write(tmp_path / "other.hdf5")
            filepaths.append(pipeline.io_helper.filepath)

        # The fixture's own write is refused too
        with pytest.raises(exceptions.InconsistentArguments):
            run_pipeline(
                "out.hdf5", flush_ngalaxies=2, before_write=write_twice
            )
        assert filepaths == [str(tmp_path / "out.hdf5")]

    @staticmethod
    def _run_files(tmp_path, name):
        """Return the segment and checkpoint files left by a run.

        Args:
            tmp_path (Path): The directory the run wrote to.
            name (str): The name of the run's output file.

        Returns:
            list: The sorted names of the files.
        """
        stem = Path(name).stem
        return sorted(
            p.name
            for p in tmp_path.iterdir()
            if p.name.startswith(f"{stem}.seg") or ".ckpt" in p.name
        )

    @pytest.mark.parametrize("interval", [0, 3600])
    def test_checkpointing_matches_unflushed(
        self, run_pipeline, tmp_path, interval
    ):
        """Checkpointing gives the same file and cleans up after itself.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            interval (float): The time between checkpoints (0 checkpoints
                after every galaxy, 3600 only at the end of the run).
        """
        # Run with and without checkpointing, the files should match
        expected = run_pipeline("expected.hdf5")
        checkpointed = run_pipeline("ckpt.hdf5", checkpoint_interval=interval)
        self._assert_files_match(expected, checkpointed)

        # The segments and checkpoints are removed once the file is written
        assert self._run_files(tmp_path, "ckpt.hdf5") == []

    def test_checkpoint_contents(self, run_pipeline, tmp_path):
        """The final checkpoint records the complete run before writing.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the run writes to.
        """

        def check(pipeline):
            """Check the checkpoint left between run and write.

            Args:
                pipeline (Pipeline): The pipeline that has just run.
            """
            with h5py.File(tmp_path / "ckpt.ckpt.hdf5") as hdf:
                # The run is complete, with every galaxy in a segment that
                # is still on disk
                assert hdf.attrs["status"] == "complete"
                assert hdf.attrs["n_done"] == self.NGAL
                assert hdf.attrs["rng_seed"] == str(pipeline.rng_seed)
                assert hdf["Segments/Rows"][...].sum() == self.NGAL
                for name in hdf["Segments/Files"][...]:
                    assert (tmp_path / name.decode()).exists()

                # It holds what a resumed run needs to carry on
                assert set(hdf["Fingerprint"].attrs) == {"config"}
                assert hdf["Fingerprint/galaxies"].shape == (self.NGAL,)
                assert "avg" in hdf["CosmicSED/Lnu/Stars"]
                assert sum(hdf["OpCounts"].attrs.values()) > 0

            # The previous checkpoint is kept as a fallback
            assert (tmp_path / "ckpt.ckpt.hdf5.prev").exists()

        run_pipeline("ckpt.hdf5", checkpoint_interval=0, before_write=check)

    def test_compaction_bounds_segments(
        self, run_pipeline, tmp_path, monkeypatch
    ):
        """Merging closed segments keeps the number of files bounded.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to lower the segment limit and
                count the segments at each checkpoint.
        """
        from synthesizer.pipeline import checkpoint

        # Merge the segments far sooner than a real run would
        monkeypatch.setattr(checkpoint, "_MAX_SEGMENTS", 2)

        # Count the segments on disk after every checkpoint
        nfiles = []
        original = Pipeline._checkpoint

        def _counting_checkpoint(pipeline, *args, **kwargs):
            """Checkpoint, then count the segments on disk.

            Args:
                pipeline (Pipeline): The pipeline checkpointing.
                *args: The arguments of Pipeline._checkpoint.
                **kwargs: The keyword arguments of Pipeline._checkpoint.
            """
            original(pipeline, *args, **kwargs)
            nfiles.append(
                len(
                    [
                        p
                        for p in self._run_files(tmp_path, "ckpt.hdf5")
                        if ".seg" in p
                    ]
                )
            )

        monkeypatch.setattr(Pipeline, "_checkpoint", _counting_checkpoint)

        # Merging the segments shouldn't change the output
        expected = run_pipeline("expected.hdf5")
        checkpointed = run_pipeline("ckpt.hdf5", checkpoint_interval=0)
        self._assert_files_match(expected, checkpointed)

        # At most the closed segments, those merged away (kept until the
        # next checkpoint) and the open segment (created on first write)
        # (one checkpoint per galaxy, then the final one)
        assert len(nfiles) == self.NGAL + 1
        assert max(nfiles) <= 2 * checkpoint._MAX_SEGMENTS

    def test_invalid_checkpoint_interval(
        self, nebular_emission_model, tmp_path
    ):
        """A negative interval or a missing outpath is rejected.

        Args:
            nebular_emission_model (EmissionModel): The model to run with.
            tmp_path (Path): The directory to point the outpath at.
        """
        # The interval can't be negative
        with pytest.raises(exceptions.InconsistentArguments):
            Pipeline(
                emission_model=nebular_emission_model,
                outpath=tmp_path / "out.hdf5",
                checkpoint_interval=-1,
            )

        # Checkpoints flush the outputs, so they need somewhere to go
        with pytest.raises(exceptions.InconsistentArguments):
            Pipeline(
                emission_model=nebular_emission_model, checkpoint_interval=0
            )

        # We can't resume a run that isn't checkpointing
        with pytest.raises(exceptions.InconsistentArguments):
            Pipeline(
                emission_model=nebular_emission_model,
                outpath=tmp_path / "out.hdf5",
                resume=True,
            )

    NCRASH = 3

    def _crash(self, run_pipeline, monkeypatch):
        """Kill a checkpointed run while unpacking a galaxy.

        The run checkpoints after every galaxy, and is killed once NCRASH
        galaxies are done.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            monkeypatch (MonkeyPatch): Used to make the run fail.
        """
        original = Pipeline._unpack_results
        calls = []

        def _crashing_unpack(pipeline, gal):
            """Unpack a galaxy, failing once NCRASH have been done.

            Args:
                pipeline (Pipeline): The pipeline unpacking the galaxy.
                gal (Galaxy): The galaxy to unpack.

            Raises:
                RuntimeError: Once NCRASH galaxies have been unpacked.
            """
            calls.append(gal)
            if len(calls) > self.NCRASH:
                raise RuntimeError("Simulated crash")
            original(pipeline, gal)

        # Run until the crash, leaving the checkpoint behind
        with monkeypatch.context() as m:
            m.setattr(Pipeline, "_unpack_results", _crashing_unpack)
            with pytest.raises(RuntimeError, match="Simulated crash"):
                run_pipeline("ckpt.hdf5", checkpoint_interval=0)

    def _resume(self, run_pipeline, monkeypatch, **kwargs):
        """Resume the run, returning its file and the galaxies redone.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            monkeypatch (MonkeyPatch): Used to count the galaxies done.
            **kwargs: Any extra arguments for run_pipeline.

        Returns:
            tuple: The path of the output file and the number of galaxies
                the resumed run processed.
        """
        original = Pipeline._unpack_results
        calls = []

        def _counting_unpack(pipeline, gal):
            """Unpack a galaxy, counting it.

            Args:
                pipeline (Pipeline): The pipeline unpacking the galaxy.
                gal (Galaxy): The galaxy to unpack.
            """
            calls.append(gal)
            original(pipeline, gal)

        # Run again from the checkpoint
        with monkeypatch.context() as m:
            m.setattr(Pipeline, "_unpack_results", _counting_unpack)
            path = run_pipeline(
                "ckpt.hdf5", checkpoint_interval=0, resume=True, **kwargs
            )
        return path, len(calls)

    def test_resume_after_crash(self, run_pipeline, tmp_path, monkeypatch):
        """A resumed run only redoes what is left and matches a clean run.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        # Get the reference file, then crash a checkpointed run
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)
        with h5py.File(tmp_path / "ckpt.ckpt.hdf5") as hdf:
            seed = hdf.attrs["rng_seed"]

        # The segment open at the crash may hold anything
        (tmp_path / "ckpt.seg99.hdf5").write_bytes(b"garbage")

        # Resuming only does the galaxies left, and gives the same file
        resumed, nredone = self._resume(run_pipeline, monkeypatch)
        assert nredone == self.NGAL - self.NCRASH
        self._assert_files_match(expected, resumed)

        # The resumed run reused the seed and cleaned up after itself
        with h5py.File(resumed) as hdf:
            assert hdf.attrs["rng_seed"] == seed
        assert self._run_files(tmp_path, "ckpt.hdf5") == []

    def test_resume_after_flush_between_checkpoints(
        self, run_pipeline, tmp_path, monkeypatch
    ):
        """Galaxies flushed since the last checkpoint are redone on resume.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        original = Pipeline._unpack_results
        calls = []

        def _crashing_unpack(pipeline, gal):
            """Unpack a galaxy, checkpointing once and then crashing.

            Args:
                pipeline (Pipeline): The pipeline unpacking the galaxy.
                gal (Galaxy): The galaxy to unpack.

            Raises:
                RuntimeError: Once NCRASH galaxies have been unpacked.
            """
            calls.append(gal)
            if len(calls) > self.NCRASH:
                raise RuntimeError("Simulated crash")

            # Only the first galaxy is followed by a checkpoint
            pipeline._checkpoint_requested = len(calls) == 1
            original(pipeline, gal)

        # Get the reference file, then crash a run which flushes every
        # galaxy but has only checkpointed the first
        expected = run_pipeline("expected.hdf5")
        with monkeypatch.context() as m:
            m.setattr(Pipeline, "_unpack_results", _crashing_unpack)
            with pytest.raises(RuntimeError, match="Simulated crash"):
                run_pipeline(
                    "ckpt.hdf5", checkpoint_interval=3600, flush_ngalaxies=1
                )

        # The galaxies flushed since the checkpoint are in the open segment
        assert (tmp_path / "ckpt.seg1.hdf5").exists()

        # Resuming redoes them (the checkpoint doesn't know about them),
        # and gives the same file
        resumed, nredone = self._resume(
            run_pipeline, monkeypatch, flush_ngalaxies=1
        )
        assert nredone == self.NGAL - 1
        self._assert_files_match(expected, resumed)
        assert self._run_files(tmp_path, "ckpt.hdf5") == []

    def test_resume_without_loading_done_galaxies(
        self, run_pipeline, make_galaxies, monkeypatch
    ):
        """A resumed run can be given only the galaxies still to do.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            make_galaxies (callable): Makes the galaxies to run.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        # Get the reference file, then crash a checkpointed run
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)

        # Resume with only the galaxies the Pipeline says are left
        n_done = []
        resumed, nredone = self._resume(
            run_pipeline,
            monkeypatch,
            galaxies=make_galaxies()[self.NCRASH :],
            before_run=lambda pipeline: n_done.append(
                pipeline.n_galaxies_done
            ),
        )
        assert n_done == [self.NCRASH]
        assert nredone == self.NGAL - self.NCRASH
        self._assert_files_match(expected, resumed)

    def test_resume_remaining_galaxies_from_prev(
        self, run_pipeline, make_galaxies, tmp_path, monkeypatch
    ):
        """The galaxies left are those of the checkpoint we will resume.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            make_galaxies (callable): Makes the galaxies to run.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        # Crash a checkpointed run and lose the newest segment, which only
        # the latest checkpoint references
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)
        with h5py.File(tmp_path / "ckpt.ckpt.hdf5") as hdf:
            newest = hdf["Segments/Files"][-1].decode()
        (tmp_path / newest).unlink()

        # The previous checkpoint is a galaxy behind, so one more galaxy
        # is left to do than the latest checkpoint says
        n_done = []
        resumed, nredone = self._resume(
            run_pipeline,
            monkeypatch,
            galaxies=make_galaxies()[self.NCRASH - 1 :],
            before_run=lambda pipeline: n_done.append(
                pipeline.n_galaxies_done
            ),
        )
        assert n_done == [self.NCRASH - 1]
        assert nredone == self.NGAL - self.NCRASH + 1
        self._assert_files_match(expected, resumed)

    @pytest.mark.parametrize("nskip", [1, 4])
    def test_resume_rejects_wrong_number_of_galaxies(
        self, run_pipeline, make_galaxies, monkeypatch, nskip
    ):
        """Resuming needs every galaxy, or exactly those still to do.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            make_galaxies (callable): Makes the galaxies to run.
            monkeypatch (MonkeyPatch): Used to crash the first run.
            nskip (int): The number of galaxies left out, fewer or more
                than the checkpoint has done.
        """
        # Crash a checkpointed run
        self._crash(run_pipeline, monkeypatch)

        # Leave out the wrong number of galaxies
        with pytest.raises(
            exceptions.InconsistentArguments, match="still to do"
        ):
            run_pipeline(
                "ckpt.hdf5",
                checkpoint_interval=0,
                resume=True,
                galaxies=make_galaxies()[nskip:],
            )

    def test_resume_falls_back_to_prev(
        self, run_pipeline, tmp_path, monkeypatch
    ):
        """A broken checkpoint falls back to the previous one.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        # Crash a checkpointed run and break its latest checkpoint
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)
        (tmp_path / "ckpt.ckpt.hdf5").write_bytes(b"garbage")

        # The previous checkpoint is a galaxy behind, which is redone
        resumed, nredone = self._resume(run_pipeline, monkeypatch)
        assert nredone == self.NGAL - self.NCRASH + 1
        self._assert_files_match(expected, resumed)

    def test_resume_keeps_fallback_segments(
        self, run_pipeline, tmp_path, monkeypatch
    ):
        """Resuming keeps the segments the previous checkpoint needs.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        from synthesizer.pipeline import checkpoint

        # Crash a checkpointed run just after its segments were merged, so
        # the previous checkpoint references segments the latest doesn't
        monkeypatch.setattr(checkpoint, "_MAX_SEGMENTS", self.NCRASH)
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)

        def _crashing_unpack(pipeline, gal):
            """Fail to unpack a galaxy.

            Args:
                pipeline (Pipeline): The pipeline unpacking the galaxy.
                gal (Galaxy): The galaxy to unpack.

            Raises:
                RuntimeError: Always.
            """
            raise RuntimeError("Simulated crash")

        # Resume, crashing again before the next checkpoint is written
        with monkeypatch.context() as m:
            m.setattr(Pipeline, "_unpack_results", _crashing_unpack)
            with pytest.raises(RuntimeError, match="Simulated crash"):
                run_pipeline("ckpt.hdf5", checkpoint_interval=0, resume=True)

        # The previous checkpoint must still be there to fall back on if
        # the latest breaks
        (tmp_path / "ckpt.ckpt.hdf5").write_bytes(b"garbage")
        resumed, nredone = self._resume(run_pipeline, monkeypatch)
        assert nredone == self.NGAL - self.NCRASH + 1
        self._assert_files_match(expected, resumed)

        # Nothing is left behind once the run is written
        assert [p.name for p in tmp_path.glob("ckpt.*")] == ["ckpt.hdf5"]

    def test_resume_warns_about_different_version(
        self, run_pipeline, tmp_path, monkeypatch
    ):
        """Resuming a checkpoint from another version warns but carries on.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash and count the runs.
        """
        # Crash a checkpointed run and make its checkpoint look like
        # another version wrote it
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)
        with h5py.File(tmp_path / "ckpt.ckpt.hdf5", "a") as hdf:
            hdf.attrs["synthesizer_version"] = "0.0.0"

        # The run still picks up where it left off, with a warning
        with pytest.warns(
            RuntimeWarning, match="written by synthesizer 0.0.0"
        ):
            resumed, nredone = self._resume(run_pipeline, monkeypatch)
        assert nredone == self.NGAL - self.NCRASH
        self._assert_files_match(expected, resumed)

    def test_resume_without_checkpoint(self, run_pipeline, tmp_path):
        """Resuming with nothing to resume from starts from scratch.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
        """
        expected = run_pipeline("expected.hdf5")
        resumed = run_pipeline("ckpt.hdf5", checkpoint_interval=0, resume=True)
        self._assert_files_match(expected, resumed)

    def test_no_resume_removes_checkpoint(
        self, run_pipeline, tmp_path, monkeypatch
    ):
        """Not resuming starts again, removing the old checkpoint.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
            monkeypatch (MonkeyPatch): Used to crash the first run.
        """
        # Crash a checkpointed run
        expected = run_pipeline("expected.hdf5")
        self._crash(run_pipeline, monkeypatch)

        # Running again without resume warns and starts from scratch
        with pytest.warns(RuntimeWarning, match="resume=True"):
            fresh = run_pipeline("ckpt.hdf5", checkpoint_interval=0)
        self._assert_files_match(expected, fresh)
        assert self._run_files(tmp_path, "ckpt.hdf5") == []

    @pytest.mark.parametrize(
        "change",
        [
            "count",
            "name",
            "operations",
            "flags",
            "analysis",
            "igm",
            "max_npart",
            "dtype",
            "model",
        ],
    )
    def test_resume_rejects_different_run(
        self, run_pipeline, make_galaxies, monkeypatch, change
    ):
        """A checkpoint can't be resumed by a run with different inputs.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            make_galaxies (callable): Makes the galaxies to run.
            monkeypatch (MonkeyPatch): Used to crash the first run.
            change (str): What differs in the resumed run, the number of
                galaxies ("count"), what is done to them ("operations"),
                what an operation writes ("flags"), the arguments of an
                analysis function ("analysis"), the IGM ("igm"), the
                size galaxies are split into ("max_npart"), the name of a
                galaxy ("name"), the precision of an output ("dtype") or a
                parameter of an emission model ("model").
        """
        from synthesizer.emission_models.attenuation import Madau96

        # Crash a checkpointed run
        self._crash(run_pipeline, monkeypatch)

        # Change the run we resume with
        kwargs = {}
        if change == "count":
            kwargs["galaxies"] = make_galaxies()[:-1]
        elif change == "flags":
            kwargs["before_run"] = lambda pipeline: setattr(
                pipeline, "_write_lnu_spectra", False
            )
        elif change == "name":
            kwargs["galaxies"] = make_galaxies()
            kwargs["galaxies"][0].name = "another galaxy"
        elif change == "dtype":
            kwargs["before_run"] = lambda pipeline: (
                pipeline._out_dtypes.__setitem__("spectra", np.float32)
            )
        elif change == "model":
            kwargs["before_run"] = lambda pipeline: (
                pipeline.emission_model.fixed_parameters.__setitem__(
                    "fesc", 0.5
                )
            )
        elif change == "igm":
            kwargs["before_run"] = lambda pipeline: setattr(
                pipeline, "_igm", Madau96()
            )
        elif change == "max_npart":
            kwargs["max_npart"] = 10
        elif change == "analysis":
            kwargs["before_run"] = lambda pipeline: (
                pipeline._analysis_kwargs.__setitem__(0, {"extra": 1})
            )
        else:
            kwargs["before_run"] = lambda pipeline: pipeline.add_analysis_func(
                lambda gal: 1.0, "Extra"
            )

        # The checkpoint no longer matches the run
        with pytest.raises(
            exceptions.InconsistentArguments, match="Cannot resume"
        ):
            run_pipeline(
                "ckpt.hdf5", checkpoint_interval=0, resume=True, **kwargs
            )

    def test_fingerprint_includes_instrument_settings(self, nircam_filters):
        """Instruments sharing a label but not their settings differ.

        Args:
            nircam_filters (FilterCollection): The instruments' filters.
        """
        from synthesizer.pipeline import checkpoint

        coarse = Instrument("JWST", filters=nircam_filters, resolution=2 * Mpc)
        fine = Instrument("JWST", filters=nircam_filters, resolution=1 * Mpc)
        same = Instrument("JWST", filters=nircam_filters, resolution=1 * Mpc)
        assert checkpoint.fingerprint(fine) == checkpoint.fingerprint(same)
        assert checkpoint.fingerprint(fine) != checkpoint.fingerprint(coarse)

    def test_checkpointing_without_galaxy_outputs(
        self, make_galaxies, nebular_emission_model, tmp_path
    ):
        """A run writing nothing per galaxy can still be checkpointed.

        Args:
            make_galaxies (callable): Makes the galaxies to run.
            nebular_emission_model (EmissionModel): The model to run.
            tmp_path (Path): The directory the runs write to.
        """

        def _run(name, **kwargs):
            """Run a pipeline which only writes a cosmic SED.

            Args:
                name (str): The name of the output file.
                **kwargs: Any extra arguments for the Pipeline.

            Returns:
                Path: The path of the output file.
            """
            pipeline = Pipeline(
                emission_model=copy.deepcopy(nebular_emission_model),
                nthreads=1,
                verbose=0,
                outpath=tmp_path / name,
                **kwargs,
            )
            pipeline.add_galaxies(make_galaxies())
            pipeline.get_spectra(write=False)
            pipeline.get_cosmic_sed(label="avg", average=True)
            pipeline.run()
            pipeline.write()
            return tmp_path / name

        # The segments hold no datasets, but the files should still match
        expected = _run("expected.hdf5")
        checkpointed = _run("ckpt.hdf5", checkpoint_interval=0)
        self._assert_files_match(expected, checkpointed)
        assert self._run_files(tmp_path, "ckpt.hdf5") == []

    def test_resume_with_no_galaxies_left(self, run_pipeline, tmp_path):
        """A run killed while writing is finished off by resuming it.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the runs write to.
        """

        def _crash(pipeline):
            """Fail before anything is written to the output file.

            Args:
                pipeline (Pipeline): The pipeline about to write.

            Raises:
                RuntimeError: Always.
            """
            raise RuntimeError("Simulated crash")

        # Get the reference file, then crash a run once every galaxy is done
        expected = run_pipeline("expected.hdf5")
        with pytest.raises(RuntimeError, match="Simulated crash"):
            run_pipeline(
                "ckpt.hdf5", checkpoint_interval=3600, before_write=_crash
            )

        # Resuming has no galaxies to do, but still writes everything
        # (including the line wavelengths the galaxies set)
        resumed = run_pipeline(
            "ckpt.hdf5", checkpoint_interval=3600, resume=True
        )
        self._assert_files_match(expected, resumed)
        assert self._run_files(tmp_path, "ckpt.hdf5") == []

    def test_resume_shares_seed_between_ranks(
        self, nebular_emission_model, tmp_path
    ):
        """A rank without a checkpoint takes the seed another restored.

        Args:
            nebular_emission_model (EmissionModel): The model to run.
            tmp_path (Path): The directory the run writes to.
        """
        pipeline = Pipeline(
            emission_model=nebular_emission_model,
            verbose=0,
            outpath=tmp_path / "out.hdf5",
            checkpoint_interval=0,
            resume=True,
            rng_seed=1,
        )

        # Pretend another rank restored a checkpoint with a different seed
        # (the allgathers share the galaxy counts, the errors and the seeds)
        pipeline.using_mpi = True
        pipeline.comm = MagicMock()
        pipeline.comm.allgather.side_effect = [
            [0, 0],
            [False, False],
            [None, 42],
        ]

        # We have no checkpoint, but must carry on with their seed
        assert pipeline._load_checkpoint() == 0
        assert pipeline.rng_seed == 42

    def test_signal_requests_checkpoint(self, run_pipeline, tmp_path):
        """The checkpoint signal checkpoints after the current galaxy.

        Args:
            run_pipeline (callable): Runs the pipeline, returning its file.
            tmp_path (Path): The directory the run writes to.
        """
        calls = []

        def _signal(gal):
            """Send the checkpoint signal while on the second galaxy.

            Args:
                gal (Galaxy): The galaxy being analysed.

            Returns:
                float: A dummy analysis result.
            """
            calls.append(gal)
            if len(calls) == 2:
                os.kill(os.getpid(), signal.SIGUSR1)
            return 1.0

        def check(pipeline):
            """Check the checkpoint the signal asked for.

            Args:
                pipeline (Pipeline): The pipeline that has just run.
            """
            # The signalled checkpoint is the one before the final one
            with h5py.File(tmp_path / "ckpt.ckpt.hdf5.prev") as hdf:
                assert hdf.attrs["n_done"] == 2
                assert hdf.attrs["status"] == "running"

        # Run with an interval too long to checkpoint without the signal
        previous = signal.getsignal(signal.SIGUSR1)
        run_pipeline(
            "ckpt.hdf5",
            checkpoint_interval=3600,
            before_run=lambda p: p.add_analysis_func(_signal, "Signal"),
            before_write=check,
        )

        # The handler we found is back in place
        assert signal.getsignal(signal.SIGUSR1) is previous


def test_empty_placeholder_replaced_by_nonempty_batch(tmp_path):
    """An empty dataset with unknown trailing shape can be replaced."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Set up a writer as the Pipeline would have it
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "placeholder.hdf5")
    io.segment_filepath = None
    io.rows_written = 0

    # An earlier empty batch left a placeholder without the trailing shape
    with h5py.File(io.filepath, "w") as hdf:
        hdf.create_dataset("Galaxies/Product", shape=(0,))

    # Writing real rows should replace it rather than fail on the shape
    io.write_dataset(np.ones((2, 3)), "Galaxies/Product")
    with h5py.File(io.filepath) as hdf:
        assert hdf["Galaxies/Product"].shape == (2, 3)


def test_sparse_product_rows_follow_galaxy_order():
    """A product first seen on a later galaxy keeps its original row."""
    from synthesizer.pipeline.pipeline_io import PipelineIOBuffers

    buffers = PipelineIOBuffers()

    # Hold three galaxies where only the second produces the spectra
    for lnu in (None, np.array([2.0]), None):
        if lnu is not None:
            buffers.append_output(lnu, "lnu_spectra", "Galaxy", "nebular")
        buffers.end_galaxy()

    # The spectra should sit in the second row, with the others zero padded
    np.testing.assert_array_equal(
        buffers.lnu_spectra["Galaxy"]["nebular"], [[0.0], [2.0], [0.0]]
    )
    assert buffers.ngalaxies == 3

    # After a flush empties the buffers, a galaxy without the spectra still
    # gets a padded row since we now know the product exists
    buffers.clear()
    buffers.end_galaxy()
    np.testing.assert_array_equal(
        buffers.lnu_spectra["Galaxy"]["nebular"], [[0.0]]
    )


def test_black_hole_fnu_spectra_written_beneath_spectra():
    """Black hole flux densities are written with the other spectra."""
    from synthesizer.pipeline.pipeline_io import PipelineIO, PipelineIOBuffers

    # Hold a galaxy with black hole flux densities
    buffers = PipelineIOBuffers()
    buffers.append_output(np.ones(2), "fnu_spectra", "BlackHole", "agn")
    buffers.end_galaxy()

    # Set up a serial writer which records where each output is written
    # rather than writing a file
    paths = []
    io = PipelineIO(buffers)
    io.write_data = lambda data, path: paths.append(path)
    io.write_galaxy_outputs({"fnu_spectra"})

    assert "Galaxies/BlackHoles/Spectra/SpectralFluxDensities" in paths
    assert not any("Photometry" in path for path in paths)


def test_spectroscopy_unpacked_from_matching_frame():
    """Each spectroscopy output is taken from its own frame's store."""
    from types import SimpleNamespace

    from synthesizer.pipeline.pipeline_io import PipelineIOBuffers

    # A galaxy holding different spectroscopy in each frame
    galaxy = SimpleNamespace(
        stars=None,
        black_holes=None,
        spectroscopy_lnu={
            "spec": {"total": SimpleNamespace(lnu=np.array([1.0]))}
        },
        spectroscopy_fnu={
            "spec": {"total": SimpleNamespace(fnu=np.array([2.0]))}
        },
    )

    # Unpack both outputs
    buffers = PipelineIOBuffers()
    buffers.unpack(galaxy, {"spectroscopy_lnu", "spectroscopy_fnu"})

    # Each output holds its own frame's spectrum
    np.testing.assert_array_equal(
        buffers.spectroscopy_lnu["Galaxy"]["spec"]["total"], [[1.0]]
    )
    np.testing.assert_array_equal(
        buffers.spectroscopy_fnu["Galaxy"]["spec"]["total"], [[2.0]]
    )


def test_late_product_backfills_flushed_rows(tmp_path):
    """A product first written after a flush includes earlier galaxy rows."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Set up a serial writer which has already flushed two galaxies
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "late.hdf5")
    io.segment_filepath = None
    io.is_parallel = io.is_collective = False
    io.verbose, io._start_time = 0, time.perf_counter()
    io.rows_written = 2

    # Write a product for the third galaxy only, which should be preceded
    # by empty rows for the flushed galaxies
    io.write_data(np.array([[3.0]]), "Galaxies/Product")
    with h5py.File(io.filepath) as hdf:
        np.testing.assert_array_equal(hdf["Galaxies/Product"], [[0], [0], [3]])


def test_retried_batch_overwrites_appended_rows(tmp_path):
    """Retrying a batch that failed partway doesn't duplicate its rows."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Set up a serial writer which has already flushed two galaxies
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "retried.hdf5")
    io.segment_filepath = None
    io.is_parallel = io.is_collective = False
    io.verbose, io._start_time = 0, time.perf_counter()
    io.rows_written = 0
    io.write_data(np.array([[1.0], [2.0]]), "Galaxies/Product")
    io.rows_written = 2

    # Write the next batch twice, as if the batch failed on a later dataset
    # (so the rows written were never counted) and was then retried
    for _ in range(2):
        io.write_data(np.array([[3.0]]), "Galaxies/Product")
    with h5py.File(io.filepath) as hdf:
        np.testing.assert_array_equal(hdf["Galaxies/Product"], [[1], [2], [3]])


def test_sfh_with_units_is_converted_in_place(nebular_emission_model):
    """An SFH carrying other units is converted in place, not relabelled."""
    from unyt import Msun, kg

    from synthesizer.units import Units

    # A stand-in parametric galaxy whose stars hold an SFH in kg
    log10ages = np.linspace(6.0, 10.0, 3)
    stars = SimpleNamespace(
        log10ages=log10ages, sfh=(np.ones(3) * Msun).to(kg)
    )
    galaxy = SimpleNamespace(stars=stars)

    # Get the SFH on the ages the stars already hold it on
    pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
    pipeline.get_sfh(log10ages)
    sfh = pipeline._get_sfh(galaxy)

    # It should be in the internal mass units, as should the stars' own SFH
    # since the conversion is done in place rather than on a copy
    assert sfh.units == stars.sfh.units == Units().mass
    np.testing.assert_allclose(sfh.to_value(Msun), 1.0)
    np.testing.assert_allclose(stars.sfh.to_value(Msun), 1.0)


def test_flushed_strings_can_grow(tmp_path):
    """Later flushes may hold longer strings than earlier ones."""
    from synthesizer.pipeline.pipeline_io import PipelineIO

    # Set up a serial writer as the Pipeline would have it
    io = PipelineIO.__new__(PipelineIO)
    io.filepath = str(tmp_path / "strings.hdf5")
    io.segment_filepath = None
    io.is_parallel = io.is_collective = False
    io.verbose, io._start_time = 0, time.perf_counter()
    io.rows_written = 0

    # Write a first batch, then a second with a longer string
    io.write_data(np.array(["ab", "cd"]), "Galaxies/Name")
    io.rows_written = 2
    io.write_data(np.array(["abcde"]), "Galaxies/Name")

    # Every string should be stored in full
    with h5py.File(io.filepath) as hdf:
        assert list(hdf["Galaxies/Name"].asstr()) == ["ab", "cd", "abcde"]


def test_buffer_outputs_cover_every_container():
    """Every output container is counted towards the results memory."""
    import dataclasses

    from synthesizer.pipeline.pipeline_io import PipelineIOBuffers

    # Everything held on the buffers other than the flushing state and
    # the cosmic SED counts should be an output
    bookkeeping = {
        "flush_ngalaxies",
        "flush_memory",
        "checkpointing",
        "ngalaxies",
        "nbytes",
        "cosmic_lnu_counts",
        "cosmic_fnu_counts",
    }
    containers = {
        f.name
        for f in dataclasses.fields(PipelineIOBuffers)
        if not f.name.startswith("_") and f.name not in bookkeeping
    }
    assert set(PipelineIOBuffers.OUTPUT_NAMES) == containers

    # Every per-galaxy output should say where it's unpacked from (other
    # than the observed line wavelengths, which unpack handles itself)
    assert set(PipelineIOBuffers.GALAXY_SOURCES) == (
        set(PipelineIOBuffers.GALAXY_OUTPUTS) - {"line_obs_lams"}
    )

    # The property should return the current containers, even once
    # they've been replaced
    buffers = PipelineIOBuffers()
    buffers.line_ids = ["H 1 4861.32A"]
    assert buffers.line_ids in buffers.outputs


class TestPipelineSeededNoise:
    """The Pipeline's noise is reproducible from its rng_seed."""

    @pytest.fixture
    def run_noisy_pipeline(
        self,
        random_particle_galaxy,
        nebular_emission_model,
        nircam_filters,
        kernel,
        tmp_path,
    ):
        """Return a function running a pipeline with noisy images.

        Args:
            random_particle_galaxy (Galaxy): The galaxy to run (copied).
            nebular_emission_model (EmissionModel): The model to run with.
            nircam_filters (FilterCollection): The filters to image in.
            kernel (np.ndarray): The smoothing kernel for the images.
            tmp_path (Path): The directory to write the outputs to.

        Returns:
            callable: The function running the pipeline.
        """
        # An imaging instrument with noise defined by a depth and SNR
        instrument = Instrument(
            "NoisyJWST",
            filters=nircam_filters,
            resolution=1 * Mpc,
            depth={
                f: 1e27 * erg / s / Hz for f in nircam_filters.filter_codes
            },
            snrs={f: 5.0 for f in nircam_filters.filter_codes},
        )

        def _run(name, **kwargs):
            """Run a pipeline making noisy images of two galaxies.

            Args:
                name (str): The name of the output file.
                **kwargs: Any extra arguments for the Pipeline.

            Returns:
                tuple: The noise image datasets keyed by their path in the
                    output file, and the base seed the Pipeline used.
            """
            # Set up the pipeline with a per particle model for the images
            model = copy.deepcopy(nebular_emission_model)
            model.set_per_particle(True)
            pipeline = Pipeline(
                emission_model=model,
                nthreads=1,
                verbose=0,
                outpath=tmp_path / name,
                **kwargs,
            )

            # Two copies of the same galaxy, so only the seed sets their
            # noise apart
            pipeline.add_galaxies(
                [copy.deepcopy(random_particle_galaxy) for _ in range(2)]
            )

            # Ask for noisy images, then run and write them out
            pipeline.get_spectra()
            pipeline.get_photometry_luminosities(instrument)
            pipeline.get_images_luminosity(
                instrument, fov=100 * Mpc, kernel=kernel
            )
            pipeline.run()
            pipeline.write()

            # Read back only the noise images
            return {
                key: data
                for key, (data, _) in _read_hdf5_datasets(
                    tmp_path / name
                ).items()
                if "NoiseImages" in key
            }, pipeline.rng_seed

        return _run

    def test_same_seed_same_noise(self, run_noisy_pipeline):
        """Two runs with the same seed give identical noisy images.

        Args:
            run_noisy_pipeline (callable): Runs a pipeline with noise.
        """
        # Run twice with the same seed
        first, seed = run_noisy_pipeline("first.hdf5", rng_seed=42)
        second, _ = run_noisy_pipeline("second.hdf5", rng_seed=42)

        # The seed we gave is the one used and the noise is identical
        assert seed == 42
        assert len(first) > 0
        for key, data in first.items():
            np.testing.assert_array_equal(second[key], data, err_msg=key)

        # Each galaxy (row) gets its own realisation
        data = next(iter(first.values()))
        assert not np.array_equal(data[0], data[1])

    def test_different_seed_different_noise(self, run_noisy_pipeline):
        """A different seed gives different noise.

        Args:
            run_noisy_pipeline (callable): Runs a pipeline with noise.
        """
        # Run twice with different seeds
        first, _ = run_noisy_pipeline("first.hdf5", rng_seed=42)
        second, _ = run_noisy_pipeline("second.hdf5", rng_seed=43)

        # Every noise image should differ
        for key, data in first.items():
            assert not np.array_equal(second[key], data), key

    def test_same_seed_same_spectroscopy_and_cube_noise(
        self,
        random_particle_galaxy,
        nebular_emission_model,
    ):
        """Two runs with the same seed give identical noisy spectra and cubes.

        Args:
            random_particle_galaxy (Galaxy): The galaxy to run (copied).
            nebular_emission_model (EmissionModel): The model to run with.
        """
        # Run twice with the same seed and a noisy spectrometer and IFU
        lam = np.linspace(4000.0, 8000.0, 20) * angstrom
        results = []
        for _ in range(2):
            spectrometer = SpectroscopicInstrument(
                "spec",
                lam=lam,
                depth=1e27 * erg / s / Hz,
                snrs=5.0,
            )
            ifu = IntegratedFieldUnit(
                label="ifu",
                lam=lam,
                resolution=1 * kpc,
                depth=1e27 * erg / s / Hz,
                snrs=5.0,
            )
            model = copy.deepcopy(nebular_emission_model)
            model.set_per_particle(True)
            pipeline = Pipeline(
                emission_model=model,
                nthreads=1,
                verbose=0,
                rng_seed=42,
            )
            pipeline.add_galaxies([copy.deepcopy(random_particle_galaxy)])
            pipeline.get_spectra()
            pipeline.get_spectroscopy_lnu(spectrometer, labels="nebular")
            pipeline.get_data_cubes_lnu(
                ifu, fov=10 * kpc, cube_type="hist", labels="nebular"
            )
            pipeline.run()
            results.append(
                (
                    pipeline.io_buffers.spectroscopy_lnu["Stars"]["spec"],
                    pipeline.io_buffers.processed_lnu_data_cubes["Stars"][
                        "ifu"
                    ],
                )
            )

        # The noise is identical in both the spectroscopy and the cubes
        for first, second in zip(*results):
            assert len(first) > 0
            for label, data in first.items():
                np.testing.assert_array_equal(
                    second[label], data, err_msg=label
                )

    def test_drawn_seed_is_written(self, run_noisy_pipeline, tmp_path):
        """Without a seed one is drawn and written to the output file.

        Args:
            run_noisy_pipeline (callable): Runs a pipeline with noise.
            tmp_path (Path): The directory the outputs were written to.
        """
        # Run without a seed, the one drawn should be in the file
        _, seed = run_noisy_pipeline("out.hdf5")
        with h5py.File(tmp_path / "out.hdf5") as hdf:
            assert int(hdf.attrs["rng_seed"]) == seed

    def test_owners_and_labels_get_their_own_seeds(self, nircam_instrument):
        """Galaxy and component noise, and each label, are independent.

        Args:
            nircam_instrument (Instrument): The instrument to seed for.
        """
        from synthesizer.imaging.postprocess import _derive_noise_seed

        # Derive a seed for each pairing of two owners and two labels
        stars = SimpleNamespace(component_type="Stars")
        galaxy = SimpleNamespace()
        seeds = {
            _derive_noise_seed(42, owner, nircam_instrument, label)
            for owner in (stars, galaxy)
            for label in ("nebular", "transmitted")
        }

        # Each pairing gets its own seed, and no base seed means no seed
        assert len(seeds) == 4
        assert _derive_noise_seed(None, stars, nircam_instrument, "a") is None


@pytest.mark.parametrize(
    "method, buffer",
    [
        ("get_photometry_luminosities", "luminosities"),
        ("get_photometry_fluxes", "fluxes"),
    ],
)
def test_photometry_of_second_instrument_keeps_the_first(
    pipeline_with_galaxies,
    uvj_instrument,
    nircam_instrument_no_psf,
    method,
    buffer,
):
    """Instruments passed over several calls all get their photometry.

    Args:
        pipeline_with_galaxies (Pipeline): A Pipeline holding galaxies.
        uvj_instrument (Instrument): The first instrument requested.
        nircam_instrument_no_psf (Instrument): The second instrument
            requested.
        method (str): The Pipeline method signalling the photometry.
        buffer (str): The Pipeline buffer holding the photometry.
    """
    # Request the photometry of each instrument in its own call
    kwargs = {"cosmo": cosmo} if buffer == "fluxes" else {}
    getattr(pipeline_with_galaxies, method)(uvj_instrument, **kwargs)
    getattr(pipeline_with_galaxies, method)(nircam_instrument_no_psf, **kwargs)
    pipeline_with_galaxies.run()

    # Every model should have the filters of both instruments
    expected = set(uvj_instrument.filters.filter_codes) | set(
        nircam_instrument_no_psf.filters.filter_codes
    )
    photometry = getattr(pipeline_with_galaxies.io_buffers, buffer)["Stars"]
    assert len(photometry) > 0
    for label in photometry:
        codes = {
            path.split("/", 1)[1]
            for path in discover_dict_structure(photometry)
            if path.startswith(f"{label}/")
        }
        assert codes == expected


def test_second_sfh_and_sfzh_call_keeps_first_axes(
    nebular_emission_model, test_grid
):
    """The axes written are those the SFH and SFZH are computed on.

    Args:
        nebular_emission_model (EmissionModel): The model for the Pipeline.
        test_grid (Grid): The grid whose axes we request.
    """
    # Signal the SFH and SFZH twice, on different axes each time
    ages = test_grid.log10ages
    metals = test_grid.metallicities
    pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
    pipeline.get_sfh(log10ages=ages)
    pipeline.get_sfh(log10ages=ages[1:-1])
    pipeline.get_sfzh(log10ages=ages, metallicities=metals)
    pipeline.get_sfzh(log10ages=ages[1:-1], metallicities=metals[1:-1])

    # The first call wins, so its axes are the ones we should write
    assert pipeline.io_buffers.sfh_log10ages is ages
    assert pipeline.io_buffers.sfzh_log10ages is ages
    np.testing.assert_array_equal(
        pipeline.io_buffers.sfzh_metallicities, metals
    )


@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("get_observed_spectra", {}),
        ("get_observed_lines", {"line_ids": ["H 1 6562.80A"]}),
    ],
)
def test_second_cosmology_is_filled_in_or_refused(
    nebular_emission_model, method, kwargs
):
    """A missing cosmology is taken from a later call, another is an error.

    Args:
        nebular_emission_model (EmissionModel): The model for the Pipeline.
        method (str): The Pipeline method taking the cosmology.
        kwargs (dict): Any other arguments the method needs.
    """
    from astropy.cosmology import WMAP9

    # Signal the operation without a cosmology, as a method needing it
    # first does when it isn't given one
    pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
    getattr(pipeline, method)(cosmo=None, **kwargs)

    # A later call should fill the cosmology in
    getattr(pipeline, method)(cosmo=cosmo, **kwargs)
    op_kwargs = pipeline._operation_kwargs.get_unique_kwargs(method)
    assert op_kwargs["cosmo"] is cosmo

    # The same cosmology is fine but a different one isn't
    getattr(pipeline, method)(cosmo=cosmo, **kwargs)
    with pytest.raises(exceptions.InconsistentArguments):
        getattr(pipeline, method)(cosmo=WMAP9, **kwargs)


def test_igm_class_is_instantiated(nebular_emission_model):
    """An IGM passed as a class can be fingerprinted for checkpointing.

    Args:
        nebular_emission_model (EmissionModel): The model for the Pipeline.
    """
    from synthesizer.emission_models.attenuation import Inoue14

    # Pass the IGM as a class
    pipeline = Pipeline(emission_model=nebular_emission_model, verbose=0)
    pipeline.get_observed_spectra(cosmo=cosmo, igm=Inoue14)

    # We should hold an instance, which matches the class or an instance
    assert isinstance(pipeline._igm, Inoue14)
    pipeline._set_igm(Inoue14)
    pipeline._set_igm(Inoue14())

    # And the checkpoint fingerprints can describe it
    assert "config" in pipeline._get_fingerprints()
