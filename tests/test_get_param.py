"""Comprehensive test suite for get_param, cache and ParameterFunction."""

import numpy as np
import pytest
import unyt

from synthesizer import exceptions
from synthesizer.emission_models.parameters import ParameterFunction
from synthesizer.emission_models.utils import (
    cache_model_params,
    get_linear_axis_value,
    get_param,
)


# Mock classes for testing
class MockModel:
    """Mock emission model for testing."""

    def __init__(self, label="test_model"):
        """Initialize mock model with label and fixed_parameters."""
        self.label = label
        self.fixed_parameters = {}


class MockEmission:
    """Mock emission object for testing."""

    def __init__(self):
        """Initialize mock emission with test attribute."""
        self.test_emission_attr = 42.0


class MockEmitter:
    """Mock emitter object for testing."""

    def __init__(self):
        """Initialize mock emitter with test attributes."""
        self.test_emitter_attr = 100.0
        self.ages = np.array([1.0, 2.0, 3.0])
        self.initial_masses = np.array([1e6, 2e6, 3e6])
        self.model_param_cache = {}


class MockObject:
    """Mock additional object for testing."""

    def __init__(self):
        """Initialize mock object with test attribute."""
        self.test_obj_attr = 200.0


class TestGetParamBasics:
    """Test basic functionality of get_param."""

    def test_get_param_from_model_fixed_parameters(self):
        """Test getting parameter from model's fixed_parameters."""
        model = MockModel()
        model.fixed_parameters["test_param"] = 10.0

        result = get_param("test_param", model, None, None)
        assert result == 10.0

    def test_get_param_from_emission(self):
        """Test getting parameter from emission object."""
        model = MockModel()
        emission = MockEmission()

        result = get_param("test_emission_attr", model, emission, None)
        assert result == 42.0

    def test_get_param_from_emitter(self):
        """Test getting parameter from emitter object."""
        model = MockModel()
        emitter = MockEmitter()

        result = get_param("test_emitter_attr", model, None, emitter)
        assert result == 100.0

    def test_get_param_from_obj(self):
        """Test getting parameter from additional object."""
        model = MockModel()
        obj = MockObject()

        result = get_param("test_obj_attr", model, None, None, obj=obj)
        assert result == 200.0

    def test_get_param_priority_model_first(self):
        """Test that model fixed_parameters have highest priority."""
        model = MockModel()
        model.fixed_parameters["test_param"] = 10.0
        emission = MockEmission()
        emission.test_param = 20.0
        emitter = MockEmitter()
        emitter.test_param = 30.0

        result = get_param("test_param", model, emission, emitter)
        assert result == 10.0

    def test_get_param_priority_emission_second(self):
        """Test that emission has second priority."""
        model = MockModel()
        emission = MockEmission()
        emission.test_param = 20.0
        emitter = MockEmitter()
        emitter.test_param = 30.0

        result = get_param("test_param", model, emission, emitter)
        assert result == 20.0

    def test_get_param_priority_emitter_third(self):
        """Test that emitter has third priority."""
        model = MockModel()
        emitter = MockEmitter()
        emitter.test_param = 30.0
        obj = MockObject()
        obj.test_param = 40.0

        result = get_param("test_param", model, None, emitter, obj=obj)
        assert result == 30.0

    def test_get_param_priority_obj_last(self):
        """Test that obj has lowest priority."""
        model = MockModel()
        obj = MockObject()
        obj.test_param = 40.0

        result = get_param("test_param", model, None, None, obj=obj)
        assert result == 40.0


class TestGetParamFixedAliases:
    """Test fixed parameters given under an alias of the parameter."""

    def test_singular_alias_overrides_emitter(self):
        """A singular fixed name overrides the emitter's plural attribute."""
        # Fix the singular name while the emitter holds the plural one
        model = MockModel()
        model.fixed_parameters["age"] = 5.0

        # The model's value must win
        assert get_param("ages", model, None, MockEmitter()) == 5.0

    def test_log_aliases(self):
        """A linear fixed name is logged for a log10 parameter."""
        # Fix the linear value and ask for the log10 one
        model = MockModel()
        model.fixed_parameters["age"] = 100.0
        assert get_param("log10ages", model, None, MockEmitter()) == 2.0

        # A log10 name doesn't fix the linear value (its units are unknown)
        model.fixed_parameters = {"log10age": 2.0}
        emitter = MockEmitter()
        assert get_param("ages", model, None, emitter) is emitter.ages

    def test_log_alias_with_units_raises(self):
        """A log10 conversion of a fixed value with units must raise."""
        # Fix a linear value with units and ask for the log10 one
        model = MockModel()
        model.fixed_parameters["ages"] = 100.0 * unyt.yr
        with pytest.raises(exceptions.InconsistentArguments):
            get_param("log10ages", model, None, MockEmitter())

    def test_log_of_string_alias(self):
        """A linear fixed alias is followed and logged for a log10 one."""
        # Fix the linear name to an alias of an attribute on the emitter
        model = MockModel()
        model.fixed_parameters["hydrogen_density"] = "hydrogen_density_blr"
        emitter = MockEmitter()
        emitter.hydrogen_density_blr = 1e4

        # The aliased value must be found and logged
        assert get_param("log10hydrogen_density", model, None, emitter) == 4.0


class TestGetParamDefaults:
    """Test default value handling in get_param."""

    def test_get_param_no_default_raises(self):
        """Test that MissingAttribute is raised when no default."""
        model = MockModel()
        with pytest.raises(exceptions.MissingAttribute):
            get_param("nonexistent_param", model, None, None)

    def test_get_param_with_direct_param(self):
        """Test that parameters found directly don't use default."""
        model = MockModel()
        model.fixed_parameters["test_param"] = 10.0

        result = get_param("test_param", model, None, None, default=999.0)
        assert result == 10.0

    def test_get_param_missing_returns_default(self):
        """Test that a missing parameter returns the default we passed."""
        # Nothing holds this parameter so we should get the default back
        model = MockModel()
        emitter = MockEmitter()
        assert get_param("missing", model, None, emitter, default=7.0) == 7.0

        # None is a valid default too
        assert get_param("missing", model, None, emitter, default=None) is None

        # The default is for the logged parameter, it must not be logged
        # or attached to the emitter
        result = get_param("log10missing", model, None, emitter, default=7.0)
        assert result == 7.0
        assert not hasattr(emitter, "log10missing")


class TestGetParamStringIndirection:
    """Test string value indirection in get_param."""

    def test_get_param_string_indirection(self):
        """Test that string values are looked up recursively."""
        model = MockModel()
        model.fixed_parameters["alias"] = "test_emitter_attr"
        emitter = MockEmitter()

        result = get_param("alias", model, None, emitter)
        assert result == 100.0

    def test_get_param_string_indirection_not_found(self):
        """Test string indirection with nonexistent target."""
        model = MockModel()
        model.fixed_parameters["alias"] = "nonexistent"
        emitter = MockEmitter()

        with pytest.raises(exceptions.MissingAttribute):
            get_param("alias", model, None, emitter)


class TestGetParamParameterFunction:
    """Test ParameterFunction handling in get_param."""

    def test_get_param_with_parameter_function(self):
        """Test that ParameterFunction is called correctly."""

        def compute_value(test_emitter_attr):
            return test_emitter_attr * 2

        model = MockModel()
        func = ParameterFunction(
            compute_value, "computed", ["test_emitter_attr"]
        )
        model.fixed_parameters["computed"] = func
        emitter = MockEmitter()

        result = get_param("computed", model, None, emitter)
        assert result == 200.0

    def test_get_param_parameter_function_with_multiple_args(self):
        """Test ParameterFunction with multiple arguments."""

        def compute_sum(test_emitter_attr, test_emission_attr):
            return test_emitter_attr + test_emission_attr

        model = MockModel()
        func = ParameterFunction(
            compute_sum, "sum", ["test_emitter_attr", "test_emission_attr"]
        )
        model.fixed_parameters["sum"] = func
        emission = MockEmission()
        emitter = MockEmitter()

        result = get_param("sum", model, emission, emitter)
        assert result == 142.0

    def test_get_param_parameter_function_with_fixed_params(self):
        """Test ParameterFunction accessing other fixed_parameters."""

        def compute_scaled(test_emitter_attr, scale):
            return test_emitter_attr * scale

        model = MockModel()
        model.fixed_parameters["scale"] = 3.0
        func = ParameterFunction(
            compute_scaled, "scaled", ["test_emitter_attr", "scale"]
        )
        model.fixed_parameters["scaled"] = func
        emitter = MockEmitter()

        result = get_param("scaled", model, None, emitter)
        assert result == 300.0

    def test_get_param_parameter_function_preserves_dependency_units(self):
        """Test preserve_units flows into ParameterFunction dependencies."""

        def identity(test_unyt):
            return test_unyt

        model = MockModel()
        model.fixed_parameters["test_unyt"] = unyt.unyt_array(
            [1.0, 2.0, 3.0], "Myr"
        )
        model.fixed_parameters["computed"] = ParameterFunction(
            identity, "computed", ["test_unyt"]
        )
        emitter = MockEmitter()

        result = get_param(
            "computed", model, None, emitter, preserve_units=True
        )
        assert hasattr(result, "units")
        assert str(result.units) == "Myr"


class TestGetParamLogged:
    """Test log10 parameter handling in get_param."""

    def test_get_param_log10_from_nonlogged(self):
        """Test that log10 parameter is computed from non-logged version."""
        model = MockModel()
        emitter = MockEmitter()

        result = get_param("log10test_emitter_attr", model, None, emitter)
        assert np.isclose(result, np.log10(100.0))

    def test_get_param_log10_caches_on_emitter(self):
        """Test that log10 value is cached on emitter."""
        model = MockModel()
        emitter = MockEmitter()

        get_param("log10test_emitter_attr", model, None, emitter)
        assert hasattr(emitter, "log10test_emitter_attr")
        assert np.isclose(emitter.log10test_emitter_attr, np.log10(100.0))

    def test_get_param_log10_array(self):
        """Test log10 with array values."""
        model = MockModel()
        emitter = MockEmitter()

        result = get_param("log10ages", model, None, emitter)
        expected = np.log10(np.array([1.0, 2.0, 3.0]))
        assert np.allclose(result, expected)


class TestGetParamPluralSingular:
    """Test plural/singular parameter name handling."""

    def test_get_param_pluralize(self):
        """Test that singular is pluralized to find parameter."""
        model = MockModel()
        emitter = MockEmitter()

        # Looking for 'age' should find 'ages'
        result = get_param("age", model, None, emitter)
        assert np.array_equal(result, np.array([1.0, 2.0, 3.0]))

    def test_get_param_depluralize(self):
        """Test that plural is depluralized to find parameter."""
        model = MockModel()
        emitter = MockEmitter()
        emitter.mass = 1e6

        # Looking for 'masses' should find 'mass'
        result = get_param("masses", model, None, emitter)
        assert result == 1e6

    def test_get_param_pluralize_with_initial_mass(self):
        """Test pluralization with 'initial_mass' -> 'initial_masses'."""
        model = MockModel()
        emitter = MockEmitter()

        # Looking for 'initial_mass' should find 'initial_masses'
        result = get_param("initial_mass", model, None, emitter)
        assert np.array_equal(result, np.array([1e6, 2e6, 3e6]))

    def test_get_param_no_infinite_pluralize_loop(self):
        """Test that pluralization doesn't create infinite loops."""
        model = MockModel()
        emitter = MockEmitter()

        # This should not cause infinite recursion
        with pytest.raises(exceptions.MissingAttribute):
            get_param("nonexistent", model, None, emitter)


class TestGetParamCaching:
    """Test parameter caching behavior."""

    def test_get_param_caches_value(self):
        """Test that values are cached on emitter."""
        model = MockModel()
        emitter = MockEmitter()
        emitter.test_param = 42.0

        get_param("test_param", model, None, emitter)

        # Check cache was created
        assert "test_model" in emitter.model_param_cache
        assert "test_param" in emitter.model_param_cache["test_model"]
        assert emitter.model_param_cache["test_model"]["test_param"] == 42.0

    def test_get_param_cache_is_passive(self):
        """Test that cache is stored but not used for lookups.

        NOTE: The cache in get_param is passive - it stores values for
        inspection but doesn't use them to speed up lookups.
        """
        model = MockModel()
        emitter = MockEmitter()
        emitter.test_param = 42.0

        # First call caches the value
        result1 = get_param("test_param", model, None, emitter)
        assert result1 == 42.0

        # Modify the attribute
        emitter.test_param = 999.0

        # Second call gets the NEW value (cache not used for lookups)
        result2 = get_param("test_param", model, None, emitter)
        assert result2 == 999.0

    def test_get_param_no_cache_without_model(self):
        """Test that values aren't cached without model."""
        emitter = MockEmitter()
        emitter.test_param = 42.0

        get_param("test_param", None, None, emitter)

        # Cache should not be created
        assert len(emitter.model_param_cache) == 0

    def test_get_param_no_cache_without_emitter(self):
        """Test that values aren't cached without emitter."""
        model = MockModel()
        model.fixed_parameters["test_param"] = 42.0

        result = get_param("test_param", model, None, None)
        assert result == 42.0


class TestGetParamArrayConversion:
    """Test C-compatible array conversion in get_param."""

    def test_get_param_keeps_list_values(self):
        """Test that lists from fixed_parameters are returned unchanged."""
        model = MockModel()
        model.fixed_parameters["test_list"] = [1.0, 2.0, 3.0]

        result = get_param("test_list", model, None, None)
        assert isinstance(result, list)
        assert result == [1.0, 2.0, 3.0]

    def test_get_param_keeps_float32_array_dtype(self):
        """Test that float32 arrays are returned with their original dtype."""
        model = MockModel()
        model.fixed_parameters["test_array"] = np.array(
            [1.0, 2.0, 3.0], dtype=np.float32
        )

        result = get_param("test_array", model, None, None)
        assert result.dtype == np.float32

    def test_get_param_preserves_unyt_units(self):
        """Test that unyt units are stripped from fixed_parameters."""
        model = MockModel()
        test_val = unyt.unyt_array([1.0, 2.0, 3.0], "Myr")
        model.fixed_parameters["test_unyt"] = test_val

        result = get_param("test_unyt", model, None, None)
        # Units are stripped when converting from fixed_parameters
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64


class TestParameterFunction:
    """Test ParameterFunction class."""

    def test_parameter_function_init(self):
        """Test ParameterFunction initialization."""

        def test_func(arg1, arg2):
            return arg1 + arg2

        param_func = ParameterFunction(test_func, "result", ["arg1", "arg2"])
        assert param_func.func == test_func
        assert param_func.func_args == ["arg1", "arg2"]
        assert param_func.sets == "result"

    def test_parameter_function_init_validates_signature(self):
        """Test that ParameterFunction validates function signature."""

        def test_func(arg1):
            return arg1

        # Should raise because func_args doesn't match function signature
        with pytest.raises(exceptions.InconsistentArguments):
            ParameterFunction(test_func, "test", ["wrong_arg"])

    def test_parameter_function_init_validates_missing_args(self):
        """Test that ParameterFunction validates all args are in func_args."""

        def test_func(arg1, arg2):
            return arg1 + arg2

        # Should raise because arg2 is not in func_args
        with pytest.raises(exceptions.InconsistentArguments):
            ParameterFunction(test_func, "test", ["arg1"])

    def test_parameter_function_call_basic(self):
        """Test calling ParameterFunction with basic arguments."""

        def test_func(arg1, arg2):
            return arg1 * arg2

        param_func = ParameterFunction(test_func, "result", ["arg1", "arg2"])
        model = MockModel()
        model.fixed_parameters["arg1"] = 5.0
        model.fixed_parameters["arg2"] = 3.0
        emitter = MockEmitter()

        result = param_func(model, None, emitter, None)
        assert result == 15.0

    def test_parameter_function_call_from_emitter(self):
        """Test ParameterFunction accessing emitter attributes."""

        def test_func(test_emitter_attr):
            return test_emitter_attr * 2

        param_func = ParameterFunction(
            test_func, "doubled", ["test_emitter_attr"]
        )
        model = MockModel()
        emitter = MockEmitter()

        result = param_func(model, None, emitter, None)
        assert result == 200.0

    def test_parameter_function_call_from_emission(self):
        """Test ParameterFunction accessing emission attributes."""

        def test_func(test_emission_attr):
            return test_emission_attr + 10

        param_func = ParameterFunction(
            test_func, "modified", ["test_emission_attr"]
        )
        model = MockModel()
        emission = MockEmission()
        emitter = MockEmitter()

        result = param_func(model, emission, emitter, None)
        assert result == 52.0

    def test_parameter_function_call_mixed_sources(self):
        """Test ParameterFunction with arguments from multiple sources."""

        def test_func(fixed_val, emitter_val, emission_val):
            return fixed_val + emitter_val + emission_val

        param_func = ParameterFunction(
            test_func, "sum", ["fixed_val", "emitter_val", "emission_val"]
        )
        model = MockModel()
        model.fixed_parameters["fixed_val"] = 10.0
        emission = MockEmission()
        emission.emitter_val = 20.0
        emitter = MockEmitter()
        emitter.emission_val = 30.0

        result = param_func(model, emission, emitter, None)
        assert result == 60.0

    def test_parameter_function_with_obj(self):
        """Test ParameterFunction with obj argument."""

        def test_func(test_obj_attr):
            return test_obj_attr / 2

        param_func = ParameterFunction(test_func, "halved", ["test_obj_attr"])
        model = MockModel()
        # Put the value in model fixed_parameters instead
        model.fixed_parameters["test_obj_attr"] = 200.0
        obj = MockObject()
        emitter = (
            MockEmitter()
        )  # ParameterFunction requires an emitter for caching

        result = param_func(model, None, emitter, obj)
        assert result == 100.0

    def test_parameter_function_missing_argument(self):
        """Test ParameterFunction with missing argument raises error."""

        def test_func(nonexistent_arg):
            return nonexistent_arg

        param_func = ParameterFunction(test_func, "fail", ["nonexistent_arg"])
        model = MockModel()
        emitter = MockEmitter()

        with pytest.raises(exceptions.MissingAttribute):
            param_func(model, None, emitter, None)

    def test_parameter_function_with_arrays(self):
        """Test ParameterFunction with array operations."""

        def test_func(ages):
            return np.mean(ages)

        param_func = ParameterFunction(test_func, "mean_age", ["ages"])
        model = MockModel()
        emitter = MockEmitter()

        result = param_func(model, None, emitter, None)
        assert result == 2.0

    def test_parameter_function_complex_computation(self):
        """Test ParameterFunction with complex computation."""

        def test_func(ages, initial_masses):
            # Compute mass-weighted age
            return np.sum(ages * initial_masses) / np.sum(initial_masses)

        param_func = ParameterFunction(
            test_func, "mass_weighted_age", ["ages", "initial_masses"]
        )
        model = MockModel()
        emitter = MockEmitter()

        result = param_func(model, None, emitter, None)
        expected = np.sum(emitter.ages * emitter.initial_masses) / np.sum(
            emitter.initial_masses
        )
        assert np.isclose(result, expected)

    def test_parameter_function_repr(self):
        """Test ParameterFunction has a nice string representation."""

        def my_test_function(param1, param2):
            return param1 + param2

        param_func = ParameterFunction(
            my_test_function, "result_param", ["param1", "param2"]
        )

        repr_str = repr(param_func)
        assert "ParameterFunction" in repr_str
        assert "my_test_function" in repr_str
        assert "result_param" in repr_str
        assert "param1" in repr_str
        assert "param2" in repr_str


class TestGetParamEdgeCases:
    """Test edge cases and error conditions."""

    def test_get_param_all_none_objects(self):
        """Test get_param with all None objects."""
        with pytest.raises(exceptions.MissingAttribute):
            get_param("test_param", None, None, None)

    def test_get_param_empty_string_parameter(self):
        """Test get_param with empty string."""
        model = MockModel()
        with pytest.raises(exceptions.MissingAttribute):
            get_param("", model, None, None)

    def test_get_param_with_none_value_on_emitter(self):
        """Test get_param raises when attribute is None (not found)."""
        model = MockModel()
        emitter = MockEmitter()
        emitter.none_attr = None

        with pytest.raises(exceptions.MissingAttribute):
            get_param("none_attr", model, None, emitter)

    def test_get_param_preserves_zero_values(self):
        """Test that zero values are preserved, not treated as missing."""
        model = MockModel()
        model.fixed_parameters["zero_val"] = 0.0

        result = get_param("zero_val", model, None, None)
        assert result == 0.0

    def test_get_param_preserves_negative_values(self):
        """Test that negative values work correctly."""
        model = MockModel()
        model.fixed_parameters["neg_val"] = -10.0

        result = get_param("neg_val", model, None, None)
        assert result == -10.0

    def test_get_param_with_special_characters_in_name(self):
        """Test parameter names with underscores and numbers."""
        model = MockModel()
        model.fixed_parameters["test_param_123"] = 42.0

        result = get_param("test_param_123", model, None, None)
        assert result == 42.0


class TestGetParams:
    """Test suite for the get_params helper function."""

    def test_get_params_multiple_parameters(self):
        """Test get_params retrieves multiple parameters at once."""
        from synthesizer.emission_models.utils import get_params

        model = MockModel()
        model.fixed_parameters["param1"] = 10.0
        model.fixed_parameters["param2"] = 20.0
        model.fixed_parameters["param3"] = 30.0

        result = get_params(["param1", "param2", "param3"], model, None, None)

        assert isinstance(result, dict)
        assert result["param1"] == 10.0
        assert result["param2"] == 20.0
        assert result["param3"] == 30.0

    def test_get_params_from_different_sources(self):
        """Test get_params retrieves parameters from different sources."""
        from synthesizer.emission_models.utils import get_params

        model = MockModel()
        model.fixed_parameters["param1"] = 100.0
        emission = MockEmission()
        emitter = MockEmitter()

        result = get_params(
            ["param1", "test_emission_attr", "test_emitter_attr"],
            model,
            emission,
            emitter,
        )

        assert result["param1"] == 100.0
        assert result["test_emission_attr"] == 42.0
        assert result["test_emitter_attr"] == 100.0

    def test_get_params_empty_list(self):
        """Test get_params with empty parameter list."""
        from synthesizer.emission_models.utils import get_params

        model = MockModel()
        result = get_params([], model, None, None)

        assert isinstance(result, dict)
        assert len(result) == 0


class TestCacheModelParams:
    """Test suite for the cache_model_params function."""

    def test_cache_extracting_model(self, test_grid):
        """Test caching parameters for an extracting emission model."""
        from synthesizer.emission_models import IncidentEmission

        # Create an extraction model
        model = IncidentEmission(grid=test_grid, label="incident_extract")
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Verify cache was created
        assert model.label in emitter.model_param_cache
        assert "extract" in emitter.model_param_cache[model.label]
        assert emitter.model_param_cache[model.label]["extract"] == (
            "incident"
        )

    def test_cache_combining_model(self, test_grid):
        """Test caching parameters for a combining emission model."""
        from synthesizer.emission_models import (
            IncidentEmission,
            StellarEmissionModel,
        )

        # Create sub-models
        model1 = IncidentEmission(grid=test_grid, label="incident_a")
        model2 = IncidentEmission(grid=test_grid, label="incident_b")

        # Create a combination model
        model = StellarEmissionModel(
            label="test_combine",
            combine=(model1, model2),
        )
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Verify cache was created
        assert "test_combine" in emitter.model_param_cache
        assert "combine" in emitter.model_param_cache["test_combine"]
        assert emitter.model_param_cache["test_combine"]["combine"] == [
            "incident_a",
            "incident_b",
        ]

    def test_cache_transforming_model_with_repr(self):
        """Test caching transformer repr for a transforming emission model."""
        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.transformers import PowerLaw

        # Create a dust curve
        dust_curve = PowerLaw(slope=-1.0)

        # Create a transformation model
        model = StellarEmissionModel(
            label="test_transform",
            apply_to="intrinsic",
            transformer=dust_curve,
        )
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Verify cache was created
        assert "test_transform" in emitter.model_param_cache
        assert "apply_to" in emitter.model_param_cache["test_transform"]
        assert "transformer" in emitter.model_param_cache["test_transform"]
        assert emitter.model_param_cache["test_transform"]["apply_to"] == (
            "intrinsic"
        )
        # Verify the transformer repr was cached
        assert emitter.model_param_cache["test_transform"]["transformer"] == (
            "PowerLaw(slope=-1.0)"
        )

    def test_cache_generating_model_with_repr(self):
        """Test caching generator repr for a generating emission model."""
        from unyt import K

        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.generators.dust import Blackbody

        # Create a generator
        generator = Blackbody(temperature=100 * K)

        # Create a generation model
        model = StellarEmissionModel(
            label="test_generate",
            generator=generator,
        )
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Verify cache was created
        assert "test_generate" in emitter.model_param_cache
        assert "generator" in emitter.model_param_cache["test_generate"]
        # Verify the generator repr was cached
        assert emitter.model_param_cache["test_generate"]["generator"] == (
            "Blackbody(temperature=100 K)"
        )

    def test_cache_model_with_masks(self, test_grid):
        """Test caching mask parameters for a masked emission model."""
        from synthesizer.emission_models import IncidentEmission

        # Create a model with masks
        model = IncidentEmission(grid=test_grid, label="incident_masked")
        model.add_mask(attr="ages", op=">", thresh=1.0 * unyt.Myr)
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Verify cache was created
        assert model.label in emitter.model_param_cache
        assert "masks" in emitter.model_param_cache[model.label]
        # Verify mask format is correct
        mask_str = emitter.model_param_cache[model.label]["masks"]
        assert "ages" in mask_str
        assert ">" in mask_str
        assert "Myr" in mask_str

    def test_cache_model_with_multiple_masks(self, test_grid):
        """Test caching multiple mask parameters."""
        from synthesizer.emission_models import IncidentEmission

        # Create a model with multiple masks
        model = IncidentEmission(
            grid=test_grid,
            label="incident_multiple_masks",
        )
        model.add_mask(attr="ages", op=">", thresh=1.0 * unyt.Myr)
        model.add_mask(attr="ages", op="<", thresh=5.0 * unyt.Myr)
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Verify cache was created
        assert model.label in emitter.model_param_cache
        assert "masks" in emitter.model_param_cache[model.label]
        # Verify masks are newline-separated
        masks = emitter.model_param_cache[model.label]["masks"]
        assert "\n" in masks
        lines = masks.split("\n")
        assert len(lines) == 2
        assert lines[0].startswith("ages > ")
        assert "Myr" in lines[0]
        assert lines[1].startswith("ages < ")
        assert "Myr" in lines[1]

    def test_cache_no_duplication_of_values(self, test_grid):
        """Test that cache stores references, not copies."""
        from synthesizer.emission_models import IncidentEmission

        # Create an extracting model with a known attribute
        model = IncidentEmission(
            grid=test_grid,
            label="incident_ref_cache",
        )
        emitter = MockEmitter()

        # Cache the parameters
        cache_model_params(model, emitter)

        # Cached value should be the exact same object (no duplication)
        cached_extract = emitter.model_param_cache[model.label]["extract"]
        assert cached_extract is model.extract

    def test_cache_multiple_models_on_same_emitter(self, test_grid):
        """Test caching parameters from multiple models on same emitter."""
        from synthesizer.emission_models import (
            IncidentEmission,
            IntrinsicEmission,
        )

        # Create multiple models
        model1 = IntrinsicEmission(grid=test_grid)
        model2 = IncidentEmission(grid=test_grid)
        emitter = MockEmitter()

        # Cache both models
        cache_model_params(model1, emitter)
        cache_model_params(model2, emitter)

        # Verify both caches exist
        assert model1.label in emitter.model_param_cache
        assert model2.label in emitter.model_param_cache
        assert emitter.model_param_cache[model1.label]["combine"] == [
            "escaped",
            "_intrinsic_reprocessed",
        ]
        assert emitter.model_param_cache[model2.label]["extract"] == "incident"


class TestCacheModelParamsWithDifferentTransformers:
    """Test caching with various transformer types."""

    def test_cache_attenuation_law_transformers(self):
        """Test caching different attenuation law transformer reprs."""
        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.transformers import (
            MWN18,
            Calzetti2000,
            PowerLaw,
        )

        emitter = MockEmitter()

        # Test PowerLaw
        model1 = StellarEmissionModel(
            label="powerlaw",
            apply_to="test",
            transformer=PowerLaw(slope=-0.7),
        )
        cache_model_params(model1, emitter)
        assert emitter.model_param_cache["powerlaw"]["transformer"] == (
            "PowerLaw(slope=-0.7)"
        )

        # Test Calzetti2000
        model2 = StellarEmissionModel(
            label="calzetti",
            apply_to="test",
            transformer=Calzetti2000(),
        )
        cache_model_params(model2, emitter)
        assert (
            "Calzetti2000"
            in emitter.model_param_cache["calzetti"]["transformer"]
        )

        # Test MWN18
        model3 = StellarEmissionModel(
            label="mwn18",
            apply_to="test",
            transformer=MWN18(),
        )
        cache_model_params(model3, emitter)
        assert emitter.model_param_cache["mwn18"]["transformer"] == "MWN18()"

    def test_cache_escape_fraction_transformers(self):
        """Test caching escape fraction transformer reprs."""
        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.transformers import (
            EscapedFraction,
            ProcessedFraction,
        )

        emitter = MockEmitter()

        # Test ProcessedFraction
        model1 = StellarEmissionModel(
            label="processed",
            apply_to="test",
            transformer=ProcessedFraction(fesc_attrs=("fesc",)),
        )
        cache_model_params(model1, emitter)
        assert (
            "ProcessedFraction"
            in emitter.model_param_cache["processed"]["transformer"]
        )

        # Test EscapedFraction
        model2 = StellarEmissionModel(
            label="escaped",
            apply_to="test",
            transformer=EscapedFraction(fesc_attrs=("fesc_ly_alpha",)),
        )
        cache_model_params(model2, emitter)
        assert (
            "EscapedFraction"
            in emitter.model_param_cache["escaped"]["transformer"]
        )

    def test_cache_igm_transformers(self):
        """Test caching IGM transformer reprs."""
        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.transformers import (
            Asada25,
            Inoue14,
            Madau96,
        )

        emitter = MockEmitter()

        # Test Inoue14
        model1 = StellarEmissionModel(
            label="inoue14",
            apply_to="test",
            transformer=Inoue14(scale_tau=1.0),
        )
        cache_model_params(model1, emitter)
        assert emitter.model_param_cache["inoue14"]["transformer"] == (
            "Inoue14(scale_tau=1.0)"
        )

        # Test Madau96
        model2 = StellarEmissionModel(
            label="madau96",
            apply_to="test",
            transformer=Madau96(),
        )
        cache_model_params(model2, emitter)
        assert emitter.model_param_cache["madau96"]["transformer"] == (
            "Madau96()"
        )

        # Test Asada25
        model3 = StellarEmissionModel(
            label="asada25",
            apply_to="test",
            transformer=Asada25(scale_tau=1.0, add_cgm=True),
        )
        cache_model_params(model3, emitter)
        assert "Asada25" in emitter.model_param_cache["asada25"]["transformer"]


class TestStringAliasMaskThreshold:
    """Test string alias support for mask thresholds."""

    def test_add_mask_accepts_string_thresh(self, test_grid):
        """Test that add_mask accepts a string alias as thresh."""
        from synthesizer.emission_models import IncidentEmission

        model = IncidentEmission(grid=test_grid, label="incident_str_thresh")
        # Should not raise — string is a valid thresh alias
        model.add_mask(attr="ages", op=">", thresh="age_thresh_attr")
        assert any(m["thresh"] == "age_thresh_attr" for m in model.masks)

    def test_add_mask_string_thresh_cached_correctly(self, test_grid):
        """Test that string alias thresh is cached as-is in the mask string."""
        from synthesizer.emission_models import IncidentEmission

        model = IncidentEmission(grid=test_grid, label="incident_str_cache")
        model.add_mask(attr="ages", op=">", thresh="age_thresh_attr")
        emitter = MockEmitter()

        cache_model_params(model, emitter)

        assert model.label in emitter.model_param_cache
        mask_str = emitter.model_param_cache[model.label]["masks"]
        assert "ages" in mask_str
        assert ">" in mask_str
        assert "age_thresh_attr" in mask_str

    def test_add_mask_rejects_plain_number_thresh(self, test_grid):
        """Test that add_mask rejects a bare number (no units, not str)."""
        from synthesizer import exceptions
        from synthesizer.emission_models import IncidentEmission

        model = IncidentEmission(grid=test_grid, label="incident_bad_thresh")
        with pytest.raises(exceptions.MissingUnits):
            model.add_mask(attr="ages", op=">", thresh=1.0)

    def test_add_mask_accepts_not_equal(self, test_grid):
        """Test that add_mask accepts "!=" like the constructor does."""
        from synthesizer.emission_models import IncidentEmission

        # The documented "!=" operation should not raise
        model = IncidentEmission(grid=test_grid, label="incident_not_equal")
        model.add_mask(attr="ages", op="!=", thresh=1.0 * unyt.Myr)
        assert model.masks[-1]["op"] == "!="


class TestCacheModelParamsWithDifferentGenerators:
    """Test caching with various generator types."""

    def test_cache_dust_emission_generators(self):
        """Test caching different dust emission generator reprs."""
        from unyt import K, um

        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.generators.dust import (
            Blackbody,
            Greybody,
        )

        emitter = MockEmitter()

        # Test Blackbody
        model1 = StellarEmissionModel(
            label="blackbody",
            generator=Blackbody(temperature=100 * K),
        )
        cache_model_params(model1, emitter)
        assert emitter.model_param_cache["blackbody"]["generator"] == (
            "Blackbody(temperature=100 K)"
        )

        # Test Greybody
        model2 = StellarEmissionModel(
            label="greybody",
            generator=Greybody(
                temperature=50 * K,
                emissivity=1.5,
                optically_thin=True,
                lam_0=100.0 * um,
            ),
        )
        cache_model_params(model2, emitter)
        assert "Greybody" in emitter.model_param_cache["greybody"]["generator"]

    def test_cache_casey12_generator(self):
        """Test caching Casey12 generator repr."""
        from unyt import K, um

        from synthesizer.emission_models import StellarEmissionModel
        from synthesizer.emission_models.generators.dust import Casey12

        emitter = MockEmitter()

        model = StellarEmissionModel(
            label="casey12",
            generator=Casey12(
                temperature=50 * K,
                emissivity=2.0,
                alpha=2.0,
                n_bb=1.0,
                lam_0=200.0 * um,
            ),
        )
        cache_model_params(model, emitter)
        assert "Casey12" in emitter.model_param_cache["casey12"]["generator"]


class TestGetLinearAxisValue:
    """Test getting an emitter's linear value along a grid axis."""

    def test_units_converted_before_logging(self):
        """A value with units is converted to the axis' units."""
        # A density in m**-3 on a cm**-3 axis
        emitter = MockEmitter()
        emitter.hydrogen_density = 1e8 / unyt.m**3
        value = get_linear_axis_value(
            "log10hydrogen_density", "cm**-3", MockModel(), emitter
        )
        np.testing.assert_allclose(value, [100.0])

    def test_linear_value_preferred_over_log10(self):
        """A changed linear value wins over a cached log10 attribute."""
        # The log10 attribute is stale after the linear value changes
        emitter = MockEmitter()
        emitter.ionisation_parameter = 1e-2
        emitter.log10ionisation_parameter = -4.0
        value = get_linear_axis_value(
            "log10ionisation_parameter", "dimensionless", MockModel(), emitter
        )
        np.testing.assert_allclose(value, [1e-2])

    def test_model_log10_value(self):
        """A log10 value fixed on the model is used as given."""
        model = MockModel()
        model.fixed_parameters["log10ionisation_parameter"] = -3.0
        value = get_linear_axis_value(
            "log10ionisation_parameter", "dimensionless", model, MockEmitter()
        )
        np.testing.assert_allclose(value, [1e-3])

    def test_integer_log10_values(self):
        """Integer log10 values (fixed or on the emitter) are made linear."""
        # A negative integer fixed on the model
        model = MockModel()
        model.fixed_parameters["log10ionisation_parameter"] = -3
        value = get_linear_axis_value(
            "log10ionisation_parameter", "dimensionless", model, MockEmitter()
        )
        np.testing.assert_allclose(value, [1e-3])

        # And integers held by the emitter
        emitter = MockEmitter()
        emitter.log10ionisation_parameter = np.array([-3, -2])
        value = get_linear_axis_value(
            "log10ionisation_parameter", "dimensionless", MockModel(), emitter
        )
        np.testing.assert_allclose(value, [1e-3, 1e-2])
