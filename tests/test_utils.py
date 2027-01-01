"""A test suite for the utils module."""

import numpy as np
import pytest
import unyt


class TestPluralization:
    """Test suite for pluralize and depluralize functions."""

    def test_pluralize_gas(self):
        """Test pluralize with 'gas' (ends in s but is singular)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("gas") == "gases"

    def test_pluralize_blackhole(self):
        """Test pluralize with 'blackhole' (codebase component)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("blackhole") == "blackholes"

    def test_depluralize_blackholes(self):
        """Test depluralize with 'blackholes' (codebase component)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("blackholes") == "blackhole"

    def test_pluralize_star(self):
        """Test pluralize with 'star' (codebase component)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("star") == "stars"

    def test_depluralize_stars(self):
        """Test depluralize with 'stars' (codebase component)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("stars") == "star"

    def test_depluralize_ages(self):
        """Test depluralize with 'ages'."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("ages") == "age"

    def test_depluralize_mass(self):
        """Test depluralize with 'mass' (should not depluralize)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("mass") == "mass"

    def test_depluralize_gas(self):
        """Test depluralize with 'gas' (should not depluralize)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("gas") == "gas"

    def test_pluralize_mass(self):
        """Test pluralize with 'mass' (common codebase attribute)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("mass") == "masses"

    def test_depluralize_masses(self):
        """Test depluralize with 'masses' (common codebase attribute)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("masses") == "mass"

    def test_pluralize_axis(self):
        """Test pluralize with 'axis' (common grid attribute)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("axis") == "axes"

    def test_depluralize_axes(self):
        """Test depluralize with 'axes' (common grid attribute)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("axes") == "axis"

    def test_pluralize_age(self):
        """Test pluralize with 'age' (common attribute)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("age") == "ages"

    def test_depluralize_ages_real(self):
        """Test depluralize ages (common attribute check)."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("ages") == "age"

    def test_pluralize_metallicity(self):
        """Test pluralize with 'metallicity' (common codebase attribute)."""
        from synthesizer.utils.util_funcs import pluralize

        assert pluralize("metallicity") == "metallicities"

    def test_depluralize_metallicities(self):
        """Test depluralize with 'metallicities'."""
        from synthesizer.utils.util_funcs import depluralize

        assert depluralize("metallicities") == "metallicity"


class TestCombineArrays:
    """Tests for combining arrays of particle properties."""

    def test_combines_arrays_with_different_units(self):
        """Compatible but different units are combined in the first's units.

        e.g. ages in yr (the grid's units) and Myr (a customised internal
        time unit) must be converted before concatenating.
        """
        from synthesizer.utils.util_funcs import combine_arrays

        arr1 = unyt.unyt_array([1.0e6, 2.0e6], "yr")
        arr2 = unyt.unyt_array([3.0, 4.0], "Myr")

        combined = combine_arrays(arr1, arr2)

        assert combined.units == arr1.units
        np.testing.assert_allclose(combined.value, [1e6, 2e6, 3e6, 4e6])

        # The input arrays are left untouched
        assert arr2.units == unyt.Myr
        np.testing.assert_allclose(arr2.value, [3.0, 4.0])


class TestPrecisionConfig:
    """Test suite for the global output precision configuration."""

    def test_default_is_float64(self):
        """The out-of-the-box default output dtype should be float64."""
        from synthesizer.utils.precision import (
            get_default_out_dtype,
            resolve_out_dtype,
        )

        assert get_default_out_dtype() == np.dtype(np.float64)
        assert resolve_out_dtype(None) == np.dtype(np.float64)

    def test_explicit_dtype_overrides_default(self):
        """An explicit out_dtype should win over the global default."""
        from synthesizer.utils.precision import resolve_out_dtype

        assert resolve_out_dtype(np.float32) == np.dtype(np.float32)

    def test_set_default_out_dtype(self):
        """Changing the global default should flow through resolution."""
        from synthesizer.utils.precision import (
            resolve_out_dtype,
            set_default_out_dtype,
        )

        set_default_out_dtype(np.float32)
        try:
            assert resolve_out_dtype(None) == np.dtype(np.float32)
        finally:
            set_default_out_dtype(np.float64)

    def test_invalid_dtype_raises(self):
        """Non-float32/float64 dtypes should be rejected."""
        from synthesizer.utils.precision import (
            resolve_out_dtype,
            set_default_out_dtype,
        )

        with pytest.raises(ValueError):
            set_default_out_dtype(np.int32)
        with pytest.raises(ValueError):
            resolve_out_dtype(np.float16)

    def test_global_default_controls_integration_output(self):
        """Integration outputs should follow the global default dtype."""
        from synthesizer.utils.integrate import integrate_last_axis
        from synthesizer.utils.precision import set_default_out_dtype

        xs = np.linspace(0.0, 1.0, 32)
        ys = np.ones((4, 32))

        assert integrate_last_axis(xs, ys).dtype == np.float64

        set_default_out_dtype(np.float32)
        try:
            assert integrate_last_axis(xs, ys).dtype == np.float32
        finally:
            set_default_out_dtype(np.float64)


class TestHDF5AttrValue:
    """Test coercing a value into something an HDF5 attribute can hold."""

    def test_a_number_is_unchanged(self):
        """Test a plain number needs no coercion."""
        from synthesizer.utils.util_funcs import hdf5_attr_value

        assert hdf5_attr_value(0.5) == (0.5, None)
        assert hdf5_attr_value(3) == (3, None)
        assert hdf5_attr_value("powerlaw") == ("powerlaw", None)
        assert hdf5_attr_value(True) == (True, None)

    def test_units_are_returned_separately(self):
        """Test a quantity's units come back rather than being dropped."""
        from synthesizer.utils.util_funcs import hdf5_attr_value

        value, units = hdf5_attr_value(60 * unyt.K)

        assert value == 60.0
        assert not hasattr(value, "units")
        assert units == "K"

    def test_a_converted_quantity_reports_its_own_units(self):
        """Test the units returned are the ones the value is in."""
        from synthesizer.utils.util_funcs import hdf5_attr_value

        value, units = hdf5_attr_value((0.2 * unyt.um).to("angstrom"))

        assert value == 2000.0
        assert units == "Å"

    def test_anything_else_is_described(self):
        """Test an object HDF5 cannot store is stored as its repr."""
        from synthesizer.utils.util_funcs import hdf5_attr_value

        class Thing:
            def __repr__(self):
                return "Thing(a=1)"

        assert hdf5_attr_value(Thing()) == ("Thing(a=1)", None)


class TestGetRotationMatrix:
    """Tests for synthesizer.utils.geometry.get_rotation_matrix."""

    def test_antiparallel_vectors_return_proper_rotation(self):
        """Anti-parallel inputs should return a proper SO(3) rotation."""
        from synthesizer.utils.geometry import get_rotation_matrix

        v = np.array([0.0, 0.0, 1.0])
        u = np.array([0.0, 0.0, -1.0])
        rot = get_rotation_matrix(v, u)

        np.testing.assert_allclose(rot @ v, u, atol=1e-12)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-12)


class TestDictsEqual:
    """Tests for synthesizer.utils.util_funcs.dicts_equal."""

    def test_compares_arrays(self):
        """Dicts of arrays compare by their keys and values."""
        from synthesizer.utils.util_funcs import dicts_equal

        a = {"x": np.arange(3.0), "y": 1.0}
        assert dicts_equal(a, {"x": np.arange(3.0), "y": 1.0})
        assert not dicts_equal(a, {"x": np.arange(3.0) + 1, "y": 1.0})
        assert not dicts_equal(a, {"x": np.arange(3.0)})


class TestGetValuesInUnit:
    """Tests for synthesizer.units.get_values_in_unit."""

    def test_converts_without_changing_the_input(self):
        """Values are converted without touching the original."""
        from synthesizer.units import get_values_in_unit

        lam = unyt.unyt_array([1.0, 2.0], "um")
        np.testing.assert_allclose(
            get_values_in_unit(lam, "angstrom"), [1e4, 2e4]
        )
        assert lam.units == unyt.um

        # No copy without a conversion, and unitless values pass through
        assert np.shares_memory(get_values_in_unit(lam, "um"), lam)
        np.testing.assert_array_equal(
            get_values_in_unit([1.0, 2.0], "um"), [1.0, 2.0]
        )
