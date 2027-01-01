"""A module for dynamically returning attributes with and without units.

The Units class below acts as a container for the unit system.

The Quantity is a descriptor object which uses the Units class to attach units
to attributes of a class. The Quantity descriptor can be used to attach units
to class attributes.

Example definition:

    class Foo:

        bar = Quantity("spatial")

        def __init__(self, bar):
            self.bar = bar

Example usage:

    foo = Foo(bar)

    bar_with_units = foo.bar
    bar_no_units = foo._bar

"""

import copy
import os
import shutil
from functools import lru_cache, wraps
from inspect import Parameter, signature

import numpy
import yaml
from unyt import (
    Unit,
    dimensionless,
    unyt_array,
    unyt_quantity,
)
from unyt.exceptions import UnitConversionError

from synthesizer import BASE_DIR, exceptions
from synthesizer._version import __version__
from synthesizer.extensions.timers import tic, toc
from synthesizer.synth_warnings import warn

# Define the path to your YAML file
FILE_PATH = os.path.join(BASE_DIR, "default_units.yml")


def _load_and_convert_unit_categories() -> dict:
    """Load the default unit system from a YAML file.

    This loads all the strings stored in the YAML file and converts them into
    unyt Unit objects.

    One thing to note is this process will treat Msun as a first class unit not
    a compound unit in the galactic base system. This is because unyt does not
    support compound units in the base system, but means we don't need to
    worry about converting between the two base systems.

    Returns:
        dict
            A dictionary of unyt Unit objects
    """
    # Load the yaml file
    data: dict
    with open(FILE_PATH, "r") as f:
        data = yaml.safe_load(f)

    # Extract the unit categories dictionary
    unit_categories: dict = data["UnitCategories"]

    # Convert the string units to unyt Unit objects
    converted: dict = {
        key: Unit(value["unit"]) for key, value in unit_categories.items()
    }

    return converted


# Get the default units system (this can be modified by the user).
# NOTE: This module-level variable will be initialized only once on import
UNIT_CATEGORIES = _load_and_convert_unit_categories()


def unit_is_compatible(value, unit):
    """Check if two values have compatible units.

    This function checks that a unyt_quantity or unyt_array or another Unit is
    compatible with a unit, i.e. it has the same dimensions.
    If they are not compatible, it raises an exception.

    This could also be done wrapping a conversion attempt in a try/except
    block but this is more efficient as it avoids the overhead of
    unyt's conversion system.

    I might have missed a method in unyt for this but I couldn't find one.

    Args:
        value (unyt_quantity/unyt_array/Unit):
            The value to check.
        unit (Unit):
            The unit to check against.

    Returns:
        bool
            True if the values have compatible units, False otherwise.
    """
    # Handle the unyt_array/unyt_quantity cases
    if isinstance(value, (unyt_quantity, unyt_array)):
        return value.units.dimensions == unit.dimensions

    # Handle the Unit case
    elif isinstance(value, Unit):
        return value.dimensions == unit.dimensions

    # If we get here then we didn't get two unyt quantities or arrays
    raise exceptions.InconsistentArguments(
        "Can only check values with units for compatibility, "
        f"not {type(value)} and {type(unit)}."
    )


def get_array_quantity_view(values, unit):
    """Wrap a raw ndarray in units without copying data.

    Args:
        values (np.ndarray):
            Raw array buffer to wrap.
        unit (unyt.Unit):
            Unit to attach to ``values``.

    Returns:
        unyt_array:
            Unit-bearing view of ``values``.
    """
    return unyt_array(values, unit, bypass_validation=True)


def get_quantity_unit(obj, attr_name):
    """Get a Quantity descriptor unit without materialising the array.

    Args:
        obj (object):
            Object whose class defines the Quantity descriptor.
        attr_name (str):
            Public descriptor name, e.g. ``"lnu"``.

    Returns:
        unyt.Unit:
            Unit attached to the descriptor.
    """
    for cls in type(obj).__mro__:
        if attr_name in cls.__dict__:
            return cls.__dict__[attr_name].unit

    raise AttributeError(
        f"{type(obj).__name__} has no Quantity descriptor named {attr_name}."
    )


class DefaultUnits:
    """The DefaultUnits class is a container for the default unit system.

    This class is used to store the default unit system for Synthesizer. It
    contains all the unit categories defined in the default unit system.

    Attributes:
        ... (unyt.unit_object.Unit)
            The unit for each category defined in the default unit system.
    """

    def __init__(self):
        """Initialise the default unit system.

        This will extract all the unit categories from the previously loaded
        YAML file and attach them as attributes to the DefaultUnits object.
        """
        for key, unit in UNIT_CATEGORIES.items():
            setattr(self, key, unit)

    def __getitem__(self, name):
        """Get a unit from the default unit system."""
        if hasattr(self, name):
            return getattr(self, name)
        raise KeyError(f"Unit category {name} not found.")

    def __setitem__(self, name, value):
        """Set a unit in the default unit system."""
        setattr(self, name, value)

    def items(self):
        """Return the items of the default unit system."""
        return UNIT_CATEGORIES.items()

    def keys(self):
        """Return the keys of the default unit system."""
        return UNIT_CATEGORIES.keys()

    def values(self):
        """Return the values of the default unit system."""
        return UNIT_CATEGORIES.values()

    def __iter__(self):
        """Iterate over the default unit system."""
        return iter(UNIT_CATEGORIES)

    def __len__(self):
        """Return the length of the default unit system."""
        return len(UNIT_CATEGORIES)

    def __type__(self):
        """Return the type of the default unit system."""
        return type(UNIT_CATEGORIES)

    def __str__(self):
        """Return a string representation of the default unit system.

        Returns:
            table (str):
                A string representation of the LineCollection object.
        """
        # Local import to avoid cyclic imports
        from synthesizer.utils import TableFormatter

        # Initialise the table formatter
        formatter = TableFormatter(self)

        return (
            formatter.get_table("Default Units")
            .replace("Attribute", "Category ")
            .replace("Value", "Unit ")
        )


# Instantiate the default unit system
default_units = DefaultUnits()


class UnitSingleton(type):
    """A metaclass used to ensure singleton behaviour for the Units class.

    A singleton design pattern is used to ensure that only one instance of the
    class can exist at any one time.
    """

    # Define a private dictionary to store instances of UnitSingleton
    _instances = {}

    def __call__(cls, new_units=None, force=False):
        """Make an instance of the child class or return the original.

        When a new instance is made, this method is called.

        Unless forced to redefine Units (highly inadvisable), the original
        instance is returned giving it a new reference to the original
        instance.

        If a new unit system is passed and one already exists and warning is
        printed and the original is returned.

        Returns:
            Units
                A new instance of Units if one does not exist (or a new one
                is forced), or the first instance of Units if one does exist.
        """
        # Are we forcing an update?... I hope not
        if force:
            cls._instances[cls] = super(UnitSingleton, cls).__call__(
                new_units, force
            )

        # Print a warning if an instance exists and arguments have been passed
        elif cls in cls._instances and new_units is not None:
            warn(
                "Units are already set. Any modified units will "
                "not take effect. Units should be configured before "
                "running anything else... but you could (and "
                "shouldn't) force it: Units(new_units_dict, force=True)."
            )

        # If we don't already have an instance the dictionary will be empty
        if cls not in cls._instances:
            cls._instances[cls] = super(UnitSingleton, cls).__call__(
                new_units, force
            )

        return cls._instances[cls]


class Units(metaclass=UnitSingleton):
    """Holds the definition of the internal unit system using unyt.

    Units is a Singleton, meaning there can only ever be one. Each time a new
    instance is instantiated the original will be returned. This enforces a
    consistent unit system is used in a single top level namespace.

    All default attributes are hardcoded but these can be modified by
    instantiating the original Units instance with a dictionary of units of
    the form {"variable": unyt.unit}. This must be done before any calculations
    have been performed, changing the unit system will not retroactively
    convert computed quantities! In fact, if any quantities have been
    calculated the original default Units object will have already been
    instantiated, thus the default Units will be returned regardless
    of the modifications dictionary due to the rules of a Singleton
    metaclass. The user can force an update but BE WARNED this is
    dangerous and should be avoided.

    Attributes:
        ... (unyt.unit_object.Unit)
            The unit for each category defined in the default unit system or
            any modifications made by the user.
    """

    def __init__(self, units=None, force=False):
        """Initialise the Units object.

        Args:
            units (dict):
                A dictionary containing any modifications to the default unit
                system. This can either modify the unit categories
                defined in the default unit system, e.g.:

                    units = {"wavelength": microns,
                             "smoothing_lengths": kpc,
                             "lam": m}

                Or, if desired, individual attributes can be modified
                explicitly, e.g.:

                    units = {"coordinates": kpc,
                             "smoothing_lengths": kpc,
                             "lam": m}
            force (bool):
                A flag for whether to force an update of the Units object.
        """
        # Define a dictionary to hold the unit system. We'll use this if we
        # need to dump the current unit system to the default units yaml file
        self._units = {}

        # First off we need to attach the default unit system
        # to the Units object
        for key, unit in default_units.items():
            setattr(self, key, unit)
            self._units[key] = unit

        # Do we have any modifications to the default unit system
        if units is not None:
            print("Redefining unit system:")

            # Loop over new units
            for key in units:
                print("%s:" % key, units[key])

                # If we are modifying an existing unit makes sure it is
                # compatible with the default unit system (we can't do this
                # for new units as we don't know what they are but other
                # errors down stream will soon alert the user to their mistake)
                if hasattr(self, key):
                    if getattr(self, key).dimensions == units[key]:
                        raise exceptions.IncorrectUnits(
                            f"Unit {units[key]} for {key} is not "
                            "compatible with the expected units "
                            f"of {getattr(self, key)}."
                        )

                # Set the new unit
                setattr(self, key, units[key])
                self._units[key] = units[key]

    def __str__(self):
        """Return a string representation of the default unit system.

        Returns:
            table (str):
                A string representation of the LineCollection object.
        """
        # Local import to avoid cyclic imports
        from synthesizer.utils import TableFormatter

        # Initialise the table formatter
        formatter = TableFormatter(self)

        return (
            formatter.get_table("Unit System")
            .replace("Attribute", "Category ")
            .replace("Value", "Unit ")
        )

    def _preserve_orig_units(self):
        """Write out the original unit system to a yaml file.

        This makes sure we can always reverse the unit system back to the
        original state.
        """
        # Get the original units file path
        original_path = os.path.join(
            os.path.dirname(__file__), "original_units.yml"
        )

        # If the original file already exists then we don't need to do anything
        if os.path.exists(original_path):
            return

        # Make a copy of the original units file
        shutil.copy(FILE_PATH, original_path)

        print(f"Original unit system has been preserved at {original_path}.")

    def overwrite_defaults_yaml(self):
        """Permanently overwrite the default unit system with the current one.

        This method is used to overwrite the default unit system with the
        current one. This is to be used when the user wants to permanently
        modify the default unit system with the current one.
        """
        # If we haven't already made a copy of the original default units
        # yaml file then do so now
        self._preserve_orig_units()

        # Construct the dictionary to write out
        new_units = {"Version": __version__}
        new_units["UnitCategories"] = {}
        for key, unit in self._units.items():
            new_units["UnitCategories"][key] = {"unit": str(unit)}

        # Write the current unit system to the default units yaml file
        with open(FILE_PATH, "w") as f:
            yaml.dump(new_units, f)

        print(f"Default unit system has been updated at {FILE_PATH}.")

    def reset_defaults_yaml(self):
        """Reset the default unit system to the original one.

        This will overwrite the default_units.yml file with the
        original_units.yml file.
        """
        # Check the original units file exists
        original_path = os.path.join(
            os.path.dirname(__file__), "original_units.yml"
        )
        if not os.path.exists(original_path):
            raise FileNotFoundError("Original units file not found.")

        # Copy the original units file to the default units file
        shutil.copy(original_path, FILE_PATH)

        # Remove the original units file since we don't need it anymore
        os.remove(original_path)

        # Reload the default unit system
        global UNIT_CATEGORIES
        UNIT_CATEGORIES = _load_and_convert_unit_categories()

        # Remove all units from the Units object
        for key in self._units:
            delattr(self, key)

        # Reset the Units object
        self.__init__(force=True)

        print(f"Default unit system has been reset to {FILE_PATH}.")


class Quantity:
    """A descriptor class controlling dynamically associated attribute units.

    Provides the ability to associate attribute values on an object with unyt
    units defined in the global unit system (Units).

    Attributes:
        unit (unyt.unit_object.Unit)
            The unit for this Quantity from the global unit system.
        public_name (str):
            The name of the class variable containing Quantity. Used the user
            wants values with a unit returned.
        private_name (str):
            The name of the class variable with a leading underscore. Used the
            mostly internally for (or when the user wants) values without a
            unit returned. A _QuantityView is installed on the class under
            this name, and the value with units is stored in the instance
            dict under this key.
    """

    def __init__(self, category):
        """Initialise the Quantity.

        This will extract the unit from the global unit system based on the
        passed category. Note that this unit can be overridden if the user
        specified a unit override for the attribute associated with this
        Quantity.

        Args:
            category (str):
                The category of the attribute. This is used to get the unit
                from the global unit system.
        """
        # Get the unit based on the category passed at initialisation. This
        # can be overridden in __set_name__ if the user set a specific unit for
        # the attribute associated with this Quantity.
        self.unit = getattr(Units(), category)

    def __set_name__(self, owner, name):
        """Store the name of the class variable when it is assigned a Quantity.

        When a class variable is assigned a Quantity() this method is called
        extracting the name of the class variable, assigning it to attributes
        for use when returning values with or without units.
        """
        self.public_name = name
        self.private_name = "_" + name

        # Do we have a unit override for this attribute?
        if hasattr(Units(), name):
            self.unit = getattr(Units(), name)

        # Install the unit-free view under the private name
        setattr(owner, self.private_name, _QuantityView(self))

    def __get__(self, obj, type=None):
        """Return the value of the attribute with units.

        When referencing an attribute with its public_name this method is
        called. It returns the stored unyt_array/unyt_quantity itself (not a
        copy), so in-place unit conversions of the returned value are
        reflected on the object. The stored value may therefore not be in
        the internal unit system, use the private_name (which goes through
        _QuantityView) for unit-free values in the internal unit system.

        If the value is None then None is returned regardless.

        Returns:
            unyt_array/unyt_quantity/None
                The value with units attached or None if value is None.
        """
        # The stored value already carries its units, and may not be in the
        # internal unit system if the user converted it in place. Hand back the
        # stored object itself so any such conversion stays consistent.
        try:
            return obj.__dict__[self.private_name]
        except KeyError:
            raise AttributeError(
                f"{obj.__class__.__name__} object has no attribute "
                f"'{self.public_name}'"
            ) from None

    def __set__(self, obj, value):
        """Set the value of the attribute with units.

        When setting a Quantity variable this method is called, firstly the
        value is converted to the expected units, in place where possible so
        the caller's array is not duplicated. Once converted the value is
        stored with units attached in the instance dict under the private_name
        key. Values without units are assumed to be in the expected units.

        Args:
            obj (Any):
                The object contain the Quantity attribute that we are storing
                value in.
            value (array-like/float/int):
                The value to store in the attribute.
        """
        # Do we need to perform a unit conversion? If not we assume value
        # is already in the default unit system
        if isinstance(value, (unyt_quantity, unyt_array)):
            if value.units == dimensionless:
                value = value.ndview
            else:
                # Convert in place rather than copying, a copy would double
                # the memory for as long as the caller holds a reference
                value = convert_in_place(value, self.unit)

        # Attach our own unit object rather than keeping the caller's. An
        # equivalent unit (e.g. 1.0*Msun) would otherwise be carried into
        # arithmetic and promote float32 values to float64. The units are
        # equal so we can rebind them on the caller's array directly, which
        # keeps the stored value and the caller's array the same object.
        if isinstance(value, (unyt_quantity, unyt_array)):
            value.units = self.unit
        elif value is not None:
            value = _attach_unit(value, self.unit)

        # Store the unit-bearing value under the private name in the instance
        # dict. The _QuantityView descriptor on the class takes precedence
        # over the instance dict so reading the private name still returns
        # the unit-free values.
        obj.__dict__[self.private_name] = value


def _attach_unit(value, unit):
    """Attach a unit to a raw value without copying where possible.

    Args:
        value (array-like/float/int):
            The raw value assumed to be in ``unit``.
        unit (unyt.Unit):
            The unit to attach.

    Returns:
        unyt_array/unyt_quantity:
            The value with units attached.
    """
    if isinstance(value, numpy.ndarray) and value.ndim > 0:
        return unyt_array(value, unit, bypass_validation=True)
    if numpy.ndim(value) == 0:
        return unyt_quantity(value, unit)
    return unyt_array(value, unit)


def deepcopy_with_shared_units(self, memo):
    """Deep copy an object while sharing the units of the unyt arrays it holds.

    This is assigned as ``__deepcopy__`` on classes holding Quantities. unyt
    deep copies a Unit by deep copying its entire unit registry (ignoring the
    memo), which costs milliseconds and a full registry's worth of memory for
    every array copied. Units are immutable in practice so sharing them is
    safe, and it keeps each Quantity's own unit object so the identity check
    in _QuantityView still applies to the copy. The array data and every
    other attribute are deep copied as normal.

    Args:
        self (object):
            The object to copy.
        memo (dict):
            The deepcopy memo.

    Returns:
        object:
            The deep copy.
    """
    cls = type(self)
    new = cls.__new__(cls)
    memo[id(self)] = new

    # Copied buffers keyed by their layout, so attributes viewing the same
    # buffer (e.g. PhotometryCollection's _photometry_data and photo_fnu)
    # keep sharing one copy rather than being split in two
    buffers = {}

    for key, value in self.__dict__.items():
        # Only plain unyt types, subclasses (e.g. yt's) get their own copy
        if (
            type(value) in (unyt_array, unyt_quantity, numpy.ndarray)
            and value.dtype != object
            and id(value) not in memo
        ):
            data = value.view(numpy.ndarray)
            layout = (
                data.__array_interface__["data"][0],
                data.shape,
                data.strides,
                data.dtype.str,
            )
            if layout not in buffers:
                buffers[layout] = data.copy(order="K")
            if type(value) is numpy.ndarray:
                copied = buffers[layout]
            else:
                copied = _attach_unit(buffers[layout], value.units)
            memo[id(value)] = copied
            new.__dict__[key] = copied
        else:
            new.__dict__[key] = copy.deepcopy(value, memo)
    return new


class _QuantityView:
    """A descriptor giving unit-free access to a Quantity's stored value.

    This is installed on the class under the Quantity's private name (e.g.
    ``_lnu``). Reading it returns the stored values in the internal unit
    system without copying, converting the stored value first if it has been
    moved into other units. Setting it routes through the Quantity so the
    stored value always carries its units.

    Attributes:
        quantity (Quantity):
            The Quantity this view belongs to.
    """

    def __init__(self, quantity):
        """Initialise the view.

        Args:
            quantity (Quantity):
                The Quantity this view belongs to.
        """
        self.quantity = quantity

    def __get__(self, obj, type=None):
        """Return the stored value without units in the internal unit system.

        Returns:
            np.ndarray/float/None:
                The unit-free value or None if value is None.
        """
        if obj is None:
            return self

        name = self.quantity.private_name
        try:
            value = obj.__dict__[name]
        except KeyError:
            raise AttributeError(
                f"{obj.__class__.__name__} object has no attribute '{name}'"
            ) from None

        if value is None:
            return None

        # If the stored value has been moved out of the internal unit system
        # convert it back in place, so the public value stays the same object
        # as the stored one. Only a read-only value is copied, in which case
        # the copy replaces it. The setter stores our unit object itself, so
        # the identity check skips unyt's slow unit comparison on the hot path.
        unit = self.quantity.unit
        if value.units is not unit:
            converted = convert_in_place(value, unit)
            converted.units = unit
            if converted is not value:
                obj.__dict__[name] = converted
            value = converted

        if value.ndim == 0:
            return value.value
        return value.ndview

    def __set__(self, obj, value):
        """Set the stored value, attaching the internal unit if needed.

        Args:
            obj (Any):
                The object containing the Quantity.
            value (array-like/float/int):
                The value to store, assumed to be in the internal unit system
                if it carries no units.
        """
        self.quantity.__set__(obj, value)


def has_units(x):
    """Check whether the passed variable has units.

    This will check the argument is a unyt_quantity or unyt_array.

    Args:
        x (generic variable):
            The variables to check.

    Returns:
        bool
            True if the variable has units, False otherwise.
    """
    # Do the check
    if isinstance(x, (unyt_array, unyt_quantity)):
        return True

    return False


@lru_cache(maxsize=None)
def _parse_unit(unit):
    """Parse a unit string into a Unit, caching the result.

    Parsing a unit string goes through sympy and is slow, while the set of
    unit strings used in the code is small and fixed.

    Args:
        unit (str):
            The unit string to parse.

    Returns:
        unyt.unit_object.Unit:
            The parsed unit.
    """
    return Unit(unit)


def convert_in_place(arr, unit):
    """Convert a `unyt_array` or `unyt_quantity` to ``unit`` in place.

    Converting in place avoids duplicating the array. The array carries a
    record of the conversion in its units, so anything else holding a
    reference to it stays consistent. Read-only arrays can't be converted in
    place, so these (and only these) are copied.

    NOTE: a view of another array with units (e.g. a slice or a row) shares
    its values with that array but not its units. Converting the view
    rewrites the values they share while the parent keeps its old units, so
    don't reuse the parent once a view of it has been converted.

    Args:
        arr (unyt_array/unyt_quantity):
            The array to convert.
        unit (unyt.unit_object.Unit/str):
            The unit to convert to.

    Returns:
        unyt_array/unyt_quantity:
            The converted array, which is ``arr`` itself unless ``arr`` is
            read-only.

    Raises:
        UnitConversionError: If the unit is not compatible with the existing
            unit.
    """
    # Coerce before comparing, a unyt Unit never compares equal to a str
    if isinstance(unit, str):
        unit = _parse_unit(unit)
    elif not isinstance(unit, Unit):
        unit = Unit(unit)

    # Nothing to do if we are already in the right units
    if arr.units == unit:
        return arr

    if not arr.flags.writeable:
        return arr.to(unit)

    arr.convert_to_units(unit)
    return arr


def get_values_in_unit(value, unit):
    """Get the values of a quantity in a unit as a plain array.

    Unlike unyt_to_ndview this never converts the quantity in place, so it
    is safe on arrays owned by something else (e.g. a grid's wavelengths).
    Values already in the unit come back as a view, without a copy.

    Args:
        value (unyt_array/unyt_quantity/array-like):
            The quantity. Values without units are taken to already be in
            the unit.
        unit (unyt.unit_object.Unit/str):
            The unit.

    Returns:
        numpy.ndarray:
            The values in the unit (a view of value's buffer if no
            conversion was needed, so treat it as read-only).
    """
    # Imported here to avoid a circular import (util_funcs imports units)
    from synthesizer.utils.util_funcs import get_attr_unit_conversion

    # Values without units are already in the unit
    if not has_units(value):
        return numpy.asarray(value)

    # Values already in the unit come back as a view
    if isinstance(unit, str):
        unit = _parse_unit(unit)
    if value.units == unit:
        return value.ndview

    # Otherwise scale them into a new array, leaving value untouched
    return value.ndview * get_attr_unit_conversion(value.units, unit)


def unyt_to_ndview(arr, unit=None):
    """Return the raw buffer of a `unyt_array` or `unyt_quantity`.

    The point of this helper is to hand downstream NumPy code a plain ndarray
    so it does not pay unyt's ufunc dispatch on every operation, and to do so
    without copying. With no unit, or a unit the array already carries, the
    buffer comes back untouched, and a unit that differs is converted in place
    (see convert_in_place) before the buffer is returned.

    Converting in place rewrites ``arr``'s values and units, so anything else
    holding ``arr`` sees the conversion recorded in its units. Any unit-free
    view of ``arr`` already handed out (e.g. a Quantity's private name) is
    rewritten without that record.

    Args:
        arr (unyt_array/unyt_quantity): The unyt_array or unyt_quantity to
            extract the data from.
        unit (unyt.unit_object.Unit): The unit to convert to. If None, the
            existing unit is used. If the unit is not compatible with the
            existing unit, an error will be raised.

    Returns:
        np.ndarray: The underlying data as a numpy array, without a copy
            unless ``arr`` is read-only and needs converting.

    Raises:
        UnitConversionError: If the unit is not compatible with the existing
            unit.
    """
    # If we don't have a unit then just return the ndview
    if unit is None:
        return arr.ndview

    return convert_in_place(arr, unit).ndview


def _raise_or_convert(expected_unit, name, value):
    """Ensure we have been passed compatible units and convert if needed.

    Args:
        expected_unit (unyt.Unit/list of unyt.Unit):
            The expected unit for the value.
        name (str):
            The name of the variable being checked (only used for error
            messages).
        value (Any):
            The value to check.

    Returns:
        Any:
            The value with the expected unit.
    """
    # Handle the unyt_array/unyt_quantity cases
    if isinstance(value, (unyt_array, unyt_quantity)):
        # We know we have units but are they compatible? Convert in place
        # rather than copying, a copy would double the memory for as long as
        # the caller holds a reference.
        if value.units != expected_unit:
            try:
                return convert_in_place(value, expected_unit)
            except UnitConversionError:
                raise exceptions.IncorrectUnits(
                    f"{name} passed with incompatible units. "
                    f"Expected {expected_unit} (or equivalent) but "
                    f"got {value.units}."
                )
        return value

    # Handle the list/tuple case
    elif isinstance(value, (list, tuple)):
        # Ensure the value is mutable
        converted = list(value)

        # Loop over the elements of the argument checking
        # they have units and those units are compatible
        for j, v in enumerate(value):
            # Are we missing units on the passed argument?
            if not has_units(v):
                raise exceptions.MissingUnits(
                    f"{name} is missing units! Expected "
                    f"to be in {expected_unit} "
                    "(or equivalent)."
                )

            # Convert to the expected units
            elif v.units != expected_unit:
                try:
                    converted[j] = _raise_or_convert(expected_unit, name, v)
                except UnitConversionError:
                    raise exceptions.IncorrectUnits(
                        f"{name}@{j} passed with "
                        "incompatible units. "
                        f"Expected {expected_unit[j]}"
                        " (or equivalent) but "
                        f"got {v.units}."
                    )
            else:
                # Otherwise the value is in the expected units
                converted[j] = v

        return converted

    # If None of these were true then we haven't got units.
    raise exceptions.MissingUnits(
        f"{name} is missing units! Expected to "
        f"be in {expected_unit} (or equivalent)."
    )


def _check_arg(units, name, value):
    """Check the units of an argument.

    This function is used to check the units of an argument passed to
    a function. If the units are missing or incompatible an error will be
    raised. If the units don't match the defined units in units then the values
    will be converted to the correct units.

    Args:
        units (dict):
            The dictionary of units defined in the accepts decorator.
        name (str):
            The name of the argument.
        value (generic variable):
            The value of the argument.

    Returns:
        generic variable
            The value of the argument with the correct units.

    Raises:
        MissingUnits
            If the argument is missing units.
        IncorrectUnits
            If the argument has incompatible units.
    """
    # Early exit if the argument isn't in the units dictionary
    if name not in units:
        return value

    # If the argument is None just skip it, its an optional argument that
    # hasn't been passed... or the user has somehow managed to pass None
    # which is sufficiently weird to cause an obvious error elsewhere
    if value is None:
        return None

    # A string names the attribute to look the value up on instead (an
    # alias, e.g. for a generator or transformer parameter), so there are no
    # units to check yet
    if isinstance(value, str):
        return value

    # A parameter declaration (a ParameterList, or a distribution to sample
    # one from) holds the values rather than being one, so the check is
    # applied to what it holds and the declaration is rebuilt around the
    # converted values. It knows how to take itself apart and put itself back
    # together; this only has to know how to check one value, which is what
    # this function already does. Duck typed rather than imported to keep the
    # unit machinery free of emission model imports.
    convert_values = getattr(value, "_convert_values", None)
    if convert_values is not None:
        return convert_values(lambda held: _check_arg(units, name, held))

    # Unpack the units from the units dictionary
    expected_units = units[name]

    # We have two cases now, either we have a single unit and the check is
    # trivial or we have a list of units and we need to check each one
    if isinstance(expected_units, (list, tuple)):
        for i, unit in enumerate(expected_units):
            # Try each unit conversion and capture the error to raise a
            # more informative error message for this situation
            try:
                return _raise_or_convert(unit, name, value)
            except (UnitConversionError, exceptions.IncorrectUnits):
                continue  # we'll raise below

        # If we get here then none of the units worked so raise an error
        raise exceptions.IncorrectUnits(
            f"{name} passed with incompatible units. "
            f"Expected any of {expected_units} (or equivalent)."
        )

    else:
        return _raise_or_convert(expected_units, name, value)


def accepts(**units):
    """Check arguments passed to the wrapped function have compatible units.

    This decorator will cross check any of the arguments passed to the wrapped
    function with the units defined in this decorators kwargs. If units are
    not compatible or are missing an error will be raised. If the units don't
    match the defined units in units then the values will be converted to the
    correct units.

    This is inspired by the accepts decorator in the unyt package, but includes
    Synthesizer specific errors and conversion functionality.

    Args:
        **units (dict):
            The keyword arguments defined with this decorator. Each takes the
            form of argument=unit_for_argument. In reality this is a
            dictionary of the form {"variable": unyt.unit}.

            In addition to normal arguments, this decorator also supports the
            name of ``*args`` and ``**kwargs`` parameters. When such a name
            is supplied, every value stored inside that argument tuple or
            keyword dictionary will be checked and converted against the
            provided unit.

    Returns:
        function
            The wrapped function.
    """

    def check_accepts(func):
        """Check arguments have compatible units.

        This will check the arguments passed to the wrapped function have
        compatible units. If the units are missing or incompatible an error
        will be raised. If the units don't match the units passed to the
        accepts decorator in units then the values will be converted
        to the correct units.

        Args:
            func (function): The function to be wrapped.

        Returns:
            function: The wrapped function.
        """
        # Use the full Python signature rather than raw co_varnames so we can
        # distinguish standard parameters from *args and **kwargs. This lets
        # us support unit validation for variable keyword dictionaries.
        func_signature = signature(func)
        parameters = func_signature.parameters

        @wraps(func)
        def wrapped(*args, **kwargs):
            """Handle all the arguments passed to the wrapped function.

            Args:
                *args:
                    The arguments passed to the wrapped function.
                **kwargs:
                    The keyword arguments passed to the wrapped function.

            Returns:
                The result of the wrapped function.
            """
            tic(f"accepts({func.__qualname__})")
            try:
                # Bind the incoming arguments to their parameter names so we
                # can treat positional and keyword arguments uniformly.
                bound = func_signature.bind_partial(*args, **kwargs)

                # Loop over the bound arguments and check their units.
                for name, value in list(bound.arguments.items()):
                    param = parameters[name]

                    # Handle the *args case.
                    if param.kind is Parameter.VAR_POSITIONAL:
                        if name in units:
                            bound.arguments[name] = tuple(
                                _check_arg(
                                    {name: units[name]},
                                    name,
                                    inner_value,
                                )
                                for inner_value in value
                            )
                        continue

                    # Handle the standard singular argument case.
                    if param.kind is not Parameter.VAR_KEYWORD:
                        if name in units:
                            bound.arguments[name] = _check_arg(
                                units, name, value
                            )
                        continue

                    # **kwargs can either be registered as a whole
                    # dictionary or as individual entries.

                    # Handle the whole dictionary case.
                    if name in units:
                        converted = {}
                        for inner_name, inner_value in value.items():
                            converted[inner_name] = _check_arg(
                                {inner_name: units[name]},
                                inner_name,
                                inner_value,
                            )
                        bound.arguments[name] = converted
                        continue

                    # Handle the individual entries case.
                    converted = {}
                    for inner_name, inner_value in value.items():
                        if inner_name in units:
                            converted[inner_name] = _check_arg(
                                units, inner_name, inner_value
                            )
                        else:
                            converted[inner_name] = inner_value
                    bound.arguments[name] = converted

            finally:
                toc(f"accepts({func.__qualname__})")

            return func(*bound.args, **bound.kwargs)

        return wrapped

    return check_accepts
