"""A module holding all photometric transmission filter functionality.

There are two main types of filter object in Synthesizer. Individual filters
described by a Filter object and Filters grouped into a FilterCollection.
These objects house all the functionality for working with filters with and
without a grid object.

In addition to the Filter and FilterCollection classes, Synthesizer also
has Instrument and InstrumentCollection classes which can make use of
FilterCollection objects to define photometric imaging instruments.

Example usage::

    filt = Filter("generic/filter.1", transmission=trans, new_lam=lams)
    filt = Filter("top_hat/filter.1", lam_min=3000, lam_max=5500)
    filt = Filter("top_hat/filter.2", lam_eff=7000, lam_fwhm=2000)
    filt = Filter("JWST/NIRCam.F200W", new_lam=lams)
    filters = FilterCollection(
        filter_codes=fs,
        tophat_dict=tophats,
        generic_dict=generics,
        new_lam=lams
    )

"""

import hashlib
import os
import urllib.request
from collections import OrderedDict
from urllib.error import URLError
from xml.etree import ElementTree

import h5py
import matplotlib.pyplot as plt
import numpy as np
from unyt import Hz, angstrom, c, unyt_array, unyt_quantity

from synthesizer import exceptions
from synthesizer._version import __version__
from synthesizer.data.initialise import get_svo_filter_cache_dir
from synthesizer.extensions.photometry import compute_photometry
from synthesizer.synth_warnings import warn
from synthesizer.units import (
    Quantity,
    accepts,
    deepcopy_with_shared_units,
    has_units,
    unyt_to_ndview,
)
from synthesizer.utils.ascii_table import TableFormatter
from synthesizer.utils.integrate import (
    integrate_weighted_last_axis,
    trapezoid,
)
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import resolve_out_dtype


@accepts(new_lam=angstrom)
def UVJ(new_lam=None):
    """Return a FilterCollection of UVJ top hat filters.

    Args:
        new_lam (np.ndarray of float):
            The wavelength array for which each filter's transmission curve is
            defined.

    Returns:
        FilterCollection
            A FilterCollection containing top hat UVJ filters.
    """
    # Define the UVJ filters dictionary.
    tophat_dict = {
        "U": {"lam_eff": 3650 * angstrom, "lam_fwhm": 660 * angstrom},
        "V": {"lam_eff": 5510 * angstrom, "lam_fwhm": 880 * angstrom},
        "J": {"lam_eff": 12200 * angstrom, "lam_fwhm": 2130 * angstrom},
    }

    return FilterCollection(tophat_dict=tophat_dict, new_lam=new_lam)


class FilterCache:
    """Simple cache for filter integration artifacts.

    This is an internal cache used by both ``Filter`` and
    ``FilterCollection``. We intentionally keep this cache unbounded because
    the number of distinct filter grids encountered in typical workflows is
    small (normally bounded by prepared filter grids), and recomputing
    interpolation/integration artifacts is relatively expensive.

    Attributes:
        _entries (OrderedDict):
            The cache entries, stored as an ordered dictionary to preserve
            insertion order. Keys are lightweight metadata tuples describing
            the wavelengths, and values are the cached artifacts
            (e.g., 2D transmission arrays).
    """

    def __init__(self):
        """Initialise an empty cache."""
        # The cache entries look up
        self._entries = OrderedDict()

    @classmethod
    def key(cls, xs, space):
        """Build a lightweight key for an array/grid."""
        digest = hashlib.sha256(xs.tobytes(order="C")).hexdigest()

        return (
            space,
            xs.shape,
            xs.dtype.str,
            xs.strides,
            digest,
        )

    def get(self, key):
        """Get a cached value by key."""
        return self._entries.get(key)

    def set(self, key, value):
        """Store a cache value by key."""
        if key in self._entries:
            self._entries[key] = value
            return

        self._entries[key] = value

    def clear(self):
        """Clear all cache entries."""
        self._entries.clear()

    def __len__(self):
        """Return current cache size."""
        return len(self._entries)

    def __contains__(self, key):
        """Support ``key in cache`` checks."""
        return key in self._entries

    def __getitem__(self, key):
        """Return cached value for a key."""
        return self._entries[key]

    def __iter__(self):
        """Iterate over cache keys."""
        return iter(self._entries)


class FilterCollection:
    """A container for multiple Filter objects.

    Holds a collection of filters (`Filter` objects) and enables various
    quality of life operations such as plotting, adding, looping, len,
    and comparisons as if the collection was a simple list.

    Filters can be derived from the
    `SVO database <http://svo2.cab.inta-csic.es/svo/theory/fps3/>`__
    , specific top hat filter
    properties or generic filter transmission curves and a wavelength array.

    All filters in the `FilterCollection` are defined in terms of the
    same wavelength array.

    In addition to creating `Filter`s from user defined arguments, a HDF5
    file of a `FilterCollection` can be created and later loaded at
    instantiation to load a saved `FilterCollection`.

    Attributes:
        filters (dict, Filter)
            A list containing the individual `Filter` objects.
        filter_codes (list, string)
            A list of the names of each filter. For SVO filters these have to
            have the form "Observatory/Instrument.Filter" matching the
            database, but for all other filter types this can be an arbitrary
            label.
        lam (Quantity, np.ndarray of float)
            The wavelength array for which each filter's transmission curve is
            defined.
        nfilters (int):
            The number of filters in this collection.
        mean_lams (Quantity, np.ndarray of float)
            The mean wavelength of each Filter in the collection.
        pivot_lams (Quantity, np.ndarray of float)
            The mean wavelength of each Filter in the collection.
    """

    # Define Quantitys
    lam = Quantity("wavelength")
    mean_lams = Quantity("wavelength")
    pivot_lams = Quantity("wavelength")

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    accepts(new_lam=angstrom)

    @timed("FilterCollection.__init__")
    def __init__(
        self,
        filter_codes=None,
        tophat_dict=None,
        generic_dict=None,
        filters=None,
        path=None,
        new_lam=None,
        fill_gaps=True,
        verbose=False,
    ):
        """Initialise the FilterCollection.

        Args:
            filter_codes  (list, string):
                A list of SVO filter codes, used to retrieve filter data from
                the database.
            tophat_dict (dict):
                A dictionary containing the data to make a collection of top
                hat filters from user defined properties. The dictionary must
                have the form:
                    {<filter_code> : {"lam_eff": <effective_wavelength>,
                                      "lam_fwhm": <FWHM_of_filter>}, ...},
                or:
                    {<filter_code> : {"lam_min": <minimum_nonzero_wavelength>,
                                      "lam_max": <maximum_nonzero_wavelength>},
                                      ...}.
            generic_dict (dict, float):
                A dictionary containing the data to make a collection of
                filters from user defined transmission curves. The dictionary
                must have the form:
                    {<filter_code1> : {"transmission": <transmission_array>}}.
                For generic filters new_lam must be provided.
            filters (list, Filter):
                A list of existing `Filter` objects to be added to the
                collection.
            path (str):
                A filepath defining the HDF5 file from which to load the
                FilterCollection.
            new_lam (np.ndarray of float):
                The wavelength array to define the transmission curve on. Can
                have units but Angstrom assumed.
            fill_gaps (bool):
                Are we filling gaps in the wavelength array? Defaults to True.
                This is only needed if new_lam has not been passed. In that
                case the filters will be resampled onto a universal wavelength
                grid and any gaps between filters can be filled with the
                minimum average resolution of all filters if fill_gaps is True.
                NOTE: This will inflate the memory footprint of the filters
                outside the region where transmission is non-zero.
            verbose (bool):
                Are we printing out information about the filters as they
                are created? Defaults to True.
        """
        # Define lists to hold our filters and filter codes
        self.filters = {}
        self.filter_codes = []
        self._batch_cache = FilterCache()

        # Ensure we haven't been passed both a path and parameters
        if path is not None:
            if filter_codes is not None:
                warn(
                    "If a path is passed only the saved FilterCollection "
                    "is loaded! Create a separate FilterCollection with "
                    "these filter codes and add them.",
                )
            if tophat_dict is not None:
                warn(
                    "If a path is passed only the saved FilterCollection "
                    "is loaded! Create a separate FilterCollection with "
                    "this top hat dictionary and add them."
                )
            if generic_dict is not None:
                warn(
                    "If a path is passed only the saved FilterCollection "
                    "is loaded! Create a separate FilterCollection with "
                    "this generic dictionary and add them."
                )

        # Are we loading an old filter collection?
        if path is not None:
            # Load the FilterCollection from the file
            self._load_filters(path)

        # Are we creating an empty FilterCollection?
        elif (
            filter_codes is None
            and tophat_dict is None
            and generic_dict is None
            and filters is None
        ):
            self.lam = None
            return

        else:
            # Ok, we aren't loading one. Make the filters instead.

            # Do we have an wavelength array? If so we will resample the
            # transmissions.
            self.lam = new_lam

            # Let's make the filters
            if filter_codes is not None:
                self._include_svo_filters(filter_codes)
            if tophat_dict is not None:
                self._include_top_hat_filters(tophat_dict)
            if generic_dict is not None:
                self._include_generic_filters(generic_dict)
            if filters is not None:
                self._include_synthesizer_filters(filters)

            # How many filters are there?
            self.nfilters = len(self.filter_codes)

            # If we weren't passed a wavelength grid we need to resample the
            # filters onto a universal wavelength grid.
            if self.lam is None:
                self.resample_filters(fill_gaps=fill_gaps, verbose=verbose)

        # If we were passed a wavelength array we need to resample on to it.
        # NOTE: this can also be done for a loaded FilterCollection so we just
        # do it here outside the logic.
        if new_lam is not None:
            self.resample_filters(new_lam=new_lam, verbose=verbose)

        # Build cached 2D transmission matrix for the current collection grid.
        self._refresh_batch_cache()

    def _load_filters(self, path=None):
        """Load a `FilterCollection` from a HDF5 file.

        This function can either load the `FilterCollection` from a file path
        or from an already open HDF5 file. The latter is used when loading
        an `Instrument` object from an `InstrumentCollection`.

        Args:
            path (str):
                The file path from which to load the `FilterCollection`.
        """
        # Open the HDF5 file
        hdf = h5py.File(path, "r")

        # Warn if the synthesizer versions don't match
        if hdf["Header"].attrs["synthesizer_version"] != __version__:
            warn(
                "Synthesizer versions differ between the code and "
                "FilterCollection file! This is probably fine but there "
                "is no guarantee it won't cause errors."
            )

        # Get the wavelength units
        lam_units = hdf["Header"].attrs["Wavelength_units"]

        # Get the FilterCollection level attributes and datasets,
        # We apply the units to ensure conversions are done correctly
        # within the Quantity instantiation
        self.nfilters = hdf["Header"].attrs["nfilters"]
        self.lam = unyt_array(hdf["Header"]["Wavelengths"][:], lam_units)
        self.filter_codes = list(hdf["Header"].attrs["filter_codes"])

        # Loop over the groups and make the filters
        for filter_code in self.filter_codes:
            # Get the filter
            filt = Filter(filter_code, hdf=hdf)

            # Store the created filter
            self.filters[filter_code] = filt

        hdf.close()

        # Ensure loaded filters are harmonised onto the collection grid.
        self._harmonise_loaded_filters()

    @classmethod
    def _from_hdf5(cls, hdf):
        """Load a `FilterCollection` from a HDF5 file.

        This function can either load the `FilterCollection` from a file path
        or from an already open HDF5 file. The latter is used when loading
        an `Instrument` object from an `InstrumentCollection`.

        Args:
            hdf (h5py.File):
                The HDF5 file from which to load the `FilterCollection`.
        """
        # Create the FilterCollection
        fc = cls()

        # Warn if the synthesizer versions don't match
        if hdf["Header"].attrs["synthesizer_version"] != __version__:
            warn(
                "Synthesizer versions differ between the code and "
                "FilterCollection file! This is probably fine but there "
                "is no guarantee it won't cause errors."
            )

        # Get the wavelength units
        lam_units = hdf["Header"].attrs["Wavelength_units"]

        # Get the FilterCollection level attributes and datasets,
        # We apply the units to ensure conversions are done correctly
        # within the Quantity instantiation
        fc.nfilters = hdf["Header"].attrs["nfilters"]
        fc.lam = unyt_array(hdf["Header"]["Wavelengths"][:], lam_units)
        fc.filter_codes = list(hdf["Header"].attrs["filter_codes"])

        # Loop over the groups and make the filters
        for filter_code in fc.filter_codes:
            # Get the filter
            filt = Filter(filter_code, hdf=hdf)

            # Store the created filter
            fc.filters[filter_code] = filt

        # Ensure loaded filters are harmonised onto the collection grid.
        fc._harmonise_loaded_filters()

        return fc

    def _harmonise_loaded_filters(self):
        """Ensure loaded filters are consistent with the collection grid."""
        # If the collection does not define a shared wavelength grid there is
        # nothing to harmonise after loading.
        if self.lam is None:
            return

        # The collection wavelength is treated as gospel
        target_lam = self.lam
        target_size = len(target_lam)

        # Make sure all filters are on the same wavelength (literally)
        for filter_code in self.filter_codes:
            filt = self.filters[filter_code]
            lam_size = len(filt.lam)
            transmission_size = len(filt.t)

            # Nothing to do if the filter is already on the collection lams
            on_collection_grid = lam_size == target_size
            if on_collection_grid:
                on_collection_grid = np.allclose(filt._lam, self._lam)
            if on_collection_grid and transmission_size == target_size:
                continue

            # We need the original wavelength and transmission arrays to be
            # able to reinterpolate
            has_original_grid = (
                filt.original_lam is not None
                and filt.original_t is not None
                and len(filt.original_lam) == len(filt.original_t)
            )

            # If we don't have the original grid information we can't
            # do anything
            if not has_original_grid:
                raise exceptions.InconsistentWavelengths(
                    "Loaded filter collection contains inconsistent "
                    f"wavelength and transmission arrays for {filter_code}. "
                    "The cached file does not contain enough original filter "
                    "information to harmonise this filter on load. Regenerate "
                    "the cache file."
                )

            # Interpolate...
            filt._interpolate_wavelength(new_lam=target_lam)

        # Refresh the batch cache to ensure it's consistent with the new
        # filter grids
        self._refresh_batch_cache()

    def _include_svo_filters(self, filter_codes):
        """Populate the `FilterCollection` with filters from SVO.

        Args:
            filter_codes (list, string):
                A list of SVO filter codes, used to retrieve filter data from
                the database.
        """
        # Loop over the given filter codes
        for f in filter_codes:
            # Get filter from SVO
            _filter = Filter(f, new_lam=self.lam)

            # Store the filter and its code
            self.filters[_filter.filter_code] = _filter
            self.filter_codes.append(_filter.filter_code)

    def _include_top_hat_filters(self, tophat_dict):
        """Populate the `FilterCollection` with user defined top-hat filters.

        Args:
            tophat_dict (dict):
                A dictionary containing the data to make a collection of top
                hat filters from user defined properties. The dictionary must
                have the form:
                    {<filter_code> : {"lam_eff": <effective_wavelength>,
                                      "lam_fwhm": <FWHM_of_filter>}, ...},
                or:
                    {<filter_code> : {"lam_min": <minimum_nonzero_wavelength>,
                                      "lam_max": <maximum_nonzero_wavelength>},
                                      ...}.
        """
        # Loop over the keys of the dictionary
        for key in tophat_dict:
            # Get this filter's properties
            if "lam_min" in tophat_dict[key]:
                lam_min = tophat_dict[key]["lam_min"]
            else:
                lam_min = None
            if "lam_max" in tophat_dict[key]:
                lam_max = tophat_dict[key]["lam_max"]
            else:
                lam_max = None
            if "lam_eff" in tophat_dict[key]:
                lam_eff = tophat_dict[key]["lam_eff"]
            else:
                lam_eff = None
            if "lam_fwhm" in tophat_dict[key]:
                lam_fwhm = tophat_dict[key]["lam_fwhm"]
            else:
                lam_fwhm = None

            # Instantiate the filter
            _filter = Filter(
                key,
                lam_min=lam_min,
                lam_max=lam_max,
                lam_eff=lam_eff,
                lam_fwhm=lam_fwhm,
                new_lam=self.lam,
            )

            # Store the filter and its code
            self.filters[_filter.filter_code] = _filter
            self.filter_codes.append(_filter.filter_code)

    def _include_generic_filters(self, generic_dict):
        """Populate the `FilterCollection` with user defined filters.

        Args:
            generic_dict (dict):
                A dictionary containing the data to make a collection of
                filters from user defined transmission curves. The dictionary
                must have the form:
                    {<filter_code1> : {"transmission": <transmission_array>}}.
                For generic filters new_lam must be provided.
        """
        # Loop over the keys of the dictionary
        for key in generic_dict:
            # Get this filter's properties
            t = generic_dict[key]

            # Instantiate the filter
            _filter = Filter(key, transmission=t, new_lam=self.lam)

            # Store the filter and its code
            self.filters[_filter.filter_code] = _filter
            self.filter_codes.append(_filter.filter_code)

    def _include_synthesizer_filters(self, filters):
        """Populate the `FilterCollection` from a list of `Filter` objects.

        Args:
            filters (list, string):
                A list of SVO filter codes, used to retrieve filter data from
                the database.
        """
        # Loop over the given filter codes
        for _filter in filters:
            # Store the filter and its code
            self.filters[_filter.filter_code] = _filter
            self.filter_codes.append(_filter.filter_code)

    def __add__(self, other_filters):
        """Add a Filter or a FilterCollection to this FilterCollection.

        Enables the addition of FilterCollections and Filters with
        filtercollection1 + filtercollection2 or filtercollection + filter
        syntax.

        NOTE: the filters are added to this FilterCollection in place and
        it is this FilterCollection that is returned. The Filter objects are
        shared with other_filters rather than copied, so anything done to
        them here (e.g. resampling onto a new wavelength array) is also seen
        by other_filters. A filter we already hold is replaced by the one
        with the same filter code in other_filters.

        Args:
            other_filters (obj, FilterCollection, Filter):
                The other FilterCollection or Filter to be added to self.

        Returns:
            FilterCollection
                This filter collection containing the filter/filters from
                other_filters.
        """
        # Are we adding a collection or a single filter?
        if isinstance(other_filters, FilterCollection):
            # Loop over the filters in other_filters
            for key in other_filters.filters:
                # Store the filter and its code (if we already have this
                # filter we don't want its code listed twice)
                if key not in self.filters:
                    self.filter_codes.append(
                        other_filters.filters[key].filter_code
                    )
                self.filters[key] = other_filters.filters[key]

        elif isinstance(other_filters, Filter):
            # Store the filter and its code (if we already have this filter
            # we don't want its code listed twice)
            if other_filters.filter_code not in self.filters:
                self.filter_codes.append(other_filters.filter_code)
            self.filters[other_filters.filter_code] = other_filters

        else:
            raise exceptions.InconsistentAddition(
                "Cannot add non-filter objects together!"
            )

        # Update the number of filters we have
        self.nfilters = len(self.filter_codes)

        # Determine the wavelength array for the combined FilterCollection
        # We only create a new wavelength array when absolutely necessary
        resample = False
        new_lam = None

        # Are both wavelength arrays None? -> Resample to derive a new one
        if self.lam is None and other_filters.lam is None:
            new_lam = None
            resample = True

        # Only self has a wavelength array - use it
        elif self.lam is not None and other_filters.lam is None:
            new_lam = self.lam
            resample = True

        # Only other_filters has a wavelength array - use it
        elif self.lam is None and other_filters.lam is not None:
            new_lam = other_filters.lam
            resample = True

        # Both have wavelength arrays - see if they agree
        else:
            # Check if they're identical (same size and values)
            if self._lam.size == other_filters._lam.size and np.allclose(
                self._lam, other_filters._lam
            ):
                # Identical arrays - no resampling needed
                new_lam = self.lam
                resample = False

            # Check if self's wavelength array covers other_filters
            elif (
                self.lam.min() <= other_filters.lam.min()
                and self.lam.max() >= other_filters.lam.max()
            ):
                # self covers other_filters - use self's array
                new_lam = self.lam
                resample = True

            # Check if other_filters' wavelength array covers self
            elif (
                other_filters.lam.min() <= self.lam.min()
                and other_filters.lam.max() >= self.lam.max()
            ):
                # other_filters covers self - use other_filters' array
                new_lam = other_filters.lam
                resample = True

            # Neither covers the other - create new combined array
            else:
                # Use logarithmic spacing for wavelength arrays that span
                # many orders of magnitude (e.g., grids)
                min_lam = min(self.lam.min(), other_filters.lam.min())
                max_lam = max(self.lam.max(), other_filters.lam.max())
                new_lam = (
                    np.logspace(
                        np.log10(min_lam),
                        np.log10(max_lam),
                        self.lam.size + other_filters.lam.size,
                    )
                    * self.lam.units
                )
                resample = True

        # Now resample the filters onto the filter collection's wavelength
        # array, but there's no need if they already agree.
        # NOTE: If the new filter extends beyond the filter collection's
        # wavelength array a warning is given and that filter curve will be
        # truncated at the limits. This is because we can't have the
        # filter collection's wavelength array modified, if that were
        # to happen it could become inconsistent with Sed wavelength arrays
        # and photometry would be impossible.
        if resample:
            self.resample_filters(new_lam=new_lam)
        else:
            self._refresh_batch_cache()

        return self

    def __str__(self):
        """Return a string representation of the FilterCollection.

        Returns:
            str: A string representation of the FilterCollection.
        """
        # Initialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("FilterCollection")

    def __len__(self):
        """Return how many filters there are."""
        return len(self.filters)

    def __iter__(self):
        """Iterate over the filters in the collection.

        Overload iteration to allow simple looping over filter objects,
        this enables for f in FilterCollection syntax. Each loop gets its
        own iterator, so leaving a loop early or nesting loops is safe.

        Returns:
            generator:
                A fresh iterator over the filters in filter_codes order.
        """
        return (self.filters[code] for code in self.filter_codes)

    def __ne__(self, other_filters):
        """Test if two FilterCollections are not equal.

        Enables the != comparison of two filter collections. If the filter
        collections contain the same filter codes they are guaranteed to
        be identical.

        Args:
            other_filters  (FilterCollection):
                The other FilterCollection to be compared to self.

        Returns:
            True/False (bool):
                Are the FilterCollections the same?
        """
        # Do they have the same number of filters?
        if self.nfilters != other_filters.nfilters:
            return True

        # Ok they do, so do they have the same filter codes? (element-wise
        # test)
        not_equal = False
        for n in range(self.nfilters):
            if self.filter_codes[n] != other_filters.filter_codes[n]:
                not_equal = True
                break

        return not_equal

    def __eq__(self, other_filters):
        """Test if two FilterCollections are equal.

        Enables the == comparison of two filter collections. If the filter
        collections contain the same filter codes they are guaranteed to
        be identical.

        Args:
            other_filters (obj, FilterCollection):
                The other FilterCollection to be compared to self.

        Returns:
            True/False (bool):
                Are the FilterCollections the same?
        """
        # Do they have the same number of filters?
        if self.nfilters != other_filters.nfilters:
            return False

        # Ok they do, so do they have the same filter codes? (element-wise
        # test)
        equal = True
        for n in range(self.nfilters):
            if self.filter_codes[n] != other_filters.filter_codes[n]:
                equal = False
                break

        return equal

    def __getitem__(self, key):
        """Return the Filter object with the given filter code.

        Enables the extraction of filter objects from the FilterCollection by
        getitem syntax (FilterCollection[key] rather than
        FilterCollection.filters[key]).

        Args:
            key (str):
                The filter code of the desired filter.

        Returns:
            Filter
                The Filter object stored at self.filters[key].

        Raises:
            KeyError
                When the filter does not exist in self.filters an error is
                raised.
        """
        return self.filters[key]

    def __contains__(self, key):
        """Test if a filter is in the FilterCollection.

        Enables the in syntax to check if a filter is in the FilterCollection.

        Args:
            key (str):
                The filter code of the desired filter.

        Returns:
            True/False (bool):
                Is the filter in the FilterCollection?
        """
        return key in self.filters

    def select(self, *filter_codes):
        """Return a FilterCollection containing the desired filters.

        Args:
            filter_codes (list, string):
                The filter codes of the desired filters.
        """
        # Get the requested filters
        filters = [self.filters[f] for f in filter_codes]

        # Create a new FilterCollection
        return FilterCollection(filters=filters, new_lam=self.lam)

    def get_non_zero_lam_lims(self):
        """Find the minimum and maximum wavelengths with non-zero transmission.

        Returns:
            unyt_quantity
                Minimum wavelength with non-zero transmission.
            unyt_quantity
                Maximum wavelength with non-zero transmission.
        """
        # Get the minimum and maximum wavelength at which transmission is
        # non-zero
        min_lam = np.inf
        max_lam = 0
        for f in self.filters:
            this_min = np.min(self.filters[f]._lam[self.filters[f].t > 0])
            this_max = np.max(self.filters[f]._lam[self.filters[f].t > 0])
            if this_min < min_lam:
                min_lam = this_min
            if this_max > max_lam:
                max_lam = this_max

        # It's possible to be here without having set self.lam, in that
        # case we use the last filter in the iteration.
        if self.lam is not None:
            return min_lam * self.lam.units, max_lam * self.lam.units
        return (
            min_lam * self.filters[f].lam.units,
            max_lam * self.filters[f].lam.units,
        )

    def _merge_filter_lams(self, fill_gaps=False):
        """Merge the wavelength arrays of multiple filters.

        Overlapping transmission adopt the values of one of the arrays.

        If a gap is found between filters it can be populated with the minimum
        average wavelength resolution of all filters if fill_gaps is True.

        Args:
            fill_gaps (bool):
                Are we filling gaps in the wavelength array? Defaults to False.

        Returns:
            np.ndarray
                The combined wavelength array with gaps filled and overlaps
                removed
        """
        # Get the indices sorted by pivot wavelength
        piv_lams = [f.pivwv() for f in self]
        sinds = np.argsort(piv_lams)

        # Get filter arrays in pivot wavelength order
        arrays = [
            self.filters[fc]._lam[self.filters[fc].t > 0]
            for fc in np.array(self.filter_codes)[sinds]
        ]

        # Include 10 zero transmission points either side of the wavelength
        # arrays
        for i, lam in enumerate(arrays):
            for _ in range(10):
                lam = np.insert(lam, 0, lam[0] - (lam[1] - lam[0]))
                lam = np.append(lam, lam[-1] + (lam[-1] - lam[-2]))

            # Drop any padding that fell at or below zero wavelength
            if lam[0] <= 0:
                lam = lam[lam > 0]
            arrays[i] = lam

        # Combine everything together in order
        new_lam = np.concatenate(arrays)

        # Remove any duplicate values
        new_lam = np.unique(new_lam)

        # New remove any overlaps by iteratively removing negative differences
        # between adjacent elements
        diffs = np.diff(new_lam)
        while np.min(diffs) < 0:
            end_val = new_lam[-1]
            new_lam = new_lam[:-1][diffs > 0]
            new_lam = np.append(new_lam, end_val)
            diffs = np.diff(new_lam)

        # Are we filling gaps?
        if fill_gaps:
            # Get the minimum resolution (largest gap between bins) of
            # each filter for gap filling
            min_res = np.max([np.max(np.diff(arr)) for arr in arrays])

            # Get the minimum resolution of the new array
            min_res_new = np.max(np.diff(new_lam))

            # Fill any gaps until the minimum resolution is reached
            while min_res_new > min_res:
                # Get the indices of the gaps
                gaps = np.where(diffs > min_res)[0]

                # Fill every gap with its midpoint in a single insert (the
                # indices are all relative to the array before this pass)
                new_lam = np.insert(
                    new_lam, gaps + 1, (new_lam[gaps] + new_lam[gaps + 1]) / 2
                )

                # Get the new minimum resolution
                diffs = np.diff(new_lam)
                min_res_new = np.max(np.diff(new_lam))

        return new_lam * piv_lams[0].units

    @accepts(new_lam=angstrom)
    @timed("FilterCollection.resample_filters")
    def resample_filters(
        self,
        new_lam=None,
        lam_size=None,
        fill_gaps=False,
        verbose=True,
    ):
        """Resample all filters onto a single wavelength array.

        If no wavelength grid is provided then the wavelength array of each
        individual Filter will be combined to cover the full range of the
        FilterCollection. Any overlapping ranges will take the values from one
        of the overlapping filters, any gaps between filters can be filled
        with the minimum average resolution of all filters to ensure a
        continuous array without needlessly inflating the memory footprint
        of any lam sized arrays.

        Alternatively, if new_lam is not passed, lam_size can be passed
        in which case a wavelength array from the minimum Filter wavelength
        to the maximum Filter wavelength will be generated with lam_size
        wavelength bins.

        Warning:
            If working with a Grid without passing the Grid wavelength
            array to a FilterCollection the wavelengths arrays will not
            agree producing at best array errors and at worst incorrect
            results from broadband photometry calculations.

        Args:
            new_lam (np.ndarray of float):
                Wavelength array on which to sample filters. Wavelengths
                should be in Angstrom. Defaults to None and an array is
                derived.
            lam_size (int):
                The desired number of wavelength bins in the new wavelength
                array, if no explicit array has been passed.
            fill_gaps (bool):
                Are we filling gaps in the wavelength array? Defaults to False.
            verbose (bool):
                Are we talking?
        """
        # Do we need to find a wavelength array from the filters?
        if new_lam is None:
            # Get the wavelength limits
            min_lam, max_lam = self.get_non_zero_lam_lims()

            # Are we making an array with a fixed size?
            if lam_size is not None:
                # Create wavelength array
                new_lam = np.linspace(min_lam, max_lam, lam_size)

            else:
                # Ok, we are trying to be clever, merge the filter wavelength
                # arrays into a single array.
                new_lam = self._merge_filter_lams(fill_gaps=fill_gaps)

            if verbose:
                print(
                    "Calculated wavelength array: \n"
                    + "min = %.2e Angstrom\n" % new_lam.min()
                    + "max = %.2e Angstrom\n" % new_lam.max()
                    + "FilterCollection.lam.size = %d" % new_lam.size
                )

        # Loop over filters unifying them onto this wavelength array NOTE:
        # Filters already on self.lam will be unaffected but doing a np.all
        # condition to check for matches and skip them is more expensive than
        # just doing the interpolation for all filters.
        for fcode in self.filters:
            f = self.filters[fcode]
            f._interpolate_wavelength(new_lam=new_lam)

        # Set the wavelength array
        self.lam = new_lam
        self._refresh_batch_cache()

    @staticmethod
    def _grid_cache_key(xs, space):
        """Build a cache key describing a grid array."""
        return FilterCache.key(xs, space)

    def _refresh_batch_cache(self):
        """Refresh collection-level batched transmission/cache arrays."""
        self._batch_cache.clear()
        native_key = ("__native__",)

        if self.lam is None or self.nfilters == 0:
            return

        trans_2d = np.vstack(
            [self.filters[code].t for code in self.filter_codes]
        )
        nu_native = (c / self.lam).to("Hz").value

        self._batch_cache.set(
            native_key,
            {
                "transmission_2d": trans_2d,
                "nu_native": nu_native,
                "lam_keys": {
                    "trapz": self._grid_cache_key(self.lam, "lam_trapz"),
                    "simps": self._grid_cache_key(self.lam, "lam_simps"),
                },
                "nu_keys": {
                    "trapz": self._grid_cache_key(nu_native, "nu_trapz"),
                    "simps": self._grid_cache_key(nu_native, "nu_simps"),
                },
            },
        )

    @timed("FilterCollection._get_batched_weights")
    def _get_batched_weights(
        self,
        xs,
        space="nu",
        method="trapz",
    ):
        """Get cached batched weights/denominators for a grid.

        Args:
            xs (np.ndarray): Integration grid.
            space (str): Either "lam" or "nu".
            method (str): Integration method.

        Returns:
            tuple[np.ndarray, np.ndarray]: (weights_2d, denominators)
        """
        if method not in ("trapz", "simps"):
            raise exceptions.InconsistentArguments(
                "Batched filter integration supports only 'trapz' and 'simps'."
            )

        xarr = xs
        if xarr.dtype not in (np.float32, np.float64):
            raise exceptions.InconsistentArguments(
                "Batched filter integration requires a float32 or float64 "
                f"grid (got {xarr.dtype})."
            )

        input_dtype = xarr.dtype
        cache_space = f"{space}_{method}"
        cache_key = self._grid_cache_key(xarr, cache_space)
        cached = self._batch_cache.get(cache_key)
        if cached is not None:
            return (
                cached["weights"],
                cached["denominators"],
                cached["starts"],
                cached["ends"],
            )

        # Native fast-path uses the cached transmission matrix directly.
        native_payload = self._batch_cache.get(("__native__",))
        trans = None
        if native_payload is not None:
            native_key = (
                native_payload["nu_keys"][method]
                if space == "nu"
                else native_payload["lam_keys"][method]
            )
            if self._grid_cache_key(xarr, cache_space) == native_key:
                trans = native_payload["transmission_2d"]

        if trans is None:
            trans = np.ascontiguousarray(
                np.vstack(
                    [
                        self.filters[code]._interpolate_transmission(
                            xarr,
                            self.filters[code]._original_nu
                            if space == "nu"
                            else self.filters[code]._original_lam,
                        )
                        for code in self.filter_codes
                    ]
                ),
                dtype=input_dtype,
            )

        weights = np.ascontiguousarray(trans / xarr, dtype=input_dtype)

        starts = np.zeros(self.nfilters, dtype=np.int64)
        ends = np.zeros(self.nfilters, dtype=np.int64)
        denominators = np.zeros(self.nfilters, dtype=input_dtype)
        for i in range(self.nfilters):
            nonzero = np.flatnonzero(weights[i] != 0)
            if nonzero.size == 0:
                starts[i] = 0
                ends[i] = 0
            else:
                # Include the sample either side of the non-zero samples so
                # the intervals where the transmission rises from and falls
                # to zero are integrated
                j0 = int(nonzero[0]) - 1
                j1 = int(nonzero[-1]) + 2

                # Clamp the support to the grid
                starts[i] = max(j0, 0)
                ends[i] = min(j1, xarr.shape[0])
                j0 = starts[i]
                j1 = ends[i]
                if method == "trapz":
                    denominators[i] = 0.5 * np.sum(
                        (xarr[j0 + 1 : j1] - xarr[j0 : j1 - 1])
                        * (weights[i, j0 + 1 : j1] + weights[i, j0 : j1 - 1])
                    )
                else:
                    xloc = xarr[j0:j1]
                    wloc = weights[i, j0:j1]
                    m = xloc.shape[0]
                    npairs = (m - 1) // 2

                    den = 0.0
                    for p in range(npairs):
                        k = 2 * p

                        # The two intervals of a pair can differ in width
                        h0 = xloc[k + 1] - xloc[k]
                        h1 = xloc[k + 2] - xloc[k + 1]
                        den += (
                            (h0 + h1)
                            / 6.0
                            * (
                                (2.0 - h1 / h0) * wloc[k]
                                + (h0 + h1) ** 2 / (h0 * h1) * wloc[k + 1]
                                + (2.0 - h0 / h1) * wloc[k + 2]
                            )
                        )

                    if (m - 1) % 2 != 0:
                        den += (
                            0.5 * (xloc[-1] - xloc[-2]) * (wloc[-1] + wloc[-2])
                        )

                    denominators[i] = den

        self._batch_cache.set(
            cache_key,
            {
                "weights": weights,
                "denominators": denominators,
                "starts": starts,
                "ends": ends,
            },
        )
        return weights, denominators, starts, ends

    @timed("FilterCollection.apply_filters")
    def apply_filters(
        self,
        arr,
        lam=None,
        nu=None,
        nthreads=1,
        integration_method="trapz",
        out_dtype=None,
    ):
        """Apply all filters to an array in a single batched integration.

        Args:
            arr (np.ndarray): Array with wavelength/frequency on final axis.
            lam (unyt_array/np.ndarray): Wavelength grid. Converted to
                Angstrom in place if it has units, otherwise assumed to
                already be in Angstrom.
            nu (unyt_array/np.ndarray): Frequency grid. Converted to Hz in
                place if it has units, otherwise assumed to already be in
                Hz.
            nthreads (int): Number of threads.
            integration_method (str): Integration method.
            out_dtype (np.dtype): Requested floating-point dtype for the
                returned photometry array. Input arrays must already be
                contiguous and share one supported floating-point precision
                family. The ``lam`` / ``nu`` grid is implicitly cast to
                match the input array's floating-point dtype.

        Returns:
            np.ndarray:
                Broadband values with shape ``(nfilters, *arr.shape[:-1])``.
        """
        # Get input array dtype
        input_dtype = arr.dtype

        # Ensure the wavelength or frequency grid is provided, or that a
        # native grid is cached that matches the dtype of the input array
        if lam is None and nu is None:
            if self.lam is None:
                raise exceptions.InconsistentArguments(
                    "No native frequency grid is cached. Provide lam/nu "
                    "or call prepare_for_grid first."
                )

            # The xs will be frequency values in Hz matching the input dtype
            xs = np.asarray((c / self.lam).to("Hz").value, dtype=input_dtype)
            space = "nu"

        # Frequencies provided, xs will be frequency values in Hz (if they
        # came with units we convert them in place, without units we assume
        # they are already in Hz)
        elif nu is not None:
            if has_units(nu):
                nu = unyt_to_ndview(nu, Hz)
            xs = np.asarray(nu, dtype=input_dtype)
            space = "nu"

        # Wavelengths provided, xs will be wavelength values in Angstrom
        # (again converted in place if they came with units)
        else:
            if has_units(lam):
                lam = unyt_to_ndview(lam, angstrom)
            xs = np.asarray(lam, dtype=input_dtype)
            space = "lam"

        # If nthreads is -1 we use all available threads
        if nthreads == -1:
            nthreads = os.cpu_count()

        # Ensure the input array last dimension matches the grid size
        if arr.shape[-1] != xs.shape[0]:
            raise exceptions.InconsistentArguments(
                "The shape of the integration grid and final axis of arr do "
                f"not match (arr.shape={arr.shape}, xs.shape={np.shape(xs)})."
            )

        # Get the cached weights and denominators for set of xs, or compute
        # and cache them if not already cached.
        weights, denominators, starts, ends = self._get_batched_weights(
            xs,
            space=space,
            method=integration_method,
        )

        # Get and return the photometry by applying the filter curves
        return compute_photometry(
            xs,
            arr,
            weights,
            denominators,
            starts,
            ends,
            nthreads,
            integration_method,
            resolve_out_dtype(out_dtype),
        )

    def unify_with_grid(self, grid, loop_spectra=False):
        """Unify a grid with this FilterCollection.

        This will interpolate the grid onto the wavelength grid of this
        FilterCollection.

        Args:
            grid (Grid):
                The grid to be unified with this FilterCollection.
            loop_spectra (bool):
                Flag for whether to do the interpolation over the whole
                grid, or loop over the first axes. The latter is less memory
                intensive, but slower. Defaults to False.
        """
        # Interpolate the grid onto this wavelength grid
        grid.interp_spectra(self.lam, loop_spectra)

    @accepts(lam=angstrom)
    @timed("FilterCollection.prepare_for_grid")
    def prepare_for_grid(self, lam=None):
        """Prepare filter integration caches for a wavelength grid.

        Args:
            lam (np.ndarray of float):
                The wavelength grid to prepare for. If None, the collection's
                current wavelength grid is used.
        """
        # Default to the collection's wavelength grid.
        if lam is None:
            lam = self.lam

        if lam is None:
            raise exceptions.InconsistentArguments(
                "Cannot prepare filters without a wavelength grid."
            )

        # Ensure filter transmission arrays match the target grid first.
        self.resample_filters(new_lam=lam, verbose=False)

        # Precompute both wavelength- and frequency-space integration data.
        for filt in self.filters.values():
            filt.prepare_for_grid(lam=lam)

        # Precompute collection-level batched weights and denominators.
        lam_vals = lam.ndview
        native_payload = self._batch_cache.get(("__native__",))
        if native_payload is None:
            raise exceptions.InconsistentArguments(
                "Failed to prepare native filter cache for this grid."
            )
        nu_vals = native_payload["nu_native"]
        self._get_batched_weights(lam_vals, space="lam", method="trapz")
        self._get_batched_weights(nu_vals, space="nu", method="trapz")

    def _transmission_curve_ax(self, ax, **kwargs):
        """Add filter transmission curves to a given axes.

        Args:
            ax  (matplotlib.axis):
                The axis to plot the transmission curves in.
            **kwargs (dict):
                Additional keyword arguments to pass to the plot function.
        """
        # TODO: Add colours

        # Loop over the filters plotting their curves.
        for key in self.filters:
            f = self.filters[key]
            ax.plot(f._lam, f.t, label=f.filter_code, **kwargs)

        # Label the axes
        ax.set_xlabel(r"$\rm \lambda/\AA$")
        ax.set_ylabel(r"$\rm T_{\lambda}$")

    def plot_transmission_curves(
        self,
        show=False,
        fig=None,
        ax=None,
        **kwargs,
    ):
        """Plot the transmission curves of all filters in the FilterCollection.

        Args:
            show (bool):
                Are we showing the output?
            fig (matplotlib.Figure):
                The matplotlib figure object to plot on. If None a new
                figure is created.
            ax (matplotlib.axis):
                The matplotlib axis object to plot on. If None a new axis
                is created.
            **kwargs (dict):
                Additional keyword arguments to pass to the plot function.

        Returns:
            fig (matplotlib.Figure)
                The matplotlib figure object containing the plot.
            ax obj (matplotlib.axis)
                The matplotlib axis object containing the plot.
        """
        # Set up figure
        if fig is None:
            fig = plt.figure(figsize=(5.0, 3.5))

        if ax is None:
            left = 0.1
            height = 0.8
            bottom = 0.15
            width = 0.85

            # Add an axis to hold plot
            ax = fig.add_axes((left, bottom, width, height))

        # Make plot
        self._transmission_curve_ax(ax, **kwargs)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            fancybox=True,
            shadow=True,
            ncol=3,
        )

        # Are we showing?
        if show:
            plt.show()

        return fig, ax

    def calc_pivot_lams(self):
        """Calculate the pivot wavelengths of all filters.

        Returns:
            pivot_lams (ndarray, float)
                An array containing the rest frame pivot wavelengths of each
                filter in the same order as self.filter_codes.
        """
        # Calculate each filters pivot wavelength
        pivot_lams = np.zeros(len(self)) * self.lam.units
        for ind, f in enumerate(self):
            pivot_lams[ind] = f.pivwv()

        return pivot_lams

    def calc_mean_lams(self):
        """Calculate the mean wavelengths of all filters.

        Returns:
            mean_lams (ndarray, float)
                An array containing the rest frame mean wavelengths of each
                filter in the same order as self.filter_codes.
        """
        # Calculate each filters pivot wavelength
        mean_lams = np.zeros(len(self)) * self.lam.units
        for ind, f in enumerate(self):
            mean_lams[ind] = f.meanwv()

        return mean_lams

    @property
    def mean_lams(self):
        """Return the mean wavelengths of all filters in the FilterCollection.

        Returns:
            mean_lams (ndarray, float)
                An array containing the rest frame mean wavelengths of each
                filter in the same order as self.filter_codes.
        """
        return self.calc_mean_lams()

    @property
    def pivot_lams(self):
        """Return the pivot wavelengths of all filters in the FilterCollection.

        Returns:
            pivot_lams (ndarray, float)
                An array containing the rest frame pivot wavelengths of each
                filter in the same order as self.filter_codes.
        """
        return self.calc_pivot_lams()

    @accepts(rest_frame_lam=angstrom)
    def find_filter(self, rest_frame_lam, redshift=None, method="pivot"):
        """Return the filter containing the passed rest frame wavelength.

        Takes a rest frame target wavelength and returns the filter that probes
        that wavelength.

        If a redshift is provided then the wavelength is shifted into the
        observer frame and the filter that probes that wavelength in the
        observed frame is returned.

        Three Methods are provided to decide which filter to return:
            "pivot" (default)  - The filter with the closest pivot wavelength
                                 is returned.
            "mean"             - The filter with the closest mean wavelength is
                                 returned.
            "transmission"     - The filter with the peak transmission at the
                                 wavelength is returned.

        Args:
            rest_frame_lam (unyt_quantity):
                The wavelength to find the nearest filter to.
            redshift (float):
                The redshift of the observation. None for rest_frame, defaults
                to None.
            method (str):
                The method to decide which filter to return. Either "pivot"
                (default), "mean", or "transmission".

        Returns:
            synthesizer.Filter
                The closest Filter in this FilterCollection. The filter-code
                of this filter is also printed.

        Raises:
            WavelengthOutOfRange:
                If the passed wavelength is out of range of any of the filters
                then an error is thrown.
        """
        # Are we working in a shifted frame or not?
        if redshift is not None:
            # Get the shifted wavelength
            lam = rest_frame_lam * (1 + redshift)

        else:
            # Get the rest frame wavelength
            lam = rest_frame_lam

        # Which method are we using?
        if method == "pivot":
            # Find the index of the closest pivot wavelength to lam
            ind = np.argmin(np.abs(self.pivot_lams - lam))

        elif method == "mean":
            # Find the index of the closest mean wavelength to lam
            ind = np.argmin(np.abs(self.mean_lams - lam))

        elif method == "transmission":
            # Compute the transmission in each filter at lam
            transmissions = np.zeros(len(self))
            for ind, f in enumerate(self):
                transmissions[ind] = f.t[np.argmin(np.abs(self.lam - lam))]

            # Find the index of the filter with the peak transmission
            ind = np.argmax(transmissions)

        else:
            raise exceptions.InconsistentArguments(
                "Method not recognized! Can be either 'pivot', "
                "'mean'' or 'transmission'"
            )

        # Get the filter code and object for the found filter
        fcode = self.filter_codes[ind]
        f = self.filters[fcode]

        # Get the transmission
        transmission = f.t[np.argmin(np.abs(self.lam - lam))]

        # Ensure the transmission is non-zero at the desired wavelength
        if transmission == 0:
            if method == "pivot" or method == "mean":
                if redshift is None:
                    raise exceptions.WavelengthOutOfRange(
                        "The wavelength "
                        f"(rest_frame_lam={rest_frame_lam:.2e} "
                        "Angstrom) has 0 transmission in the closest "
                        f"Filter ({fcode}). Try method='transmission'."
                    )
                else:
                    raise exceptions.WavelengthOutOfRange(
                        f"The wavelength (rest_frame_lam={rest_frame_lam:.2e} "
                        f"Angstrom, observed_lam={lam:.2e} Angstrom)"
                        " has 0 transmission in the closest "
                        f"Filter ({fcode}). Try method='transmission'."
                    )
            else:
                if redshift is None:
                    raise exceptions.WavelengthOutOfRange(
                        f"The wavelength (rest_frame_lam={rest_frame_lam:.2e} "
                        "Angstrom) does not fall in any Filters."
                    )
                else:
                    raise exceptions.WavelengthOutOfRange(
                        f"The wavelength (rest_frame_lam={rest_frame_lam:.2e} "
                        f"Angstrom, observed_lam={lam:.2e} Angstrom)"
                        " does not fall in any Filters."
                    )

        if redshift is None:
            print(
                "Filter containing rest_frame_lam=%.2e Angstrom: %s"
                % (lam, fcode)
            )
        else:
            print(
                "Filter containing rest_frame_lam=%.2e Angstrom "
                "(with observed wavelength=%.2e Angstrom): %s"
                % (rest_frame_lam, lam, fcode)
            )

        return f

    def _write_filters_to_group(self, hdf):
        """Write the filters to a HDF5 group.

        This is split off so that it can be called either from
        write_filters or when writing out an Instrument
        (instruments/Instrument.py).)

        Args:
            hdf (h5py.Group):
                The group to write the filters to.
        """
        # Create header group
        head = hdf.create_group("Header")

        # Include the Synthesizer version
        head.attrs["synthesizer_version"] = __version__

        # Write the FilterCollection attributes
        head.attrs["nfilters"] = self.nfilters

        # Write the wavelengths
        head.create_dataset("Wavelengths", data=self._lam)

        # Store the wavelength units
        head.attrs["Wavelength_units"] = str(self.lam.units)

        # Write the filter codes
        head.attrs["filter_codes"] = self.filter_codes

        # For each filter...
        for fcode, filt in self.filters.items():
            # Create the filter group
            f_grp = hdf.create_group(fcode.replace("/", "."))

            # Write out the filter type
            f_grp.attrs["filter_type"] = filt.filter_type

            # Write out the filter code
            f_grp.attrs["filter_code"] = filt.filter_code

            # Write out the type specific attributes
            if filt.filter_type == "SVO":
                f_grp.attrs["svo_url"] = filt.svo_url
                f_grp.attrs["observatory"] = filt.observatory
                f_grp.attrs["instrument"] = filt.instrument
                f_grp.attrs["filter_"] = filt.filter_
            elif filt.filter_type == "TopHat":
                if filt._lam_min is not None:
                    f_grp.attrs["lam_min"] = filt._lam_min
                    f_grp.attrs["lam_max"] = filt._lam_max
                else:
                    f_grp.attrs["lam_eff"] = filt._lam_eff
                    f_grp.attrs["lam_fwhm"] = filt._lam_fwhm

            # Create transmission dataset
            f_grp.create_dataset("Transmission", data=filt.t)

            # Persist the original wavelength and transmission curves whenever
            # they are available so loaded filters can be reharmonised onto the
            # collection grid if needed.
            if filt.original_lam is not None and filt.original_t is not None:
                f_grp.create_dataset(
                    "Original_Wavelength", data=filt._original_lam
                )
                f_grp.create_dataset(
                    "Original_Transmission", data=filt.original_t
                )

    def write_filters(self, path):
        """Write the current state of the FilterCollection to a HDF5 file.

        Args:
            path (str):
                The file path at which to save the FilterCollection.
        """
        # Open the HDF5 file  (will overwrite existing file at path)
        with h5py.File(path, "w") as hdf:
            # Write the Filters
            self._write_filters_to_group(hdf)


class Filter:
    """A container for a filter's transmission curve and wavelength array.

    A filter can either be retrieved from the
    `SVO database <http://svo2.cab.inta-csic.es/svo/theory/fps3/>`__,
    made from specific top hat filter properties, or made from a generic
    filter transmission curve and wavelength array.

    Also contains methods for calculating basic filter properties taken from
    `here <http://stsdas.stsci.edu/stsci_python_epydoc/SynphotManual.pdf>`__
    (page 42 (5.1))

    Attributes:
        filter_code (str):
            The full name defining this Filter.
        observatory (str):
            The name of the observatory
        instrument (str):
            The name of the instrument.
        filter_ (str):
            The name of the filter.
        filter_type (str):
            A string describing the filter type: "SVO", "TopHat", or "Generic".
        lam_min (Quantity)
            If a top hat filter: The minimum wavelength where transmission is
            nonzero.
        lam_max (Quantity)
            If a top hat filter: The maximum wavelength where transmission is
            nonzero.
        lam_eff (Quantity)
            If a top hat filter: The effective wavelength of the filter curve.
        lam_fwhm (Quantity)
            If a top hat filter: The FWHM of the filter curve.
        svo_url (str):
            If an SVO filter: the url from which the data was extracted.
        t (np.ndarray of float):
            The transmission curve.
        lam (Quantity, np.ndarray of float)
            The wavelength array for which the transmission is defined.
        nu (Quantity, np.ndarray of float)
            The frequency array for which the transmission is defined. Derived
            from self.lam.
        original_lam (Quantity, np.ndarray of float)
            The original wavelength extracted from SVO. In a non-SVO filter
            self.original_lam == self.lam.
        original_nu (Quantity, np.ndarray of float)
            The original frequency derived from self.original_lam. In a non-SVO
            filter self.original_nu == self.nu.
        original_t (np.ndarray of float):
            The original transmission extracted from SVO. In a non-SVO filter
            self.original_t == self.t.
    """

    # Define Quantitys
    lam_min = Quantity("wavelength")
    lam_max = Quantity("wavelength")
    lam_eff = Quantity("wavelength")
    lam_fwhm = Quantity("wavelength")
    lam = Quantity("wavelength")
    nu = Quantity("frequency")
    original_lam = Quantity("wavelength")
    original_nu = Quantity("frequency")

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    @accepts(
        lam_min=angstrom,
        lam_max=angstrom,
        lam_eff=angstrom,
        lam_fwhm=angstrom,
        new_lam=angstrom,
    )
    @timed("Filter.__init__")
    def __init__(
        self,
        filter_code,
        transmission=None,
        lam_min=None,
        lam_max=None,
        lam_eff=None,
        lam_fwhm=None,
        new_lam=None,
        hdf=None,
    ):
        """Initialise a filter.

        Args:
            filter_code (str):
                The full name defining this Filter.
            transmission : array-like (float):
                An array describing the filter's transmission curve. Only used
                for generic filters.
            lam_min (float):
                If a top hat filter: The minimum wavelength where transmission
                is nonzero.
            lam_max (float):
                If a top hat filter: The maximum wavelength where transmission
                is nonzero.
            lam_eff (float):
                If a top hat filter: The effective wavelength of the filter
                curve.
            lam_fwhm (float):
                If a top hat filter: The FWHM of the filter curve.
            new_lam (np.ndarray of float):
                The wavelength array for which the transmission is defined.
            hdf (h5py.Group):
                The HDF5 root group of a HDF5 file from which to load the
                filter.
        """
        # Metadata of this filter
        self.filter_code = filter_code
        self.observatory = None
        self.instrument = None
        self.filter_ = None
        self.filter_type = None

        # Properties for a top hat filter
        self.lam_min = lam_min
        self.lam_max = lam_max
        self.lam_eff = lam_eff
        self.lam_fwhm = lam_fwhm

        # Properties for a filter from SVO
        self.svo_url = None

        # Define transmission curve and wavelength (if provided) of this
        # filter.
        self.t = transmission
        self.lam = new_lam
        self.original_lam = new_lam
        self.original_t = transmission
        self._shifted_t = None
        self._integration_cache = FilterCache()
        self._native_grid_keys = {}

        # Are loading from a hdf5 group?
        if hdf is not None:
            self._load_filter_from_hdf5(hdf)

        # Is this a generic filter? (Everything other than the label is
        # defined above.)
        elif transmission is not None and new_lam is not None:
            self.filter_type = "Generic"

        # Is this a top hat filter?
        elif (lam_min is not None and lam_max is not None) or (
            lam_eff is not None and lam_fwhm is not None
        ):
            self._make_top_hat_filter()

        # Is this an SVO filter?
        elif "/" in filter_code and "." in filter_code:
            self._make_svo_filter()

        # Otherwise we haven't got a valid combination of inputs.
        else:
            raise exceptions.InconsistentArguments(
                "Invalid combination of filter inputs. \n For a generic "
                "filter provide a transmission and wavelength array. "
                "\nFor a filter from the SVO database provide a filter "
                "code of the form Observatory/Instrument.Filter that "
                "matches the database."
                " \nFor a top hat provide either a minimum and maximum "
                "wavelength or an effective wavelength and FWHM."
            )

        # Define the original wavelength and transmission for property
        # calculation later.
        if self.original_lam is None:
            self.original_lam = self.lam
        if self.original_t is None:
            self.original_t = self.t

        # Calculate frequencies
        self.nu = (c / self.lam).to("Hz").value
        self.original_nu = (c / self.original_lam).to("Hz").value
        self._update_native_grid_keys()

        # Ensure transmission curves are in a valid range (we expect 0-1,
        # some SVO curves return strange values above this e.g. ~60-80)
        self.clip_transmission()

    @property
    def transmission(self):
        """Alias for self.t."""
        return self.t

    def __add__(self, other_filter):
        """Add two filters together.

        This combines two filters into a new FilterCollection.

        Args:
            other_filter (Filter):
                The other filter to be added to this one.

        Returns:
            FilterCollection: The new FilterCollection containing both filters.
        """
        # Create a new FilterCollection with the two filters
        return FilterCollection(filters=[self, other_filter])

    def __str__(self):
        """Return a string representation of the Filter.

        Returns:
            str: A string representation of the Filter.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("Filter")

    def _load_filter_from_hdf5(self, hdf):
        """Load a filter from an HDF5 group.

        Args:
            hdf (h5py.Group):
                The HDF5 root group containing the filter data.
        """
        # Get the wavelength units
        lam_units = hdf["Header"].attrs["Wavelength_units"]

        # Get the filter group
        f_grp = hdf[self.filter_code.replace("/", ".")]

        # Get the filter type
        filter_type = f_grp.attrs["filter_type"]

        # Set wavelength array
        self.lam = unyt_array(hdf["Header"]["Wavelengths"][:], lam_units)

        # For SVO filters we don't want to send a request to the
        # database so instead instantiate it as a generic filter and
        # overwrite some attributes after the fact
        if filter_type == "SVO":
            # Set the SVO specific attributes
            self.filter_type = filter_type
            self.svo_url = f_grp.attrs["svo_url"]
            self.observatory = f_grp.attrs["observatory"]
            self.instrument = f_grp.attrs["instrument"]
            self.filter_ = f_grp.attrs["filter_"]
            self.original_lam = unyt_array(
                f_grp["Original_Wavelength"][:], lam_units
            )
            self.original_t = f_grp["Original_Transmission"][:]
            self.t = f_grp["Transmission"][:]

        elif filter_type == "TopHat":
            # For a top hat filter we can pass the related parameters
            # and build the filter as normal

            # Set up key word params, we have to do this to handle to
            # two methods for creating top hat filters
            tophat_dict = {
                key: None
                for key in [
                    "lam_min",
                    "lam_max",
                    "lam_eff",
                    "lam_fwhm",
                ]
            }

            # Loop over f_grp keys and set those that exist
            for key in f_grp.attrs.keys():
                if "lam" in key:
                    tophat_dict[key] = unyt_quantity(
                        f_grp.attrs[key],
                        lam_units,
                    )

            # Attach top hat properties
            for key, value in tophat_dict.items():
                setattr(self, key, value)

            # Finally, construct the top hat filter
            self._make_top_hat_filter()

        else:
            # For a generic filter just set the transmission and
            # wavelengths
            self.filter_type = filter_type
            self.t = f_grp["Transmission"][:]
            if "Original_Wavelength" in f_grp:
                self.original_lam = unyt_array(
                    f_grp["Original_Wavelength"][:], lam_units
                )
            if "Original_Transmission" in f_grp:
                self.original_t = f_grp["Original_Transmission"][:]

    def clip_transmission(self):
        """Clip transmission curve between 0 and 1.

        Some transmission curves from SVO can come with strange
        upper limits, the way we use them requires the maximum of a
        transmission curve is at most 1. So for one final check lets
        clip the transmission curve between 0 and 1
        """
        # Warn the user we are are doing this
        if self.t.max() > 1 or self.t.min() < 0:
            warn(
                "Out of range transmission values found "
                f"(min={self.t.min()}, max={self.t.max()}). "
                "Transmission will be clipped to [0-1]"
            )
            self.t = np.clip(self.t, 0, 1)

    def _make_top_hat_filter(self):
        """Make a top hat filter from the Filter's attributes."""
        # Define the type of this filter
        self.filter_type = "TopHat"

        # If filter has been defined with an effective wavelength and FWHM
        # calculate the minimum and maximum wavelength.
        if self.lam_eff is not None and self.lam_fwhm is not None:
            self.lam_min = self.lam_eff - (self.lam_fwhm / 2.0)
            self.lam_max = self.lam_eff + (self.lam_fwhm / 2.0)

        # Otherwise, use the explicit min and max

        # How much zero transmission do we want either side of the filter?
        # (1000 Angstrom, or the filter's own width if it is narrower than
        # that, otherwise the fixed number of points can't resolve it)
        pad = np.min([1000, self._lam_max - self._lam_min])

        # Define this top hat filters wavelength array if it hasn't been
        # provided (we never start below half the minimum wavelength, a
        # grid starting at 0 Angstrom gives NaN pivot and mean wavelengths)
        lam = np.linspace(
            np.max([self._lam_min / 2, self._lam_min - pad]),
            self._lam_max + pad,
            1000,
        )

        # Define the transmission curve (1 inside, 0 outside)
        self.t = np.zeros(len(lam))
        s = (lam > self.lam_min) & (lam <= self.lam_max)
        self.t[s] = 1.0

        # Ensure we actually have some transmission
        if self.t.sum() == 0:
            raise exceptions.InconsistentArguments(
                f"{self.filter_code} has no non-zero transmission "
                f"(lam_min={self.lam_min}, lam_max={self.lam_max}). "
                f"Consider removing this filter ({self.filter_code}) "
                "or extending the wavelength range."
            )

        # Set the original arrays to the current arrays (they are the same
        # for a top hat filter)
        self.original_lam = lam
        self.original_t = self.t

        # Do we have a new wavelength array to interpolate onto?
        if isinstance(self._lam, np.ndarray):
            self._interpolate_wavelength()
        else:
            self.lam = self.original_lam
            self.t = self.original_t

    def _make_svo_filter(self):
        """Intialise a Filter from the SVO database.

        Retrieve a filter's data from the SVO database based on the Filter's
        attributes.

        Raises:
            SVOFilterNotFound
                If a filter code cannot be matched to a database entry or a
                connection cannot be made to the database and error is thrown.
        """
        # Define the type of this filter
        self.filter_type = "SVO"

        # Get the information stored in the filter code
        self.observatory = self.filter_code.split("/")[0]
        self.instrument = self.filter_code.split("/")[1].split(".")[0]
        self.filter_ = self.filter_code.split(".")[-1]

        # Read directly from the SVO archive.
        self.svo_url = (
            f"http://svo2.cab.inta-csic.es/theory/"
            f"fps/fps.php?ID={self.observatory}/"
            f"{self.instrument}.{self.filter_}"
        )

        # Check the SVO filter cache to avoid unnecessary requests.
        cache_key = self.filter_code.replace("/", "_")
        cache_dir = get_svo_filter_cache_dir()
        cache_file = cache_dir / f"{cache_key}.hdf5"
        if cache_file.exists():
            try:
                with h5py.File(cache_file, "r") as f:
                    self.original_lam = f["wavelength"][:]
                    self.original_t = f["transmission"][:]
                    self.svo_url = f.attrs["svo_url"]
                if isinstance(self._lam, np.ndarray):
                    self._interpolate_wavelength()
                else:
                    self.lam = self.original_lam
                    self.t = self.original_t
                return
            except Exception:
                pass  # Corrupt cache; fall through to HTTP request

        # Check the CI HDF5 cache (a single file with all filters).
        ci_cache_file = cache_dir / "ci_svo_filter_cache.hdf5"
        if ci_cache_file.exists():
            try:
                with h5py.File(ci_cache_file, "r") as f:
                    grp_key = cache_key
                    if grp_key in f:
                        self.original_lam = f[grp_key]["wavelength"][:]
                        self.original_t = f[grp_key]["transmission"][:]
                        attr_key = f"{grp_key}_svo_url"
                        if attr_key in f.attrs:
                            self.svo_url = f.attrs[attr_key]
                        if isinstance(self._lam, np.ndarray):
                            self._interpolate_wavelength()
                        else:
                            self.lam = self.original_lam
                            self.t = self.original_t
                        return
            except Exception:
                pass  # Corrupt CI cache; fall through to HTTP request

        # Make a request for the data and handle a failure more informatively
        try:
            with urllib.request.urlopen(self.svo_url) as f:
                # Get the root of the XML tree
                root = ElementTree.parse(f).getroot()

                # Find the unit data
                field = root.find(".//*[@name='Transmission']")

                # Find the Table data
                data = root.find(".//TABLEDATA")

        except URLError:
            raise exceptions.SVOInaccessible(
                (
                    f"The SVO Database at {self.svo_url} "
                    "is not responding. Is it down?"
                )
            )

        # Throw an error if we didn't find the filter.
        if field is None:
            raise exceptions.SVOFilterNotFound(
                (
                    f"Filter ({self.filter_code}) not in the database. "
                    "Double check the database: http://svo2.cab.inta-csic.es/"
                    "svo/theory/fps3/. This could also mean you have no"
                    " connection."
                )
            )

        # An effective area is the transmission curve scaled by the
        # collecting area, flag it so we can normalise it below
        unit = field.attrib["unit"]
        is_effective_area = unit in ["m2", "cm2"]

        if unit not in ["", "ephot"] and not is_effective_area:
            raise exceptions.SVOTransmissionHasUnits(
                (
                    f"The SVO filter at {self.svo_url} has "
                    f"units {unit}, which should not be "
                    "the case for a transmission curve. Please check "
                    "that the filter you are querying returns "
                    "the transmission / response."
                )
            )

        # Extract the wavelength and transmission given by SVO
        self.original_lam = np.array(
            [float(child.findall("TD")[0].text) for child in data]
        )

        self.original_t = np.array(
            [float(child.findall("TD")[1].text) for child in data]
        )

        # Normalise an effective area by its peak. Photometry only depends
        # on the shape of the curve so this is equivalent to dividing by the
        # collecting area.
        if is_effective_area:
            self.original_t /= self.original_t.max()

        # Cache the response for future use.
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with h5py.File(cache_file, "w") as f:
                f.create_dataset("wavelength", data=self.original_lam)
                f.create_dataset("transmission", data=self.original_t)
                f.attrs["svo_url"] = self.svo_url
        except Exception:
            pass  # Cache write failure is non-fatal

        # If a new wavelength grid is provided, interpolate
        # the transmission curve on to that grid
        if isinstance(self._lam, np.ndarray):
            self._interpolate_wavelength()
        else:
            self.lam = self.original_lam
            self.t = self.original_t

    @accepts(new_lam=angstrom)
    @timed("Filter._interpolate_wavelength")
    def _interpolate_wavelength(self, new_lam=None):
        """Interpolate a the transmission curve onto the a wavelength array.

        Args:
            new_lam (np.ndarray of float):
                The wavelength array to interpolate onto. If None self.lam
                is used.

        Returns:
            array-like (float):
                Transmission curve interpolated onto the new wavelength array.
        """
        # If we've been handed a wavelength array we must overwrite the current
        # one.
        if new_lam is not None:
            # Warn the user if we're about to truncate the existing wavelength
            # array.
            truncated = False
            if new_lam.min() > self.original_lam[self.original_t > 0].min():
                truncated = True
            if new_lam.max() < self.original_lam[self.original_t > 0].max():
                truncated = True
            if truncated:
                warn(
                    f"{self.filter_code} will be truncated where "
                    "transmission is non-zero "
                    "(old_lam_bounds = "
                    f"({self.lam[self.t > 0].min():.2e}, "
                    f"{self.lam[self.t > 0].max():.2e}), "
                    "new_lam_bounds = "
                    f"({new_lam.min():.2e}, {new_lam.max():.2e}))"
                )

            self.lam = new_lam

        # Perform interpolation
        self.t = np.interp(
            self._lam,
            self._original_lam,
            self.original_t,
            left=0.0,
            right=0.0,
        )

        # Ensure we don't have 0 transmission
        if self.t.sum() == 0:
            raise exceptions.InconsistentWavelengths(
                "Interpolated transmission curve has no non-zero values. "
                f"Consider removing this filter ({self.filter_code}), "
                "extending the wavelength range or increasing the "
                "wavelength."
            )

        # And ensure transmission is in expected range
        self.clip_transmission()

        # Keep dependent frequency grid in sync with the wavelength grid.
        self.nu = (c / self.lam).to("Hz").value
        self._update_native_grid_keys()

        # Reset any cached integration data because the transmission curve has
        # changed.
        self._reset_integration_cache()

    def _reset_integration_cache(self):
        """Clear cached integration data."""
        self._integration_cache.clear()

    def _update_native_grid_keys(self):
        """Update signatures for native wavelength/frequency grids."""
        self._native_grid_keys = {
            "lam": self._grid_cache_key(self._lam, "lam"),
            "nu": self._grid_cache_key(self._nu, "nu"),
        }

    def _grid_cache_key(self, xs, space):
        """Build a cache key for a grid array."""
        return FilterCache.key(xs, space)

    def _interpolate_transmission(self, xs, original_xs):
        """Interpolate the transmission curve onto a target grid."""
        xp = original_xs
        fp = self.original_t
        x_eval = xs

        # np.interp requires ascending xp; frequencies are often descending.
        if xp[0] > xp[-1]:
            xp = xp[::-1]
            fp = fp[::-1]

        # Preserve x ordering from caller while still feeding ascending x to
        # np.interp.
        if x_eval[0] > x_eval[-1]:
            return np.interp(x_eval[::-1], xp, fp, left=0.0, right=0.0)[::-1]

        return np.interp(x_eval, xp, fp, left=0.0, right=0.0)

    def _is_native_grid(self, xs, space):
        """Return whether xs matches this filter's native grid in space."""
        xarr = xs
        if self._grid_cache_key(xarr, space) != self._native_grid_keys[space]:
            return False
        return True

    @timed("Filter._get_weighted_integration_data")
    def _get_weighted_integration_data(self, xs, original_xs, space):
        """Return transmission and integration weights for a target grid."""
        # Fast-path: if xs matches the filter's native grid, we can use self.t
        # directly and avoid interpolation.
        if self._is_native_grid(xs, space):
            xarr = xs
            native_key = self._native_grid_keys[space]
            cached_native = self._integration_cache.get(native_key)
            if cached_native is not None:
                return (
                    cached_native["t"],
                    cached_native["weights"],
                    cached_native["has_transmission"],
                )

            weights = self.t / xarr
            has_transmission = np.any(weights != 0)

            self._integration_cache.set(
                native_key,
                {
                    "t": self.t,
                    "weights": weights,
                    "has_transmission": has_transmission,
                },
            )

            return (
                self.t,
                weights,
                has_transmission,
            )

        # General path: reuse cached interpolation if the grid buffer matches.
        xarr = xs
        cache_key = self._grid_cache_key(xarr, space)
        cached = self._integration_cache.get(cache_key)
        if cached is not None:
            return (
                cached["t"],
                cached["weights"],
                cached["has_transmission"],
            )

        t = self._interpolate_transmission(xarr, original_xs)
        weights = t / xarr
        has_transmission = np.any(weights != 0)

        self._integration_cache.set(
            cache_key,
            {
                "t": t,
                "weights": weights,
                "has_transmission": has_transmission,
            },
        )

        return (
            t,
            weights,
            has_transmission,
        )

    @accepts(lam=angstrom)
    @timed("Filter.prepare_for_grid")
    def prepare_for_grid(self, lam=None, nu=None):
        """Precompute interpolation/weight data for a target grid.

        If both lam and nu are None, this prepares the filter's native grid.

        Args:
            lam (np.ndarray of float): Wavelength grid.
            nu (np.ndarray of float): Frequency grid.
        """
        if lam is None and nu is None:
            # Prepare native wavelength and frequency grids.
            self._get_weighted_integration_data(
                self._lam, self._original_lam, "lam"
            )
            self._get_weighted_integration_data(
                self._nu, self._original_nu, "nu"
            )
            return

        if lam is not None:
            xs = lam.ndview
            self._get_weighted_integration_data(xs, self._original_lam, "lam")
            # If we have a wavelength grid we can also precompute the matching
            # frequency-grid cache entries.
            nu = (c / (xs * angstrom)).to("Hz")
            self._get_weighted_integration_data(
                nu.value,
                self._original_nu,
                "nu",
            )

        if nu is not None:
            self._get_weighted_integration_data(
                nu.ndview, self._original_nu, "nu"
            )

    def _resolve_integration_grid(self, lam=None, nu=None):
        """Resolve integration grid arrays for filter convolution.

        Handles whether wavelengths or frequencies were passed.

        Returns:
            tuple[np.ndarray, np.ndarray, str]:
                The integration grid, corresponding original grid,
                and integration space label ("lam" or "nu").
        """
        if lam is None and nu is None:
            return self._nu, self._original_nu, "nu"

        if nu is not None:
            if lam is not None:
                warn(
                    "Both wavelengths and frequencies were provided, "
                    "frequencies take priority over wavelengths for "
                    "filter convolution."
                )

            return nu.ndview, self._original_nu, "nu"

        return lam.ndview, self._original_lam, "lam"

    @accepts(lam=angstrom, nu=Hz)
    def apply_filter(
        self,
        arr,
        lam=None,
        nu=None,
        verbose=True,
        nthreads=1,
        integration_method="trapz",
    ):
        """Apply the transmission curve to any array.

        Applies this filter's transmission curve to an arbitrary dimensioned
        array returning the sum of the array convolved with the filter
        transmission curve along the wavelength axis (final axis).

        If no wavelength or frequency array is provided then the filters rest
        frame frequency is assumed.

        To apply to llam or flam, wavelengths must be provided. To apply to
        lnu or fnu frequencies must be provided.

        Args:
            arr (np.ndarray of float):
                The array to convolve with the filter's transmission curve. Can
                be any dimension but wavelength must be the final axis.
            lam (unyt_array/np.ndarray of float):
                The wavelength array to integrate with respect to.
                Defaults to the rest frame frequency if neither lams or nus are
                provided.
            nu  (unyt_array/np.ndarray of float):
                The frequency array to integrate with respect to.
                Defaults to the rest frame frequency if neither lams or nus are
                provided.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use in the integration. If -1 then
                all available threads are used. Defaults to 1.
            integration_method (str):
                The method to use in the integration. Can be either "trapz"
                or "simps". Defaults to "trapz".

        Returns:
            float:
                The array (arr) convolved with the transmission curve
                and summed along the wavelength axis.

        Raises:
            ValueError:
                If the shape of the transmission and wavelength array differ
                the convolution cannot be done.
            InconsistentArguments:
                If `integration_method` is an incompatible option an error
                is raised.
        """
        # Validate integration method
        xs, original_xs, space = self._resolve_integration_grid(lam, nu)

        # Ensure the xs array and arr are a compatible shape
        if arr.shape[-1] != xs.shape[0]:
            raise exceptions.InconsistentArguments(
                "The shape of the transmission curve and the final axis of "
                "the array to be convolved do not match. "
                f"(arr.shape={arr.shape}, xs.shape={xs.shape})"
            )

        # Get transmission and weights, using cached/prepared values where
        # possible.
        t, weights, has_transmission = self._get_weighted_integration_data(
            xs, original_xs, space
        )

        # Store this shifted transmission for external diagnostics/inspection.
        self._shifted_t = t

        # If there is no transmission on this grid, avoid C extension calls.
        if not has_transmission:
            if arr.shape[0] > 0:
                warn(f"{self.filter_code} outside of emission array.")
            return np.zeros(arr.shape[:-1]) if arr.ndim > 1 else 0

        # Integrate in one weighted pass over the final axis.
        sum_in_band = integrate_weighted_last_axis(
            xs,
            arr,
            weights,
            nthreads=nthreads,
            method=integration_method,
        )

        return sum_in_band

    def pivwv(self):
        """Calculate the pivot wavelength.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float:
                Pivot wavelength.
        """
        return (
            np.sqrt(
                trapezoid(
                    self._original_lam * self.original_t, x=self._original_lam
                )
                / trapezoid(
                    self.original_t / self._original_lam, x=self._original_lam
                )
            )
            * self.original_lam.units
        )

    def pivT(self):
        """Calculate the transmission at the pivot wavelength.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float:
                Transmission at pivot wavelength.
        """
        return np.interp(
            self.pivwv().value, self._original_lam, self.original_t
        )

    def meanwv(self):
        """Calculate the mean wavelength.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float:
                Mean wavelength.
        """
        return (
            np.exp(
                trapezoid(
                    np.log(self._original_lam)
                    * self.original_t
                    / self._original_lam,
                    x=self._original_lam,
                )
                / trapezoid(
                    self.original_t / self._original_lam, x=self._original_lam
                )
            )
            * self.original_lam.units
        )

    def bandw(self):
        """Calculate the bandwidth.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float:
                The bandwidth.
        """
        # Calculate the left and right hand side.
        A = np.sqrt(
            trapezoid(
                (np.log(self._original_lam / self.meanwv().value) ** 2)
                * self.original_t
                / self._original_lam,
                x=self._original_lam,
            )
        )

        B = np.sqrt(
            trapezoid(
                self.original_t / self._original_lam, x=self._original_lam
            )
        )

        return self.meanwv() * (A / B)

    def fwhm(self):
        """Calculate the FWHM.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float
                The FWHM of the filter.
        """
        return np.sqrt(8.0 * np.log(2)) * self.bandw()

    def Tpeak(self):
        """Calculate the peak transmission.

        For an SVO filter this uses the transmission from the database.

        Returns:
            float
                The peak transmission.
        """
        return np.max(self.original_t)

    def rectw(self):
        """Calculate the rectangular width.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float
                The rectangular width.
        """
        return trapezoid(self.original_t, x=self._original_lam) / self.Tpeak()

    def max(self):
        """Calculate the longest wavelength with transmission >0.01.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float
                The maximum wavelength at which transmission is nonzero.
        """
        return self.original_lam[self.original_t > 1e-2][-1]

    def min(self):
        """Calculate the shortest wavelength with transmission >0.01.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float
                The minimum wavelength at which transmission is nonzero.
        """
        return self.original_lam[self.original_t > 1e-2][0]

    def mnmx(self):
        """Calculate the minimum and maximum wavelengths.

        For an SVO filter this uses the wavelength and transmission from
        the database.

        Returns:
            float
                The minimum wavelength.
            float
                The maximum wavelength.
        """
        return (self.original_lam.min(), self.original_lam.max())
