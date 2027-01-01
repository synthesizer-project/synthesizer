"""The Grid class containing tabulated spectral and line data.

This object underpins all of Synthesizer function which generates synthetic
spectra and line luminosities from models or simulation outputs. The Grid
object contains attributes and methods for interfacing with spectral and line
grids.

The grids themselves use a standardised HDF5 format which can be generated
using the syncretize sister package.

Example usage:

    from synthesizer import Grid

    # Load a grid
    grid = Grid("bc03_salpeter")

    # Get the axes of the grid
    print(grid.axes)

    # Get the spectra grid
    print(grid.spectra)
"""

import copy

import cmasher as cmr
import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm
from scipy.interpolate import interp1d
from spectres import spectres
from unyt import Hz, Lsun, Unit, angstrom, erg, s, unyt_array, unyt_quantity
from unyt.dimensions import mass as mass_dim

from synthesizer import exceptions
from synthesizer.data.initialise import get_grids_dir
from synthesizer.emissions import LineCollection, Sed
from synthesizer.extensions.grid_interpolation import interpolate_grid_array
from synthesizer.synth_warnings import warn
from synthesizer.units import (
    Quantity,
    Units,
    accepts,
    deepcopy_with_shared_units,
    get_array_quantity_view,
    get_quantity_unit,
    unyt_to_ndview,
)
from synthesizer.utils.ascii_table import TableFormatter
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import (
    convert_array_dtype,
    max_abs,
    resolve_out_dtype,
    verify_out_precision,
)
from synthesizer.utils.util_funcs import as_contiguous


class Grid:
    """The Grid class containing tabulated spectral and line data.

    This object contains attributes and methods for reading and
    manipulating the spectral grids which underpin all spectra/line
    generation in synthesizer.

    Attributes:
        grid_dir (str):
            The directory containing the grid HDF5 file.
        grid_name (str):
            The name of the grid (as defined by the file name)
            with no extension.
        grid_ext (str):
            The grid extension. Either ".hdf5" or ".h5". If the passed
            grid_name has no extension then ".hdf5" is assumed.
        grid_filename (str):
            The full path to the grid file.
        available_lines (bool/list)
            A list of lines on the Grid.
        available_spectra (bool/list)
            A list of spectra on the Grid.
        lam (Quantity, float)
            The wavelengths at which the spectra are defined.
        spectra (dict, np.ndarray of float)
            The spectra array from the grid. This is an N-dimensional
            grid where N is the number of axes of the SPS grid. The final
            dimension is always wavelength.
        line_lams (dict, dist, float)
            A dictionary of line wavelengths.
        line_lums (dict, dict, float)
            A dictionary of line luminosities.
        line_conts (dict, dict, float)
            A dictionary of line continuum luminosities.
        parameters (dict):
            A dictionary containing the grid's parameters used in its
            generation.
        axes (list, str)
            A list of the names of the spectral grid axes.
        naxes
            The number of axes the spectral grid has.
        logQ10 (dict):
            A dictionary of ionisation Q parameters. (DEPRECATED)
        log10_specific_ionising_luminosity (dict):
            A dictionary of log10 specific ionising luminosities.
        <grid_axis> (np.ndarray of float):
            A Grid will always contain 1D arrays corresponding to the axes
            of the spectral grid. These are read dynamically from the HDF5
            file so can be anything but usually contain at least stellar ages
            and stellar metallicity.
    """

    # Define Quantities
    lam = Quantity("wavelength")
    line_lams = Quantity("wavelength")

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    @accepts(new_lam=angstrom)
    @timed("Grid.__init__")
    def __init__(
        self,
        grid_name,
        grid_dir=None,
        ignore_spectra=False,
        spectra_to_read=None,
        ignore_lines=False,
        new_lam=None,
        lam_lims=(),
        use_precision=None,
        spectra_group=None,
    ):
        """Initialise the grid object.

        This will open the grid file and extract the axes, spectra (if
        requested), and lines (if requested) and any other relevant data.

        Args:
            grid_name (str):
                The file name of the grid (if no extension is provided then
                hdf5 is assumed).
            grid_dir (str):
                The file path to the directory containing the grid file.
            ignore_spectra (bool):
                Should we ignore spectra (i.e. not load them into the Grid)?
            spectra_to_read (list):
                A list of spectra to read in. If None then all available
                spectra will be read. Default is None.
            ignore_lines (bool):
                Should we ignore lines  (i.e. not load them into the Grid)?
            new_lam (np.ndarray of float):
                An optional user defined wavelength array the spectra will be
                interpolated onto, see Grid.interp_spectra.
            lam_lims (tuple, float):
                A tuple of the lower and upper wavelength limits to truncate
                the grid to (i.e. (lower_lam, upper_lam)). If new_lam is
                provided these limits will be ignored.
            use_precision (np.dtype/type/None):
                If provided, coerce the loaded grid arrays to either
                ``np.float32`` or ``np.float64`` in place before returning.
            spectra_group (str/None):
                The HDF5 group to read the spectra from. If None (the
                default), "spectra" is used, falling back to
                "extinction_curves" for dust grids. Dust grids holding more
                than one kind of curve (e.g. "attenuation_curves") can select
                one here.
        """
        # Which HDF5 group holds the spectra (None means auto-detect)
        self._spectra_group = spectra_group

        # Get the grid file path data
        self.grid_dir = ""
        self.grid_name = ""
        self.grid_ext = "hdf5"  # can be updated if grid_name has an extension
        self._parse_grid_path(grid_dir, grid_name)

        # Prepare lists of available lines, spectra, and emissions
        self.available_lines = []
        self.available_spectra_emissions = []
        self.available_line_emissions = []
        self.available_emissions = []

        # Set up property flags. These will be set when their property methods
        # are first called to avoid reading the file too often.
        self._reprocessed = None
        self._lines_available = None
        self._ignore_lines = ignore_lines

        # Set up spectra and lines dictionaries (if we don't read them they'll
        # just stay as empty dicts).
        self.lam = None
        self.spectra = {}
        self.line_lams = None
        self.line_lums = {}
        self.line_conts = {}

        # Set up cache for stellar fraction
        self._stellar_frac = None

        # Track the target floating-point dtype for all loaded arrays. We
        # resolve this before reading anything so HDF5 datasets are converted
        # during the read itself, avoiding a float64 copy of the whole grid
        # when a reduced precision is requested.
        if use_precision is not None:
            self._dtype = np.dtype(use_precision)
            if self._dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                raise exceptions.InconsistentArguments(
                    "use_precision must be either np.float32 or np.float64"
                )
        else:
            self._dtype = np.dtype(np.float64)

        # Get the axes of the grid from the HDF5 file
        self.axes = []  # axes names
        self._axes_values = {}
        self._axes_units = {}
        self._extract_axes = []
        self._extract_axes_values = {}
        self._get_axes()

        # Read in the metadata
        self._weight_var = None
        self._model_metadata = {}
        self._get_grid_metadata()

        # Get the ionising luminosity (if available)
        self._get_ionising_luminosity()

        # Read in spectra
        if not ignore_spectra:
            self._get_spectra_grid(spectra_to_read)

            # Save the spectra keys as available emissions
            self.available_spectra_emissions = list(self.spectra.keys())

            # Prepare the wavelength axis (if new_lam and lam_lims are all
            # None, this will do nothing, leaving the grid's wavelength array
            # as it is in the HDF5 file).
            self._prepare_lam_axis(new_lam, lam_lims)

        # Read in lines but only if the grid has been reprocessed
        if not ignore_lines and self.reprocessed:
            self._get_lines_grid()

            # Save the line lums keys as available emissions
            self.available_line_emissions = list(self.line_lums.keys())

        # Combine the two emissions lists and remove repeats
        self.available_emissions = list(
            set(
                self.available_line_emissions
                + self.available_spectra_emissions
            )
        )

        # Convert the grid to match Synthesizer's internal units
        self._convert_grid_to_internal_units()

        # If a precision has been passed we need to coerce everything
        # on the grid to this precision. We do this inplace at this point
        # because we want to modify self
        if use_precision is not None:
            self.convert_precision(use_precision, inplace=True)

        # Record the largest absolute value in each emission array
        self._compute_max_grid_values()

    def _compute_max_grid_values(self):
        """Record the largest absolute value in each emission array.

        These bound the values extraction can produce, which lets it skip
        scanning reduced precision outputs for overflow (see
        utils.precision.weighted_sum_fits). Grid methods that change the
        arrays' values call this again.

        NOTE: If you assign to or modify the spectra or line arrays directly,
        call this afterwards so the bounds stay valid.
        """
        self._max_grid_values = {
            "spectra": {k: max_abs(v) for k, v in self.spectra.items()},
            "line_lum": {k: max_abs(v) for k, v in self.line_lums.items()},
            "line_cont": {k: max_abs(v) for k, v in self.line_conts.items()},
        }

    def _convert_grid_to_internal_units(self):
        """Convert the grid to match Synthesizer's internal units.

        Extraction multiplies raw weights (in Synthesizer's internal units)
        by raw grid values, so the grid must be expressed in those units.
        The conversions are done in place.
        """
        self._convert_weight_to_internal_units()
        self._convert_line_lums_to_internal_units()

    def _convert_weight_to_internal_units(self):
        """Rescale luminosity weighted grids to the internal luminosity unit.

        AGN grids are normalised per erg/s of bolometric luminosity, but
        bolometric luminosities are stored in the internal luminosity unit
        (Lsun by default), so the grid is rescaled to be per internal unit.
        """
        if self._weight_var not in (
            "bolometric_luminosity",
            "bolometric_luminosities",
        ):
            return

        factor = unyt_quantity(1.0, Units().luminosity).to_value("erg/s")
        for spectra in self.spectra.values():
            spectra *= factor
        for cont in self.line_conts.values():
            cont *= factor
        for lum in self.line_lums.values():
            lum *= factor
        for log10_lum in getattr(
            self, "log10_specific_ionising_lum", {}
        ).values():
            log10_lum += np.log10(factor)

    def _convert_line_lums_to_internal_units(self):
        """Convert the line luminosities to the internal luminosity unit.

        Line luminosities are stored in erg/s, which overflows float32 once
        multiplied by the weights of realistic populations; in the internal
        unit (Lsun by default) they fit.
        """
        for lum in self.line_lums.values():
            lum.convert_to_units(Units().luminosity)

    def _read_floats(self, dset):
        """Read an HDF5 dataset, converting floats to the target dtype.

        The conversion happens during the read itself (via h5py's astype)
        so a float64 copy of the data is never materialised when a reduced
        precision has been requested.

        Args:
            dset (h5py.Dataset):
                The dataset to read.

        Returns:
            np.ndarray:
                The dataset contents at the grid's target dtype (non-float
                datasets are returned unchanged).
        """
        if (
            np.issubdtype(dset.dtype, np.floating)
            and dset.dtype != self._dtype
        ):
            return dset.astype(self._dtype)[...]
        return dset[...]

    def _read_float_axis(self, dset):
        """Read a grid axis from an HDF5 dataset along with its units.

        Axes are read like any other floating point dataset (see
        _read_floats), with one exception: mass axes. Grid files store these
        in whatever units the grid was made with but unyt treats Msun as a
        composite unit made up of kg. When logged this can lead to values in
        the range of 38 when values are expected in the range of 0-10 (i.e.
        kg vs Msun). To avoid this we convert any mass axes to the internal
        mass unit (Msun) before returning them just to be sure. Note that
        this is safe for grids made with pure Msun (in the galactic base)
        units.

        The conversion is done before the values are reduced to the grid's
        precision since masses in kg (~1e39 for black holes) exceed the
        float32 range.

        Args:
            dset (h5py.Dataset):
                The axis dataset to read.

        Returns:
            tuple
                The axis values (at the grid's target dtype) and their units
                (as a string, matching the Units attribute of the file).
        """
        # What are the units of this axis?
        units = dset.attrs.get("Units")

        # Anything without units (including the "None" and empty string
        # sentinels) or that isn't a mass can be read as is, reducing the
        # precision during the read itself
        if units in (None, "None", "") or Unit(units).dimensions != mass_dim:
            return self._read_floats(dset), units

        # Mass axes are read at the precision they were stored at, converted
        # to the internal mass unit, and only then reduced to the grid's
        # precision (the axes are tiny so this intermediate copy is cheap)
        mass_units = Units().mass
        values = unyt_array(dset[...], units).to_value(mass_units)
        return values.astype(self._dtype), str(mass_units)

    def _ensure_axis_data_contiguous(self):
        """Ensure stored axis arrays are contiguous."""
        for axis_name in self.axes:
            self._axes_values[axis_name] = as_contiguous(
                self._axes_values[axis_name]
            )

        for axis_name in self._extract_axes:
            self._extract_axes_values[axis_name] = as_contiguous(
                self._extract_axes_values[axis_name]
            )

    def _ensure_spectra_data_contiguous(self):
        """Ensure stored spectra arrays and wavelengths are contiguous."""
        if self.lam is not None:
            self.lam = as_contiguous(self.lam)

        for spectra_id in self.spectra:
            self.spectra[spectra_id] = as_contiguous(self.spectra[spectra_id])

    def _ensure_line_data_contiguous(self):
        """Ensure stored line arrays and wavelengths are contiguous."""
        if self.line_lams is not None:
            self.line_lams = as_contiguous(self.line_lams)

        for spectra_id in self.line_lums:
            self.line_lums[spectra_id] = as_contiguous(
                self.line_lums[spectra_id]
            )
        for spectra_id in self.line_conts:
            self.line_conts[spectra_id] = as_contiguous(
                self.line_conts[spectra_id]
            )

    @property
    def available_spectra(self):
        """Return a list of available emission types.

        For spectra, these are the available spectra.
        """
        return self.available_spectra_emissions

    def _parse_grid_path(self, grid_dir, grid_name):
        """Parse the grid path and set the grid directory and filename."""
        # If we haven't been given a grid directory, assume the grid is in
        # the package's "data/grids" directory.
        if grid_dir is None:
            grid_dir = get_grids_dir()

        # Ensure the grid directory is a string
        grid_dir = str(grid_dir)

        # Store the grid directory
        self.grid_dir = grid_dir

        # Have we been passed an extension?
        grid_name_split = grid_name.split(".")[-1]
        ext = grid_name_split[-1]
        if ext == "hdf5" or ext == "h5":
            self.grid_ext = ext

        # Strip the extension off the name (harmless if no extension)
        self.grid_name = grid_name.replace(f".{self.grid_ext}", "")

        # Construct the full path
        self.grid_filename = (
            f"{self.grid_dir}/{self.grid_name}.{self.grid_ext}"
        )

    def _get_grid_metadata(self):
        """Unpack the grids metadata into the Grid."""
        # Open the file
        with h5py.File(self.grid_filename, "r") as hf:
            # What component variable do we need to weight by for the
            # emission in the grid?
            self._weight_var = hf.attrs.get("WeightVariable")
            if self._weight_var == "None":
                self._weight_var = None

            # Loop over the Model metadata stored in the Model group
            # and store it in the Grid object
            if "Model" in hf:
                for key, value in hf["Model"].attrs.items():
                    self._model_metadata[key] = value

            # Attach all the root level attribtues to the grid object
            for k, v in hf.attrs.items():
                # Skip the axes attribute as we've already read that
                if k == "axes" or k == "WeightVariable":
                    continue
                setattr(self, k, v)

    def __getattr__(self, name):
        """Return an attribute handling arbitrary axis names.

        This method allows for the dynamic extraction of axes with units,
        either logged or not.
        """
        # First up, do we just have the attribute and it isn't an axis?
        if name in self.__dict__:
            return self.__dict__[name]

        # Check if axes attribute exists to avoid recursion
        if "axes" not in self.__dict__:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        # If we have the axis name, return the axis with units.
        if name in self.axes:
            return unyt_array(self._axes_values[name], self._axes_units[name])

        # It might be a Quantity style unitless request.
        elif name[1:] in self.axes:
            return self._axes_values[name[1:]]

        # Are we doing a log10 request?
        elif name[:5] == "log10" and name[5:] in self.axes:
            return np.log10(self._axes_values[name[5:]])

        # If we get here, we don't have the attribute
        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )

    def _get_axes(self):
        """Get the grid axes from the HDF5 file."""
        # Get basic info of the grid
        with h5py.File(self.grid_filename, "r") as hf:
            # Get list of axes
            axes = list(hf.attrs["axes"])

            # Set the values of each axis as an attribute
            # e.g. self.log10age == hdf["axes"]["log10age"]
            for axis in axes:
                log_axis = hf["axes"][axis].attrs.get("log_on_read")

                if "log10" in axis:
                    raise exceptions.GridError(
                        "Logged axes are no longer supported because "
                        "of ambiguous units. Please update your grid file."
                    )

                # Get the values and their units (mass axes are converted to
                # the internal mass unit so they match the emitter masses
                # they are compared against during extraction)
                values, axis_units = self._read_float_axis(hf["axes"][axis])

                # Set all the axis attributes as is (without accounting
                # for any log10 conversions needed for extraction)
                self.axes.append(axis)
                self._axes_values[axis] = values
                self._axes_units[axis] = axis_units

                # Now we handle the extractions
                if log_axis:
                    self._extract_axes.append(f"log10{axis}")
                    self._extract_axes_values[f"log10{axis}"] = np.log10(
                        values
                    )
                else:
                    self._extract_axes.append(axis)
                    self._extract_axes_values[axis] = values

            # Number of axes
            self.naxes = len(self.axes)

    def _get_ionising_luminosity(self):
        """Get the ionising luminosity from the HDF5 file."""
        # Get basic info of the grid
        with h5py.File(self.grid_filename, "r") as hf:
            # Extract any ionising luminosities
            if "log10_specific_ionising_luminosity" in hf.keys():
                self.log10_specific_ionising_lum = {}
                for ion in hf["log10_specific_ionising_luminosity"].keys():
                    self.log10_specific_ionising_lum[ion] = self._read_floats(
                        hf["log10_specific_ionising_luminosity"][ion]
                    )

    @property
    def stellar_fraction(self):
        """Get the stellar fraction from the HDF5 file.

        This is a two-dimensional array with the first axis being age and
        the second axis being metallicity.

        Args:
            key (str): The key to use for retrieving the stellar fraction.

        Returns:
            np.ndarray of float:
                The stellar fraction array from the grid.

        Raises:
            GridError: If the grid does not contain a stellar fraction
                array with the specified key.
        """
        if self._stellar_frac is None:
            with h5py.File(self.grid_filename, "r") as hf:
                if "star_fraction" in hf.keys():
                    self._stellar_frac = np.array(
                        hf["star_fraction"], dtype=self._dtype
                    )
                else:
                    raise exceptions.GridError(
                        f"Grid {self.grid_name} does not contain a stellar "
                        f"fraction array with key 'star_fraction'."
                    )
        return self._stellar_frac

    def _get_spectra_grid(self, spectra_to_read):
        """Get the spectra grid from the HDF5 file.

        If using a cloudy reprocessed grid this method will automatically
        calculate the nebular continuum spectra not native to the grid file:
            nebular_continuum = nebular - linecont

        If the grid file stores the incident light scattered back towards
        the source separately ("reflected_incident", written by grids that
        account for reflected light in open geometries), it is added to
        "nebular" on read, so that transmitted + nebular remains the total
        reprocessed emission and nebular_continuum includes it. The
        "reflected_incident" spectrum itself (if read) is left unchanged;
        it is already included in "nebular" and should not be added again.

        Args:
            spectra_to_read (list):
                A list of spectra to read in. If None then all available
                spectra will be read.
        """
        with h5py.File(self.grid_filename, "r") as hf:
            # Most of the time the key will be "spectra" but for dust
            # attenuation curve grids the key is "extinction_curves", unless
            # a specific group was requested
            if self._spectra_group is not None:
                if self._spectra_group not in hf.keys():
                    raise exceptions.GridError(
                        f"The grid file has no '{self._spectra_group}' "
                        "group to read spectra from."
                    )
                spectra_key = self._spectra_group
            elif "spectra" in hf.keys():
                spectra_key = "spectra"
            elif "extinction_curves" in hf.keys():
                spectra_key = "extinction_curves"
            else:
                raise exceptions.GridError(
                    "No spectra found in the grid file. Either pass "
                    "`ignore_spectra=True` or load a grid containing "
                    "spectra."
                )

            # Are we reading everything?
            if spectra_to_read is None:
                spectra_to_read = self._get_spectra_ids_from_file(spectra_key)
            elif isinstance(spectra_to_read, list):
                all_spectra = self._get_spectra_ids_from_file(spectra_key)

                # Check the requested spectra are available
                missing_spectra = set(spectra_to_read) - set(all_spectra)
                if len(missing_spectra) > 0:
                    raise exceptions.MissingSpectraType(
                        f"The following requested spectra are not available"
                        "in the supplied grid file: "
                        f"{missing_spectra}"
                    )
            else:
                raise exceptions.InconsistentArguments(
                    "spectra_to_read must either be None or a list "
                    "containing a subset of spectra to read."
                )

            # Read the wavelengths and attach the units stored on the file.
            lams = self._read_floats(hf[spectra_key + "/wavelength"])
            lam_units = hf[spectra_key + "/wavelength"].attrs.get("Units")
            if lam_units is None:
                lam_units = angstrom
            self.lam = unyt_array(lams, lam_units).to(angstrom)

            # Get all our spectra
            for spectra_id in spectra_to_read:
                self.spectra[spectra_id] = self._read_floats(
                    hf[spectra_key][spectra_id]
                )

            # Grids that store the incident light scattered back towards the
            # source separately (reflected_incident) have it removed from
            # nebular. Fold it back in so that transmitted + nebular is the
            # total reprocessed emission, as for grids without it (where it
            # is already inside nebular). We read it here even if it was not
            # requested, so nebular is consistent whatever spectra are read.
            if (
                "nebular" in self.spectra
                and "reflected_incident" in hf[spectra_key]
            ):
                if "reflected_incident" in self.spectra:
                    reflected_incident = self.spectra["reflected_incident"]
                else:
                    reflected_incident = self._read_floats(
                        hf[spectra_key]["reflected_incident"]
                    )
                self.spectra["nebular"] = (
                    self.spectra["nebular"] + reflected_incident
                )

        # If a full cloudy grid is available calculate some
        # other spectra for convenience.
        if self.reprocessed is True:
            # The nebular continuum is the nebular emission with the line
            # contribution removed (including any reflected incident light
            # folded into nebular above)
            self.spectra["nebular_continuum"] = (
                self.spectra["nebular"] - self.spectra["linecont"]
            )

        self._ensure_spectra_data_contiguous()

    def _get_lines_grid(self):
        """Get the lines grid from the HDF5 file."""
        # Double check we actually have lines to read
        if not self.lines_available:
            if not self.reprocessed:
                raise exceptions.GridError(
                    "Grid hasn't been reprocessed with cloudy and has no "
                    "lines. Either pass `read_lines=False` or load a grid "
                    "which has been run through cloudy."
                )

            else:
                raise exceptions.GridError(
                    (
                        "No lines available on this grid object. "
                        "Either set `read_lines=False`, or load a grid "
                        "containing line information"
                    )
                )

        with h5py.File(self.grid_filename, "r") as hf:
            self.available_lines = np.array(
                [id.decode("utf-8") for id in hf["lines"]["id"][:]]
            )

            # Read the line wavelengths
            lams = self._read_floats(hf["lines"]["wavelength"])
            lam_units = hf["lines"]["wavelength"].attrs.get("Units")
            self.line_lams = unyt_array(lams, lam_units).to(angstrom)

            # Get the units, we only do this once since all the
            # luminosities and continuums will have the same units
            lum_units = hf["lines"]["luminosity"].attrs.get("Units")

            # Grids generated without spectra have no line continua (they
            # are derived from the spectra), in which case we use zeros
            # so every line emission still has a continuum to extract
            has_conts = all(
                key in hf["lines"]
                for key in ("nebular_continuum", "transmitted")
            )
            if has_conts:
                cont_units = hf["lines"]["nebular_continuum"].attrs.get(
                    "Units"
                )
            else:
                cont_units = "erg/s/Hz"
                warn("Grid has no line continua, line continua will be zero.")

            def read_cont(key):
                if has_conts:
                    return self._read_floats(hf["lines"][key])
                return np.zeros(
                    self.line_lums["nebular"].shape, dtype=self._dtype
                )

            # Read the nebular line luminosities and continuums
            self.line_lums["nebular"] = unyt_array(
                self._read_floats(hf["lines"]["luminosity"]),
                lum_units,
            )
            self.line_conts["nebular"] = unyt_array(
                read_cont("nebular_continuum"),
                cont_units,
            )

            # Read the line contribution luminosities and continuums (as
            # called by cloudy, this is the same as nebular in our
            # nomenclature - the line emissions from the birth cloud)
            self.line_lums["linecont"] = unyt_array(
                self._read_floats(hf["lines"]["luminosity"]),
                lum_units,
            )
            self.line_conts["linecont"] = unyt_array(
                np.zeros(self.line_lums["nebular"].shape, dtype=self._dtype),
                cont_units,
            )

            # Read the nebular continuum luminosities and continuums
            self.line_lums["nebular_continuum"] = unyt_array(
                np.zeros(self.line_lums["nebular"].shape, dtype=self._dtype),
                lum_units,
            )
            self.line_conts["nebular_continuum"] = unyt_array(
                read_cont("nebular_continuum"),
                cont_units,
            )

            # Read the transmitted line luminosities and continuums (the
            # emission transmitted through the birth cloud)
            self.line_lums["transmitted"] = unyt_array(
                np.zeros(self.line_lums["nebular"].shape, dtype=self._dtype),
                lum_units,
            )
            self.line_conts["transmitted"] = unyt_array(
                read_cont("transmitted"),
                cont_units,
            )

            # As for the spectra (see _get_spectra_grid), fold any reflected
            # incident light into the nebular continuum at each line. The
            # stored line continua exclude it, so interpolate the stored
            # reflected_incident spectrum (on the file's own wavelength grid,
            # independent of any spectra read or resampled) to the line
            # wavelengths.
            if "spectra" in hf and "reflected_incident" in hf["spectra"]:
                spec_lam = self._read_floats(hf["spectra"]["wavelength"])
                spec_lam_units = hf["spectra"]["wavelength"].attrs.get("Units")
                if spec_lam_units is None:
                    spec_lam_units = angstrom
                spec_lam = unyt_array(spec_lam, spec_lam_units).to_value(
                    angstrom
                )
                reflected_incident_conts = interp1d(
                    spec_lam,
                    self._read_floats(hf["spectra"]["reflected_incident"]),
                    axis=-1,
                    kind="linear",
                    fill_value=0.0,
                    bounds_error=False,
                )(self.line_lams.to_value(angstrom))
                reflected_incident_conts = unyt_array(
                    reflected_incident_conts.astype(self._dtype, copy=False),
                    cont_units,
                )
                for key in ("nebular", "nebular_continuum"):
                    self.line_conts[key] = (
                        self.line_conts[key] + reflected_incident_conts
                    )

            # Now that we have read the line data itself we need to populate
            # the other spectra entries, if any exist. the line luminosities
            # for all entries other than nebular are 0 but the continuums
            # need to be sampled from the spectra.

            # Before doing this though, we need to check the lines are within
            # the wavelength range of the grid. Its not a big issue if any are
            # outside the range but we should warn the user since it could lead
            # to confusion.

            if self.available_spectra_emissions:
                lines_outside_lam = []
                for ind, line in enumerate(self.available_lines):
                    if (
                        self.line_lams[ind] < self.lam[0]
                        or self.line_lams[ind] > self.lam[-1]
                    ):
                        lines_outside_lam.append(line)

                # If we have lines outside the wavelength range of the grid
                # warn the user
                if len(lines_outside_lam) > 0:
                    warn(
                        "The following lines are outside the wavelength "
                        f"range of the grid: {lines_outside_lam}"
                    )

                for spectra in self.available_spectra_emissions:
                    # Define the extraction key
                    extract = spectra

                    # Skip those we have already read
                    if extract in self.line_conts:
                        continue

                    # Create an interpolation function for this spectra
                    interp_func = interp1d(
                        self._lam,
                        self.spectra[extract],
                        axis=-1,
                        kind="linear",
                        fill_value=0.0,
                        bounds_error=False,
                    )

                    # Get the continuum luminosities by interpolating the to
                    # get the continuum at the line wavelengths (we use scipy
                    # here because spectres can't handle single value
                    # interpolation). The linecont continuum is explicitly 0
                    # and set above.
                    self.line_conts[spectra] = unyt_array(
                        interp_func(self.line_lams),
                        cont_units,
                    )

                    # Set the line luminosities to 0 as long as they haven't
                    # already been set
                    self.line_lums[spectra] = unyt_array(
                        np.zeros(
                            (*self.spectra[spectra].shape[:-1], self.nlines)
                        ),
                        lum_units,
                    )

            self._ensure_line_data_contiguous()

    def _prepare_lam_axis(
        self,
        new_lam,
        lam_lims,
    ):
        """Modify the grid wavelength axis to match user defined wavelengths.

        This method will do nothing if the user has not provided new_lam
        or lam_lims.

        If the user has passed any of these the wavelength array will be
        limited and/or interpolated to match the user's input.

        - If new_lam is provided, the spectra will be interpolated onto this
          array.
        - If lam_lims are provided, the grid will be truncated to these
          limits.

        Args:
            new_lam (np.ndarray of float):
                An optional user defined wavelength array the spectra will be
                interpolated onto.
            lam_lims (tuple, float):
                A tuple of the lower and upper wavelength limits to truncate
                the grid to (i.e. (lower_lam, upper_lam)).
        """
        # If we have both new_lam and wavelength limits
        # the limits become meaningless tell the user so.
        if len(lam_lims) > 0 and (new_lam is not None):
            warn(
                "Passing new_lam and lam_lims is contradictory, "
                "lam_lims will be ignored."
            )

        # Has a new wavelength grid been passed to interpolate
        # the spectra onto?
        if new_lam is not None:
            # Interpolate the spectra grid
            self.interp_spectra(new_lam)

        # If we have been given wavelength limits truncate the grid
        elif len(lam_lims) > 0:
            self.reduce_rest_frame_range(*lam_lims, inplace=True)

    @property
    def reprocessed(self):
        """Flag for whether grid has been reprocessed through cloudy.

        This will only access the file the first time this property is
        accessed.

        Returns:
            True if reprocessed, False otherwise.
        """
        if self._reprocessed is None:
            with h5py.File(self.grid_filename, "r") as hf:
                old_grids = (
                    True if "cloudy_version" in hf.attrs.keys() else False
                )
                new_grid = True if "CloudyParams" in hf.keys() else False
                self._reprocessed = old_grids or new_grid

        return self._reprocessed

    @property
    def lines_available(self):
        """Flag for whether line emission exists.

        This will only access the file the first time this property is
        accessed.

        Returns:
            bool:
                True if lines are available, False otherwise.
        """
        # If lines were explicitly ignored during initialization, return False
        if self._ignore_lines:
            return False

        if self._lines_available is None:
            with h5py.File(self.grid_filename, "r") as hf:
                self._lines_available = True if "lines" in hf.keys() else False

        return self._lines_available

    @property
    def new_line_format(self):
        """Return whether the grid has the new line format."""
        if not self.lines_available:
            return False

        # If the lines group has a luminosity dataset then we have the new
        # format
        with h5py.File(self.grid_filename, "r") as hf:
            return "luminosity" in hf["lines"]

    @property
    def has_spectra(self):
        """Return whether the Grid has spectra."""
        return len(self.spectra) > 0

    @property
    def has_lines(self):
        """Return whether the Grid has lines."""
        return len(self.line_lums) > 0

    @property
    def line_ids(self):
        """Return the line IDs."""
        return self.available_lines

    def _get_spectra_ids_from_file(self, spectra_key="spectra"):
        """Get a list of the spectra available in a grid file.

        Args:
            spectra_key (str):
                The key in the HDF5 file under which the spectra are stored.
                Defaults to "spectra".

        Returns:
            list:
                List of available spectra
        """
        with h5py.File(self.grid_filename, "r") as hf:
            spectra_keys = list(hf[spectra_key].keys())

        # Clean up the available spectra list
        spectra_keys.remove("wavelength")

        # Remove normalisation dataset
        if "normalisation" in spectra_keys:
            spectra_keys.remove("normalisation")

        return spectra_keys

    def _get_line_ids_from_file(self):
        """Get a list of the lines available on a grid.

        Returns:
            list:
                List of available lines
                List of associated wavelengths.
        """
        with h5py.File(self.grid_filename, "r") as hf:
            lines = np.array(
                [id.decode("utf-8") for id in hf["lines"]["id"][:]]
            )

            # Read the line wavelengths
            lams = self._read_floats(hf["lines"]["wavelength"])
            lam_units = hf["lines"]["wavelength"].attrs.get("Units")
            lams = unyt_array(lams, lam_units).to(angstrom)

        return lines, lams

    def convert_precision(self, precision, inplace=False):
        """Convert loaded grid arrays to a single floating precision.

        Args:
            precision (np.dtype/type):
                Target precision. Must resolve to ``np.float32`` or
                ``np.float64``.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                grid object. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with converted
                precision. If inplace=True, returns None and modifies the
                current grid.
        """
        # Get the target dtype and check it's valid
        dtype = np.dtype(precision)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(
                "precision must be either np.float32 or np.float64"
            )

        # Resolve whether we are modifying inplace or returning a new grid
        grid = self if inplace else copy.deepcopy(self)

        # Convert all the grid axis arrays to the target precision
        for axis_name in grid.axes:
            grid._axes_values[axis_name] = convert_array_dtype(
                grid._axes_values[axis_name], dtype
            )

        # Convert all the extraction axis arrays to the target precision
        # (helpful arrays that handle log10 conversions of the axes for us)
        for axis_name in grid._extract_axes:
            grid._extract_axes_values[axis_name] = convert_array_dtype(
                grid._extract_axes_values[axis_name], dtype
            )

        # Convert the wavelengths to the target precision, safe if we don't
        # have spectra
        grid.lam = convert_array_dtype(grid.lam, dtype)

        # Convert the line wavelengths to the target precision, safe if we
        # don't have lines
        grid.line_lams = convert_array_dtype(grid.line_lams, dtype)

        # Convert all the spectra to the target precision
        for spectra_id in grid.spectra:
            grid.spectra[spectra_id] = convert_array_dtype(
                grid.spectra[spectra_id], dtype
            )

        # Convert all the line luminosities and continuums to the target
        for line_id in grid.line_lums:
            grid.line_lums[line_id] = convert_array_dtype(
                grid.line_lums[line_id], dtype
            )
        for line_id in grid.line_conts:
            grid.line_conts[line_id] = convert_array_dtype(
                grid.line_conts[line_id], dtype
            )

        # Convert the ionising luminosities to the target precision if we
        # have them
        if hasattr(grid, "log10_specific_ionising_lum"):
            for ion in grid.log10_specific_ionising_lum:
                grid.log10_specific_ionising_lum[ion] = convert_array_dtype(
                    grid.log10_specific_ionising_lum[ion], dtype
                )

        # Track the target dtype for lazy-loaded arrays
        grid._dtype = dtype

        # Convert the stellar fraction to the target precision, safe if we
        # don't have it
        grid._stellar_frac = convert_array_dtype(grid._stellar_frac, dtype)

        # If we created a new grid object return it
        if not inplace:
            return grid

    @accepts(new_lam=angstrom)
    @timed("Grid.interp_spectra")
    def interp_spectra(self, new_lam, loop_grid=False):
        """Interpolates the spectra grid onto the provided wavelength grid.

        NOTE: this will overwrite self.lam and self.spectra, overwriting
        the attributes loaded from the grid file. To get these back a new grid
        will need to instantiated with no lam argument passed.

        Args:
            new_lam (unyt_array/np.ndarray of float):
                The new wavelength array to interpolate the spectra onto.
            loop_grid (bool):
                flag for whether to do the interpolation over the whole
                grid, or loop over the first axes. The latter is less memory
                intensive, but slower. Defaults to False.
        """
        # Loop over spectra to interpolate
        for spectra_type in self.available_spectra_emissions:
            # Are we doing the look up in one go, or looping?
            if loop_grid:
                new_spectra = [None] * len(self.spectra[spectra_type])

                # Loop over first axis of spectra array
                for i, _spec in enumerate(self.spectra[spectra_type]):
                    new_spectra[i] = spectres(
                        new_lam.value,
                        self._lam,
                        _spec,
                        fill=0,
                        verbose=False,
                    )

                del self.spectra[spectra_type]
                new_spectra = np.asarray(new_spectra)
            else:
                # Evaluate the function at the desired wavelengths
                new_spectra = spectres(
                    new_lam.value,
                    self._lam,
                    self.spectra[spectra_type],
                    fill=0,
                    verbose=False,
                )

            # Update this spectra, keeping the grid's precision (spectres
            # always returns float64)
            self.spectra[spectra_type] = new_spectra.astype(
                self._dtype,
                copy=False,
            )

        # Update wavelength array, again at the grid's precision
        self.lam = new_lam.astype(self._dtype, copy=False)

        self._ensure_spectra_data_contiguous()

        # Remove any lines outside the new wavelength range
        if self.lines_available:
            self._remove_lines_outside_lam()

        # Resampling changes the values, so update their bounds
        self._compute_max_grid_values()

    @accepts(lam=angstrom)
    @timed("Grid.get_spectra_at_lam")
    def get_spectra_at_lam(self, lam):
        """Return spectra evaluated at a single wavelength.

        Args:
            lam (unyt_quantity/unyt_array):
                The wavelength at which to evaluate the grid spectra.

        Returns:
            dict:
                A dictionary mapping spectra ids to arrays with the same grid
                shape as the source spectra, but with the wavelength axis
                removed.
        """
        lam = np.atleast_1d(lam.to(angstrom))
        if lam.size != 1:
            raise exceptions.InconsistentArguments(
                "get_spectra_at_lam expects exactly one wavelength."
            )

        spectra_at_lam = {}
        for spectra_type in self.available_spectra_emissions:
            interp = interp1d(
                self._lam,
                self.spectra[spectra_type],
                axis=-1,
                kind="linear",
                bounds_error=False,
                fill_value=0.0,
            )
            spectra_at_lam[spectra_type] = interp(lam.value)

        return spectra_at_lam

    def __str__(self):
        """Return a string representation of the particle object.

        Returns:
            table (str):
                A string representation of the particle object.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("Grid")

    @property
    def axes_values(self):
        """Returns the grid axes values."""
        return self._axes_values

    @property
    def shape(self):
        """Return the shape of the grid."""
        # Check to see if there are spectra associated with the grid...
        if self.available_spectra_emissions:
            return self.spectra[self.available_spectra_emissions[0]].shape
        # ... if not, check lines...
        elif self.available_line_emissions:
            return self.line_lums[self.available_line_emissions[0]].shape
        # ...otherwise raise an exception.
        else:
            raise exceptions.UnrecognisedOption(
                "The grid has neither spectra or lines associated with it."
            )

    @property
    def ndim(self):
        """Return the number of dimensions in the grid."""
        return len(self.shape)

    @property
    def nlam(self):
        """Return the number of wavelengths in the grid."""
        return len(self.lam)

    @property
    def nlines(self):
        """Return the number of lines in the grid."""
        return len(self.available_lines)

    def _remove_lines_outside_lam(self):
        """Remove lines outside the wavelength range of the grid."""
        if (
            self.lines_available
            and hasattr(self, "line_lams")
            and self.line_lams is not None
        ):
            # Both are wavelength Quantities so share the internal units
            line_lams = self._line_lams
            lines_to_keep = np.where(
                (line_lams >= self._lam[0]) & (line_lams <= self._lam[-1])
            )[0]

            if len(lines_to_keep) < len(self.line_lams):
                warn(
                    f"{len(self.line_lams) - len(lines_to_keep)} "
                    "lines are outside the wavelength range of the "
                    "grid and will be removed."
                )

            self.available_lines = self.available_lines[lines_to_keep]
            self.line_lams = self.line_lams[lines_to_keep]

            for spectra_id in self.available_line_emissions:
                self.line_lums[spectra_id] = self.line_lums[spectra_id][
                    ..., lines_to_keep
                ]
                self.line_conts[spectra_id] = self.line_conts[spectra_id][
                    ..., lines_to_keep
                ]

            self._ensure_line_data_contiguous()

    @accepts(lam_min=angstrom, lam_max=angstrom)
    @timed("Grid.reduce_rest_frame_range")
    def reduce_rest_frame_range(self, lam_min, lam_max, inplace=False):
        """Limit the wavelength range of the grid.

        Args:
            lam_min (unyt_quantity/float):
                The minimum wavelength to limit the grid to.
            lam_max (unyt_quantity/float):
                The maximum wavelength to limit the grid to.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                wavelength range. If inplace=True, returns None and modifies
                the current grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Check the limits are valid
        if lam_min >= lam_max:
            raise exceptions.InconsistentArguments(
                "lam_min must be less than lam_max"
            )

        # Find the indices of the wavelength limits
        min_index = grid.get_nearest_index(lam_min, grid.lam)
        max_index = grid.get_nearest_index(lam_max, grid.lam) + 1

        # Limit the wavelength array
        grid.lam = grid.lam[min_index:max_index]

        # Limit all the spectra arrays
        for spectra_id in grid.available_spectra_emissions:
            grid.spectra[spectra_id] = grid.spectra[spectra_id][
                ..., min_index:max_index
            ]

        grid._ensure_spectra_data_contiguous()

        # Remove lines outside the new wavelength range
        if grid.lines_available:
            grid._remove_lines_outside_lam()

        # Return the grid if not inplace
        if not inplace:
            return grid

    @accepts(lam_min=angstrom, lam_max=angstrom)
    def reduce_observed_range(self, lam_min, lam_max, redshift, inplace=False):
        """Limit the wavelength range of the grid to observer frame limits.

        Args:
            lam_min (unyt_quantity/float):
                The minimum observed wavelength to limit the grid to.
            lam_max (unyt_quantity/float):
                The maximum observed wavelength to limit the grid to.
            redshift (float):
                The redshift to use for converting the observed wavelengths
                to rest frame.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                wavelength range. If inplace=True, returns None and modifies
                the current grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Check the limits are valid
        if lam_min >= lam_max:
            raise exceptions.InconsistentArguments(
                "lam_min must be less than lam_max"
            )

        # Convert to rest frame
        rest_lam_min = lam_min / (1 + redshift)
        rest_lam_max = lam_max / (1 + redshift)

        # Find the indices of the wavelength limits
        min_index = grid.get_nearest_index(rest_lam_min, grid.lam)
        max_index = grid.get_nearest_index(rest_lam_max, grid.lam) + 1

        # Limit the wavelength array
        grid.lam = grid.lam[min_index:max_index]

        # Limit all the spectra arrays
        for spectra_id in grid.available_spectra_emissions:
            grid.spectra[spectra_id] = grid.spectra[spectra_id][
                ..., min_index:max_index
            ]

        grid._ensure_spectra_data_contiguous()

        # Remove lines outside the new wavelength range
        if grid.lines_available:
            grid._remove_lines_outside_lam()

        # Return the grid if not inplace
        if not inplace:
            return grid

    def reduce_rest_frame_filters(self, filters, inplace=False):
        """Limit the wavelength range of the grid to the range of filters.

        Args:
            filters (FilterCollection):
                A list of Filter objects to use for determining the
                wavelength range to limit the grid to.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                wavelength range. If inplace=True, returns None and modifies
                the current grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Unpack the transmission and wavelengths of the filters so we can
        # resample onto the grid wavelength array
        transmissions = [f.transmission for f in filters]

        # Resample the filter transmissions onto the grid wavelength array
        transmissions_resampled = [
            spectres(
                grid._lam,
                filters._lam,
                t,
                fill=0.0,
                verbose=False,
            )
            for t in transmissions
        ]

        # Find all non-zero transmission wavelengths in the filters
        lam_mask = np.zeros(grid.lam.shape, dtype=bool)
        for t in transmissions_resampled:
            lam_mask |= t > 0.0

        # If no filters overlap the grid wavelength range, raise an error
        if not np.any(lam_mask):
            raise exceptions.InconsistentArguments(
                "None of the provided filters overlap the wavelength range "
                f"of the grid: filter_range {np.min(filters.lam)}, "
                f"{np.max(filters.lam)}, "
                f"grid_range {(grid.lam[0], grid.lam[-1])}"
            )

        # Remove wavelengths and spectra outside the filter range
        grid.lam = grid.lam[lam_mask]
        for spectra_id in grid.available_spectra_emissions:
            grid.spectra[spectra_id] = grid.spectra[spectra_id][..., lam_mask]

        grid._ensure_spectra_data_contiguous()

        # Remove lines outside the new wavelength range this will leave lines
        # that don't lie within non-zero transmission regions of the filters
        # but we can at least get rid of ones fully outside the range.
        if grid.lines_available:
            grid._remove_lines_outside_lam()

        # Return the grid if not inplace
        if not inplace:
            return grid

    def reduce_observed_filters(self, filters, redshift, inplace=False):
        """Limit the wavelength range of the grid to the range of filters.

        Args:
            filters (FilterCollection):
                A list of Filter objects to use for determining the
                wavelength range to limit the grid to.
            redshift (float):
                The redshift to use for converting the observed wavelengths
                to rest frame.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                wavelength range. If inplace=True, returns None and modifies
                the current grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Unpack the transmission and wavelengths of the filters so we can
        # resample onto the grid wavelength array
        transmissions = [f.transmission for f in filters]
        wavelengths = filters.lam

        # Convert filter wavelengths to rest frame
        rest_wavelengths = filters._lam / (1 + redshift)

        # Resample the filter transmissions onto the grid wavelength array
        transmissions_resampled = [
            spectres(
                grid._lam,
                rest_wavelengths,
                t,
                fill=0.0,
                verbose=False,
            )
            for t in transmissions
        ]

        # Find all non-zero transmission wavelengths in the filters
        lam_mask = np.zeros(grid.lam.shape, dtype=bool)
        for t in transmissions_resampled:
            lam_mask |= t > 0.0

        # If no filters overlap the grid wavelength range, raise an error
        if not np.any(lam_mask):
            raise exceptions.InconsistentArguments(
                "None of the provided filters overlap the wavelength range "
                f"of the grid: filter_range {np.min(wavelengths)}, "
                f"{np.max(wavelengths)}, "
                f"grid_range {(grid.lam[0], grid.lam[-1])}"
            )

        # Remove wavelengths and spectra outside the filter range
        grid.lam = grid.lam[lam_mask]
        for spectra_id in grid.available_spectra_emissions:
            grid.spectra[spectra_id] = grid.spectra[spectra_id][..., lam_mask]

        grid._ensure_spectra_data_contiguous()

        # Remove lines outside the new wavelength range this will leave lines
        # that don't lie within non-zero transmission regions of the filters
        # but we can at least get rid of ones fully outside the range.
        if grid.lines_available:
            grid._remove_lines_outside_lam()

        # Return the grid if not inplace
        if not inplace:
            return grid

    @accepts(lam=angstrom)
    @timed("Grid.reduce_rest_frame_lam")
    def reduce_rest_frame_lam(self, lam, inplace=False):
        """Limit the wavelength range of the grid to the range of a new lam.

        Args:
            lam (unyt_array):
                The rest frame wavelength array to resample the grid to.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                wavelength range. If inplace=True, returns None and modifies
                the current grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        grid.interp_spectra(lam)

        # Return the grid if not inplace
        if not inplace:
            return grid

    @accepts(lam=angstrom)
    def reduce_observed_lam(self, lam, redshift, inplace=False):
        """Limit the wavelength range of the grid to the range of a new lam.

        Args:
            lam (unyt_array):
                The observer wavelength array to resample the grid to.
            redshift (float):
                The redshift to use for converting the observed wavelengths
                to rest frame.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                wavelength range. If inplace=True, returns None and modifies
                the current grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Convert to rest frame
        rest_lam = lam / (1 + redshift)

        grid.interp_spectra(rest_lam)

        # Return the grid if not inplace
        if not inplace:
            return grid

    def _where_axis(self, axis_name):
        """Return the dimension index of a given axis name."""
        candidate_names = [axis_name]
        if axis_name == "metallicity":
            candidate_names.append("metallicities")
        elif axis_name == "metallicities":
            candidate_names.append("metallicity")

        for candidate in candidate_names:
            if candidate in self.axes:
                return self.axes.index(candidate)
            if candidate in self._extract_axes:
                return self._extract_axes.index(candidate)

        raise exceptions.InconsistentArguments(
            f"Axis {axis_name} not found in grid. Available axes: "
            f"{self.axes} or {self._extract_axes}"
        )

    def _have_axis(self, axis_name):
        """Check if the grid has a given axis name."""
        try:
            self._where_axis(axis_name)
            return True
        except exceptions.InconsistentArguments:
            return False

    def reduce_axis(self, axis_low, axis_high, axis_name, inplace=False):
        """Limit a grid axis to a specified range.

        Args:
            axis_low (unyt_quantity):
                The lower limit of the axis to limit the grid to.
            axis_high (unyt_quantity):
                The upper limit of the axis to limit the grid to.
            axis_name (str):
                The name of the axis to limit.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the reduced
                axis. If inplace=True, returns None and modifies the current
                grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Get the current axis values (and ensure the axis exists)
        axis_values = getattr(grid, axis_name, None)
        if axis_values is None:
            raise exceptions.InconsistentArguments(
                f"Axis {axis_name} not found in grid. Available axes: "
                f"{grid.axes}"
            )

        # Check the limits are valid
        if axis_low >= axis_high:
            raise exceptions.InconsistentArguments(
                "axis_low must be less than axis_high"
            )
        if axis_low < np.min(axis_values) or axis_high > np.max(axis_values):
            raise exceptions.InconsistentArguments(
                f"axis_low ({axis_low}) and axis_high ({axis_high}) must be "
                "within the range of the "
                f"axis {axis_name}: ({np.min(axis_values)}, "
                f"{np.max(axis_values)})"
            )

        # Find the indices of the axis limits
        low_index = grid.get_nearest_index(axis_low, axis_values)
        high_index = grid.get_nearest_index(axis_high, axis_values) + 1

        # Which axis is this? Note that this uses self.axes and
        # self._extract_axes to get the correct index not grid but since
        # grid.axis and grid._extract_axes are copies of self.axes and
        # self._extract_axes this is fine.
        axis_index = grid._where_axis(axis_name)

        # Now we know the index get the keys without an naming nonsense
        _axis_name = grid.axes[axis_index]
        _extract_axis_name = grid._extract_axes[axis_index]

        # Limit the axis values
        setattr(
            grid,
            _axis_name,
            axis_values[low_index:high_index],
        )
        grid._axes_values[_axis_name] = getattr(grid, _axis_name)
        grid._extract_axes_values[_extract_axis_name] = (
            grid._extract_axes_values[_extract_axis_name][low_index:high_index]
        )

        grid._ensure_axis_data_contiguous()

        # Limit all the spectra arrays
        for spectra_id in grid.available_spectra_emissions:
            grid.spectra[spectra_id] = np.take(
                grid.spectra[spectra_id],
                indices=range(low_index, high_index),
                axis=axis_index,
            )

        grid._ensure_spectra_data_contiguous()

        # Limit all the line luminosity and continuum arrays
        for spectra_id in grid.available_line_emissions:
            grid.line_lums[spectra_id] = np.take(
                grid.line_lums[spectra_id],
                indices=range(low_index, high_index),
                axis=axis_index,
            )
            grid.line_conts[spectra_id] = np.take(
                grid.line_conts[spectra_id],
                indices=range(low_index, high_index),
                axis=axis_index,
            )

        grid._ensure_line_data_contiguous()

        # Return the grid if not inplace
        if not inplace:
            return grid

    @staticmethod
    def get_nearest_index(value, array):
        """Calculate the closest index in an array for a given value.

        TODO: What is this doing here!? [circa 2023]
        Found this years later and its still here [Will 2025-10-15]
        This should be a standalone function somewhere.

        Args:
            value (float/unyt_quantity):
                The target value.
            array (np.ndarray/unyt_array):
                The array to search.

        Returns:
            int
                The index of the closet point in the grid (np.ndarray):
        """
        # Handle units on both value and array
        # First do we need a conversion?
        if isinstance(array, unyt_array) and isinstance(value, unyt_quantity):
            if array.units != value.units:
                value = value.to(array.units)

        # Get the values
        if isinstance(array, unyt_array):
            array = array.value
        if isinstance(value, unyt_quantity):
            value = value.value

        return (np.abs(array - value)).argmin()

    def get_fraction_outside_grid(self, emitter, model=None):
        """Get the fraction of an emitter outside this grid's axes.

        Attributes outside the grid's axes are clamped onto the grid's edges
        when the emission is extracted, so their emission is only
        approximate. This is a one off check of how well the grid covers a
        set of inputs, see the emitter's own get_fraction_outside_grid for
        how the fraction is defined.

        Args:
            emitter (Stars/Gas/BlackHoles/Galaxy):
                The component (or galaxy) to check against the grid.
            model (EmissionModel):
                The emission model, for attributes given as its fixed
                parameters, or None.

        Returns:
            float/dict:
                The fraction of the component outside the grid's axes, or
                for a galaxy a dictionary of the fraction of each component.

        Raises:
            MissingAttribute:
                If the emitter has no value along one of the grid's axes.
        """
        return emitter.get_fraction_outside_grid(self, model)

    def get_grid_point(self, **kwargs):
        """Identify the nearest grid point for a tuple of values.

        Any axes not specified will be returned as a full slice.

        Args:
            **kwargs (dict):
                Pairs of axis names and values for the desired grid point,
                e.g. log10ages=9.3, log10metallicities=-2.1.

        Returns:
            tuple
                A tuple of integers specifying the closest grid point.
        """
        # Normalize accepted aliases first
        normalized_kwargs = {}
        valid_axis_keys = set(self.axes)
        valid_axis_keys.update(f"log10{axis}" for axis in self.axes)

        alias_pairs = {
            "metallicity": "metallicities",
            "metallicities": "metallicity",
            "log10metallicity": "log10metallicities",
            "log10metallicities": "log10metallicity",
        }

        for key, value in kwargs.items():
            normalized_key = key
            if normalized_key not in valid_axis_keys:
                alias_key = alias_pairs.get(normalized_key)
                if alias_key in valid_axis_keys:
                    normalized_key = alias_key

            if normalized_key in normalized_kwargs:
                raise TypeError(
                    f"Multiple values provided for axis '{normalized_key}'."
                )
            normalized_kwargs[normalized_key] = value

        # Create a list we will return
        indices = []

        # Loop over axes and get the nearest index for each
        for axis in self.axes:
            log10_axis = f"log10{axis}"
            if axis in normalized_kwargs:
                indices.append(
                    self.get_nearest_index(
                        normalized_kwargs.pop(axis), getattr(self, axis)
                    )
                )
            elif log10_axis in normalized_kwargs:
                indices.append(
                    self.get_nearest_index(
                        normalized_kwargs.pop(log10_axis),
                        getattr(self, log10_axis),
                    )
                )
            else:
                indices.append(slice(None))

        # Error if any kwargs weren't valid grid axes
        if len(normalized_kwargs) > 0:
            raise TypeError(
                f"Invalid grid axis name(s): {list(normalized_kwargs.keys())}"
            )

        return tuple(indices)

    def _collapse_grid_marginalize(self, axis, marginalize_function):
        """Collapse the grid by marginalizing over an entire axis.

        Args:
            axis (str):
                The name of the axis to collapse.
            marginalize_function (function):
                The function to use for marginalizing over the axis.
        """
        # Get the index of the axis to collapse
        axis_index = self._where_axis(axis)

        for spectra_id in self.available_spectra_emissions:
            # Marginalize over the entire axis
            self.spectra[spectra_id] = marginalize_function(
                self.spectra[spectra_id], axis=axis_index
            )

        # Marginalize the line luminosities and continua (these are looped
        # over separately since a grid can have lines without spectra and
        # vice versa)
        for spectra_id in self.available_line_emissions:
            self.line_lums[spectra_id] = marginalize_function(
                self.line_lums[spectra_id], axis=axis_index
            )
            self.line_conts[spectra_id] = marginalize_function(
                self.line_conts[spectra_id], axis=axis_index
            )

        self._ensure_spectra_data_contiguous()
        self._ensure_line_data_contiguous()

    def _collapse_grid_interpolate(self, axis, value, pre_interp_function):
        """Collapse the grid by interpolating to the specified value.

        Args:
            axis (str):
                The name of the axis to collapse.
            value (float):
                The value to collapse the grid at.
            pre_interp_function (function):
                A function to apply to the axis values before interpolation.
        """
        # Get the index of the axis to collapse
        axis_index = self._where_axis(axis)
        axis_values = getattr(self, axis)

        # Check the value is provided
        if value is None:
            raise exceptions.InconsistentParameter(
                "Must provide kwarg `value` if `method` is "
                "`interpolate` or `nearest`"
            )

        # Check the value is within the bounds of the axis
        if value < np.min(axis_values) or value > np.max(axis_values):
            raise exceptions.InconsistentParameter(
                f"Value {value} is outside the bounds of the axis {axis}."
            )

        # Validate axis monotonicity
        dv = np.diff(axis_values)
        if not np.all(dv > 0):
            raise exceptions.UnimplementedFunctionality(
                "Axis values must be strictly increasing for interpolation."
            )

        # Adopt pre-interpolation function if provided
        pre_interp_function = pre_interp_function or (lambda x: x)

        # A single point axis has nothing to interpolate between, so just
        # take that point (the bounds check above guarantees value is it)
        if len(axis_values) == 1:
            self._collapse_grid_nearest(axis, value)
            return

        # Get the bracketing grid points and their interpolation weights
        # (these are the same for every spectra and line array), clamping
        # the lower point so a value at the top of the axis uses the final
        # pair of points rather than indexing past the end
        i0 = min(
            np.argmax(axis_values[axis_values <= value]),
            len(axis_values) - 2,
        )
        i1 = i0 + 1
        value_0 = pre_interp_function(axis_values[i0])
        value_1 = pre_interp_function(axis_values[i1])
        value_i = pre_interp_function(value)
        c0 = float((value_1 - value_i) / (value_1 - value_0))
        c1 = float((value_i - value_0) / (value_1 - value_0))

        for spectra_id in self.available_spectra_emissions:
            # Interpolate the spectra
            self.spectra[spectra_id] = np.sum(
                [
                    c0
                    * np.take(self.spectra[spectra_id], i0, axis=axis_index),
                    c1
                    * np.take(self.spectra[spectra_id], i1, axis=axis_index),
                ],
                axis=0,
            )

        # Interpolate the line luminosities and continua (these are looped
        # over separately since a grid can have lines without spectra and
        # vice versa). The arithmetic is done on views of the raw buffers,
        # with the units reattached to the result without a copy, since
        # summing a list of unyt slices with np.sum would strip the units.
        slice_0 = (slice(None),) * axis_index + (i0,)
        slice_1 = (slice(None),) * axis_index + (i1,)
        for spectra_id in self.available_line_emissions:
            for arrs in (self.line_lums, self.line_conts):
                raw = unyt_to_ndview(arrs[spectra_id])
                out = raw[slice_0] * c0
                out += raw[slice_1] * c1
                arrs[spectra_id] = get_array_quantity_view(
                    out, arrs[spectra_id].units
                )

        self._ensure_spectra_data_contiguous()
        self._ensure_line_data_contiguous()

    def _collapse_grid_nearest(self, axis, value):
        """Collapse the grid by extracting the nearest value of the axis.

        Args:
            axis (str):
                The name of the axis to collapse.
            value (float):
                The value to collapse the grid at.
        """
        # Get the index of the axis to collapse
        axis_index = self._where_axis(axis)
        axis_values = getattr(self, axis)

        # Check the value is provided
        if value is None:
            raise exceptions.InconsistentParameter(
                "Must provide kwarg `value` if `method` is "
                "`interpolate` or `nearest`"
            )
        # Check the value is within the bounds of the axis
        if value < np.min(axis_values) or value > np.max(axis_values):
            raise exceptions.InconsistentParameter(
                f"Value {value} is outside the bounds of the axis {axis}."
            )

        for spectra_id in self.available_spectra_emissions:
            # Extract the nearest value in the axis
            self.spectra[spectra_id] = np.take(
                self.spectra[spectra_id],
                np.argmin(np.abs(axis_values - value)),
                axis=axis_index,
            )

        # Extract the line luminosities and continua (these are looped
        # over separately since a grid can have lines without spectra and
        # vice versa)
        for spectra_id in self.available_line_emissions:
            self.line_lums[spectra_id] = np.take(
                self.line_lums[spectra_id],
                np.argmin(np.abs(axis_values - value)),
                axis=axis_index,
            )
            self.line_conts[spectra_id] = np.take(
                self.line_conts[spectra_id],
                np.argmin(np.abs(axis_values - value)),
                axis=axis_index,
            )

        self._ensure_spectra_data_contiguous()
        self._ensure_line_data_contiguous()

    def collapse(
        self,
        axis,
        method="marginalize",
        value=None,
        marginalize_function=np.average,
        pre_interp_function=None,
        inplace=False,
    ):
        """Collapse the grid along a specified axis.

        Reduces the dimensionality of the grid by collapsing along the
        specified axis, using the specified method. The method can be
        "marginalize", "interpolate", or "nearest". Note that
        interpolation can yield unrealistic results if the grid is
        particularly coarse, and should be used with caution.

        Args:
            axis (str):
                The name of the axis to collapse.
            method (str):
                The method to use for collapsing the grid. Options are
                "marginalize", "interpolate", or "nearest". Defaults
                to "marginalize".
            value (float):
                The value to collapse the grid at. Required if method
                is "interpolate" or "nearest".
            marginalize_function (function):
                The function to use for marginalizing over the axis.
                Defaults to np.average.
            pre_interp_function (function):
                A function to apply to the axis values before interpolation.
                Can be used to interpolate in logarithmic space, for example.
                Defaults to None, i.e., interpolation in linear space.
            inplace (bool):
                Whether to modify the current grid in place or return a new
                modified grid. Defaults to False.

        Returns:
            Grid/None:
                If inplace=False, returns a new Grid object with the collapsed
                axis. If inplace=True, returns None and modifies the current
                grid.
        """
        # Decide which grid to work on
        if inplace:
            grid = self
        else:
            grid = copy.deepcopy(self)

        # Check the axis is valid
        if not self._have_axis(axis):
            raise exceptions.InconsistentParameter(
                f"Axis {axis} is not a valid axis on the grid."
            )

        # Check the method is valid
        if method not in ["marginalize", "interpolate", "nearest"]:
            raise exceptions.InconsistentParameter(
                f"Method {method} is not a valid collapse method."
            )

        # Collapse the spectra based on the method
        if method == "marginalize":
            # Marginalize over the entire axis
            grid._collapse_grid_marginalize(axis, marginalize_function)

        elif method == "interpolate":
            # Interpolate the grid at the given value
            grid._collapse_grid_interpolate(axis, value, pre_interp_function)

        elif method == "nearest":
            # Extract the nearest value in the axis
            grid._collapse_grid_nearest(axis, value)

        # Update the grid metadata
        axis_index = self._where_axis(axis)
        axis_name = grid.axes[axis_index]
        extract_axis_name = grid._extract_axes[axis_index]
        grid.axes.pop(axis_index)
        grid._axes_values.pop(axis_name)
        grid._axes_units.pop(axis_name)
        grid._extract_axes.pop(axis_index)
        grid._extract_axes_values.pop(extract_axis_name)
        if hasattr(grid, axis_name):
            delattr(grid, axis_name)
        if hasattr(grid, f"log10{axis_name}"):
            delattr(grid, f"log10{axis_name}")
        grid.naxes -= 1

        # Marginalising can change the values, so update their bounds
        grid._compute_max_grid_values()

        # Return the grid if not inplace
        if not inplace:
            return grid

    def get_sed_at_grid_point(self, grid_point, spectra_type="incident"):
        """Create an Sed object for a specific grid point.

        Args:
            grid_point (tuple):
                A tuple of integers specifying the closest grid point.
            spectra_type (str):
                The name of the spectra (in the grid) that is desired.

        Returns:
            synthesizer.emissions.Sed
                A synthesizer.emissions object
        """
        # Throw exception if the spectra_id not in list of available spectra
        if spectra_type not in self.available_spectra:
            raise exceptions.InconsistentParameter(
                "Provided spectra_id is not in the list of available spectra."
            )

        # Throw exception if the grid_point has a different shape from the grid
        if len(grid_point) != self.naxes:
            raise exceptions.InconsistentParameter(
                "The grid_point tuple provided"
                "as an argument should have the same shape as the grid."
            )

        # Throw an exception if grid point is outside grid bounds
        try:
            return Sed(
                self.lam,
                lnu=self.spectra[spectra_type][grid_point] * erg / s / Hz,
            )
        except IndexError:
            # Modify the error message for clarity
            raise IndexError(
                f"grid_point is outside of the grid (grid.shape={self.shape}, "
                f"grid_point={grid_point})"
            )

    def get_sed_for_full_grid(self, spectra_type="incident"):
        """Create an Sed object for the full grid.

        Args:
            spectra_type (str):
                The name of the spectra (in the grid) that is desired.

        Returns:
            synthesizer.emissions.Sed:
                A synthesizer.emissions object
        """
        # Throw exception if the spectra_id not in list of available spectra
        if spectra_type not in self.available_spectra:
            raise exceptions.InconsistentParameter(
                "Provided spectra_id is not in the list of available spectra."
            )

        return Sed(self.lam, self.spectra[spectra_type] * erg / s / Hz)

    def get_sed(self, grid_point=None, spectra_type="incident"):
        """Create an Sed object from the grid.

        This can either get an Sed containing the entire grid (if
        grid_point=False) or for a specific grid point.

        This enables grid wide use of Sed methods for flux, photometry,
        indices, ionising photons, etc.

        Args:
            grid_point (tuple/bool):
                A tuple of integers specifying the closest grid point or a
                bool.
            spectra_type (str):
                The key of the spectra grid to extract as an Sed object.

        Returns:
            Sed:
                An Sed object.
        """
        # If a grid point is provided call the function above ...
        if grid_point is not None:
            return self.get_sed_at_grid_point(
                grid_point=grid_point,
                spectra_type=spectra_type,
            )

        # ... otherwise, return the entire Sed grid.
        else:
            return self.get_sed_for_full_grid(
                spectra_type=spectra_type,
            )

    def _interpolate_grid_array(
        self,
        grid_data,
        coords,
        method="cic",
        out_dtype=None,
    ):
        """Perform vectorized N-dimensional interpolation on a grid data array.

        Args:
            grid_data (np.ndarray or unyt_array):
                The grid data of some shape (dim0, dim1, ...).
            coords (dict):
                A dictionary mapping axis names to 1D arrays of coordinate
                values.
            method (str):
                The interpolation method, either "cic" (linear) or
                "ngp" (nearest).
            out_dtype (np.dtype):
                Requested floating-point dtype for the returned array.

        Returns:
            np.ndarray or unyt_array:
                The interpolated values.
        """
        out_dtype = resolve_out_dtype(out_dtype)

        # Extract units if the input is a unyt_array, and work on the
        # raw value array
        units = getattr(grid_data, "units", None)
        grid_val = getattr(grid_data, "value", grid_data)

        # The grid data and its axes must share a single floating point
        # dtype, so work at the grid's own precision throughout.
        grid_dtype = self._dtype

        # Prepare grid axes coordinate arrays
        grid_axes_list = []
        for axis in self.axes:
            log10_axis = f"log10{axis}"
            is_logged = log10_axis in self._extract_axes
            if is_logged:
                grid_axis = self._extract_axes_values[log10_axis]
            else:
                grid_axis = self._extract_axes_values[axis]
            grid_axes_list.append(
                np.ascontiguousarray(grid_axis, dtype=grid_dtype)
            )
        grid_axes_tuple = tuple(grid_axes_list)

        # Prepare target coordinate arrays where we want
        # to evaluate/interpolate. These are independent of the grid dtype
        # but must all share a single dtype with each other.
        target_coords_list = []
        for axis in self.axes:
            target_coords_list.append(
                np.ascontiguousarray(coords[axis], dtype=grid_dtype)
            )
        target_coords_tuple = tuple(target_coords_list)

        ndim = len(self.axes)
        n_coords = len(target_coords_list[0])
        extra_shape = grid_val.shape[ndim:]
        n_extra = (
            np.prod(extra_shape, dtype=int) if len(extra_shape) > 0 else 1
        )

        # Reshape grid values to exactly ndim + 1 dimensions
        grid_shape = tuple(len(ax) for ax in grid_axes_list)
        grid_val_reshaped = grid_val.reshape(grid_shape + (n_extra,))
        grid_val_contiguous = np.ascontiguousarray(
            grid_val_reshaped, dtype=grid_dtype
        )

        # Call the C++ extension module
        out = interpolate_grid_array(
            grid_val_contiguous,
            grid_axes_tuple,
            target_coords_tuple,
            ndim,
            n_coords,
            n_extra,
            method,
            1,  # nthreads (1 by default, runs serial)
            out_dtype,
            tuple(self.axes),  # property names
        )

        # Reshape back to the expected target shape
        out = out.reshape((n_coords,) + extra_shape)

        # Re-apply the unyt units to the interpolated output
        if units is not None:
            out = unyt_array(out, units)

        return out

    def interpolate_grid_at_axes_value(
        self,
        method="cic",
        spectra_type=None,
        out_dtype=None,
        **kwargs,
    ):
        """Interpolate the grid at the specified axes values.

        Args:
            method (str):
                The interpolation method to use. Options are "cic" and "ngp".
            spectra_type (str):
                The spectra type to extract. Default is None.
            out_dtype (np.dtype):
                Requested floating-point dtype for the interpolated outputs.
            **kwargs:
                Coordinate values for each grid axis.

        Returns:
            dict:
                A dictionary that may contain:
                    - 'spectra': Sed object with the interpolated spectra
                    - 'lines': LineCollection object with the interpolated
                      lines
                    - any other available datasets in the grid
        """
        # Validate method
        if method not in ("cic", "ngp"):
            raise exceptions.InconsistentParameter(
                f"Interpolation method must be 'cic' or 'ngp', not {method}"
            )

        out_dtype = resolve_out_dtype(out_dtype)

        if spectra_type is None:
            warn(
                "spectra_type is None: no spectra will be interpolated and "
                "the returned LineCollection will contain zeros. Pass a "
                f"spectra_type from {self.available_spectra} to interpolate "
                "spectra and lines."
            )

        # Normalise accepted aliases first
        normalized_kwargs = {}
        valid_axis_keys = set(self.axes)
        valid_axis_keys.update(f"log10{axis}" for axis in self.axes)

        alias_pairs = {
            "metallicity": "metallicities",
            "metallicities": "metallicity",
            "log10metallicity": "log10metallicities",
            "log10metallicities": "log10metallicity",
        }

        for key, value in kwargs.items():
            normalized_key = key
            if normalized_key not in valid_axis_keys:
                alias_key = alias_pairs.get(normalized_key)
                if alias_key in valid_axis_keys:
                    normalized_key = alias_key

            if normalized_key in normalized_kwargs:
                raise TypeError(
                    f"Multiple values provided for axis '{normalized_key}'."
                )
            normalized_kwargs[normalized_key] = value

        # Process and align coordinates for all grid axes
        coords = {}
        for axis in self.axes:
            log10_axis = f"log10{axis}"
            is_logged = log10_axis in self._extract_axes
            grid_axis_units = self._axes_units[axis]

            if axis in normalized_kwargs:
                val = normalized_kwargs.pop(axis)
                if isinstance(val, (unyt_array, unyt_quantity)):
                    val = val.to(grid_axis_units).value
                else:
                    val = np.asarray(val)

                if is_logged:
                    coords[axis] = np.log10(val)
                else:
                    coords[axis] = val

            elif log10_axis in normalized_kwargs:
                val = normalized_kwargs.pop(log10_axis)
                if isinstance(val, (unyt_array, unyt_quantity)):
                    val = val.value
                else:
                    val = np.asarray(val)

                if not is_logged:
                    coords[axis] = 10**val
                else:
                    coords[axis] = val
            else:
                raise TypeError(
                    f"Missing required coordinate for axis '{axis}'"
                )

        if len(normalized_kwargs) > 0:
            raise TypeError(
                f"Invalid grid axis name(s): {list(normalized_kwargs.keys())}"
            )

        # Broadcast all coordinates to a common shape
        broadcasted_coords = np.broadcast_arrays(
            *(coords[axis] for axis in self.axes)
        )
        coord_shape = broadcasted_coords[0].shape

        # Flatten coordinates for vectorised calculation
        flattened_coords = {}
        for d, axis in enumerate(self.axes):
            flattened_coords[axis] = broadcasted_coords[d].ravel()

        # Grid axes shape (used for HDF5 traversal)
        grid_shape = tuple(len(self._axes_values[ax]) for ax in self.axes)

        # Initialize results dictionary.
        results = {}

        # Interpolate spectra if available.
        if (spectra_type is not None) and self.has_spectra:
            if spectra_type not in self.available_spectra:
                raise exceptions.InconsistentParameter(
                    f"Provided spectra_type '{spectra_type}' is not in "
                    f"available spectra: {self.available_spectra}"
                )
            spectra_grid = self.spectra[spectra_type]
            interp_spectra = self._interpolate_grid_array(
                spectra_grid,
                flattened_coords,
                method=method,
                out_dtype=out_dtype,
            )
            interp_spectra_reshaped = interp_spectra.reshape(
                coord_shape + (self.nlam,)
            )
            sed_lnu = unyt_array(interp_spectra_reshaped, erg / s / Hz)
            results["spectra"] = Sed(self.lam, sed_lnu)

        # Interpolate lines if available and conditions are met.
        if self.has_lines:
            if spectra_type != "incident" and spectra_type in self.line_lums:
                lum_grid = self.line_lums[spectra_type]
                cont_grid = self.line_conts[spectra_type]

                interp_lum = self._interpolate_grid_array(
                    lum_grid,
                    flattened_coords,
                    method=method,
                    out_dtype=out_dtype,
                )
                interp_cont = self._interpolate_grid_array(
                    cont_grid,
                    flattened_coords,
                    method=method,
                    out_dtype=out_dtype,
                )

                # The interpolated arrays keep the grid's units
                line_lum = interp_lum.reshape(coord_shape + (self.nlines,))
                line_cont = interp_cont.reshape(coord_shape + (self.nlines,))

                results["lines"] = LineCollection(
                    line_ids=self.available_lines,
                    lam=self.line_lams,
                    lum=line_lum,
                    cont=line_cont,
                )
            else:
                # If lines are available but the spectra_type is
                # 'incident' or not in line_lums
                # we still add an empty LineCollection to results.
                nlines = self.nlines
                line_ids = self.available_lines
                lam = (
                    self.line_lams
                    if self.line_lams is not None
                    else unyt_array([], "angstrom")
                )
                line_lum = (
                    np.zeros(coord_shape + (nlines,), dtype=out_dtype) * Lsun
                )
                line_cont = np.zeros(
                    coord_shape + (nlines,), dtype=out_dtype
                ) * (erg / s / Hz)
                results["lines"] = LineCollection(
                    line_ids=line_ids,
                    lam=lam,
                    lum=line_lum,
                    cont=line_cont,
                )

        with h5py.File(self.grid_filename, "r") as hf:
            stack = [("", hf)]
            while stack:
                prefix, group = stack.pop()
                for key, node in group.items():
                    name = f"{prefix}/{key}" if prefix else key
                    path_parts = name.split("/")

                    # Skip groups or datasets inside axes, spectra,
                    # lines, or failures
                    if path_parts[0] in (
                        "axes",
                        "spectra",
                        "lines",
                        "failures",
                        "wavelength",
                    ):
                        continue

                    if isinstance(node, h5py.Group):
                        stack.append((name, node))
                    elif isinstance(node, h5py.Dataset):
                        ds_shape = node.shape
                        if (
                            len(ds_shape) >= len(grid_shape)
                            and ds_shape[: len(grid_shape)] == grid_shape
                        ):
                            units_str = node.attrs.get("Units")
                            if units_str:
                                if isinstance(units_str, bytes):
                                    units_str = units_str.decode("utf-8")
                                if units_str not in (
                                    "None",
                                    "dimensionless",
                                    "",
                                ):
                                    # Wrap as a unyt_array
                                    grid_data = unyt_array(node[:], units_str)
                                else:
                                    grid_data = node[:]
                            else:
                                grid_data = node[:]

                            # Interpolate dataset
                            interp_ds = self._interpolate_grid_array(
                                grid_data,
                                flattened_coords,
                                method=method,
                                out_dtype=out_dtype,
                            )
                            extra_shape = ds_shape[len(grid_shape) :]
                            interp_ds_reshaped = interp_ds.reshape(
                                coord_shape + extra_shape
                            )
                            results[name] = interp_ds_reshaped

        return results

    def get_lines_at_grid_point(
        self, grid_point, line_id=None, spectra_type="nebular"
    ):
        """Create a LineCollection object for a specific grid point.

        Args:
            grid_point (tuple):
                A tuple of integers specifying the closest grid point.
            line_id (str/list):
                The id/s of the line. If a string contains a comma separated
                list of line_ids a composite line will be returned containing
                the sum of the luminosities and the mean of the wavelengths.
                If a list of line_ids is provided a subset of lines will be
                returned. If None then all available lines will be returned.
            spectra_type (str):
                The spectra type to extract the line from. Default is
                "nebular", all other spectra will have line luminosities of 0
                by definition.

        Returns:
            synthesizer.emissions.Sed
                A synthesizer.emissions object
        """
        # Get views of the lines at this grid point. The LineCollection will
        # share these with the Grid, so we make them read only to stop the
        # Grid itself being changed through it (e.g. by scaling in place)
        lum = self.line_lums[spectra_type][grid_point]
        cont = self.line_conts[spectra_type][grid_point]
        lum.flags.writeable = False
        cont.flags.writeable = False

        # First create a LineCollection containing the grid point
        all_lines = LineCollection(
            line_ids=self.available_lines,
            lam=self.line_lams,
            lum=lum,
            cont=cont,
        )

        # If we have no line_id we are done and can return the full collection
        if line_id is None:
            return all_lines

        # Now we simply extract the line we want from the collection
        line = all_lines[line_id]

        # Formally delete the all_lines object, gargabe collection would
        # probably do this anyway but we do it here to be sure.
        del all_lines

        return line

    def get_lines_for_full_grid(self, line_id=None, spectra_type="nebular"):
        """Create a LineCollection object for a the full grid.

        Args:
            line_id (str/list):
                The id/s of the line. If a string contains a comma separated
                list of line_ids a composite line will be returned containing
                the sum of the luminosities and the mean of the wavelengths.
                If a list of line_ids is provided a subset of lines will be
                returned. If None then all available lines will be returned.
            spectra_type (str):
                The spectra type to extract the line from. Default is
                "nebular", all other spectra will have line luminosities of 0
                by definition.

        Returns:
            Sed:
                A synthesizer.emissions object
        """
        # Get views of the lines on the whole grid. The LineCollection will
        # share these with the Grid, so we make them read only to stop the
        # Grid itself being changed through it (e.g. by scaling in place)
        lum = self.line_lums[spectra_type][...]
        cont = self.line_conts[spectra_type][...]
        lum.flags.writeable = False
        cont.flags.writeable = False

        # First create a LineCollection containing the grid point
        all_lines = LineCollection(
            line_ids=self.available_lines,
            lam=self.line_lams,
            lum=lum,
            cont=cont,
        )

        # If we have no line_id we are done and can return the full collection
        if line_id is None:
            return all_lines

        # Now we simply extract the line we want from the collection
        line = all_lines[line_id]

        # Formally delete the all_lines object, gargabe collection would
        # probably do this anyway but we do it here to be sure.
        del all_lines

        return line

    def get_lines(self, grid_point=None, line_id=None, spectra_type="nebular"):
        """Create a Line object for a given line_id and grid_point.

        Args:
            grid_point (tuple/bool):
                A tuple of integers specifying the closest grid point.
            line_id (str/list):
                The id/s of the line. If a string contains a comma separated
                list of line_ids a composite line will be returned containing
                the sum of the luminosities and the mean of the wavelengths.
                If a list of line_ids is provided a subset of lines will be
                returned. If None then all available lines will be returned.
            spectra_type (str):
                The spectra type to extract the line from. Default is
                "nebular", all other spectra will have line luminosities of 0
                by definition.

        Returns:
            lines (LineCollection):
                A LineCollection object containing the line luminosities and
                continuums.
        """
        # If a grid point is provided call the function above ...
        if grid_point is not None:
            return self.get_lines_at_grid_point(
                grid_point=grid_point,
                line_id=line_id,
                spectra_type=spectra_type,
            )
        # ... otherwise return the full grid.
        else:
            return self.get_lines_for_full_grid(
                line_id=line_id, spectra_type=spectra_type
            )

    def plot_specific_ionising_lum(
        self,
        ion="HI",
        hsize=3.5,
        vsize=None,
        cmap=cmr.sapphire,
        vmin=None,
        vmax=None,
        max_log10age=None,
    ):
        """Make a simple plot of the specific ionising photon luminosity.

        The resulting figure will show the (log) specific ionsing photon
        luminosity as a function of (log) age and metallicity for a given grid
        and ion.

        Args:
            ion (str):
                The desired ion. Most grids only have HI and HII calculated by
                default.
            hsize (float):
                The horizontal size of the figure
            vsize (float):
                The vertical size of the figure
            cmap (object/str):
                A colourmap object or string defining the matplotlib colormap.
            vmin (float):
                The minimum specific ionising luminosity used in the colourmap
            vmax (float):
                The maximum specific ionising luminosity used in the colourmap
            max_log10age (float):
                The maximum log10(age) to plot

        Returns:
            matplotlib.Figure
                The created figure containing the axes.
            matplotlib.Axis
                The axis on which to plot.
            matplotlib.Axis
                The colorbar axis.
        """
        # Define the axis coordinates
        left = 0.2
        height = 0.65
        bottom = 0.15
        width = 0.75

        # Scale the plot height if necessary
        if vsize is None:
            vsize = hsize * width / height

        # Create the figure
        fig = plt.figure(figsize=(hsize, vsize))

        # Create the axes
        ax = fig.add_axes((left, bottom, width, height))
        cax = fig.add_axes([left, bottom + height + 0.01, width, 0.05])

        # Create an index array
        y = np.arange(len(self.metallicities))

        # Select grid for specific ion
        log10_specific_ionising_lum = self.log10_specific_ionising_lum[ion]

        # Truncate grid if max age provided
        if max_log10age is not None:
            ia_max = self.get_nearest_index(max_log10age, self.log10ages)
            log10_specific_ionising_lum = log10_specific_ionising_lum[
                :ia_max, :
            ]
        else:
            ia_max = -1

        # If no limits are supplied set a sensible range for HI ion otherwise
        # use min max
        if ion == "HI":
            if vmin is None:
                vmin = 42.5
            if vmax is None:
                vmax = 47.5
        else:
            if vmin is None:
                vmin = np.min(log10_specific_ionising_lum)
            if vmax is None:
                vmax = np.max(log10_specific_ionising_lum)

        # Plot the grid of log10_specific_ionising_lum
        ax.imshow(
            log10_specific_ionising_lum.T,
            origin="lower",
            extent=[
                self.log10ages[0],
                self.log10ages[ia_max],
                y[0] - 0.5,
                y[-1] + 0.5,
            ],
            cmap=cmap,
            aspect="auto",
            vmin=vmin,
            vmax=vmax,
        )

        # Define the normalisation for the colorbar
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        cmapper = cm.ScalarMappable(norm=norm, cmap=cmap)
        cmapper.set_array([])

        # Add colourbar
        fig.colorbar(cmapper, cax=cax, orientation="horizontal")
        cax.xaxis.tick_top()
        cax.xaxis.set_label_position("top")
        cax.set_xlabel(
            r"$\rm log_{10}(\dot{n}_{" + ion + "}/s^{-1}\\ M_{\\odot}^{-1})$"
        )
        cax.set_yticks([])

        # Set custom tick marks
        ax.set_yticks(y, self.metallicities.to_value())
        ax.minorticks_off()

        # Set labels
        ax.set_xlabel("$\\log_{10}(\\mathrm{age}/\\mathrm{yr})$")
        ax.set_ylabel("$Z$")

        return fig, ax, cax

    def get_delta_lambda(self, spectra_id="incident"):
        """Calculate the delta lambda for the given spectra.

        Args:
            spectra_id (str):
                Identifier for the spectra (default is "incident").

        Returns:
            tuple
                A tuple containing the list of wavelengths and delta lambda.
        """
        # Calculate delta lambda for each wavelength
        delta_lambda = np.log10(self.lam[1:]) - np.log10(self.lam[:-1])

        # Return tuple of wavelengths and delta lambda
        return self.lam, delta_lambda

    def get_flattened_axes_values(self):
        """Get the flattened axis values for the grid.

        This will return a dictionary of the axes values that correspond to
        the grid once flattened.

        Returns:
            dict
                A dictionary containing the flattened versions of the axes.
        """
        # Create a tuple of the axes values
        axes_values_tuple = (self._axes_values[axis] for axis in self.axes)

        # Create a meshgrid of the axes_values
        axes_values_mesh_tuple = np.meshgrid(*axes_values_tuple, indexing="ij")

        # Create a dictionary with flattened versions of the axes values
        flattened_axes_values = {
            axis: unyt_array(
                axes_values_mesh_tuple[axis_index].flatten(),
                self._axes_units[axis],
            )
            for axis_index, axis in enumerate(self.axes)
        }

        return flattened_axes_values

    def animate_grid(
        self,
        show=False,
        save_path=None,
        fps=30,
        spectra_type="incident",
    ):
        """Create an animation of the grid stepping through wavelength.

        Each frame of the animation is a wavelength bin.

        Args:
            show (bool):
                Should the animation be shown?
            save_path (str, optional):
                Path to save the animation. If not specified, the
                animation is not saved.
            fps (int, optional):
                the number of frames per second in the output animation.
                Default is 30 frames per second.
            spectra_type (str):
                The spectra type to animate. Default is "incident".

        Returns:
            matplotlib.animation.FuncAnimation: The animation object.
        """
        # Create the figure and axes
        fig, ax = plt.subplots(1, 1, figsize=(6, 8))

        # Get the spectra grid
        spectra = self.spectra[spectra_type]

        # Get the normalisation
        vmin = 10**10
        vmax = np.percentile(spectra, 99.9)

        # Define the norm
        norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)

        # Create a placeholder image
        img = ax.imshow(
            spectra[:, :, 0],
            extent=[
                self.log10ages.min(),
                self.log10ages.max(),
                self.metallicities.min(),
                self.metallicities.max(),
            ],
            origin="lower",
            animated=True,
            norm=norm,
            aspect="auto",
        )

        cbar = fig.colorbar(img)
        cbar.set_label(
            r"$L_{\nu}/[\mathrm{erg s}^{-1}\mathrm{ Hz}^{-1} "
            r"\mathrm{ M_\odot}^{-1}]$"
        )

        lam_unit = get_quantity_unit(self, "lam")
        ax.set_title(f"Wavelength: {self.lam[0]:.2f}{lam_unit}")
        ax.set_xlabel("$\\log_{10}(\\mathrm{age}/\\mathrm{yr})$")
        ax.set_ylabel("$Z$")

        def update(i):
            # Update the image for the ith frame
            img.set_data(spectra[:, :, i])
            ax.set_title(f"Wavelength: {self.lam[i]:.2f}{lam_unit}")
            return [
                img,
            ]

        # Calculate interval in milliseconds based on fps
        interval = 1000 / fps

        # Create the animation
        anim = FuncAnimation(
            fig, update, frames=self.lam.size, interval=interval, blit=False
        )

        # Save if a path is provided
        if save_path is not None:
            anim.save(save_path, writer="imagemagick")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return anim


class Template:
    """A simplified grid contain only a single template spectra.

    The model is different to all other emission models in that it scales a
    template by bolometric luminosity.

    Attributes:
        sed (Sed)
            The template spectra for the AGN.
        normalisation (unyt_quantity):
            The normalisation for the spectra. In reality this is the
            bolometric luminosity.
    """

    # Define Quantities
    lam = Quantity("wavelength")
    lnu = Quantity("luminosity_density_frequency")

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    @accepts(lam=angstrom, lnu=erg / s / Hz)
    def __init__(
        self,
        lam,
        lnu,
        unify_with_grid=None,
        **kwargs,
    ):
        """Initialise the Template.

        Args:
            lam (unyt_array):
                Wavelength array.
            lnu (unyt_array):
                Luminosity array. This is converted to erg/s/Hz and
                normalised by its bolometric luminosity in place. With
                unify_with_grid the resampled copy is normalised instead, so
                only the unit conversion touches the input. A read-only
                array that needs converting is copied and left alone.
            unify_with_grid (Grid):
                A grid object to unify the template with. This will ensure
                the template has the same wavelength array as the grid.
            **kwargs (dict):
                Additional keyword arguments to pass to the Sed object.

        """
        # It's convenient to have an sed object for the next steps
        sed = Sed(lam, lnu)

        # Before we do anything, do we have a grid we need to unify with?
        if unify_with_grid is not None:
            # Interpolate the template Sed onto the grid wavelength array
            sed = sed.get_resampled_sed(new_lam=unify_with_grid.lam)

        # Attach the template now we've done the interpolation (if needed)
        self._sed = sed
        self.lam = sed.lam

        # Normalise, just in case
        self.normalisation = sed.bolometric_luminosity
        self._sed._lnu /= self.normalisation.to_value(Lsun)

    @accepts(bolometric_luminosity=Lsun)
    @verify_out_precision()
    def get_spectra(self, bolometric_luminosity, out_dtype=None):
        """Calculate the blackhole spectra by scaling the template.

        Args:
            bolometric_luminosity (float):
                The bolometric luminosity of the blackhole(s) for scaling.
            out_dtype (np.dtype):
                The precision of the spectra. Defaults to the global default
                output dtype.

        """
        # Ensure we have units for safety
        if bolometric_luminosity is not None and not isinstance(
            bolometric_luminosity, unyt_array
        ):
            raise exceptions.MissingUnits(
                "bolometric luminosity must be provided with units"
            )

        # The template is normalised per Lsun of bolometric luminosity (the
        # units accepts converts to), so scale it by each luminosity, writing
        # straight into an array at the output precision
        lnu_units = get_quantity_unit(self._sed, "lnu")
        luminosities = bolometric_luminosity.ndview
        lnu = np.multiply(
            self._sed._lnu,
            luminosities[..., np.newaxis],
            out=np.empty(
                (*np.shape(luminosities), self._sed._lnu.size),
                dtype=resolve_out_dtype(out_dtype),
            ),
            casting="same_kind",
        )
        return Sed(self._sed.lam, lnu * lnu_units)
