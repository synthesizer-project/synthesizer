"""The PhotometryGrid class containing tabulated photometry.

A PhotometryGrid is the photometric counterpart of a Grid. Where a Grid
tabulates spectra on a set of axes, a PhotometryGrid tabulates the photometry
an emission model produces on those axes, plus any further axes the model
depends on (e.g. an optical depth). Photometry for any number of emitters can
then be found by interpolating the grid, without ever generating a spectrum.

A PhotometryGrid is created once from an emission model and a set of filters,
which evaluates the model with the standard Synthesizer machinery at every
grid point and writes the result to a file in the grid format. After that it
is loaded by name, exactly like a Grid.

Example usage:

    from synthesizer import Grid, PhotometryGrid
    from synthesizer.emission_models import LOSStellarEmission

    # Create a photometry grid (this only needs doing once)
    grid = Grid("test_grid")
    pgrid = PhotometryGrid.create(
        "test_photometry_grid",
        LOSStellarEmission(grid),
        filters,
        sampled_axes={"tau_v": np.linspace(0, 5, 20)},
        fixed={"young_tau_v": 0.0, "fesc": 0.0, "fesc_ly_alpha": 1.0},
    )

    # Load an existing photometry grid
    pgrid = PhotometryGrid("test_photometry_grid")

    # Get the photometry of some stars per unit initial mass
    photo = pgrid.get_photo_lnu(
        "stellar_total",
        ages=ages,
        metallicities=metallicities,
        tau_v=tau_v,
    )
"""

import os

import h5py
import numpy as np
from unyt import Hz, Unit, erg, s, unyt_array

from synthesizer import exceptions
from synthesizer._version import __version__
from synthesizer.data.initialise import get_grids_dir
from synthesizer.grid import Grid
from synthesizer.utils.ascii_table import TableFormatter
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.util_funcs import get_attr_unit_conversion

# The fractional offset in dex of the nodes placed either side of a mask
# threshold
MASK_NODE_OFFSET = 1e-5


class PhotometryGrid(Grid):
    """The PhotometryGrid class containing tabulated photometry.

    This is a Grid whose final dimension is a set of filters rather than
    wavelength. It shares the Grid's file format, axis handling and
    interpolation, but holds photometry and so none of the Grid's spectra or
    line methods apply to it.

    Attributes:
        grid_dir (str):
            The directory containing the grid HDF5 file.
        grid_name (str):
            The name of the grid (as defined by the file name) with no
            extension.
        grid_filename (str):
            The full path to the grid file.
        axes (list, str):
            A list of the names of the grid axes.
        naxes (int):
            The number of axes the grid has.
        photo_lnu (dict, np.ndarray of float):
            The photometry of each emission model label in erg/s/Hz per unit
            weight. Each is an N+1 dimensional array where N is the number of
            axes. The final dimension is always the filter.
        available_photometry (list, str):
            The emission model labels with photometry on the grid.
        filter_codes (list, str):
            The filter codes along the final dimension of the photometry.
        log_blend_axes (list, str):
            The axes which are interpolated geometrically rather than
            linearly.
        <grid_axis> (np.ndarray of float):
            A PhotometryGrid always contains 1D arrays corresponding to its
            axes, as for a Grid.
    """

    @timed("PhotometryGrid.__init__")
    def __init__(self, grid_name, grid_dir=None):
        """Initialise the photometry grid object.

        This will open the grid file and extract the axes, the photometry
        and any other relevant data.

        Args:
            grid_name (str):
                The file name of the grid (if no extension is provided then
                hdf5 is assumed).
            grid_dir (str):
                The file path to the directory containing the grid file.
        """
        # Get the grid file path data
        self.grid_dir = ""
        self.grid_name = ""
        self.grid_ext = "hdf5"  # can be updated if grid_name has an extension
        self._parse_grid_path(grid_dir, grid_name)

        # Photometry grids are always held at double precision
        self._dtype = np.dtype(np.float64)

        # Get the axes of the grid from the HDF5 file
        self.axes = []  # axes names
        self._axes_values = {}
        self._axes_units = {}
        self._extract_axes = []
        self._extract_axes_values = {}
        self._get_axes()

        # Read in the metadata (this attaches the filter codes and the log
        # blended axes, which are stored as root level attributes)
        self._weight_var = None
        self._model_metadata = {}
        self._get_grid_metadata()
        self.filter_codes = [str(code) for code in self.filter_codes]
        self.log_blend_axes = [str(axis) for axis in self.log_blend_axes]

        # Read in the photometry
        self.photo_lnu = {}
        self._get_photometry_grid()
        self.available_photometry = list(self.photo_lnu.keys())

    def _get_photometry_grid(self):
        """Get the photometry grid from the HDF5 file."""
        with h5py.File(self.grid_filename, "r") as hf:
            for label in hf["photometry"].keys():
                self.photo_lnu[label] = np.ascontiguousarray(
                    self._read_floats(hf["photometry"][label])
                )

    def __str__(self):
        """Return a string representation of the photometry grid.

        Returns:
            table (str):
                A string representation of the photometry grid.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("PhotometryGrid")

    @property
    def shape(self):
        """Return the shape of the grid."""
        return self.photo_lnu[self.available_photometry[0]].shape

    @property
    def nfilters(self):
        """Return the number of filters in the grid."""
        return len(self.filter_codes)

    def _get_extract_coords(self, coords):
        """Convert coordinates into the space the grid interpolates in.

        Args:
            coords (dict):
                The coordinates along every axis keyed by axis name. A logged
                axis can be keyed by its log10 name instead (e.g. log10ages).
                Coordinates with units are converted to the axis units.

        Returns:
            dict:
                The coordinates keyed by axis name, as arrays in the space
                used for interpolation (logged for logged axes).

        Raises:
            InconsistentArguments:
                If an axis is missing, or an unknown axis is given.
        """
        # Don't modify the caller's dictionary
        coords = dict(coords)

        # Loop over the axes collecting the coordinates along each
        extract_coords = {}
        for axis, extract_axis in zip(self.axes, self._extract_axes):
            is_logged = extract_axis != axis

            # Coordinates given directly in log space need no conversion
            if is_logged and extract_axis in coords:
                extract_coords[axis] = np.atleast_1d(
                    np.asarray(coords.pop(extract_axis), dtype=self._dtype)
                )
                continue

            if axis not in coords:
                raise exceptions.InconsistentArguments(
                    f"Missing coordinates for the '{axis}' axis."
                )
            values = coords.pop(axis)

            # Convert any units to the units of the axis
            units = getattr(values, "units", None)
            values = np.atleast_1d(
                np.asarray(getattr(values, "value", values), dtype=self._dtype)
            )
            if units is not None:
                values = values * get_attr_unit_conversion(
                    units, self._axes_units[axis]
                )

            extract_coords[axis] = np.log10(values) if is_logged else values

        # Error if any coordinates weren't valid grid axes
        if len(coords) > 0:
            raise exceptions.InconsistentArguments(
                f"Invalid grid axis name(s): {list(coords.keys())}"
            )

        return extract_coords

    def _interpolate_photometry(self, label, coords, blend_axes):
        """Interpolate the photometry, blending geometrically where asked.

        Each log blended axis is handled by interpolating at the two nodes
        bracketing each coordinate along it and blending the two results
        geometrically. Once none are left the standard grid interpolation
        is used.

        Args:
            label (str):
                The emission model label to interpolate.
            coords (dict):
                The coordinates keyed by axis name, in the space used for
                interpolation.
            blend_axes (list, str):
                The log blended axes still to be handled.

        Returns:
            np.ndarray of float:
                The interpolated photometry, with shape (ncoords, nfilters).
        """
        # With no axes left to blend this is a standard grid interpolation
        if len(blend_axes) == 0:
            return self._interpolate_grid_array(self.photo_lnu[label], coords)

        # Find the cell of each coordinate along the axis and the fraction
        # along it, clamping to the ends of the axis
        axis = blend_axes[0]
        nodes = self._extract_axes_values[
            self._extract_axes[self.axes.index(axis)]
        ]
        values = np.clip(coords[axis], nodes[0], nodes[-1])
        upper = np.clip(np.searchsorted(nodes, values), 1, nodes.size - 1)
        lower = upper - 1
        frac = (values - nodes[lower]) / (nodes[upper] - nodes[lower])
        frac = frac[:, None]

        # Interpolate at the bracketing nodes, where the grid is exact along
        # this axis
        low = self._interpolate_photometry(
            label, {**coords, axis: nodes[lower]}, blend_axes[1:]
        )
        high = self._interpolate_photometry(
            label, {**coords, axis: nodes[upper]}, blend_axes[1:]
        )

        # Blend geometrically, falling back to a linear blend where there is
        # no emission to take the log of
        positive = (low > 0) & (high > 0)
        out = (1 - frac) * low + frac * high
        geometric = np.exp(
            (1 - frac) * np.log(low, where=positive, out=np.zeros_like(low))
            + frac * np.log(high, where=positive, out=np.zeros_like(high))
        )
        out[positive] = geometric[positive]

        return out

    @timed("PhotometryGrid.get_photo_lnu")
    def get_photo_lnu(self, label, **coords):
        """Get the photometry at arbitrary coordinates on the grid.

        The grid is interpolated linearly along each axis (in log space for
        logged axes) and geometrically along the log blended axes.
        Coordinates off the edge of an axis are clamped to it.

        Args:
            label (str):
                The emission model label to get the photometry of.
            **coords (dict):
                The coordinates along every axis, keyed by axis name, e.g.
                ages=..., metallicities=..., tau_v=.... A logged axis can be
                keyed by its log10 name instead (e.g. log10ages). Coordinates
                without units are assumed to be in the units of the axis.

        Returns:
            unyt_array of float:
                The photometry per unit weight (e.g. per Msun of initial
                mass), with shape (ncoords, nfilters).

        Raises:
            InconsistentArguments:
                If the label is not on the grid.
        """
        if label not in self.photo_lnu:
            raise exceptions.InconsistentArguments(
                f"'{label}' is not on the grid. Available photometry: "
                f"{self.available_photometry}"
            )

        # Convert the coordinates into the space the axes are stored in
        extract_coords = self._get_extract_coords(coords)

        # Interpolate, blending geometrically along any log blended axes
        photo = self._interpolate_photometry(
            label, extract_coords, self.log_blend_axes
        )

        return unyt_array(photo, erg / s / Hz)

    @staticmethod
    def _get_source_grid(model):
        """Get the single Grid an emission model extracts from.

        Args:
            model (EmissionModel):
                The emission model.

        Returns:
            Grid:
                The grid every extraction in the model uses.

        Raises:
            InconsistentArguments:
                If the model extracts from no grid or from several.
        """
        grids = {
            id(this_model.grid): this_model.grid
            for _, this_model in model.items()
            if this_model.grid is not None
        }
        if len(grids) != 1:
            raise exceptions.InconsistentArguments(
                "A PhotometryGrid can only be created from a model that "
                f"extracts from exactly one Grid (found {len(grids)})."
            )
        return next(iter(grids.values()))

    @staticmethod
    def _add_mask_nodes(model, axes, units):
        """Place nodes either side of every mask threshold in a model.

        A model's output steps at a mask threshold, which interpolation
        would smear across a whole cell. Any node on a threshold is replaced
        by two nodes, one just either side of it, confining the step to the
        narrow band between them.

        Args:
            model (EmissionModel):
                The emission model.
            axes (dict):
                The node values of each axis keyed by axis name. This is
                modified in place.
            units (dict):
                The units of each axis keyed by axis name.
        """
        # Collect the thresholds of every mask on an axis, in axis units
        thresholds = {axis: set() for axis in axes}
        for _, this_model in model.items():
            for mask in this_model.masks:
                if mask["attr"] not in axes:
                    continue
                thresh = mask["thresh"]
                value = float(getattr(thresh, "value", thresh))
                if hasattr(thresh, "units"):
                    value *= get_attr_unit_conversion(
                        thresh.units, units[mask["attr"]]
                    )
                thresholds[mask["attr"]].add(value)

        # Replace any node on a threshold with a node just either side of it
        lower, upper = 10**-MASK_NODE_OFFSET, 10**MASK_NODE_OFFSET
        for axis, axis_thresholds in thresholds.items():
            nodes = axes[axis]
            for threshold in axis_thresholds:
                on_threshold = (nodes > threshold * lower) & (
                    nodes < threshold * upper
                )
                nodes = np.concatenate(
                    (
                        nodes[~on_threshold],
                        [threshold * lower, threshold * upper],
                    )
                )
            axes[axis] = np.sort(nodes)

    @classmethod
    @timed("PhotometryGrid.create")
    def create(
        cls,
        grid_name,
        model,
        filters,
        sampled_axes=None,
        fixed=None,
        log_blend_axes=(),
        labels=None,
        grid_dir=None,
        chunk=1000,
        overwrite=False,
        nthreads=1,
    ):
        """Create a photometry grid file from an emission model.

        The model is evaluated with the standard Synthesizer machinery on
        particle Stars of unit initial mass placed at every grid point, and
        the resulting photometry is written to a file in the grid format.

        The axes of the photometry grid are the axes of the Grid the model
        extracts from, with extra nodes either side of any mask thresholds,
        followed by the sampled axes.

        Args:
            grid_name (str):
                The name of the grid file to create (without an extension).
            model (EmissionModel):
                The per particle stellar emission model to evaluate.
            filters (FilterCollection):
                The filters to compute photometry in.
            sampled_axes (dict):
                The nodes of any further axes, keyed by the name of the
                stellar attribute the model reads (e.g. {"tau_v": nodes}).
            fixed (dict):
                The values of any further stellar attributes the model reads
                which are constant across the grid (e.g. {"fesc": 0.0}).
            log_blend_axes (list, str):
                The axes to interpolate geometrically rather than linearly.
                Use this for axes the emission depends on exponentially,
                such as an optical depth.
            labels (list, str):
                The emission model labels to store. If None every saved
                label is stored.
            grid_dir (str):
                The directory to create the file in. If None the Synthesizer
                grids directory is used.
            chunk (int):
                The number of grid points to evaluate at once, which bounds
                the memory used by the per particle spectra.
            overwrite (bool):
                Whether to overwrite an existing file.
            nthreads (int):
                The number of threads to use when generating spectra and
                photometry.

        Returns:
            PhotometryGrid:
                The photometry grid, loaded from the new file.

        Raises:
            InconsistentArguments:
                If the file exists and overwrite is False, the model is not
                per particle, a log blended axis or label does not exist, or
                the model's Grid is not weighted by initial mass.
        """
        # Avoid a circular import
        from synthesizer.particle.stars import Stars

        sampled_axes = {} if sampled_axes is None else sampled_axes
        fixed = {} if fixed is None else fixed

        # Where are we writing? Never silently replace an existing grid
        grid_dir = str(get_grids_dir() if grid_dir is None else grid_dir)
        filename = f"{grid_dir}/{grid_name}.hdf5"
        if os.path.exists(filename) and not overwrite:
            raise exceptions.InconsistentArguments(
                f"{filename} already exists. Pass overwrite=True to "
                "replace it."
            )

        # We evaluate the model on particles so it must produce per
        # particle emission
        if not model.per_particle:
            raise exceptions.InconsistentArguments(
                "A PhotometryGrid can only be created from a per particle "
                "emission model."
            )

        # The fake stars carry unit initial mass, so that must be what the
        # model's grid is weighted by
        source_grid = cls._get_source_grid(model)
        if source_grid._weight_var != "initial_masses":
            raise exceptions.InconsistentArguments(
                "A PhotometryGrid can only be created from a Grid weighted "
                f"by initial_masses (not {source_grid._weight_var})."
            )

        # Collect the axes: the source grid's own followed by the sampled
        # ones. All are stored unlogged, as in a Grid.
        axes, units, log_on_read = {}, {}, {}
        for axis, extract_axis in zip(
            source_grid.axes, source_grid._extract_axes
        ):
            axes[axis] = np.array(
                source_grid._axes_values[axis], dtype=np.float64
            )
            units[axis] = str(source_grid._axes_units[axis])
            log_on_read[axis] = extract_axis != axis
        for axis, nodes in sampled_axes.items():
            axes[axis] = np.array(
                getattr(nodes, "value", nodes), dtype=np.float64
            )
            units[axis] = str(getattr(nodes, "units", "dimensionless"))
            log_on_read[axis] = False

        # Check the log blended axes exist
        for axis in log_blend_axes:
            if axis not in axes:
                raise exceptions.InconsistentArguments(
                    f"Log blended axis '{axis}' is not an axis of the grid "
                    f"(axes: {list(axes.keys())})."
                )

        # Resolve the steps at any mask thresholds
        cls._add_mask_nodes(model, axes, units)

        # Evaluate the model a chunk of grid points at a time
        shape = tuple(nodes.size for nodes in axes.values())
        npoints = int(np.prod(shape))
        photo_lnu = {}
        for start in range(0, npoints, chunk):
            # Get the coordinates of this chunk of grid points
            flat_inds = np.arange(start, min(start + chunk, npoints))
            inds = np.unravel_index(flat_inds, shape)

            # Make stars of unit initial mass at these grid points carrying
            # every attribute the model reads
            star_kwargs = {
                name: np.full(flat_inds.size, value)
                for name, value in fixed.items()
            }
            for (axis, nodes), axis_inds in zip(axes.items(), inds):
                values = nodes[axis_inds]
                if not Unit(units[axis]).is_dimensionless:
                    values = unyt_array(values, units=units[axis])
                star_kwargs[axis] = values
            stars = Stars(
                initial_masses=unyt_array(
                    np.ones(flat_inds.size), units="Msun"
                ),
                **star_kwargs,
            )

            # Compute the photometry with the standard machinery
            stars.get_spectra(model, verbose=False, nthreads=nthreads)
            stars.get_particle_photo_lnu(
                filters, verbose=False, nthreads=nthreads
            )

            # Now we know which labels exist we can check the requested ones
            # and allocate the grids
            if len(photo_lnu) == 0:
                available = list(stars.particle_photo_lnu.keys())
                labels = available if labels is None else labels
                for label in labels:
                    if label not in available:
                        raise exceptions.InconsistentArguments(
                            f"'{label}' is not a saved label of the model "
                            f"(available: {available})."
                        )
                    photo_lnu[label] = np.zeros(
                        (npoints, len(filters.filter_codes))
                    )

            # Store this chunk (the photometry is (nfilters, nstars))
            for label in labels:
                photo_lnu[label][flat_inds] = stars.particle_photo_lnu[
                    label
                ].photo_lnu.T

        # Write the file in the grid format
        with h5py.File(filename, "w") as hf:
            # Root level metadata
            str_dtype = h5py.string_dtype()
            hf.attrs.create("axes", list(axes.keys()), dtype=str_dtype)
            hf.attrs.create(
                "log_blend_axes", list(log_blend_axes), dtype=str_dtype
            )
            hf.attrs.create(
                "filter_codes", list(filters.filter_codes), dtype=str_dtype
            )
            hf.attrs["WeightVariable"] = "initial_masses"
            hf.attrs["synthesizer_version"] = __version__

            # What made this grid
            model_group = hf.create_group("Model")
            model_group.attrs["emission_model"] = type(model).__name__
            model_group.attrs["source_grid"] = source_grid.grid_name
            for name, value in fixed.items():
                model_group.attrs[f"fixed_{name}"] = value

            # The axes
            axes_group = hf.create_group("axes")
            for axis, nodes in axes.items():
                dset = axes_group.create_dataset(axis, data=nodes)
                dset.attrs["Units"] = units[axis]
                dset.attrs["log_on_read"] = log_on_read[axis]

            # The photometry
            photo_group = hf.create_group("photometry")
            photo_group.attrs["Units"] = "erg/s/Hz"
            for label, photo in photo_lnu.items():
                photo_group.create_dataset(
                    label, data=photo.reshape(*shape, -1)
                )

        return cls(grid_name, grid_dir=grid_dir)
