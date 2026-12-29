"""A submodule for getting the emission of many parametric galaxies at once.

Getting each galaxy's emission on its own pays the cost of running an
emission model once per galaxy, which dominates for large samples of
parametric galaxies (e.g. mock catalogues, or libraries for SED fitting).
A GalaxyPopulation instead gets the emission of every galaxy from one run of
the model.

Example usage::

    population = GalaxyPopulation(galaxies)
    model.set_per_population(True)
    spectra = population.get_spectra(model)  # one spectrum per galaxy
    population.stars.spectra  # every spectrum of the model, by label
"""

import numpy as np
from unyt import unyt_array, yr

from synthesizer import exceptions
from synthesizer.emission_models.utils import get_linear_axis_name
from synthesizer.parametric.galaxy import Galaxy
from synthesizer.parametric.stars import Stars
from synthesizer.synth_warnings import warn
from synthesizer.units import convert_in_place

# Attributes only some Stars have (depending on how they were made) that
# aren't emitter parameters
_NOT_PARAMETERS = ("sfzh_normalisation", "stellar_fraction")


class _GalaxyStars(Stars):
    """The stars of many galaxies stored as the populations of one Stars.

    Extracting emission from a grid only depends on the mass at each of its
    (age, metallicity) points. For each grid it is extracted from, every
    galaxy's stars are therefore reduced to these weights, which are held as
    zero width bins at the grid's points so that the extraction gives exactly
    the galaxy's weights. They are only computed the first time a grid is
    used.

    The object's own bins are a placeholder holding each galaxy's total mass,
    no emission is extracted with them.
    """

    @classmethod
    def _from_galaxies(cls, galaxies):
        """Make the stars of a set of galaxies.

        Args:
            galaxies (list of Galaxy):
                The galaxies, which must all have stars.

        Returns:
            _GalaxyStars:
                The galaxies' stars, without any emitter parameters.
        """
        first = galaxies[0].stars
        stars = cls.from_binned(
            [0.0, 10 ** np.max(first.log10ages)] * yr,
            [0.0, 1.0],
            np.array([[[np.sum(gal.stars.bin_masses)]] for gal in galaxies]),
            log10ages=first.log10ages,
            metallicities=first.metallicities,
        )

        # Hold on to the bins each galaxy has now (a Stars replaces its bins
        # rather than changing them in place), so that later changes to a
        # galaxy can't reach only the grids that haven't been used yet
        stars._galaxy_bins = [
            (gal.stars, gal.stars._bin_edges, gal.stars._bin_masses)
            for gal in galaxies
        ]

        # The bins on each grid we've extracted from
        stars._extraction_bins = {}
        return stars

    def _get_extraction_bins(self, grid):
        """Get every galaxy's weights on a grid, as zero width bins.

        Args:
            grid (Grid):
                The grid the emission is extracted from.

        Returns:
            tuple:
                The bin edges keyed by axis name and the bin masses, with
                one row per galaxy.

        Raises:
            InconsistentArguments:
                If the grid's first two axes aren't its ages and
                metallicities, or a galaxy is distributed along another of
                its axes.
        """
        # Ensure the grid is one we can weight
        axes = list(grid._extract_axes)
        names = [get_linear_axis_name(axis) for axis in axes]
        if names[:2] != ["ages", "metallicities"]:
            raise exceptions.InconsistentArguments(
                "A GalaxyPopulation needs grids whose first two axes are "
                f"their ages and metallicities, got {axes}."
            )

        # The weights only depend on the grid's age and metallicity axes, so
        # look them up by those (grids can share a name but not axes)
        key = tuple(
            (
                axis,
                str(grid._axes_units[name]),
                np.asarray(grid._extract_axes_values[axis]).tobytes(),
            )
            for axis, name in zip(axes[:2], names)
        )

        # Any further axis can have a value per galaxy but not a
        # distribution, since the weights are only in age and metallicity
        for _, edges, _ in self._galaxy_bins:
            for axis in list(edges)[2:]:
                if get_linear_axis_name(axis) in names[2:]:
                    raise exceptions.InconsistentArguments(
                        "A GalaxyPopulation can't hold galaxies distributed "
                        f"along the grid's {axis} axis (get each galaxy's "
                        "emission on its own instead)."
                    )

        # Compute the bins if we haven't used these axes before
        if key not in self._extraction_bins:
            self._extraction_bins[key] = self._compute_grid_bins(grid)
        return self._extraction_bins[key]

    def _compute_grid_bins(self, grid):
        """Compute every galaxy's weights on a grid, as zero width bins.

        Args:
            grid (Grid):
                The grid, whose first two axes are the ages and
                metallicities.

        Returns:
            tuple:
                The bin edges keyed by axis name and the bin masses, with
                one row per galaxy.
        """
        # The linear value of every point along each axis (ages in years)
        points = []
        for axis in grid._extract_axes[:2]:
            name = get_linear_axis_name(axis)
            values = np.asarray(
                grid._extract_axes_values[axis], dtype=np.float64
            )
            if axis.startswith("log10"):
                values = 10**values
            if name == "ages":
                values = convert_in_place(
                    unyt_array(values, grid._axes_units[name]), yr
                ).ndview
            points.append(values)

        # Every point is a zero width bin with an empty finite bin between
        # each pair of points (the masses go in the even indices)
        age_edges, _ = self._points_to_bins(points[0], 0.0)
        metal_edges, _ = self._points_to_bins(points[1], 0.0)
        masses = np.zeros(
            (self.npop, age_edges.size - 1, metal_edges.size - 1)
        )
        for i, (stars, edges, bin_masses) in enumerate(self._galaxy_bins):
            masses[i, ::2, ::2] = stars._bins_to_grid(
                grid, edges, bin_masses, 2
            )

        return {"ages": age_edges, "metallicities": metal_edges}, masses


class ComponentEmission:
    """The emission of one component (e.g. the stars) of many galaxies.

    This mirrors where a component of a single Galaxy holds its emission,
    but with one row per galaxy.

    Attributes:
        spectra (dict):
            The spectra, keyed by label, each with one spectrum per galaxy.
        lines (dict):
            The lines, keyed by label, each with one row of lines per galaxy.
    """

    def __init__(self):
        """Set up the containers for the emission."""
        self.spectra = {}
        self.lines = {}


class GalaxyPopulation:
    """Many parametric galaxies, whose emission is got at once.

    One run of a per population emission model gives every galaxy exactly the
    emission it gets on its own. The galaxies are otherwise unrelated: each
    has its own star formation and metallicity history, and its own emitter
    parameters (e.g. tau_v, fesc).

    The grids are those of the emission model, so the same population can be
    used with models on different grids, or with one model that uses several.
    Whatever is computed for a grid is kept, and reused whenever a model uses
    that grid again.

    Only the emission of the galaxies' stars is supported for now. Emission
    models masked on age or metallicity (e.g. with an age pivot) are refused:
    a mask splits the bins of a galaxy's star formation history that straddle
    it, which its weights on the grid no longer hold.

    The galaxies aren't changed, and are used as they are when the population
    is made: later changes to them don't reach the population.

    Attributes:
        galaxies (list of Galaxy):
            The galaxies.
        stars (ComponentEmission):
            The emission of the galaxies' stars, with one row per galaxy. As
            on a galaxy, its spectra and lines are keyed by label, and a
            model adds to these and replaces any with the same label.
    """

    def __init__(self, galaxies, **params):
        """Set up the population.

        Args:
            galaxies (list of Galaxy):
                The parametric galaxies, each with stars. The parameters of
                their stars (e.g. tau_v, fesc) are used just as they are for
                a galaxy on its own.
            **params (dict):
                Any emitter parameters to use in place of those on the
                galaxies' stars, each a single value or an array of one value
                per galaxy.

        Raises:
            InconsistentArguments:
                If there are no galaxies, any isn't a parametric Galaxy with
                stars, or their parameters can't be combined (see
                _combine_parameter).
        """
        # Ensure we have parametric galaxies with stars
        self.galaxies = list(galaxies)
        if len(self.galaxies) == 0:
            raise exceptions.InconsistentArguments(
                "A GalaxyPopulation needs at least one galaxy."
            )
        for i, gal in enumerate(self.galaxies):
            if not isinstance(gal, Galaxy) or gal.stars is None:
                raise exceptions.InconsistentArguments(
                    "A GalaxyPopulation needs parametric Galaxy objects with "
                    f"stars (galaxy {i} is a {type(gal).__name__}"
                    f"{' without stars' if isinstance(gal, Galaxy) else ''})."
                )

        # The emission of each component, laid out as on a Galaxy
        self.stars = ComponentEmission()

        # The galaxies as the populations of one Stars, kept between
        # get_spectra and get_lines since dust emission lines need the
        # spectra. (This isn't the public stars since its own spectra are
        # summed over the galaxies)
        self._stars = _GalaxyStars._from_galaxies(self.galaxies)

        # Attach the galaxies' parameters
        for name, value in {**self._get_params(params), **params}.items():
            setattr(self._stars, name, value)

    @property
    def ngalaxies(self):
        """The number of galaxies."""
        return len(self.galaxies)

    def _get_params(self, skip):
        """Get the parameters of the galaxies' stars, one value per galaxy.

        Args:
            skip (container of str):
                The names of any parameters to leave out.

        Returns:
            dict:
                The value of each parameter, a single value where every
                galaxy has the same one.
        """
        # A parameter is anything passed to a Stars or attached to it since
        # (which we can tell apart from what every Stars has by comparing to
        # one without any parameters). The points of an axis a Stars is
        # distributed along are attributes too, but aren't parameters.
        standard = vars(self._stars)
        names = {}
        for gal in self.galaxies:
            stars = gal.stars
            attached = [
                name
                for name in vars(stars)
                if not name.startswith("_") and name not in standard
            ]
            for name in (*sorted(stars._parameter_names), *attached):
                if name not in (*skip, *stars.bin_axes, *_NOT_PARAMETERS):
                    names[name] = None

        # Combine the galaxies' values, leaving out any that aren't set
        params = {}
        for name in names:
            value = self._combine_parameter(name)
            if value is not None:
                params[name] = value
        return params

    def _combine_parameter(self, name):
        """Combine the galaxies' values of a parameter.

        Args:
            name (str):
                The name of the parameter.

        Returns:
            float/str/np.ndarray/unyt_array:
                One value per galaxy, a single value if every galaxy has the
                same one, or None if there is nothing to use.

        Raises:
            InconsistentArguments:
                If only some galaxies have the parameter, only some give it
                units, or a galaxy has a different value for each of its own
                populations.
        """
        values = [getattr(gal.stars, name, None) for gal in self.galaxies]

        # Every galaxy needs a value, unless none have one
        missing = [i for i, value in enumerate(values) if value is None]
        if len(missing) == len(values):
            return None
        if missing:
            raise exceptions.InconsistentArguments(
                f"Only some of the galaxies' stars have {name} (galaxy "
                f"{missing[0]} doesn't). Set it on all of them, or pass "
                f"{name} to the GalaxyPopulation."
            )

        # A galaxy's own populations are summed on the grid, so they can't
        # have their own values
        for i, (gal, value) in enumerate(zip(self.galaxies, values)):
            if gal.stars.npop > 1 and np.size(value) == gal.stars.npop:
                raise exceptions.InconsistentArguments(
                    f"Galaxy {i} has a {name} for each of its stars' "
                    "populations, but a GalaxyPopulation needs one value per "
                    "galaxy."
                )

        # Anything that isn't a number (e.g. the name of another attribute)
        # or is an array can only be used if it is shared
        numbers = all(
            np.size(value) == 1
            and np.issubdtype(np.asarray(value).dtype, np.number)
            for value in values
        )
        if not numbers:
            if all(
                value is values[0]
                or (isinstance(value, str) and value == values[0])
                for value in values
            ):
                return values[0]
            warn(
                f"Can't combine {name} into one value per galaxy, the "
                "GalaxyPopulation won't have it."
            )
            return None

        # Get one value per galaxy, in the units of the first
        has_units = [isinstance(value, unyt_array) for value in values]
        if any(has_units) and not all(has_units):
            raise exceptions.InconsistentArguments(
                f"Only some of the galaxies' stars give {name} with units."
            )
        if all(has_units):
            units = values[0].units
            combined = unyt_array(
                [np.asarray(v.to_value(units)).item() for v in values], units
            )
        else:
            combined = np.array([np.asarray(v).item() for v in values])

        # Keep a single value if the galaxies agree
        return combined[0] if np.all(combined == combined[0]) else combined

    def _check_model(self, emission_model):
        """Check an emission model gives each galaxy's emission exactly.

        Args:
            emission_model (EmissionModel):
                The emission model.

        Raises:
            InconsistentArguments:
                If the model isn't per population, isn't only for stars, or
                is masked on age or metallicity.
        """
        if not emission_model.per_population:
            raise exceptions.InconsistentArguments(
                "A GalaxyPopulation needs a per population emission model "
                "(emission_model.set_per_population(True)), so that each "
                "galaxy gets its own emission."
            )
        for label, model in emission_model._models.items():
            if model.emitter != "stellar":
                raise exceptions.InconsistentArguments(
                    f"'{label}' has a {model.emitter} emitter, but a "
                    "GalaxyPopulation only supports stellar emission."
                )
            for mask in getattr(model, "masks", None) or []:
                if get_linear_axis_name(mask["attr"]) in (
                    "ages",
                    "metallicities",
                ):
                    raise exceptions.InconsistentArguments(
                        f"'{label}' is masked on {mask['attr']}, which a "
                        "GalaxyPopulation can't do exactly (get each "
                        "galaxy's emission on its own instead)."
                    )

    def get_spectra(self, emission_model, nthreads=1):
        """Get the spectra of every galaxy.

        Args:
            emission_model (EmissionModel):
                A per population emission model, on any grid (or grids) whose
                first two axes are its ages and metallicities.
            nthreads (int):
                The number of threads to use.

        Returns:
            Sed:
                The emission model's spectra, with one spectrum per galaxy
                (every other spectrum of the model is in stars.spectra).
        """
        self._check_model(emission_model)
        self._stars.get_spectra(emission_model, nthreads=nthreads)
        self.stars.spectra = dict(self._stars.population_spectra)
        return self.stars.spectra[emission_model.label]

    def get_lines(self, line_ids, emission_model, nthreads=1):
        """Get the emission lines of every galaxy.

        Args:
            line_ids (list):
                The ids of the lines.
            emission_model (EmissionModel):
                A per population emission model, on any grid (or grids) whose
                first two axes are its ages and metallicities.
            nthreads (int):
                The number of threads to use.

        Returns:
            LineCollection:
                The emission model's lines, with one row of lines per galaxy
                (every other model's lines are in stars.lines).
        """
        self._check_model(emission_model)
        self._stars.get_lines(line_ids, emission_model, nthreads=nthreads)
        self.stars.lines = dict(self._stars.population_lines)
        return self.stars.lines[emission_model.label]
