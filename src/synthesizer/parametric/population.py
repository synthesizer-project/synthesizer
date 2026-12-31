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
    population.stars.spectra  # every stellar spectrum, by label
    population.black_holes.spectra  # those of the galaxies' black holes
    population.spectra  # and those of the galaxies as a whole
"""

from contextlib import contextmanager
from inspect import getattr_static

import numpy as np
from unyt import Msun, deg, unyt_array, yr

from synthesizer import exceptions
from synthesizer.emission_models.model_queue import ModelQueue
from synthesizer.emission_models.utils import get_linear_axis_name
from synthesizer.parametric.blackholes import BlackHole
from synthesizer.parametric.galaxy import Galaxy
from synthesizer.parametric.stars import Stars
from synthesizer.particle.blackholes import BlackHoles
from synthesizer.synth_warnings import warn
from synthesizer.units import Quantity, convert_in_place
from synthesizer.utils import depluralize, pluralize

# Attributes of a galaxy or its components that aren't emitter parameters
# (they describe the object, or only some have them depending on how they
# were made)
_NOT_PARAMETERS = (
    "sfzh_normalisation",
    "stellar_fraction",
    "component_type",
    "galaxy_type",
    "name",
    "centre",
    "morphology",
    "nparticles",
    "nbh",
    "stars",
    "gas",
    "black_holes",
)


def _get_parameter_names(obj):
    """Get the names of everything set on an object that may be a parameter.

    Args:
        obj (Stars/BlackHole/BlackHoles/Galaxy):
            The object.

    Returns:
        list of str:
            The names, leaving out containers (e.g. of spectra), private
            attributes and log10 values cached by an earlier emission model.
    """
    names = []
    for name, value in vars(obj).items():
        # A Quantity is stored under its private name
        if name.startswith("_"):
            name = name[1:]
            if not isinstance(getattr_static(type(obj), name, None), Quantity):
                continue
        if isinstance(value, dict) or name in _NOT_PARAMETERS:
            continue

        # Looking up a log10 parameter attaches it next to the linear value,
        # so only the objects that have been used have it
        if name.startswith("log10"):
            linear = name[5:]
            if any(
                getattr(obj, alias, None) is not None
                for alias in (linear, depluralize(linear), pluralize(linear))
            ):
                continue
        names.append(name)
    return names


def _combine_parameter(name, objs, what):
    """Combine the values of a parameter into one per galaxy.

    Args:
        name (str):
            The name of the parameter.
        objs (list of Stars/BlackHole/Galaxy):
            The object holding the parameter for each galaxy.
        what (str):
            What the objects are, for any messages.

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
    values = [getattr(obj, name, None) for obj in objs]

    # Every galaxy needs a value, unless none have one
    missing = [i for i, value in enumerate(values) if value is None]
    if len(missing) == len(values):
        return None
    if missing:
        raise exceptions.InconsistentArguments(
            f"Only some of the {what} have {name} (galaxy {missing[0]} "
            "doesn't). Set it on all of them"
            + (
                f", or pass {name} to the GalaxyPopulation."
                if isinstance(objs[0], Stars)
                else "."
            )
        )

    # A galaxy's own populations are summed on the grid, so they can't
    # have their own values
    for i, (obj, value) in enumerate(zip(objs, values)):
        npop = getattr(obj, "npop", 1)
        if npop > 1 and np.size(value) == npop:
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
            f"Only some of the {what} give {name} with units."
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

    def _attach_params(self, params):
        """Attach the parameters of the galaxies' stars.

        Args:
            params (dict):
                Any parameters to use in place of the galaxies' own.

        Raises:
            InconsistentArguments:
                If the galaxies' parameters can't be combined (see
                _combine_parameter).
        """
        # A parameter is anything passed to a Stars or attached to it since
        # (which we can tell apart from what every Stars has by comparing to
        # one without any parameters). The points of an axis a Stars is
        # distributed along are attributes too, but aren't parameters.
        standard = set(vars(self))
        galaxy_stars = [stars for stars, _, _ in self._galaxy_bins]
        names = {}
        for stars in galaxy_stars:
            attached = [
                name
                for name in _get_parameter_names(stars)
                if name not in standard and f"_{name}" not in standard
            ]
            for name in (*sorted(stars._parameter_names), *attached):
                if name not in (*params, *stars.bin_axes, *_NOT_PARAMETERS):
                    names[name] = None

        # Attach the galaxies' values, leaving out any that aren't set
        for name in names:
            value = _combine_parameter(name, galaxy_stars, "galaxies' stars")
            if value is not None:
                setattr(self, name, value)

        # The masses every Stars has are otherwise those of all the galaxies
        # together, which would be wrong for a parameter worked out from them
        for name in ("initial_mass", "surviving_mass"):
            value = None
            if all(getattr(st, name) is not None for st in galaxy_stars):
                value = _combine_parameter(
                    name, galaxy_stars, "galaxies' stars"
                )
            setattr(self, name, value)

        # Anything given to the population takes priority
        for name, value in params.items():
            setattr(self, name, value)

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


class _GalaxyBlackHoles(BlackHoles):
    """The black holes of many galaxies, one particle per galaxy.

    Everything on a galaxy's black hole is copied as it is, including what
    was derived when it was made. Deriving it again could change it (the
    random transmission fractions, or anything since set by hand).
    """

    @classmethod
    def _from_galaxies(cls, galaxies):
        """Make the black holes of a set of galaxies.

        Args:
            galaxies (list of Galaxy):
                The galaxies, which must all have a black hole.

        Returns:
            _GalaxyBlackHoles:
                The galaxies' black holes.

        Raises:
            InconsistentArguments:
                If the black holes' parameters can't be combined (see
                _combine_parameter).
        """
        # Make placeholder black holes, note which attributes have a value
        # for each of them, then clear them all so none can be left over
        ngal = len(galaxies)
        ones = np.ones(ngal)
        bhs = cls(
            masses=ones * Msun,
            accretion_rates=ones * Msun / yr,
            epsilons=ones,
            inclinations=ones * deg,
            spins=ones,
            metallicities=ones,
        )
        names = _get_parameter_names(bhs)
        arrays = {name for name in names if np.ndim(getattr(bhs, name)) == 1}
        for name in names:
            setattr(bhs, name, None)

        # Attach the galaxies' values
        singles = [gal.black_holes for gal in galaxies]
        for name in dict.fromkeys(
            name for bh in singles for name in _get_parameter_names(bh)
        ):
            value = _combine_parameter(name, singles, "galaxies' black holes")
            if value is not None and name in arrays and np.ndim(value) == 0:
                value = value * ones
            setattr(bhs, name, value)

        # Point the plural names at the same values
        for singular, plural in (
            *cls._plural_names,
            ("blue_bump_temperature", "blue_bump_temperatures"),
        ):
            value = getattr(bhs, singular, None)
            if value is None:
                value = getattr(bhs, plural, None)
            setattr(bhs, singular, value)
            setattr(bhs, plural, value)
        return bhs


class _GalaxyRows(Galaxy):
    """The emitter of galaxy level emission, with one row per galaxy.

    This has the parameters of the galaxies themselves (e.g. a tau_v set on
    each Galaxy). It doesn't have their components, since anything a Galaxy
    works out from those would be for all the galaxies together.
    """

    @classmethod
    def _from_galaxies(cls, galaxies):
        """Make the emitter for a set of galaxies.

        Args:
            galaxies (list of Galaxy):
                The galaxies.

        Returns:
            _GalaxyRows:
                The emitter.
        """
        rows = cls()
        rows.npop = len(galaxies)
        rows.nparticles = len(galaxies)
        rows.particle_spectra = {}
        rows.particle_lines = {}

        # Anything can be attached to a Galaxy (e.g. its properties in a
        # catalogue), so what can't be combined is only left out. A model
        # that needs it will say it's missing.
        for name in dict.fromkeys(
            name for gal in galaxies for name in _get_parameter_names(gal)
        ):
            try:
                value = _combine_parameter(name, galaxies, "galaxies")
            except exceptions.InconsistentArguments as e:
                warn(f"{e} The GalaxyPopulation won't have it.")
                continue
            if value is not None:
                setattr(rows, name, value)
        return rows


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
    has its own star formation and metallicity history, its own black hole,
    and its own emitter parameters (e.g. tau_v, fesc).

    The emission model can be for the galaxies' stars, their black holes, or
    the galaxies as a whole (e.g. dust emission powered by both). A model can
    only use a component that every galaxy has.

    The grids are those of the emission model, so the same population can be
    used with models on different grids, or with one model that uses several.
    Whatever is computed for the stars on a grid is kept, and reused whenever
    a model uses that grid again.

    Stellar emission models masked on age or metallicity (e.g. with an age
    pivot) are refused: a mask splits the bins of a galaxy's star formation
    history that straddle it, which its weights on the grid no longer hold.

    The galaxies aren't changed, and are used as they are when the population
    is made: later changes to them don't reach the population.

    The emission is laid out as on a Galaxy, but with one row per galaxy. A
    model adds to the spectra and lines, and replaces any with the same label.

    Attributes:
        galaxies (list of Galaxy):
            The galaxies.
        stars (ComponentEmission):
            The emission of the galaxies' stars (None unless every galaxy has
            stars).
        black_holes (ComponentEmission):
            The emission of the galaxies' black holes (None unless every
            galaxy has one).
        spectra (dict):
            The spectra of the galaxies as a whole, keyed by label, each with
            one spectrum per galaxy.
        lines (dict):
            The lines of the galaxies as a whole, keyed by label, each with
            one row of lines per galaxy.
    """

    def __init__(self, galaxies, **params):
        """Set up the population.

        Args:
            galaxies (list of Galaxy):
                The parametric galaxies, each with stars, a black hole or
                both. The parameters of each galaxy and its components (e.g.
                tau_v, fesc) are used just as they are for a galaxy on its
                own.
            **params (dict):
                Any emitter parameters to use in place of those on the
                galaxies' stars, each a single value or an array of one value
                per galaxy. (Those of the black holes and of the galaxies
                themselves can only be set on them)

        Raises:
            InconsistentArguments:
                If there are no galaxies, any isn't a parametric Galaxy with
                stars or a black hole, or the parameters of their components
                can't be combined (see _combine_parameter).
        """
        # Ensure we have parametric galaxies with something to emit
        self.galaxies = list(galaxies)
        if len(self.galaxies) == 0:
            raise exceptions.InconsistentArguments(
                "A GalaxyPopulation needs at least one galaxy."
            )
        for i, gal in enumerate(self.galaxies):
            if not isinstance(gal, Galaxy):
                raise exceptions.InconsistentArguments(
                    "A GalaxyPopulation needs parametric Galaxy objects "
                    f"(galaxy {i} is a {type(gal).__name__})."
                )
            if gal.stars is None and gal.black_holes is None:
                raise exceptions.InconsistentArguments(
                    f"Galaxy {i} has neither stars nor a black hole."
                )
            if not isinstance(gal.black_holes, (BlackHole, type(None))):
                raise exceptions.InconsistentArguments(
                    "A GalaxyPopulation needs galaxies with a parametric "
                    f"BlackHole (galaxy {i} has a "
                    f"{type(gal.black_holes).__name__})."
                )

        # The emission, laid out as on a Galaxy
        self.stars = None
        self.black_holes = None
        self.spectra = {}
        self.lines = {}

        # The emitters holding every galaxy, for the components they all
        # have. These are kept since they hold the weights on each grid, and
        # the emission later models may need (e.g. dust emission lines need
        # the spectra). They aren't public since their own spectra are summed
        # over the galaxies.
        self._emitters = {"galaxy": _GalaxyRows._from_galaxies(self.galaxies)}
        if all(gal.stars is not None for gal in self.galaxies):
            stars = _GalaxyStars._from_galaxies(self.galaxies)
            stars._attach_params(params)
            self._emitters["stellar"] = stars
            self.stars = ComponentEmission()
        elif params:
            raise exceptions.InconsistentArguments(
                f"Can't set {', '.join(params)} on the galaxies' stars, not "
                "every galaxy has stars."
            )
        if all(gal.black_holes is not None for gal in self.galaxies):
            self._emitters["blackhole"] = _GalaxyBlackHoles._from_galaxies(
                self.galaxies
            )
            self.black_holes = ComponentEmission()

    @property
    def ngalaxies(self):
        """The number of galaxies."""
        return len(self.galaxies)

    def _check_model(self, emission_model):
        """Check an emission model gives each galaxy's emission exactly.

        Args:
            emission_model (EmissionModel):
                The emission model.

        Raises:
            InconsistentArguments:
                If the model isn't per population, needs a component not
                every galaxy has, or masks the stars on age or metallicity.
        """
        # Galaxy level models are never per population themselves, we take
        # care of those (see _galaxy_models_per_population)
        for label, model in emission_model._models.items():
            if model.emitter != "galaxy" and not model.per_population:
                raise exceptions.InconsistentArguments(
                    "A GalaxyPopulation needs a per population emission "
                    "model (emission_model.set_per_population(True)), so "
                    f"that each galaxy gets its own emission ('{label}' "
                    "isn't)."
                )
            if model.emitter != "stellar":
                continue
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

        # Only the models that will be run need their emitter
        for label, model in ModelQueue(emission_model).models.items():
            if model.emitter not in self._emitters:
                raise exceptions.InconsistentArguments(
                    f"'{label}' has a {model.emitter} emitter, which not "
                    "every galaxy in the GalaxyPopulation has."
                )

    @staticmethod
    @contextmanager
    def _galaxy_models_per_population(emission_model):
        """Make galaxy level models give one row per galaxy for one run.

        An EmissionModel can't have per population galaxy level models, since
        a Galaxy is a single object. Here every row is a galaxy, so they work
        as those of any other emitter do. The models are put back as they
        were afterwards, so they can still be used with a Galaxy.

        Args:
            emission_model (EmissionModel):
                The emission model.
        """
        models = [
            model
            for model in emission_model._models.values()
            if model.emitter == "galaxy"
        ]
        try:
            for model in models:
                model._per_particle = True
            yield
        finally:
            for model in models:
                model._per_particle = False

    def _store_emission(self, emission_model, kind, summed, rows):
        """Store the emission from a run of an emission model.

        Args:
            emission_model (EmissionModel):
                The emission model.
            kind (str):
                The type of emission, "spectra" or "lines".
            summed (dict):
                The emission summed over the galaxies, by label.
            rows (dict):
                The emission of each galaxy, by label.

        Returns:
            Sed/LineCollection:
                The emission of the emission model itself.
        """
        public = {
            "galaxy": self,
            "stellar": self.stars,
            "blackhole": self.black_holes,
        }
        for label, model in emission_model._models.items():
            if label not in rows:
                continue

            # Models reusing existing emission look for it on the emitter
            emitter = self._emitters[model.emitter]
            getattr(emitter, kind)[label] = summed[label]
            getattr(emitter, f"particle_{kind}")[label] = rows[label]
            getattr(public[model.emitter], kind)[label] = rows[label]
        return rows[emission_model.label]

    def get_spectra(self, emission_model, nthreads=1):
        """Get the spectra of every galaxy.

        Args:
            emission_model (EmissionModel):
                A per population emission model. Any grids stellar emission
                is extracted from must have age and metallicity as their
                first two axes.
            nthreads (int):
                The number of threads to use.

        Returns:
            Sed:
                The emission model's spectra, with one spectrum per galaxy.
                Every spectrum of the model is also stored, on stars,
                black_holes or the population itself (for galaxy level
                spectra).
        """
        self._check_model(emission_model)
        with self._galaxy_models_per_population(emission_model):
            summed, rows = emission_model._get_spectra(
                emitters=self._emitters, nthreads=nthreads
            )
        return self._store_emission(emission_model, "spectra", summed, rows)

    def get_lines(self, line_ids, emission_model, nthreads=1):
        """Get the emission lines of every galaxy.

        Args:
            line_ids (list):
                The ids of the lines.
            emission_model (EmissionModel):
                A per population emission model. Any grids stellar emission
                is extracted from must have age and metallicity as their
                first two axes.
            nthreads (int):
                The number of threads to use.

        Returns:
            LineCollection:
                The emission model's lines, with one row of lines per galaxy.
                All of the model's lines are also stored, on stars,
                black_holes or the population itself (for galaxy level
                lines).
        """
        self._check_model(emission_model)
        with self._galaxy_models_per_population(emission_model):
            summed, rows = emission_model._get_lines(
                line_ids=line_ids, emitters=self._emitters, nthreads=nthreads
            )
        return self._store_emission(emission_model, "lines", summed, rows)
