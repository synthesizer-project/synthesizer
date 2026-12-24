"""A submodule for getting the emission of many parametric galaxies at once.

Getting each galaxy's emission on its own pays the cost of running an
emission model once per galaxy, which dominates for large samples of
parametric galaxies (e.g. mock catalogues, or libraries for SED fitting).
A GalaxyPopulation instead gets the emission of every galaxy from one run of
the model.

Example usage::

    population = GalaxyPopulation(grid, [gal.stars for gal in galaxies],
                                  tau_v=tau_vs)
    model.set_per_population(True)
    spectra = population.get_spectra(model)  # one spectrum per galaxy
"""

import numpy as np
from unyt import unyt_array, yr

from synthesizer import exceptions
from synthesizer.emission_models.utils import get_linear_axis_name
from synthesizer.parametric.stars import Stars
from synthesizer.units import convert_in_place


class GalaxyPopulation:
    """The stars of many parametric galaxies, whose emission is got at once.

    Extracting spectra from a grid only depends on the mass at each of its
    (age, metallicity) points. Each galaxy's stars are therefore reduced to
    these weights, and the galaxies are held as the populations of one Stars
    with all of their mass at the grid's points, so one run of a per
    population emission model gives every galaxy's emission exactly.

    The galaxies' Stars aren't changed, and any emission model on the same
    grid can be used. Emission models masked on age or metallicity (e.g.
    with an age pivot) are refused: a mask splits the bins of a galaxy's
    star formation history that straddle it, which its weights on the grid
    no longer hold.

    Attributes:
        grid (Grid):
            The grid the galaxies' stars are mapped onto.
        weights (np.ndarray):
            The mass (Msun) of each galaxy at each (age, metallicity) point
            of the grid, with shape (ngalaxies, n_ages, n_metallicities).
        spectra (dict):
            The spectra of the last get_spectra, keyed by label, each with
            one spectrum per galaxy.
        lines (dict):
            The lines of the last get_lines, keyed by label, each with one
            row of lines per galaxy.
    """

    def __init__(self, grid, stars, **params):
        """Set up the population.

        Args:
            grid (Grid):
                The grid, whose first two axes are the ages and
                metallicities.
            stars (list of Stars):
                The parametric stars of each galaxy.
            **params (dict):
                The galaxies' emitter parameters (e.g. tau_v, fesc), each a
                single value or an array of one value per galaxy.

        Raises:
            InconsistentArguments:
                If the grid's first two axes aren't its ages and
                metallicities.
        """
        axes = list(grid._extract_axes[:2])
        if [get_linear_axis_name(axis) for axis in axes] != [
            "ages",
            "metallicities",
        ]:
            raise exceptions.InconsistentArguments(
                "A GalaxyPopulation needs a grid whose first two axes are its "
                f"ages and metallicities, got {axes}."
            )
        self.grid = grid
        self.weights = np.stack(
            [
                gal._bins_to_grid(grid, gal._bin_edges, gal._bin_masses, 2)
                for gal in stars
            ]
        )
        self.spectra = {}
        self.lines = {}

        # The galaxies as the populations of one Stars, kept between
        # get_spectra and get_lines since dust emission lines need the
        # spectra
        self._stars = self._stack(params)

    @property
    def ngalaxies(self):
        """The number of galaxies."""
        return self.weights.shape[0]

    def _stack(self, params):
        """Make a Stars with each galaxy as a population.

        Each (age, metallicity) point of the grid becomes a zero width bin,
        holding the galaxy's mass there, so extraction from the grid gives
        exactly the galaxy's weights.

        Args:
            params (dict):
                The galaxies' emitter parameters.

        Returns:
            Stars:
                The galaxies as populations.
        """
        # The linear value of every point along each axis
        points = []
        for axis in self.grid._extract_axes[:2]:
            values = np.asarray(
                self.grid._extract_axes_values[axis], dtype=np.float64
            )
            if axis.startswith("log10"):
                values = 10**values
            unit = self.grid._axes_units[get_linear_axis_name(axis)]
            if get_linear_axis_name(axis) == "ages":
                values = convert_in_place(unyt_array(values, unit), yr).ndview
            points.append(values)

        # Every point is a zero width bin with an empty finite bin between
        # each pair of points (the masses go in the even indices)
        age_edges, _ = Stars._points_to_bins(points[0], 0.0)
        metal_edges, _ = Stars._points_to_bins(points[1], 0.0)
        masses = np.zeros(
            (self.ngalaxies, age_edges.size - 1, metal_edges.size - 1)
        )
        masses[:, ::2, ::2] = self.weights

        return Stars.from_binned(
            age_edges * yr,
            metal_edges,
            masses,
            log10ages=self.grid.log10ages,
            metallicities=self.grid.metallicities,
            **params,
        )

    def _check_model(self, emission_model):
        """Check an emission model gives each galaxy's emission exactly.

        Args:
            emission_model (EmissionModel):
                The emission model.

        Raises:
            InconsistentArguments:
                If the model isn't per population, or is masked on age or
                metallicity.
        """
        if not emission_model.per_population:
            raise exceptions.InconsistentArguments(
                "A GalaxyPopulation needs a per population emission model "
                "(emission_model.set_per_population(True)), so that each "
                "galaxy gets its own emission."
            )
        for label, model in emission_model._models.items():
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
                A per population emission model on this population's grid.
            nthreads (int):
                The number of threads to use.

        Returns:
            Sed:
                The emission model's spectra, with one spectrum per galaxy
                (every other spectrum of the model is in spectra).
        """
        self._check_model(emission_model)
        self._stars.get_spectra(emission_model, nthreads=nthreads)
        self.spectra = dict(self._stars.population_spectra)
        return self.spectra[emission_model.label]

    def get_lines(self, line_ids, emission_model, nthreads=1):
        """Get the emission lines of every galaxy.

        Args:
            line_ids (list):
                The ids of the lines.
            emission_model (EmissionModel):
                A per population emission model on this population's grid.
            nthreads (int):
                The number of threads to use.

        Returns:
            LineCollection:
                The emission model's lines, with one row of lines per galaxy
                (every other model's lines are in lines).
        """
        self._check_model(emission_model)
        self._stars.get_lines(line_ids, emission_model, nthreads=nthreads)
        self.lines = dict(self._stars.population_lines)
        return self.lines[emission_model.label]
