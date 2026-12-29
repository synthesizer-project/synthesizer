"""Shared setup for the parametric profiling scripts.

A "population" here is one parametric stellar component with its own SFZH
and morphology, e.g. a bulge, a disk or one annulus of a resolved galaxy.
The scripts compare two ways of handling them: a separate Stars object per
population (every operation loops over them) and a single Stars holding
every population (Stars.from_populations), where each operation is one call.
A "galaxy" is a bulge+disk, i.e. a single Stars combining two populations.
"""

import sys

import numpy as np
from unyt import Gyr, Msun, kpc, unyt_array

from synthesizer.parametric import SFH, Galaxy, Sersic2D, Stars, ZDist

# The population counts profiled, spanning a single component, bulge+disk
# and finely resolved annuli
NPOPS = np.array([1, 2, 5, 10, 20, 50, 100])

# The galaxy counts profiled, from a single galaxy to a large catalogue
NGALS = np.array([1, 10, 100, 1000, 10000])


def make_populations(grid, npops, seed=42):
    """Build npops parametric populations on the grid axes.

    Each population has a delayed exponential SFH, a normal metallicity
    distribution and a Sersic morphology with randomly drawn parameters.

    Args:
        grid (Grid):
            The grid whose axes define the SFZH.
        npops (int):
            The number of populations to make.
        seed (int):
            The random seed.

    Returns:
        list of Stars:
            The populations.
    """
    rng = np.random.default_rng(seed)
    pops = []
    for _ in range(npops):
        pops.append(
            Stars(
                grid.log10ages,
                grid.metallicities,
                sf_hist=SFH.DelayedExponential(
                    tau=rng.uniform(0.1, 3) * Gyr,
                    max_age=rng.uniform(0.5, 10) * Gyr,
                ),
                metal_dist=ZDist.Normal(
                    mean=rng.uniform(0.002, 0.02),
                    sigma=rng.uniform(0.001, 0.005),
                ),
                initial_mass=10 ** rng.uniform(8, 10) * Msun,
                morphology=Sersic2D(
                    r_eff=rng.uniform(0.5, 5) * kpc,
                    sersic_index=rng.uniform(1, 4),
                    x_0=0 * kpc,
                    y_0=0 * kpc,
                ),
            )
        )
    return pops


def combine_populations(pops):
    """Combine populations into a single multi population Stars.

    Args:
        pops (list of Stars):
            The populations.

    Returns:
        Stars:
            One Stars holding every population (with a PerPopulation
            morphology).
    """
    return Stars.from_populations(pops)


def make_galaxies(grid, ngals, seed=42):
    """Build ngals bulge+disk parametric galaxies on the grid axes.

    Each galaxy holds a single Stars combining two populations (see
    make_populations), each with its own Sersic morphology.

    Args:
        grid (Grid):
            The grid whose axes define the SFZHs.
        ngals (int):
            The number of galaxies to make.
        seed (int):
            The random seed.

    Returns:
        list of Galaxy:
            The galaxies.
    """
    # Draw a different seed for each galaxy so their populations differ
    rng = np.random.default_rng(seed)
    return [
        Galaxy(
            stars=combine_populations(
                make_populations(grid, 2, seed=rng.integers(2**32))
            )
        )
        for _ in range(ngals)
    ]


def get_obj_size_manual(obj, seen=None):
    """Estimate object size in bytes, handling nested containers and arrays.

    This avoids bugs in pympler.asizeof with certain numpy versions.

    Args:
        obj (object):
            The object to measure.
        seen (set of int):
            The ids of the objects already counted, so anything shared (e.g.
            a wavelength array) is only counted once. Pass the same set to
            several calls to share it between them.

    Returns:
        int:
            The size in bytes.
    """
    # Only count each object once
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))

    # Arrays are their buffers, containers and objects the sum of what they
    # hold
    size = 0
    if isinstance(obj, dict):
        for v in obj.values():
            size += get_obj_size_manual(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            size += get_obj_size_manual(v, seen)
    elif isinstance(obj, (np.ndarray, unyt_array)):
        size += obj.nbytes
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            size += get_obj_size_manual(v, seen)
    else:
        size += sys.getsizeof(obj)
    return size
