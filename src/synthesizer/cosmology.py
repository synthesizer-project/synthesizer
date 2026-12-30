"""A module containing helper functions for cosmology calculations.

This module mainly interfaces with astropy.cosmology and provides helpful
wrappers and importantly cached functions for hot path cosmology calculations.

The module is explicitly tested against, and supports, the following
astropy cosmology models:

    - FLRW (base class)
    - FlatLambdaCDM (flat ΛCDM model)
    - wCDM (constant dark energy equation of state)
    - FlatwCDM (flat version of wCDM)
    - w0waCDM (time-varying dark energy equation of state)
    - Flatw0waCDM (flat version of w0waCDM)
    - wpwaCDM (pivot redshift parameterization)
    - FlatwpwaCDM (flat version of wpwaCDM)
    - w0wzCDM (redshift derivative parameterization)
    - Flatw0wzCDM (flat version of w0wzCDM)
"""

import inspect
import threading
from functools import lru_cache

import astropy.cosmology as cosmo_module
import numpy as np
from astropy import units as u
from unyt import Mpc, unyt_array

from synthesizer import exceptions

# NOTE: Constructing an astropy cosmology leaves reference cycles (from unit
# composition) that pin the calling frames, e.g. a whole galaxy, until the
# garbage collector runs. Cache misses therefore use the caller's cosmology,
# stored here by key, rather than reconstructing one.
_cosmologies = {}

# The most cosmologies to keep, matching the distance caches' size
_MAX_COSMOLOGIES = 1024

# The step in ln(1 + z) of the grid an array of redshifts is interpolated on.
# Measured against astropy this keeps distances within 2e-7 (relative) of
# the exact values up to z = 30, against a target of 1e-6.
_DISTANCE_GRID_STEP = 1e-3

# The interpolation grids for arrays of redshifts, one per cosmology, stored
# by cosmology key as (index of the first node, ln(1 + z) of the nodes,
# D_M / z at the nodes). Node i of every grid is at ln(1 + z) =
# i * _DISTANCE_GRID_STEP, so a grid can be extended to cover a wider range
# of redshifts without recomputing the nodes it already has.
_distance_grids = {}

# The most cosmologies to keep a grid for (a grid reaching z = 10 has about
# 2400 nodes, 40 kB)
_MAX_DISTANCE_GRIDS = 16

# The lock held while a grid is made or extended, so threads sharing a
# cosmology can't lose each other's nodes
_distance_grid_lock = threading.Lock()


def _remember_cosmology(cosmo_key, cosmo):
    """Store a cosmology so distance cache misses can use it.

    The distance caches are keyed by a hashable representation of the
    cosmology (see _get_cosmo_key), since astropy cosmologies aren't hashable.
    On a cache miss they need an actual cosmology object to compute the
    distance with. Rather than reconstructing one from the key, which leaves
    reference cycles that pin the caller's frames (see the note on
    _cosmologies), they look up the caller's own cosmology stored here.

    The store keeps at most _MAX_COSMOLOGIES entries, so it can't grow without
    bound if a run sees many distinct cosmologies. When it is full the oldest
    entry is dropped. A cache miss for a dropped cosmology falls back to
    reconstructing it, which is still correct, just without avoiding the
    reference cycles.

    Args:
        cosmo_key (tuple):
            The hashable representation of the cosmology, as used to key
            the distance caches.
        cosmo (astropy.cosmology.FLRW):
            The cosmology the key was made from.
    """
    # Keep the first cosmology stored for a key, they are all equivalent
    if cosmo_key in _cosmologies:
        return

    # Make room by dropping the oldest entry (dicts keep insertion order)
    if len(_cosmologies) >= _MAX_COSMOLOGIES:
        del _cosmologies[next(iter(_cosmologies))]

    _cosmologies[cosmo_key] = cosmo


def _get_cosmo_key(cosmo):
    """Create a hashable key for a cosmology object.

    We need this because astropy cosmology objects are not hashable by default,
    but we want to use them as keys in a cache. This function extracts the key
    parameters of the cosmology and returns them as a tuple which can be used
    as a cache key and then used to reconstruct the cosmology object.

    Args:
        cosmo (astropy.cosmology.FLRW): An instance of an astropy cosmology.

    Returns:
        tuple: A hashable tuple representing the cosmology parameters.
    """
    # Get the class name for proper reconstruction
    class_name = cosmo.__class__.__name__

    # Extract all the key parameters needed to reconstruct the cosmology
    params = {}

    # Get the valid parameters for this cosmology class from its constructor
    valid_params = set(
        inspect.signature(cosmo.__class__.__init__).parameters.keys()
    )
    valid_params.discard("self")  # Remove 'self'

    # Dynamically extract all parameters that the constructor accepts
    for param_name in valid_params:
        if hasattr(cosmo, param_name):
            value = getattr(cosmo, param_name)

            # Only include non-None values that are hashable or convertible
            if value is not None:
                # Handle astropy Quantities explicitly
                if isinstance(value, u.Quantity):
                    # Arrays must be tuples, otherwise extract values
                    if isinstance(value.value, np.ndarray):
                        params[param_name] = tuple(value.value.tolist())
                    else:
                        params[param_name] = value.value
                elif isinstance(value, (int, float, str)):
                    # Simple hashable types
                    params[param_name] = value
                else:
                    # Skip unhashable types, not needed for reconstruction
                    pass

    # Create a sorted hashable representation
    param_items = tuple(sorted(params.items()))

    return (class_name, param_items)


def _reconstruct_cosmology(cosmo_key):
    """Reconstruct a cosmology object from its key.

    Args:
        cosmo_key (tuple): A tuple containing (class_name, param_items).

    Returns:
        astropy.cosmology.FLRW: The reconstructed cosmology object.
    """
    # Unpack the key (contains everything needed to reconstruct)
    class_name, param_items = cosmo_key
    params = dict(param_items)

    # The name tells us which class to instantiate
    cosmo_class = getattr(cosmo_module, class_name)

    # Get the valid parameters for this cosmology class and filter out the self
    valid_params = set(
        inspect.signature(cosmo_class.__init__).parameters.keys()
    )
    valid_params.discard("self")  # Remove 'self'

    # What are the required parameters for this class?
    required_params = {
        name
        for name, param in inspect.signature(
            cosmo_class.__init__
        ).parameters.items()
        if param.default is param.empty and name != "self"
    }

    # Are we missing any required parameters?
    for param in required_params:
        if param not in params:
            raise ValueError(
                f"Cannot reconstruct {class_name} cosmology: we seem to be "
                f"missing required parameter '{param}'"
            )

    # Prepare parameters with proper units where needed
    kwargs = {}
    for key, value in params.items():
        # Skip parameters not valid for this cosmology class
        if key not in valid_params:
            continue

        # Add units where necessary
        if key == "H0":
            kwargs[key] = value * u.km / u.s / u.Mpc
        elif key == "Tcmb0":
            kwargs[key] = value * u.K
        elif isinstance(value, tuple):
            # Reconstruct Quantity arrays
            kwargs[key] = u.Quantity(value, u.eV)
        else:
            # All other parameters are plain floats/ints/strings
            kwargs[key] = value

    return cosmo_class(**kwargs)


@lru_cache(maxsize=_MAX_COSMOLOGIES)  # Cache up to 1000 combinations
def _cached_luminosity_distance(cosmo_key, redshift):
    """Internal cached function for luminosity distance calculation.

    Here we cache the results of luminosity distance calculations based on
    the cosmology parameters and redshift. If we haven't got a cached result
    for the given cosmology and redshift, we reconstruct the cosmology and
    compute the distance, cheap since we only need to do this once per unique
    cosmology and redshift.

    Args:
        cosmo_key (tuple): A hashable representation of the cosmology.
        redshift (float): The redshift for which to compute the distance.

    Returns:
        float: The luminosity distance value in Mpc.
    """
    cosmo = _cosmologies.get(cosmo_key)
    if cosmo is None:
        cosmo = _reconstruct_cosmology(cosmo_key)
    return cosmo.luminosity_distance(redshift).to("Mpc").value


@lru_cache(maxsize=_MAX_COSMOLOGIES)  # Cache up to 1000 combinations
def _cached_angular_diameter_distance(cosmo_key, redshift):
    """Internal cached function for angular diameter distance calculation.

    Here we cache the results of angular diameter distance calculations based
    on the cosmology parameters and redshift. If we haven't got a cached result
    for the given cosmology and redshift, we reconstruct the cosmology and
    compute the distance, cheap since we only need to do this once per unique
    cosmology and redshift.

    Args:
        cosmo_key (tuple): A hashable representation of the cosmology.
        redshift (float): The redshift for which to compute the distance.

    Returns:
        float: The angular diameter distance value in Mpc.
    """
    cosmo = _cosmologies.get(cosmo_key)
    if cosmo is None:
        cosmo = _reconstruct_cosmology(cosmo_key)
    return cosmo.angular_diameter_distance(redshift).to("Mpc").value


def _get_distance_grid(cosmo, first, last):
    """Get the distance interpolation grid covering a range of nodes.

    The grid holds D_M / z, with D_M the transverse comoving distance, at
    nodes uniform in ln(1 + z): node i is at ln(1 + z) = i *
    _DISTANCE_GRID_STEP for every cosmology and every call. One grid is kept
    per cosmology (see _distance_grids). If it already covers the nodes
    requested it is returned as it is, so repeated calls with redshifts
    inside the range already seen cost no astropy calls. Otherwise only the
    missing nodes are computed and the stored grid is replaced by the
    extended one.

    The grid returned can cover more than the range requested. Its arrays
    are shared between calls and are read-only.

    Args:
        cosmo (astropy.cosmology.FLRW): An instance of an astropy cosmology.
        first (int): The index of the lowest node needed.
        last (int): The index of the highest node needed.

    Returns:
        tuple: The ln(1 + z) of the nodes (np.ndarray of float) and D_M / z
            in Mpc at the nodes (np.ndarray of float).
    """

    def _compute_nodes(start, stop):
        """Compute the grid for the nodes from start up to stop.

        Args:
            start (int): The index of the first node to compute.
            stop (int): The index one past the last node to compute.

        Returns:
            tuple: The ln(1 + z) of the nodes (np.ndarray of float) and
                D_M / z in Mpc at the nodes (np.ndarray of float).
        """
        # Where are these nodes?
        node_x = np.arange(start, stop) * _DISTANCE_GRID_STEP
        node_z = np.expm1(node_x)

        # Compute D_M / z (astropy returns distances in Mpc), taking its
        # limit (the Hubble distance) for the node at z = 0
        node_dist = cosmo.comoving_transverse_distance(node_z).value
        nonzero = node_z != 0
        np.divide(node_dist, node_z, out=node_dist, where=nonzero)
        node_dist[~nonzero] = cosmo.hubble_distance.value

        return node_x, node_dist

    # Do we already have a grid for this cosmology? (This is the same key
    # the scalar distance caches use)
    cosmo_key = _get_cosmo_key(cosmo)
    cached = _distance_grids.get(cosmo_key)

    # If the grid we have covers the nodes requested we're done (a stored
    # grid is never modified, so this needs no lock)
    if cached is not None:
        grid_first, grid_x, grid_dist = cached
        if grid_first <= first and last <= grid_first + grid_x.size - 1:
            return grid_x, grid_dist

    # Otherwise we need to make or extend the grid. Only one thread may do
    # this at a time, or one could overwrite the nodes another just added.
    with _distance_grid_lock:
        # Get the grid again, another thread may have changed it while we
        # waited for the lock
        cached = _distance_grids.get(cosmo_key)

        if cached is None:
            # Make room by dropping the oldest grid (dicts keep insertion
            # order)
            if len(_distance_grids) >= _MAX_DISTANCE_GRIDS:
                _distance_grids.pop(next(iter(_distance_grids)), None)

            # Nothing to reuse, compute every node requested
            grid_first = first
            grid_x, grid_dist = _compute_nodes(first, last + 1)

        else:
            grid_first, grid_x, grid_dist = cached
            grid_last = grid_first + grid_x.size - 1

            # Compute only the nodes missing below and above the grid
            pieces = [(grid_x, grid_dist)]
            if first < grid_first:
                pieces.insert(0, _compute_nodes(first, grid_first))
                grid_first = first
            if last > grid_last:
                pieces.append(_compute_nodes(grid_last + 1, last + 1))

            # If another thread already added them there is nothing to do
            if len(pieces) == 1:
                return grid_x, grid_dist

            grid_x = np.concatenate([piece[0] for piece in pieces])
            grid_dist = np.concatenate([piece[1] for piece in pieces])

        # The grid is shared between calls so nothing may modify it
        grid_x.flags.writeable = False
        grid_dist.flags.writeable = False

        # Store the new grid in a single assignment, so a thread reading
        # without the lock sees either the old grid or the new one
        _distance_grids[cosmo_key] = (grid_first, grid_x, grid_dist)

    return grid_x, grid_dist


def _get_array_distance(cosmo, redshift, luminosity):
    """Compute the distance to each of an array of redshifts.

    The scalar distance caches are keyed on a single redshift, so an array
    is handled here instead. Astropy integrates each redshift separately for
    a cosmology with radiation or massive neutrinos, costing 10-20
    microseconds per redshift, so calling it on one redshift per particle is
    too slow. Instead the transverse comoving distance, D_M, is interpolated
    linearly on a grid of redshifts which is cached for each cosmology (see
    _get_distance_grid).

    What is interpolated is D_M / z against ln(1 + z). Unlike D_M itself this
    varies slowly and stays finite as z tends to 0 (where it tends to the
    Hubble distance), so the relative error does not grow at low redshift.
    With a step of _DISTANCE_GRID_STEP the result is within 1e-6 (relative)
    of astropy's.

    If the array holds no more redshifts than the grid needs nodes to span
    them, astropy is called on the redshifts themselves, which is exact and
    is cheaper than building those nodes.

    Args:
        cosmo (astropy.cosmology.FLRW): An instance of an astropy cosmology.
        redshift (array-like, float): The redshifts for which to compute
            the distance, of any shape.
        luminosity (bool): If True the luminosity distance, D_M (1 + z), is
            returned, otherwise the angular diameter distance,
            D_M / (1 + z).

    Returns:
        unyt_array: The distances in Mpc, with the shape of redshift.
    """
    # Get the redshifts as a double precision array (not a copy if they
    # already are one)
    z = np.asarray(redshift, dtype=np.float64)

    # Which grid nodes span these redshifts? The range is snapped outwards
    # to whole nodes
    lo, hi = (np.log1p(z.min()), np.log1p(z.max())) if z.size else (0.0, 0.0)
    first = int(np.floor(lo / _DISTANCE_GRID_STEP))
    last = int(np.ceil(hi / _DISTANCE_GRID_STEP))

    # With fewer redshifts than nodes the grid would be the more expensive
    # route, so compute the distances directly
    if z.size <= last - first + 1:
        # Astropy returns distances in Mpc
        dist = cosmo.comoving_transverse_distance(z).value
        scratch = z + 1.0

    else:
        # Get the grid of D_M / z (cached, and never to be modified)
        grid_x, grid_dist = _get_distance_grid(cosmo, first, last)

        # Interpolate D_M / z at each redshift and convert it back to D_M
        scratch = np.log1p(z)
        dist = np.interp(scratch, grid_x, grid_dist)
        dist *= z

        # Reuse the scratch array for 1 + z
        np.add(z, 1.0, out=scratch)

    # Convert the transverse comoving distance to the requested distance
    if luminosity:
        dist *= scratch
    else:
        dist /= scratch

    return unyt_array(dist, "Mpc")


def get_luminosity_distance(cosmo, redshift):
    """Get the luminosity distance for a given redshift and cosmology.

    This function is cached to improve performance on repeated calls with
    the same parameters, i.e. the lru_cache will return the previously
    computed value if the same redshift is requested again with the same
    cosmology.

    Args:
        cosmo (astropy.cosmology.FLRW): An instance of an astropy cosmology.
        redshift (float/array-like, float): The redshift for which to
            compute the luminosity distance. An array of redshifts does not
            use the cache: its distances are interpolated on a grid of
            redshifts (kept for each cosmology) and agree with the scalar
            results to a relative tolerance of 1e-6.

    Returns:
        unyt_quantity/unyt_array: The luminosity distance in Mpc, with the
            shape of redshift.

    Raises:
        InconsistentArguments: If no cosmology is passed.
    """
    if cosmo is None:
        raise exceptions.InconsistentArguments(
            "Cosmology object cannot be None"
        )

    # An array of redshifts can't use the cache, it has its own calculation
    if np.ndim(redshift) != 0:
        return _get_array_distance(cosmo, redshift, luminosity=True)

    cosmo_key = _get_cosmo_key(cosmo)
    _remember_cosmology(cosmo_key, cosmo)
    result_value = _cached_luminosity_distance(cosmo_key, redshift)
    return result_value * Mpc


def get_angular_diameter_distance(cosmo, redshift):
    """Get the angular diameter distance for a given redshift and cosmology.

    This function is cached to improve performance on repeated calls with
    the same parameters, i.e. the lru_cache will return the previously
    computed value if the same redshift is requested again with the same
    cosmology.

    Args:
        cosmo (astropy.cosmology.FLRW): An instance of an astropy cosmology.
        redshift (float/array-like, float): The redshift for which to
            compute the angular diameter distance. An array of redshifts does
            not use the cache: its distances are interpolated on a grid of
            redshifts (kept for each cosmology) and agree with the scalar
            results to a relative tolerance of 1e-6.

    Returns:
        unyt_quantity/unyt_array: The angular diameter distance in Mpc, with
            the shape of redshift.
    """
    # An array of redshifts can't use the cache, it has its own calculation
    if np.ndim(redshift) != 0:
        return _get_array_distance(cosmo, redshift, luminosity=False)

    cosmo_key = _get_cosmo_key(cosmo)
    _remember_cosmology(cosmo_key, cosmo)
    result_value = _cached_angular_diameter_distance(cosmo_key, redshift)
    return result_value * Mpc
