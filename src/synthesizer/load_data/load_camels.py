"""A submodule for loading CAMELS data into the synthesizer.

Example usage::

    # Load CAMELS-IllustrisTNG data
    galaxies = load_CAMELS_IllustrisTNG(
        _dir="path/to/data",
        snap_name="snap_033.hdf5",
        group_name="fof_subhalo_tab_033.hdf5",
        group_dir="path/to/group",
        verbose=True,
        dtm=0.3,
        physical=True,
        age_lookup=True,
        age_lookup_delta_a=1e-4,
    )
"""

from functools import partial

import h5py
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from unyt import Mpc, Msun, kpc, yr

from synthesizer.exceptions import UnmetDependency
from synthesizer.load_data.utils import (
    age_lookup_table,
    get_begin_end_pointers,
    get_subfind_particle_indices,
    lookup_age,
)
from synthesizer.synth_warnings import warn

from ..particle.galaxy import Galaxy


def _read_part_ids(hf, ptype):
    """Read the IDs of the snapshot particles of a type, if they are stored.

    Args:
        hf (h5py.File):
            The open snapshot file.
        ptype (int):
            The particle type.

    Returns:
        part_ids (np.ndarray of int):
            IDs of the snapshot particles of this type, or None if the
            snapshot doesn't store them.
    """
    # Not every snapshot keeps the IDs (without them we have to assume the
    # snapshot is group ordered)
    if "ParticleIDs" not in hf[f"PartType{ptype}"]:
        return None
    return hf[f"PartType{ptype}/ParticleIDs"][:]


def _subfind_members(group_file, ptype, part_ids, group_ordered=False):
    """Find the snapshot indices of the particles bound to each subhalo.

    Args:
        group_file (string):
            Path to the Subfind catalogue.
        ptype (int):
            The particle type.
        part_ids (np.ndarray of int):
            IDs of the snapshot particles of this type, or None if the
            snapshot doesn't store them.
        group_ordered (bool):
            Is the snapshot known to be group ordered (e.g. IllustrisTNG)?
            If so there's no need to warn when we can't match on IDs.

    Returns:
        indices (np.ndarray of int or slice):
            Snapshot indices of the bound particles, in subhalo order.
    """
    with h5py.File(group_file, "r") as hf:
        # Do we have the group information? If not (e.g. a catalogue cut
        # down to just the subhaloes) all we can do is assume the snapshot
        # holds the subhalo particles one after another
        if "Group" not in hf:
            warn(
                "The Subfind catalogue has no group information, so the "
                "subhalo particles are assumed to be the first ones in the "
                "snapshot, one subhalo after another. Are you sure the "
                "snapshot is ordered like this?"
            )
            return slice(0, int(hf["Subhalo/SubhaloLenType"][:, ptype].sum()))

        # We can only match on IDs if both the catalogue and the snapshot
        # have them, otherwise the snapshot is assumed to be group ordered
        has_ids = part_ids is not None and "IDs" in hf and "ID" in hf["IDs"]

        # Without the IDs we can't check the ordering, so let the user know
        # what we are assuming (unless we know the snapshot is group ordered)
        if not has_ids and not group_ordered:
            warn(
                "Particle IDs are missing from the snapshot or the Subfind "
                "catalogue, so the snapshot is assumed to be group ordered. "
                "If it isn't (e.g. CAMELS Simba or Astrid) the subhaloes "
                "will be given the wrong particles."
            )
        return get_subfind_particle_indices(
            hf["Subhalo/SubhaloLenType"][:],
            hf["Group/GroupLenType"][:],
            hf["Subhalo/SubhaloGrNr"][:],
            hf["Group/GroupFirstSub"][:],
            ptype,
            ids=hf["IDs/ID"][:] if has_ids else None,
            part_ids=part_ids,
        )


def _load_CAMELS(
    lens,
    imasses,
    ages,
    metallicities,
    s_oxygen,
    s_hydrogen,
    coods,
    masses,
    g_coods,
    g_masses,
    g_metallicities,
    g_hsml,
    star_forming,
    redshift,
    centre,
    s_hsml=None,
    dtm=0.3,
    dtype=np.float64,
):
    """Load CAMELS galaxies into a galaxy object.

    Arbitrary back end for different CAMELS simulation suites

    Args:
        lens (np.ndarray of int):
            subhalo particle length array
        imasses (np.ndarray of float):
            initial masses particle array
        ages (np.ndarray of float):
            particle ages array
        metallicities (array):
            particle summed metallicities array
        s_oxygen (array):
            particle oxygen abundance array
        s_hydrogen (array):
            particle hydrogen abundance array
        s_hsml (array):
            star particle smoothing lengths array, comoving
        coods (array):
            particle coordinates array, comoving
        masses (array):
            current mass particle array
        g_coods (array):
            gas particle coordinates array, comoving
        g_masses (array):
            gas particle masses array
        g_metallicities (array):
            gas particle overall metallicities array
        g_hsml (array):
            gas particle smoothing lengths array, comoving
        star_forming (array):
            boolean array flagging star forming gas particles
        redshift (float):
            Galaxies redshift
        centre (array):
            Coordinates of the galaxies centre. Can be defined
            as required (e.g. can be centre of mass)
        dtm (float):
            dust-to-metals ratio to apply to all particles
        dtype (type):
            The numpy dtype to cast arrays to after unit
            multiplication. Needed because unyt unit multiplication
            (e.g. ``* Msun``) can promote lower-precision dtypes.

    Returns:
        galaxies (object):
            `ParticleGalaxy` object containing specified
            stars and gas objects
    """
    begin, end = get_begin_end_pointers(lens[:, 4])
    galaxies = [None] * len(begin)
    for i, (b, e) in enumerate(zip(begin, end)):
        galaxies[i] = Galaxy()
        galaxies[i].redshift = redshift
        galaxies[i].centre = centre[i] * kpc

        if s_hsml is None:
            smoothing_lengths = s_hsml
        else:
            smoothing_lengths = (s_hsml[b:e] * kpc).astype(dtype)

        galaxies[i].load_stars(
            initial_masses=(imasses[b:e] * Msun)
            .in_base("galactic")
            .astype(dtype),
            ages=(ages[b:e] * yr).astype(dtype),
            metallicities=metallicities[b:e].astype(dtype),
            s_oxygen=s_oxygen[b:e].astype(dtype),
            s_hydrogen=s_hydrogen[b:e].astype(dtype),
            coordinates=(coods[b:e, :] * kpc).astype(dtype),
            current_masses=(masses[b:e] * Msun)
            .in_base("galactic")
            .astype(dtype),
            smoothing_lengths=smoothing_lengths,
        )

    begin, end = get_begin_end_pointers(lens[:, 0])
    for i, (b, e) in enumerate(zip(begin, end)):
        galaxies[i].load_gas(
            coordinates=(g_coods[b:e] * kpc).astype(dtype),
            masses=(g_masses[b:e] * Msun).in_base("galactic").astype(dtype),
            metallicities=g_metallicities[b:e].astype(dtype),
            star_forming=star_forming[b:e],
            smoothing_lengths=(g_hsml[b:e] * kpc).astype(dtype),
            dust_to_metal_ratio=dtm,
        )

    return galaxies


def load_CAMELS_IllustrisTNG(
    _dir=".",
    snap_name="snap_033.hdf5",
    group_name="fof_subhalo_tab_033.hdf5",
    group_dir=None,
    verbose=False,
    dtm=0.3,
    physical=True,
    age_lookup=True,
    age_lookup_delta_a=1e-4,
    dtype=np.float64,
    **kwargs,
):
    """Load CAMELS-IllustrisTNG galaxies.

    Args:
        dir (string):
            data location
        snap_name (string):
            snapshot filename
        group_name (string):
            subfind / FOF filename
        group_dir (string):
            optional argument specifying lcoation of fof file
            if different to snapshot
        verbose (bool):
            verbosity flag
        dtm (float):
            dust-to-metals ratio to apply to all gas particles
        physical (bool):
            Should the lengths (coordinates, smoothing lengths and
            centres) be converted from comoving to physical? The factor of
            h is always removed, so they come out in comoving kpc when
            this is False.
        age_lookup (bool):
            Create a lookup table for ages
        age_lookup_delta_a (float):
            Scale factor resolution of the age lookup
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.
        **kwargs (dict):
            Additional keyword arguments to pass to the
            `_load_CAMELS` function.

    Returns:
        galaxies (object):
            `ParticleGalaxy` object containing star and gas particle
    """
    with h5py.File(f"{_dir}/{snap_name}", "r") as hf:
        scale_factor = hf["Header"].attrs["Time"]
        redshift = 1.0 / scale_factor - 1
        h = hf["Header"].attrs["HubbleParam"]
        Om0 = hf["Header"].attrs["Omega0"]

        star_ids = _read_part_ids(hf, 4)
        form_time = hf["PartType4/GFM_StellarFormationTime"][:]
        coods = hf["PartType4/Coordinates"][:]  # kpc (comoving)
        masses = hf["PartType4/Masses"][:]
        imasses = hf["PartType4/GFM_InitialMass"][:]
        _metals = hf["PartType4/GFM_Metals"][:]
        metallicity = hf["PartType4/GFM_Metallicity"][:]
        hsml = hf["PartType4/SubfindHsml"][:]

        gas_ids = _read_part_ids(hf, 0)
        g_sfr = hf["PartType0/StarFormationRate"][:]
        g_masses = hf["PartType0/Masses"][:]
        g_metals = hf["PartType0/GFM_Metallicity"][:]
        g_coods = hf["PartType0/Coordinates"][:]  # kpc (physical)
        g_hsml = hf["PartType0/SubfindHsml"][:]

    if group_dir:
        _dir = group_dir  # replace if symlinks for fof files are broken
    with h5py.File(f"{_dir}/{group_name}", "r") as hf:
        lens = hf["Subhalo/SubhaloLenType"][:]
        pos = hf["Subhalo/SubhaloPos"][:]  # kpc (comoving)

    # Keep only the particles bound to subhaloes, in subhalo order (the
    # IllustrisTNG snapshots are group ordered so don't need the IDs)
    s_idx = _subfind_members(
        f"{_dir}/{group_name}", 4, star_ids, group_ordered=True
    )
    g_idx = _subfind_members(
        f"{_dir}/{group_name}", 0, gas_ids, group_ordered=True
    )
    form_time, coods, masses, imasses = (
        a[s_idx] for a in (form_time, coods, masses, imasses)
    )
    _metals, metallicity, hsml = (
        a[s_idx] for a in (_metals, metallicity, hsml)
    )
    g_sfr, g_masses, g_metals, g_coods, g_hsml = (
        a[g_idx] for a in (g_sfr, g_masses, g_metals, g_coods, g_hsml)
    )

    """
    remove wind particles
    """
    mask = form_time <= 0.0  # mask for wind particles

    if verbose:
        print("Wind particles:", np.sum(mask))

    # reduce the length of the subhaloes containing wind particles
    subhalo = np.repeat(np.arange(len(lens)), lens[:, 4])
    lens[:, 4] = np.bincount(subhalo[~mask], minlength=len(lens))

    # filter particle arrays
    imasses = imasses[~mask]
    form_time = form_time[~mask]
    coods = coods[~mask]
    metallicity = metallicity[~mask]
    masses = masses[~mask]
    _metals = _metals[~mask]
    hsml = hsml[~mask]

    masses = (masses * 1e10) / h
    g_masses = (g_masses * 1e10) / h
    imasses = (imasses * 1e10) / h

    star_forming = g_sfr > 0.0

    s_oxygen = _metals[:, 4]
    s_hydrogen = 1.0 - np.sum(_metals[:, 1:], axis=1)

    # Convert the lengths from comoving kpc/h to kpc (the h always comes
    # out, the scale factor only goes in if we want physical lengths)
    length_conv = scale_factor / h if physical else 1.0 / h
    coods *= length_conv
    g_coods *= length_conv
    hsml *= length_conv
    g_hsml *= length_conv
    pos *= length_conv

    # convert formation times to ages
    cosmo = FlatLambdaCDM(H0=h * 100, Om0=Om0)
    universe_age = cosmo.age(redshift)

    # Are we creating a lookup table for ages?
    if age_lookup:
        # Create the lookup grid
        scale_factors, ages = age_lookup_table(
            cosmo,
            redshift=redshift,
            delta_a=age_lookup_delta_a,
            low_lim=1e-4,
        )

        # Look up the ages for the particles
        _ages = lookup_age(form_time, scale_factors, ages)
    else:
        # Calculate ages of these explicitly using astropy
        _ages = cosmo.age(1.0 / form_time - 1)

    # Calculate ages at snapshot redshift
    ages = (universe_age - _ages).to("yr").value

    # Cast all particle arrays to a common (user-controlled) dtype to avoid
    # mixed-precision errors in downstream kernels.
    masses = masses.astype(dtype, copy=False)
    imasses = imasses.astype(dtype, copy=False)
    ages = ages.astype(dtype, copy=False)
    metallicity = metallicity.astype(dtype, copy=False)
    s_oxygen = s_oxygen.astype(dtype, copy=False)
    s_hydrogen = s_hydrogen.astype(dtype, copy=False)
    coods = coods.astype(dtype, copy=False)
    hsml = hsml.astype(dtype, copy=False)
    g_masses = g_masses.astype(dtype, copy=False)
    g_metals = g_metals.astype(dtype, copy=False)
    g_coods = g_coods.astype(dtype, copy=False)
    g_hsml = g_hsml.astype(dtype, copy=False)

    return _load_CAMELS(
        lens=lens,
        imasses=imasses,
        ages=ages,
        metallicities=metallicity,
        s_oxygen=s_oxygen,
        s_hydrogen=s_hydrogen,
        s_hsml=hsml,
        coods=coods,
        masses=masses,
        g_coods=g_coods,
        g_masses=g_masses,
        g_metallicities=g_metals,
        g_hsml=g_hsml,
        star_forming=star_forming,
        redshift=redshift,
        centre=pos,
        dtm=dtm,
        dtype=dtype,
    )


def load_CAMELS_Astrid(
    _dir=".",
    snap_name="snap_090.hdf5",
    group_name="fof_subhalo_tab_090.hdf5",
    group_dir=None,
    dtm=0.3,
    physical=True,
    age_lookup=True,
    age_lookup_delta_a=1e-4,
    dtype=np.float64,
    **kwargs,
):
    """Load CAMELS-Astrid galaxies.

    Args:
        dir (string):
            data location
        snap_name (string):
            snapshot filename
        group_name (string):
            subfind / FOF filename
        group_dir (string):
            optional argument specifying lcoation of fof file
            if different to snapshot
        dtm (float):
            dust to metals ratio for all gas particles
        physical (bool):
            Should the lengths (coordinates, smoothing lengths and
            centres) be converted from comoving to physical? The factor of
            h is always removed, so they come out in comoving kpc when
            this is False.
        age_lookup (bool):
            Create a lookup table for ages
        age_lookup_delta_a (float):
            Scale factor resolution of the age lookup
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.
        **kwargs (dict):
            Additional keyword arguments to pass to the
            `_load_CAMELS` function.

    Returns:
        galaxies (object):
            `ParticleGalaxy` object containing star and gas particle
    """
    with h5py.File(f"{_dir}/{snap_name}", "r") as hf:
        redshift = hf["Header"].attrs["Redshift"].astype(np.float32)[0]
        scale_factor = hf["Header"].attrs["Time"].astype(np.float32)[0]
        h = hf["Header"].attrs["HubbleParam"][0]
        Om0 = hf["Header"].attrs["Omega0"][0]

        star_ids = _read_part_ids(hf, 4)
        form_time = hf["PartType4/GFM_StellarFormationTime"][:]
        coods = hf["PartType4/Coordinates"][:]  # kpc (comoving)
        masses = hf["PartType4/Masses"][:]

        # Not stored: each gas element (1.27e-3) spawns four star particles
        imasses = np.ones(len(masses)) * 1.27e-3 / 4

        _metals = hf["PartType4/GFM_Metals"][:]
        metallicity = hf["PartType4/GFM_Metallicity"][:]

        gas_ids = _read_part_ids(hf, 0)
        g_sfr = hf["PartType0/StarFormationRate"][:]
        g_masses = hf["PartType0/Masses"][:]
        g_metals = hf["PartType0/GFM_Metallicity"][:]
        g_coods = hf["PartType0/Coordinates"][:]  # kpc (comoving)
        g_hsml = hf["PartType0/SmoothingLength"][:]

    masses = (masses * 1e10) / h
    g_masses = (g_masses * 1e10) / h
    imasses = (imasses * 1e10) / h

    star_forming = g_sfr > 0.0

    s_oxygen = _metals[:, 4]
    s_hydrogen = 1 - np.sum(_metals[:, 1:], axis=1)

    # convert formation times to ages
    cosmo = FlatLambdaCDM(H0=h * 100, Om0=Om0)
    universe_age = cosmo.age(redshift)

    # Are we creating a lookup table for ages?
    if age_lookup:
        # Create the lookup grid
        scale_factors, ages = age_lookup_table(
            cosmo, redshift=redshift, delta_a=age_lookup_delta_a
        )

        # Look up the ages for the particles
        _ages = lookup_age(form_time, scale_factors, ages)
    else:
        # Calculate ages of these explicitly using astropy
        _ages = cosmo.age(1.0 / form_time - 1)

    # Calculate ages at snapshot redshift
    ages = (universe_age - _ages).to("yr").value

    if group_dir:
        _dir = group_dir  # replace if symlinks for fof files are broken
    with h5py.File(f"{_dir}/{group_name}", "r") as hf:
        lens = hf["Subhalo/SubhaloLenType"][:]
        pos = hf["Subhalo/SubhaloPos"][:]  # kpc (comoving)

    # Keep only the particles bound to subhaloes, in subhalo order
    s_idx = _subfind_members(f"{_dir}/{group_name}", 4, star_ids)
    g_idx = _subfind_members(f"{_dir}/{group_name}", 0, gas_ids)
    ages, coods, masses, imasses = (
        a[s_idx] for a in (ages, coods, masses, imasses)
    )
    metallicity, s_oxygen, s_hydrogen = (
        a[s_idx] for a in (metallicity, s_oxygen, s_hydrogen)
    )
    star_forming, g_masses, g_metals, g_coods, g_hsml = (
        a[g_idx] for a in (star_forming, g_masses, g_metals, g_coods, g_hsml)
    )

    # Convert the lengths from comoving kpc/h to kpc (the h always comes
    # out, the scale factor only goes in if we want physical lengths)
    length_conv = scale_factor / h if physical else 1.0 / h
    coods *= length_conv
    g_coods *= length_conv
    g_hsml *= length_conv
    pos *= length_conv

    # Cast all particle arrays to a common (user-controlled) dtype to avoid
    # mixed-precision errors in downstream kernels.
    masses = masses.astype(dtype, copy=False)
    imasses = imasses.astype(dtype, copy=False)
    ages = ages.astype(dtype, copy=False)
    metallicity = metallicity.astype(dtype, copy=False)
    s_oxygen = s_oxygen.astype(dtype, copy=False)
    s_hydrogen = s_hydrogen.astype(dtype, copy=False)
    coods = coods.astype(dtype, copy=False)
    g_masses = g_masses.astype(dtype, copy=False)
    g_metals = g_metals.astype(dtype, copy=False)
    g_coods = g_coods.astype(dtype, copy=False)
    g_hsml = g_hsml.astype(dtype, copy=False)

    return _load_CAMELS(
        redshift=redshift,
        lens=lens,
        imasses=imasses,
        ages=ages,
        metallicities=metallicity,
        s_oxygen=s_oxygen,
        s_hydrogen=s_hydrogen,
        coods=coods,
        masses=masses,
        g_coods=g_coods,
        g_masses=g_masses,
        g_metallicities=g_metals,
        g_hsml=g_hsml,
        star_forming=star_forming,
        dtm=dtm,
        centre=pos,
        dtype=dtype,
    )


def load_CAMELS_Simba(
    _dir=".",
    snap_name="snap_033.hdf5",
    group_name="fof_subhalo_tab_033.hdf5",
    group_dir=None,
    dtm=0.3,
    physical=True,
    age_lookup=True,
    age_lookup_delta_a=1e-4,
    dtype=np.float64,
    **kwargs,
):
    """Load CAMELS-SIMBA galaxies.

    Args:
        dir (string):
            data location
        snap_name (string):
            snapshot filename
        group_name (string):
            subfind / FOF filename
        group_dir (string):
            optional argument specifying lcoation of fof file
            if different to snapshot
        dtm (float):
            dust to metals ratio for all gas particles
        physical (bool):
            Should the lengths (coordinates, smoothing lengths and
            centres) be converted from comoving to physical? The factor of
            h is always removed, so they come out in comoving kpc when
            this is False.
        age_lookup (bool):
            Create a lookup table for ages
        age_lookup_delta_a (float):
            Scale factor resolution of the age lookup
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.
        **kwargs (dict):
            Additional keyword arguments to pass to the
            `_load_CAMELS` function.

    Returns:
        galaxies (object):
            `ParticleGalaxy` object containing star and gas particle
    """
    with h5py.File(f"{_dir}/{snap_name}", "r") as hf:
        redshift = hf["Header"].attrs["Redshift"]
        scale_factor = hf["Header"].attrs["Time"]
        h = hf["Header"].attrs["HubbleParam"]
        Om0 = hf["Header"].attrs["Omega0"]

        star_ids = _read_part_ids(hf, 4)
        form_time = hf["PartType4/StellarFormationTime"][:]
        coods = hf["PartType4/Coordinates"][:]  # kpc (comoving)
        masses = hf["PartType4/Masses"][:]
        imasses = (
            np.ones(len(masses)) * 0.00155
        )  # * hf['Header'].attrs['MassTable'][1]
        _metals = hf["PartType4/Metallicity"][:]

        gas_ids = _read_part_ids(hf, 0)
        g_sfr = hf["PartType0/StarFormationRate"][:]
        g_masses = hf["PartType0/Masses"][:]
        g_metals = hf["PartType0/Metallicity"][:][:, 0]
        g_coods = hf["PartType0/Coordinates"][:]  # kpc (comoving)
        g_hsml = hf["PartType0/SmoothingLength"][:]

    masses = (masses * 1e10) / h
    g_masses = (g_masses * 1e10) / h
    imasses = (imasses * 1e10) / h

    star_forming = g_sfr > 0.0

    s_oxygen = _metals[:, 4]
    s_hydrogen = 1 - np.sum(_metals[:, 1:], axis=1)
    metallicity = _metals[:, 0]

    # convert formation times to ages
    cosmo = FlatLambdaCDM(H0=h * 100, Om0=Om0)
    universe_age = cosmo.age(redshift)

    # Are we creating a lookup table for ages?
    if age_lookup:
        # Create the lookup grid
        scale_factors, ages = age_lookup_table(
            cosmo, redshift=redshift, delta_a=age_lookup_delta_a
        )

        # Look up the ages for the particles
        _ages = lookup_age(form_time, scale_factors, ages)
    else:
        # Calculate ages of these explicitly using astropy
        _ages = cosmo.age(1.0 / form_time - 1)

    # Calculate ages at snapshot redshift
    ages = (universe_age - _ages).to("yr").value

    if group_dir:
        _dir = group_dir  # replace if symlinks for fof files are broken
    with h5py.File(f"{_dir}/{group_name}", "r") as hf:
        lens = hf["Subhalo/SubhaloLenType"][:]
        pos = hf["Subhalo/SubhaloPos"][:]  # kpc (comoving)

    # Keep only the particles bound to subhaloes, in subhalo order
    s_idx = _subfind_members(f"{_dir}/{group_name}", 4, star_ids)
    g_idx = _subfind_members(f"{_dir}/{group_name}", 0, gas_ids)
    ages, coods, masses, imasses = (
        a[s_idx] for a in (ages, coods, masses, imasses)
    )
    metallicity, s_oxygen, s_hydrogen = (
        a[s_idx] for a in (metallicity, s_oxygen, s_hydrogen)
    )
    star_forming, g_masses, g_metals, g_coods, g_hsml = (
        a[g_idx] for a in (star_forming, g_masses, g_metals, g_coods, g_hsml)
    )

    # Convert the lengths from comoving kpc/h to kpc (the h always comes
    # out, the scale factor only goes in if we want physical lengths)
    length_conv = scale_factor / h if physical else 1.0 / h
    coods *= length_conv
    g_coods *= length_conv
    g_hsml *= length_conv
    pos *= length_conv

    # Cast all particle arrays to a common (user-controlled) dtype to avoid
    # mixed-precision errors in downstream kernels.
    masses = masses.astype(dtype, copy=False)
    imasses = imasses.astype(dtype, copy=False)
    ages = ages.astype(dtype, copy=False)
    metallicity = metallicity.astype(dtype, copy=False)
    s_oxygen = s_oxygen.astype(dtype, copy=False)
    s_hydrogen = s_hydrogen.astype(dtype, copy=False)
    coods = coods.astype(dtype, copy=False)
    g_masses = g_masses.astype(dtype, copy=False)
    g_metals = g_metals.astype(dtype, copy=False)
    g_coods = g_coods.astype(dtype, copy=False)
    g_hsml = g_hsml.astype(dtype, copy=False)

    return _load_CAMELS(
        redshift=redshift,
        lens=lens,
        imasses=imasses,
        ages=ages,
        metallicities=metallicity,
        s_oxygen=s_oxygen,
        s_hydrogen=s_hydrogen,
        coods=coods,
        masses=masses,
        g_coods=g_coods,
        g_masses=g_masses,
        g_metallicities=g_metals,
        g_hsml=g_hsml,
        star_forming=star_forming,
        dtm=dtm,
        centre=pos,
        dtype=dtype,
    )


def load_CAMELS_SwiftEAGLE_subfind(
    _dir=".",
    snap_name="snapshot_033.hdf5",
    group_name="groups_033.hdf5",
    group_dir=None,
    dtm=0.3,
    physical=True,
    min_star_part=10,
    num_threads=-1,
    age_lookup=True,
    age_lookup_delta_a=1e-4,
    dtype=np.float64,
    **kwargs,
):
    """Load CAMELS-Swift-EAGLE galaxies.

    Args:
        dir (string):
            data location
        snap_name (string):
            snapshot filename
        group_name (string):
            subfind / FOF filename
        group_dir (string):
            optional argument specifying location of fof file
            if different to snapshot
        verbose (bool):
            verbosity flag
        dtm (float):
            dust-to-metals ratio to apply to all gas particles
        physical (bool):
            Should the coordinates be converted to physical?
        min_star_part (int):
            minimum number of star particles required to load galaxy
        num_threads (int):
            number of threads to use for multiprocessing.
            Default is -1, i.e. use all available cores.
        age_lookup (bool):
            Create a lookup table for ages
        age_lookup_delta_a (int):
            Scale factor resolution of the age lookup
        dtype (type):
            The numpy dtype to cast all numerical particle arrays to.
            Defaults to np.float64 to match standard SPS grids. Set to
            np.float32 (with Grid(use_precision=np.float32)) to reduce
            memory.
        **kwargs (dict):
            Additional keyword arguments to pass to the
            `_load_CAMELS` function.

    Returns:
        galaxies (object):
            `ParticleGalaxy` object containing star and gas particle
    """
    try:
        import schwimmbad
    except ImportError:
        raise UnmetDependency(
            "Loading Swift-EAGLE CAMELS data requires the `schwimmbad`"
            "package. You currently do not have schwimmbad installed. "
            "Install it via `pip install schwimmbad`"
        )

    if num_threads == 1:
        pool = schwimmbad.SerialPool()
    elif num_threads == -1:
        pool = schwimmbad.MultiPool()
    else:
        pool = schwimmbad.MultiPool(processes=num_threads)

    # Check if snapshot and subfind files in same directory
    if group_dir is None:
        group_dir = _dir

    # Load cosmology information
    with h5py.File(f"{_dir}/{snap_name}", "r") as hf:
        scale_factor = hf["Cosmology"].attrs["Scale-factor"][0]
        redshift = hf["Cosmology"].attrs["Redshift"][0]
        Om0 = hf["Cosmology"].attrs["Omega_m"][0]
        h = hf["Cosmology"].attrs["h"][0]

        # SWIFT smoothing lengths are h, the kernel support is gamma * h
        kernel_gamma = float(hf["HydroScheme"].attrs["Kernel gamma"][0])

    # get subfind particle info (lens and IDs) for subsetting snapshot info
    with h5py.File(f"{group_dir}/{group_name}", "r") as hf:
        lentype = hf["Subhalo/SubhaloLenType"][:]
        grp_lentype = hf["Group/GroupLenType"][:]
        grpn = hf["Subhalo/SubhaloGrNr"][:]
        grp_firstsub = hf["Group/GroupFirstSub"][:]
        ids = hf["IDs/ID"][:]
        pos = hf["Subhalo/SubhaloPos"][:] / h  # kpc (comoving)

    with h5py.File(f"{_dir}/{snap_name}", "r") as hf:
        # Load star particle information
        star_ids = hf["PartType4/ParticleIDs"][:]
        form_time = hf["PartType4/BirthScaleFactors"][:]
        coods = hf["PartType4/Coordinates"][:]
        masses = hf["PartType4/Masses"][:]
        imasses = hf["PartType4/InitialMasses"][:]
        _metals = hf["PartType4/SmoothedElementMassFractions"][:]
        metallicity = hf["PartType4/SmoothedMetalMassFractions"][:]
        hsml = hf["PartType4/SmoothingLengths"][:]

        # Load gas particle information
        gas_ids = hf["PartType0/ParticleIDs"][:]
        g_sfr = hf["PartType0/StarFormationRates"][:]
        g_masses = hf["PartType0/Masses"][:]
        g_metals = hf["PartType0/SmoothedMetalMassFractions"][:]
        g_coods = hf["PartType0/Coordinates"][:]
        g_hsml = hf["PartType0/SmoothingLengths"][:]

    masses = masses * 1e10
    imasses = imasses * 1e10
    g_masses = g_masses * 1e10

    # Convert comoving coordinates to physical kpc
    if physical:
        coods *= scale_factor
        g_coods *= scale_factor
        hsml *= scale_factor
        g_hsml *= scale_factor
        pos *= scale_factor

    # Get subhalos with minimum number of star particles
    mask = np.where(lentype[:, 4] > min_star_part)[0]

    # Convert formation times to ages
    cosmo = FlatLambdaCDM(H0=h * 100, Om0=Om0)
    universe_age = cosmo.age(redshift)

    # Are we creating a lookup table for ages?
    if age_lookup:
        # Create the lookup grid
        scale_factors, ages = age_lookup_table(
            cosmo, redshift=redshift, delta_a=age_lookup_delta_a
        )

        # Look up the ages for the particles
        _ages = lookup_age(form_time, scale_factors, ages)
    else:
        # Calculate ages of these explicitly using astropy
        _ages = cosmo.age(1.0 / form_time - 1)

    # Calculate ages at snapshot redshift
    ages = (universe_age - _ages).to("yr").value

    # Cast all particle arrays to a common (user-controlled) dtype to avoid
    # mixed-precision errors in downstream kernels.
    masses = masses.astype(dtype, copy=False)
    imasses = imasses.astype(dtype, copy=False)
    ages = ages.astype(dtype, copy=False)
    metallicity = metallicity.astype(dtype, copy=False)
    _metals = _metals.astype(dtype, copy=False)
    coods = coods.astype(dtype, copy=False)
    hsml = hsml.astype(dtype, copy=False)
    g_masses = g_masses.astype(dtype, copy=False)
    g_metals = g_metals.astype(dtype, copy=False)
    g_coods = g_coods.astype(dtype, copy=False)
    g_hsml = g_hsml.astype(dtype, copy=False)

    def swifteagle_particle_assignment(
        idx,
        redshift,
        pos,
        grpn,
        grp_lentype,
        grp_firstsub,
        lentype,
        ids,
        star_ids,
        gas_ids,
        ages,
        coods,
        masses,
        imasses,
        metallicity,
        hsml,
        g_sfr,
        g_masses,
        g_metals,
        g_coods,
        g_hsml,
        kernel_gamma,
    ):
        gal = Galaxy(name=idx)
        gal.redshift = redshift
        gal.centre = pos[idx] * kpc
        gal.index = idx

        # Find star particles in this subhalo
        ptype = 4

        # First find group number for this subhalo
        _grpn = grpn[idx]

        # Find particle index for preceding groups
        grp_lowi = np.sum(grp_lentype[:_grpn])

        # Find particle index for preceding subhalos in same group
        sh_lowi = np.sum(lentype[grp_firstsub[_grpn] : idx])

        # Find particle index upto this subhalo
        lowi = grp_lowi + sh_lowi + np.sum(lentype[idx, :ptype])

        # Find upper index for this subhalo particle type
        uppi = lowi + lentype[idx, ptype] + 1

        # Filter particle IDs for this subhalo
        part_ids = np.where(np.isin(star_ids, ids[lowi:uppi]))[0]

        # Filter particle arrays for this subhalo
        sh_ages = ages[part_ids]
        sh_coods = coods[part_ids]
        sh_masses = masses[part_ids]
        sh_imasses = imasses[part_ids]
        sh_metallicity = metallicity[part_ids]
        sh_hsml = hsml[part_ids]

        # Get individual element abundances
        s_oxygen = _metals[part_ids, 4]
        s_hydrogen = 1.0 - np.sum(_metals[part_ids, 1:], axis=1)

        # Check for smoothing lengths
        if sh_hsml is None:
            smoothing_lengths = sh_hsml
        else:
            smoothing_lengths = sh_hsml * Mpc

        gal.load_stars(
            initial_masses=(sh_imasses * Msun)
            .in_base("galactic")
            .astype(dtype),
            ages=(sh_ages * yr).astype(dtype),
            metallicities=sh_metallicity.astype(dtype),
            s_oxygen=s_oxygen.astype(dtype),
            s_hydrogen=s_hydrogen.astype(dtype),
            coordinates=(sh_coods * Mpc).astype(dtype),
            current_masses=(sh_masses * Msun)
            .in_base("galactic")
            .astype(dtype),
            smoothing_lengths=smoothing_lengths,
            kernel_gamma=kernel_gamma,
        )

        # Check there are gas particles in this subhalo
        if lentype[idx, 0] > 0:
            # Find gas particles in this subhalo
            ptype = 0

            # Find particle index upto this subhalo
            lowi = grp_lowi + sh_lowi + np.sum(lentype[idx, :ptype])

            # Find upper index for this subhalo particle type
            uppi = lowi + lentype[idx, ptype] + 1

            # Filter particle IDs for this subhalo
            part_ids = np.where(np.isin(gas_ids, ids[lowi:uppi]))[0]

            sh_g_sfr = g_sfr[part_ids]
            sh_g_masses = g_masses[part_ids]
            sh_g_metals = g_metals[part_ids]
            sh_g_coods = g_coods[part_ids]
            sh_g_hsml = g_hsml[part_ids]

            star_forming = sh_g_sfr > 0.0

            gal.load_gas(
                coordinates=(sh_g_coods * Mpc).astype(dtype),
                masses=(sh_g_masses * Msun).in_base("galactic").astype(dtype),
                metallicities=sh_g_metals.astype(dtype),
                star_forming=star_forming,
                smoothing_lengths=(sh_g_hsml * Mpc).astype(dtype),
                dust_to_metal_ratio=dtm,
                kernel_gamma=kernel_gamma,
            )

        return gal

    _f = partial(
        swifteagle_particle_assignment,
        redshift=redshift,
        pos=pos,
        grpn=grpn,
        grp_lentype=grp_lentype,
        grp_firstsub=grp_firstsub,
        lentype=lentype,
        ids=ids,
        star_ids=star_ids,
        gas_ids=gas_ids,
        ages=ages,
        coods=coods,
        masses=masses,
        imasses=imasses,
        metallicity=metallicity,
        hsml=hsml,
        g_sfr=g_sfr,
        g_masses=g_masses,
        g_metals=g_metals,
        g_coods=g_coods,
        g_hsml=g_hsml,
        kernel_gamma=kernel_gamma,
    )

    galaxies = list(pool.map(_f, mask))
    pool.close()

    return galaxies
