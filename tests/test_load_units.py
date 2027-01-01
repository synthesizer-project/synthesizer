"""Tests for the unit conversions made by the simulation loaders.

Each test writes a tiny synthetic snapshot holding one star and one gas
particle with known lengths in the simulation's own units (comoving kpc/h)
and checks the loaded galaxy holds them in kpc.
"""

import sys
import types

import h5py
import numpy as np
import pytest

# The cosmology of the fake snapshots (z=1)
SCALE_FACTOR = 0.5
HUBBLE = 0.7

# The lengths we write, all in comoving kpc/h
CENTRE = np.array([5000.0, 5000.0, 5000.0])
STAR_OFFSET = np.array([7.0, 0.0, 0.0])
GAS_OFFSET = np.array([0.0, 14.0, 0.0])
STAR_HSML = 2.0
GAS_HSML = 3.0


def _length_conv(physical):
    """Return the expected conversion from comoving kpc/h to kpc.

    Args:
        physical (bool):
            Whether the lengths should come out physical (or comoving).

    Returns:
        float:
            The factor the raw lengths should have been multiplied by.
    """
    return (SCALE_FACTOR if physical else 1.0) / HUBBLE


def _write_snapshot(path, array_attrs=False):
    """Write a one star, one gas particle Gadget style snapshot.

    The file holds the datasets of every flavour we load (IllustrisTNG,
    Astrid and Simba naming), each loader just reads the ones it wants.

    Args:
        path (pathlib.Path):
            Where to write the snapshot.
        array_attrs (bool):
            Whether the header attributes are length 1 arrays (as Astrid has
            them) rather than scalars.
    """
    # Astrid stores its header values as arrays
    wrap = np.atleast_1d if array_attrs else np.float64

    with h5py.File(path, "w") as hf:
        # Write the header
        header = hf.create_group("Header")
        header.attrs["Time"] = wrap(SCALE_FACTOR)
        header.attrs["Redshift"] = wrap(1.0 / SCALE_FACTOR - 1.0)
        header.attrs["HubbleParam"] = wrap(HUBBLE)
        header.attrs["Omega0"] = wrap(0.3)

        # Write the star (formed at a=0.4, masses in 1e10 Msun / h)
        hf["PartType4/Coordinates"] = (CENTRE + STAR_OFFSET)[None, :]
        hf["PartType4/SubfindHsml"] = np.array([STAR_HSML])
        hf["PartType4/Masses"] = np.array([1e-4])
        hf["PartType4/GFM_InitialMass"] = np.array([1e-4])
        hf["PartType4/GFM_StellarFormationTime"] = np.array([0.4])
        hf["PartType4/StellarFormationTime"] = np.array([0.4])
        hf["PartType4/GFM_Metallicity"] = np.array([0.01])
        hf["PartType4/GFM_Metals"] = np.full((1, 10), 0.01)
        hf["PartType4/Metallicity"] = np.full((1, 11), 0.01)

        # Write the gas particle
        hf["PartType0/Coordinates"] = (CENTRE + GAS_OFFSET)[None, :]
        hf["PartType0/SubfindHsml"] = np.array([GAS_HSML])
        hf["PartType0/SmoothingLength"] = np.array([GAS_HSML])
        hf["PartType0/Masses"] = np.array([1e-4])
        hf["PartType0/StarFormationRate"] = np.array([0.0])
        hf["PartType0/GFM_Metallicity"] = np.array([0.01])
        hf["PartType0/Metallicity"] = np.full((1, 11), 0.01)
        hf["PartType0/Dust_Masses"] = np.array([1e-6])
        hf["PartType0/FractionH2"] = np.array([0.1])
        hf["PartType0/InternalEnergy"] = np.array([1.0])


def _assert_lengths(gal, conv, star_hsml=True, centre=True):
    """Assert a loaded galaxy holds the lengths we wrote, in kpc.

    Args:
        gal (Galaxy):
            The loaded galaxy.
        conv (float):
            The factor converting the raw lengths to kpc.
        star_hsml (bool):
            Whether the loader reads stellar smoothing lengths.
        centre (bool):
            Whether the loader attaches the centre we wrote.
    """
    # The galaxy centre
    if centre:
        np.testing.assert_allclose(
            gal.centre.to_value("kpc"), CENTRE * conv, rtol=1e-6
        )

    # The coordinates
    np.testing.assert_allclose(
        gal.stars.coordinates.to_value("kpc")[0],
        (CENTRE + STAR_OFFSET) * conv,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        gal.gas.coordinates.to_value("kpc")[0],
        (CENTRE + GAS_OFFSET) * conv,
        rtol=1e-6,
    )

    # The smoothing lengths
    if star_hsml:
        np.testing.assert_allclose(
            gal.stars.smoothing_lengths.to_value("kpc"),
            STAR_HSML * conv,
            rtol=1e-6,
        )
    np.testing.assert_allclose(
        gal.gas.smoothing_lengths.to_value("kpc"), GAS_HSML * conv, rtol=1e-6
    )


@pytest.mark.parametrize("physical", [True, False])
@pytest.mark.parametrize("flavour", ["IllustrisTNG", "Astrid", "Simba"])
def test_camels_loaders_remove_h_from_lengths(tmp_path, flavour, physical):
    """Test the CAMELS loaders convert lengths from comoving kpc/h to kpc.

    Args:
        tmp_path (pathlib.Path):
            A temporary directory to write the fake snapshot to.
        flavour (str):
            Which CAMELS suite's loader to test.
        physical (bool):
            Whether to ask for physical lengths.
    """
    from synthesizer.load_data import load_camels

    # Write the snapshot and a catalogue with a single subhalo
    _write_snapshot(tmp_path / "snap.hdf5", array_attrs=flavour == "Astrid")
    with h5py.File(tmp_path / "groups.hdf5", "w") as hf:
        hf["Subhalo/SubhaloLenType"] = np.array([[1, 0, 0, 0, 1, 0]])
        hf["Subhalo/SubhaloPos"] = CENTRE[None, :]

    # Load the galaxy
    gal = getattr(load_camels, f"load_CAMELS_{flavour}")(
        _dir=str(tmp_path),
        snap_name="snap.hdf5",
        group_name="groups.hdf5",
        physical=physical,
    )[0]

    # Only the IllustrisTNG loader reads stellar smoothing lengths
    _assert_lengths(
        gal, _length_conv(physical), star_hsml=flavour == "IllustrisTNG"
    )


def test_simba_loader_converts_gas_smoothing_lengths(tmp_path):
    """Test load_Simba converts gas smoothing lengths like coordinates.

    Args:
        tmp_path (pathlib.Path):
            A temporary directory to write the fake snapshot to.
    """
    from synthesizer.load_data.load_simba import load_Simba

    # Write the snapshot and a Caesar file with a single galaxy (Caesar
    # positions are comoving kpc without the h)
    _write_snapshot(tmp_path / "snap.hdf5")
    with h5py.File(tmp_path / "caesar.hdf5", "w") as hf:
        params = hf.create_group("simulation_attributes/parameters")
        params.attrs["Time"] = SCALE_FACTOR
        for name in ("slist", "glist"):
            hf[f"galaxy_data/lists/{name}"] = np.array([0])
            hf[f"galaxy_data/{name}_start"] = np.array([0])
            hf[f"galaxy_data/{name}_end"] = np.array([1])
        hf["galaxy_data/pos"] = CENTRE[None, :] / HUBBLE

    # Load the galaxy
    gal = load_Simba(
        directory=str(tmp_path),
        snap_name="snap.hdf5",
        caesar_name="caesar.hdf5",
    )[0]

    # This loader always returns physical lengths and has no stellar
    # smoothing lengths
    _assert_lengths(gal, _length_conv(True), star_hsml=False)


def test_simba_slab_loader_converts_gas_smoothing_lengths(tmp_path):
    """Test load_Simba_slab converts gas smoothing lengths like coordinates.

    Args:
        tmp_path (pathlib.Path):
            A temporary directory to write the fake snapshot to.
    """
    from synthesizer.load_data.load_simba import load_Simba_slab

    # Load a slab (in physical Mpc) holding both of our particles
    _write_snapshot(tmp_path / "snap.hdf5")
    gal = load_Simba_slab(
        directory=str(tmp_path),
        snap_name="snap.hdf5",
        bounds=[[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]],
    )

    # The slab has its own centre and no stellar smoothing lengths
    _assert_lengths(gal, _length_conv(True), star_hsml=False, centre=False)


@pytest.mark.parametrize("physical", [True, False])
def test_illustris_loader_removes_h(tmp_path, monkeypatch, physical):
    """Test load_IllustrisTNG takes h out of lengths and the mass limit.

    Args:
        tmp_path (pathlib.Path):
            A temporary directory to write the fake snapshot to.
        monkeypatch (pytest.MonkeyPatch):
            Used to stand in for the illustris_python module.
        physical (bool):
            Whether to ask for physical lengths.
    """
    # Write the particles of our one interesting subhalo
    _write_snapshot(tmp_path / "snap.hdf5")

    def load_header(directory, snap_number):
        """Return the fake group catalogue header.

        Args:
            directory (str):
                The (ignored) simulation directory.
            snap_number (int):
                The (ignored) snapshot number.

        Returns:
            dict:
                The header values the loader reads.
        """
        return {
            "Time": np.float64(SCALE_FACTOR),
            "Redshift": np.float64(1.0 / SCALE_FACTOR - 1.0),
            "HubbleParam": HUBBLE,
        }

    def load_subhalos(directory, snap_number, fields=None):
        """Return a fake catalogue of 1e7 Msun and 5e6 Msun subhaloes.

        Args:
            directory (str):
                The (ignored) simulation directory.
            snap_number (int):
                The (ignored) snapshot number.
            fields (list of str):
                The (ignored) fields to load.

        Returns:
            dict:
                The stellar masses (in 1e10 Msun / h) and positions.
        """
        masses = np.zeros((2, 6))
        masses[:, 4] = np.array([1e7, 5e6]) * HUBBLE / 1e10
        return {
            "SubhaloMassType": masses,
            "SubhaloPos": np.tile(CENTRE, (2, 1)),
        }

    def load_subhalo(directory, snap_number, idx, ptype, fields=None):
        """Return the particles of a subhalo from the fake snapshot.

        Args:
            directory (str):
                The directory holding the fake snapshot.
            snap_number (int):
                The (ignored) snapshot number.
            idx (int):
                The (ignored) subhalo index.
            ptype (str):
                The particle type, "stars" or "gas".
            fields (list of str):
                The fields to load.

        Returns:
            dict:
                The particle count and the requested fields.
        """
        group = "PartType4" if ptype == "stars" else "PartType0"
        with h5py.File(f"{directory}/snap.hdf5", "r") as hf:
            output = {field: hf[f"{group}/{field}"][:] for field in fields}
        output["count"] = 1
        return output

    # Stand in for illustris_python (an optional dependency), both for the
    # loader's import and in case the loader was already imported
    fake_il = types.ModuleType("illustris_python")
    fake_il.groupcat = types.SimpleNamespace(
        loadHeader=load_header, loadSubhalos=load_subhalos
    )
    fake_il.snapshot = types.SimpleNamespace(loadSubhalo=load_subhalo)
    monkeypatch.setitem(sys.modules, "illustris_python", fake_il)
    from synthesizer.load_data import load_illustris

    monkeypatch.setattr(load_illustris, "il", fake_il)

    # Load with the default mass limit (8.5e6 Msun)
    galaxies, subhalo_mask = load_illustris.load_IllustrisTNG(
        directory=str(tmp_path),
        verbose=False,
        physical=physical,
    )

    # Only the 1e7 Msun subhalo is above the limit
    np.testing.assert_array_equal(subhalo_mask, [True, False])

    # And its lengths should be in kpc
    _assert_lengths(galaxies[0], _length_conv(physical))


@pytest.mark.parametrize("flavour", ["IllustrisTNG", "Astrid", "Simba"])
def test_camels_loaders_match_members_on_ids(tmp_path, flavour):
    """Test the CAMELS loaders find subhalo members by ID when they can.

    The snapshot is written out of group order (and with an unbound star),
    so the right particles only come out if the IDs are matched.

    Args:
        tmp_path (pathlib.Path):
            A temporary directory to write the fake snapshot to.
        flavour (str):
            Which CAMELS suite's loader to test.
    """
    from synthesizer.load_data import load_camels

    # Astrid stores its header values as arrays
    wrap = np.atleast_1d if flavour == "Astrid" else np.float64

    # The snapshot order of the particles (the mass of each one is set by
    # its ID so we can tell them apart)
    star_ids = np.array([13, 12, 11, 10])
    gas_ids = np.array([21, 20])

    with h5py.File(tmp_path / "snap.hdf5", "w") as hf:
        # Write the header
        header = hf.create_group("Header")
        header.attrs["Time"] = wrap(SCALE_FACTOR)
        header.attrs["Redshift"] = wrap(1.0 / SCALE_FACTOR - 1.0)
        header.attrs["HubbleParam"] = wrap(HUBBLE)
        header.attrs["Omega0"] = wrap(0.3)

        # Write the stars and gas, with the datasets of every flavour
        for ptype, ids in ((4, star_ids), (0, gas_ids)):
            n = len(ids)
            grp = hf.create_group(f"PartType{ptype}")
            grp["ParticleIDs"] = ids
            grp["Coordinates"] = np.tile(CENTRE, (n, 1))
            grp["Masses"] = ids * 1e-5
            grp["SubfindHsml"] = np.ones(n)
            grp["GFM_Metallicity"] = np.full(n, 0.01)
            grp["Metallicity"] = np.full((n, 11), 0.01)
        hf["PartType4/GFM_InitialMass"] = star_ids * 1e-5
        hf["PartType4/GFM_StellarFormationTime"] = np.full(4, 0.4)
        hf["PartType4/StellarFormationTime"] = np.full(4, 0.4)
        hf["PartType4/GFM_Metals"] = np.full((4, 10), 0.01)
        hf["PartType0/SmoothingLength"] = np.ones(2)
        hf["PartType0/StarFormationRate"] = np.zeros(2)

    # Write a catalogue of one group holding two subhaloes (2 stars and 1
    # gas particle, then 1 of each) with star 13 left unbound. The member
    # IDs go subhalo by subhalo in type blocks, unbound particles last.
    with h5py.File(tmp_path / "groups.hdf5", "w") as hf:
        hf["Subhalo/SubhaloLenType"] = np.array(
            [[1, 0, 0, 0, 2, 0], [1, 0, 0, 0, 1, 0]]
        )
        hf["Subhalo/SubhaloPos"] = np.tile(CENTRE, (2, 1))
        hf["Subhalo/SubhaloGrNr"] = np.array([0, 0])
        hf["Group/GroupLenType"] = np.array([[2, 0, 0, 0, 4, 0]])
        hf["Group/GroupFirstSub"] = np.array([0])
        hf["IDs/ID"] = np.array([20, 10, 11, 21, 12, 13])

    # Load the galaxies
    gals = getattr(load_camels, f"load_CAMELS_{flavour}")(
        _dir=str(tmp_path),
        snap_name="snap.hdf5",
        group_name="groups.hdf5",
    )

    # Each subhalo should hold exactly its own members (masses are stored
    # in 1e10 Msun / h)
    conv = 1e5 / HUBBLE
    assert len(gals) == 2
    for gal, stars, gas in zip(gals, ([10, 11], [12]), ([20], [21])):
        np.testing.assert_allclose(
            gal.stars.current_masses.to_value("Msun"),
            np.array(stars) * conv,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            gal.gas.masses.to_value("Msun"), np.array(gas) * conv, rtol=1e-6
        )
