"""Tests for the smoothing length convention (kernel_gamma).

Particle components scale their smoothing lengths by ``kernel_gamma`` (in
place) at construction, so everything downstream sees the kernel support
radius. Lengths h with ``kernel_gamma=g`` should therefore behave exactly like
lengths ``g * h`` with ``kernel_gamma=1``.
"""

import h5py
import numpy as np
import pytest
from unyt import Mpc, unyt_array

from synthesizer.kernel_functions import Kernel
from synthesizer.particle import Galaxy, Gas, Stars

# The Wendland C2 gamma, anything != 1 would do
GAMMA = 1.936


def _make_stars(smls, kernel_gamma):
    """Make a fixed random Stars object with the given smoothing lengths.

    Args:
        smls (np.ndarray of float):
            The smoothing lengths in Mpc (50 of them).
        kernel_gamma (float):
            The kernel_gamma to pass to the stars.

    Returns:
        Stars:
            The stars.
    """
    # Draw the same coordinates every time
    coords = np.random.default_rng(0).normal(0.0, 0.5, (50, 3))

    return Stars(
        initial_masses=unyt_array(np.full(50, 1e6), "Msun"),
        ages=unyt_array(np.full(50, 10.0), "Myr"),
        metallicities=np.full(50, 0.01),
        redshift=0.0,
        coordinates=unyt_array(coords, "Mpc"),
        current_masses=unyt_array(np.full(50, 1e6), "Msun"),
        smoothing_lengths=unyt_array(smls, "Mpc"),
        centre=unyt_array(np.zeros(3), "Mpc"),
        kernel_gamma=kernel_gamma,
    )


def _make_gas(smls, kernel_gamma):
    """Make a fixed random Gas object with the given smoothing lengths.

    Args:
        smls (np.ndarray of float):
            The smoothing lengths in Mpc (300 of them).
        kernel_gamma (float):
            The kernel_gamma to pass to the gas.

    Returns:
        Gas:
            The gas.
    """
    # Draw the same coordinates every time
    coords = np.random.default_rng(1).normal(0.0, 0.5, (300, 3))

    return Gas(
        masses=unyt_array(np.full(300, 1e6), "Msun"),
        metallicities=np.full(300, 0.01),
        redshift=0.0,
        coordinates=unyt_array(coords, "Mpc"),
        smoothing_lengths=unyt_array(smls, "Mpc"),
        dust_to_metal_ratio=0.3,
        kernel_gamma=kernel_gamma,
    )


def test_construction_scales_in_place_to_support_radius():
    """Test the lengths are scaled in place (no copy) to the support."""
    # Make the stars from an array we keep hold of
    smls = np.random.default_rng(2).uniform(0.05, 0.2, 50)
    expected = smls * GAMMA
    stars = _make_stars(smls, GAMMA)

    # The stored lengths are the support radius and share our buffer (so
    # our array has been scaled too)
    np.testing.assert_allclose(stars.smoothing_lengths.value, expected)
    assert np.shares_memory(stars._smoothing_lengths, smls)
    np.testing.assert_allclose(smls, expected)


@pytest.mark.parametrize("force_loop", [1, 0], ids=["loop", "tree"])
def test_los_matches_scaled_lengths(force_loop):
    """Test LOS with h and kernel_gamma g matches g * h and gamma 1.

    Args:
        force_loop (int):
            Whether to force the loop rather than the tree.
    """
    # Make the stars and the two equivalent gas distributions
    rng = np.random.default_rng(3)
    star_smls = rng.uniform(0.05, 0.2, 50)
    gas_smls = rng.uniform(0.1, 0.4, 300)
    stars = _make_stars(star_smls, 1.0)
    gas_gamma = _make_gas(gas_smls.copy(), GAMMA)
    gas_scaled = _make_gas(gas_smls * GAMMA, 1.0)
    kernel = Kernel(name="cubic", binsize=1000)

    # Compute the column densities with both
    col_gamma = stars.get_los_column_density(
        gas_gamma, "masses", kernel, force_loop=force_loop
    )
    col_scaled = stars.get_los_column_density(
        gas_scaled, "masses", kernel, force_loop=force_loop
    )

    # Make sure the test means something and that they agree
    assert np.count_nonzero(col_scaled.value) > 0
    np.testing.assert_allclose(col_gamma.value, col_scaled.value, rtol=1e-12)


def test_imaging_matches_scaled_lengths():
    """Test a smoothed map with h and kernel_gamma g matches g * h."""
    # Make two equivalent galaxies
    smls = np.random.default_rng(4).uniform(0.05, 0.2, 50)
    gal_gamma = Galaxy(stars=_make_stars(smls.copy(), GAMMA), redshift=0.0)
    gal_scaled = Galaxy(stars=_make_stars(smls * GAMMA, 1.0), redshift=0.0)
    kernel = Kernel().get_kernel()

    # Make the smoothed stellar mass maps
    maps = [
        gal.get_map_stellar_mass(
            resolution=0.05 * Mpc,
            fov=3.0 * Mpc,
            img_type="smoothed",
            kernel=kernel,
        )
        for gal in (gal_gamma, gal_scaled)
    ]

    # They should be the same
    np.testing.assert_allclose(maps[0].arr, maps[1].arr, rtol=1e-12)


def test_split_does_not_scale_twice():
    """Test split children keep the parent's (already scaled) lengths."""
    # Split some stars with a non-trivial gamma
    smls = np.random.default_rng(5).uniform(0.05, 0.2, 50)
    stars = _make_stars(smls, GAMMA)
    expected = stars.smoothing_lengths.value.copy()
    children = stars.split(20)

    # Neither the parent nor the children should have been scaled again
    np.testing.assert_allclose(stars.smoothing_lengths.value, expected)
    np.testing.assert_allclose(
        np.concatenate([c.smoothing_lengths.value for c in children]),
        expected,
    )


def test_camels_swift_loader_reads_kernel_gamma(tmp_path):
    """Test the CAMELS-Swift-EAGLE loader applies the snapshot's gamma.

    Args:
        tmp_path (pathlib.Path):
            A temporary directory to write the fake snapshot to.
    """
    pytest.importorskip("schwimmbad")
    from synthesizer.load_data.load_camels import (
        load_CAMELS_SwiftEAGLE_subfind,
    )

    # Define a tiny single-subhalo snapshot (gas IDs first, then stars)
    ngas, nstar = 4, 5
    rng = np.random.default_rng(6)
    gas_ids = np.arange(ngas)
    star_ids = np.arange(ngas, ngas + nstar)

    # Write the snapshot with the metadata SWIFT provides
    with h5py.File(tmp_path / "snap.hdf5", "w") as hf:
        cosmo = hf.create_group("Cosmology")
        cosmo.attrs["Scale-factor"] = np.array([0.5])
        cosmo.attrs["Redshift"] = np.array([1.0])
        cosmo.attrs["Omega_m"] = np.array([0.3])
        cosmo.attrs["h"] = np.array([0.7])
        hydro = hf.create_group("HydroScheme")
        hydro.attrs["Kernel gamma"] = np.array([GAMMA], dtype=np.float32)
        hf["PartType4/ParticleIDs"] = star_ids
        hf["PartType4/BirthScaleFactors"] = np.full(nstar, 0.4)
        hf["PartType4/Coordinates"] = rng.uniform(0, 1, (nstar, 3))
        hf["PartType4/Masses"] = np.full(nstar, 1e-4)
        hf["PartType4/InitialMasses"] = np.full(nstar, 1e-4)
        hf["PartType4/SmoothedElementMassFractions"] = np.full(
            (nstar, 9), 0.01
        )
        hf["PartType4/SmoothedMetalMassFractions"] = np.full(nstar, 0.01)
        hf["PartType4/SmoothingLengths"] = np.full(nstar, 0.1)
        hf["PartType0/ParticleIDs"] = gas_ids
        hf["PartType0/StarFormationRates"] = np.zeros(ngas)
        hf["PartType0/Masses"] = np.full(ngas, 1e-4)
        hf["PartType0/SmoothedMetalMassFractions"] = np.full(ngas, 0.01)
        hf["PartType0/Coordinates"] = rng.uniform(0, 1, (ngas, 3))
        hf["PartType0/SmoothingLengths"] = np.full(ngas, 0.2)

    # Write the matching subfind catalogue
    with h5py.File(tmp_path / "groups.hdf5", "w") as hf:
        hf["Subhalo/SubhaloLenType"] = np.array([[ngas, 0, 0, 0, nstar, 0]])
        hf["Group/GroupLenType"] = np.array([[ngas, 0, 0, 0, nstar, 0]])
        hf["Subhalo/SubhaloGrNr"] = np.array([0])
        hf["Group/GroupFirstSub"] = np.array([0])
        hf["IDs/ID"] = np.concatenate([gas_ids, star_ids])
        hf["Subhalo/SubhaloPos"] = np.array([[500.0, 500.0, 500.0]])

    # Load the galaxy (physical lengths are h * a in kpc, stored in Mpc)
    gal = load_CAMELS_SwiftEAGLE_subfind(
        _dir=str(tmp_path),
        snap_name="snap.hdf5",
        group_name="groups.hdf5",
        min_star_part=1,
        num_threads=1,
    )[0]

    # Both components should hold support radii
    np.testing.assert_allclose(
        gal.stars.smoothing_lengths.to_value("Mpc"),
        0.1 * 0.5 * GAMMA,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        gal.gas.smoothing_lengths.to_value("Mpc"),
        0.2 * 0.5 * GAMMA,
        rtol=1e-6,
    )


def test_calculate_smoothing_lengths_returns_support_radius():
    """Test the default lengths are the (corrected) kth neighbour distance."""
    from scipy.spatial import cKDTree

    from synthesizer.particle.utils import calculate_smoothing_lengths

    # Some random coordinates
    coords = np.random.default_rng(7).uniform(0.0, 1.0, (200, 3))
    smls = calculate_smoothing_lengths(unyt_array(coords, "Mpc"))

    # With the defaults (32 neighbours, a speedup factor of 2) this is the
    # 16th neighbour distance (counting the particle itself) times 2^(1/3)
    dist, _ = cKDTree(coords).query(coords, k=16)
    np.testing.assert_allclose(smls.value, dist[:, -1] * 2 ** (1 / 3))


def test_calculate_smoothing_lengths_warns_for_h():
    """Test asking for h (kernel_gamma != 1) warns about the convention."""
    from synthesizer.particle.utils import calculate_smoothing_lengths

    coords = np.random.default_rng(8).uniform(0.0, 1.0, (50, 3))
    with pytest.warns(RuntimeWarning, match="support radius"):
        calculate_smoothing_lengths(
            unyt_array(coords, "Mpc"), kernel_gamma=1.4
        )


def test_calculate_smoothing_lengths_with_few_particles():
    """Test too few particles for the neighbour search gives finite lengths."""
    from synthesizer.particle.utils import calculate_smoothing_lengths

    # Fewer particles than the 16 neighbours the defaults search for
    coords = np.random.default_rng(9).uniform(0.0, 1.0, (5, 3))

    # We should be told the search has been limited to what we have
    with pytest.warns(RuntimeWarning, match="Only 5 source particles"):
        smls = calculate_smoothing_lengths(unyt_array(coords, "Mpc"))

    # The lengths should reach the furthest particle (times the speedup
    # correction) rather than being infinite
    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.testing.assert_allclose(smls.value, dists.max(axis=1) * 2 ** (1 / 3))
