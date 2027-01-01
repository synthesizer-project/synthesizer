"""Tests for the load_data binning helpers."""

import h5py
import numpy as np
import pytest

from synthesizer.exceptions import InconsistentArguments
from synthesizer.load_data.utils import (
    bin_overlap_matrix,
    cic_matrix,
    get_subfind_particle_indices,
    split_age_bins,
)

GRID = 10 ** np.arange(6.0, 8.1, 0.5)  # 1e6, 3.16e6, 1e7, 3.16e7, 1e8 yr
LOG10_GRID = np.log10(GRID)


def test_split_narrow_bin_unchanged():
    """A bin between two grid ages stays one segment at its midpoint."""
    b, mid, frac = split_age_bins(np.array([1.2e6]), np.array([2e6]), GRID)
    assert b.tolist() == [0]
    assert mid.tolist() == [1.6e6]
    assert frac.tolist() == [1.0]


def test_split_wide_bin():
    """A bin spanning grid ages is cut at each one, fractions by width."""
    lo, hi = np.array([0.0, 5e7]), np.array([2e7, 6e7])
    b, mid, frac = split_age_bins(lo, hi, GRID)
    # First bin contains 1e6, 3.16e6 and 1e7; second contains no grid age
    np.testing.assert_array_equal(b, [0, 0, 0, 0, 1])
    np.testing.assert_allclose(np.bincount(b, weights=frac), 1.0)
    cuts = np.array([0.0, GRID[0], GRID[1], GRID[2], 2e7])
    np.testing.assert_allclose(frac[:4], np.diff(cuts) / 2e7)
    np.testing.assert_allclose(mid[:4], 0.5 * (cuts[1:] + cuts[:-1]))


def test_overlap_matrix():
    """Overlap fractions sum to one and follow the bin in cell spread."""
    W = bin_overlap_matrix(
        np.array([0.0, 5e8]), np.array([2e7, 6e8]), LOG10_GRID
    )
    np.testing.assert_allclose(W.sum(axis=1), 1.0)
    # A bin older than the grid lands entirely on the last grid age
    np.testing.assert_array_equal(W[1], [0, 0, 0, 0, 1])
    # A bin ending at the first grid age lands entirely on it
    W = bin_overlap_matrix(np.array([0.0]), np.array([GRID[0]]), LOG10_GRID)
    np.testing.assert_array_equal(W[0], [1, 0, 0, 0, 0])


def test_overlap_matches_parametric_stars(test_grid):
    """The overlap rule matches a Constant SFH binned by parametric Stars."""
    from unyt import Msun, yr

    from synthesizer.parametric import Stars
    from synthesizer.parametric.metal_dist import DeltaConstant
    from synthesizer.parametric.sf_hist import Constant

    ages = 10**test_grid.log10ages
    lo, hi = 0.0, 1e8
    slow = Stars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=Constant(min_age=lo * yr, max_age=hi * yr),
        metal_dist=DeltaConstant(metallicity=0.01),
        initial_mass=1 * Msun,
    ).sfzh.sum(axis=1)
    fast = bin_overlap_matrix(np.array([lo]), np.array([hi]), np.log10(ages))[
        0
    ]
    np.testing.assert_allclose(fast, slow, atol=1e-8)


def test_cic_matrix():
    """Linear weights between neighbours, clamped beyond the grid."""
    grid = np.array([-3.0, -2.0, -1.0])
    w = cic_matrix(np.array([-2.25, -5.0, 0.0]), grid)
    np.testing.assert_allclose(w, [[0.25, 0.75, 0.0], [1, 0, 0], [0, 0, 1]])


def test_zero_width_bin_is_burst():
    """A zero-width bin puts all its mass at its age."""
    lo = hi = np.array([5e6])
    b, mid, frac = split_age_bins(lo, hi, GRID)
    assert b.tolist() == [0]
    assert mid.tolist() == [5e6]
    assert frac.tolist() == [1.0]
    # The burst is split between its bounding grid ages in log10 age
    overlap = bin_overlap_matrix(lo, hi, LOG10_GRID)
    frac = (np.log10(5e6) - 6.5) / 0.5
    np.testing.assert_allclose(overlap, [[0, 1 - frac, frac, 0, 0]])
    # A bin with a negative width is a burst at its lower edge
    np.testing.assert_array_equal(
        bin_overlap_matrix(lo, np.array([4e6]), LOG10_GRID), overlap
    )


def _subfind_catalogue():
    """Two groups of gas (0) and stars (4), each with unbound particles."""
    lentype = np.zeros((3, 6), dtype=int)
    lentype[:, 0], lentype[:, 4] = [2, 1, 0], [3, 1, 2]
    grp_lentype = np.zeros((2, 6), dtype=int)
    grp_lentype[:, 0], grp_lentype[:, 4] = [4, 0], [6, 3]
    return lentype, grp_lentype, np.array([0, 0, 1]), np.array([0, 2])


def test_subfind_indices_group_ordered():
    """Unbound particles at the end of a group are skipped."""
    indices = get_subfind_particle_indices(*_subfind_catalogue(), 4)
    np.testing.assert_array_equal(indices, [0, 1, 2, 3, 6, 7])
    indices = get_subfind_particle_indices(*_subfind_catalogue(), 0)
    np.testing.assert_array_equal(indices, [0, 1, 2])


def test_subfind_indices_id_matched():
    """Members are found by ID in a snapshot that is not group ordered."""
    # Catalogue order: [sub0 gas, sub0 stars, sub1 gas, sub1 star,
    # unbound gas, unbound stars], [sub2 stars, unbound star]
    ids = np.arange(100, 113)
    star_ids = ids[[2, 3, 4, 6, 8, 9, 10, 11, 12]]
    perm = np.random.default_rng(0).permutation(len(star_ids))
    indices = get_subfind_particle_indices(
        *_subfind_catalogue(), 4, ids=ids, part_ids=star_ids[perm]
    )
    np.testing.assert_array_equal(
        star_ids[perm][indices], ids[[2, 3, 4, 6, 10, 11]]
    )


def test_subfind_indices_repeated_ids():
    """Repeated IDs are each matched to a different particle."""
    ids = np.arange(100, 113)
    ids[3] = ids[2]
    star_ids = ids[[2, 3, 4, 6, 8, 9, 10, 11, 12]]
    indices = get_subfind_particle_indices(
        *_subfind_catalogue(), 4, ids=ids, part_ids=star_ids
    )
    assert len(np.unique(indices)) == len(indices)
    np.testing.assert_array_equal(star_ids[indices], ids[[2, 3, 4, 6, 10, 11]])


def test_subfind_indices_not_type_ordered():
    """Members that are not in type blocks within a subhalo are rejected."""
    ids = np.arange(100, 113)
    star_ids = ids[[2, 3, 4, 6, 8, 9, 10, 11, 12]]
    ids[[1, 2]] = ids[[2, 1]]  # interleave gas and stars in subhalo 0
    with pytest.raises(InconsistentArguments):
        get_subfind_particle_indices(
            *_subfind_catalogue(), 4, ids=ids, part_ids=star_ids
        )


def test_subfind_members_warns_without_groups(tmp_path):
    """Test we warn and take the leading particles without group data."""
    from synthesizer.load_data.load_camels import _subfind_members

    # Write a catalogue cut down to just the subhalo lengths (2 and 3 stars)
    path = tmp_path / "groups.hdf5"
    with h5py.File(path, "w") as hf:
        lens = np.zeros((2, 6), dtype=np.int32)
        lens[:, 4] = [2, 3]
        hf["Subhalo/SubhaloLenType"] = lens

    # We should be told about the assumption and get the first 5 particles
    with pytest.warns(RuntimeWarning, match=r"no\s+group\s+information"):
        indices = _subfind_members(path, 4, None)
    assert indices == slice(0, 5)


def test_subfind_members_warns_without_ids(tmp_path):
    """Test we warn when assuming the snapshot is group ordered."""
    from synthesizer.load_data.load_camels import _subfind_members

    # Write a full catalogue with one group holding one subhalo of 3 stars,
    # but without any IDs
    path = tmp_path / "groups.hdf5"
    with h5py.File(path, "w") as hf:
        lens = np.zeros((1, 6), dtype=np.int32)
        lens[:, 4] = 3
        hf["Subhalo/SubhaloLenType"] = lens
        hf["Group/GroupLenType"] = lens
        hf["Subhalo/SubhaloGrNr"] = np.zeros(1, dtype=np.int32)
        hf["Group/GroupFirstSub"] = np.zeros(1, dtype=np.int32)

    # We should be told about the assumption and get the group ordered stars
    with pytest.warns(
        RuntimeWarning, match=r"assumed\s+to\s+be\s+group\s+ordered"
    ):
        indices = _subfind_members(path, 4, None)
    assert np.array_equal(indices, [0, 1, 2])


def test_subfind_members_quiet_when_group_ordered(tmp_path, recwarn):
    """Test we don't warn about IDs for a snapshot known to be ordered."""
    from synthesizer.load_data.load_camels import _subfind_members

    # Write a full catalogue with one group holding one subhalo of 3 stars,
    # but without any IDs
    path = tmp_path / "groups.hdf5"
    with h5py.File(path, "w") as hf:
        lens = np.zeros((1, 6), dtype=np.int32)
        lens[:, 4] = 3
        hf["Subhalo/SubhaloLenType"] = lens
        hf["Group/GroupLenType"] = lens
        hf["Subhalo/SubhaloGrNr"] = np.zeros(1, dtype=np.int32)
        hf["Group/GroupFirstSub"] = np.zeros(1, dtype=np.int32)

    # We know the ordering, so we should get the stars without a warning
    indices = _subfind_members(path, 4, None, group_ordered=True)
    assert np.array_equal(indices, [0, 1, 2])
    assert len(recwarn) == 0
