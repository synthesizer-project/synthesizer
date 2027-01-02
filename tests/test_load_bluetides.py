"""Tests for the BlueTides load_data submodule."""

import numpy as np
import pytest

bigfile = pytest.importorskip("bigfile")

from synthesizer.load_data.load_bluetides import (  # noqa: E402
    BlueTidesDataHolder,
    load_BlueTides,
)


@pytest.fixture
def bluetides_folder(tmp_path):
    """Write a tiny synthetic set of BlueTides z=7 PIG and sunset files.

    The files hold 2 FOF groups, the first with 3 stars and the second with
    2 stars, each with a single black hole. The second black hole has the
    higher accretion rate.

    Args:
        tmp_path (pathlib.Path):
            The pytest temporary directory.

    Returns:
        str:
            The folder (with a trailing separator) holding the files.
    """
    # Write the FOF group, black hole and star data
    with bigfile.BigFile(str(tmp_path / "PIG_208"), create=True) as pig:
        with pig.create("Header") as header:
            header.attrs["Time"] = 1 / (1 + 7.0)
        length_by_type = np.zeros((2, 6), dtype=np.int32)
        length_by_type[:, 4] = [3, 2]
        length_by_type[:, 5] = 1
        pig.create_from_array("FOFGroups/LengthByType", length_by_type)
        pig.create_from_array(
            "5/BlackholeAccretionRate", np.array([1e-3, 2e-3])
        )
        pig.create_from_array("5/BlackholeMass", np.array([1e-3, 2e-3]))
        pig.create_from_array("5/ID", np.array([10, 20], dtype=np.uint64))
        pig.create_from_array("5/Position", np.full((2, 3), 100.0))
        pig.create_from_array("4/Metallicity", np.full(5, 0.01))
        pig.create_from_array("4/StarFormationTime", np.full(5, 0.11))
        pig.create_from_array("4/Position", np.arange(15.0).reshape(5, 3))
        pig.create_from_array("4/Velocity", np.zeros((5, 3)))

    # Write the sunset file
    with bigfile.BigFile(str(tmp_path / "sunset_208"), create=True) as sunset:
        sunset.create_from_array("4/MetSurfaceDensity", np.zeros(5))

    return str(tmp_path) + "/"


def test_data_holder_units(bluetides_folder):
    """Test the data holder sorts by accretion rate and converts units."""
    holder = BlueTidesDataHolder(
        "7",
        bluetides_data_folder=bluetides_folder,
        end_of_arr=2,
    )

    # The black holes should be sorted by descending accretion rate, with
    # each pointing at its own FOF group
    assert np.array_equal(holder.bhid, [20, 10])
    assert np.array_equal(holder.offsetIndex, [1, 0])

    # The accretion rates should be plain numbers in Msun / yr (one internal
    # unit is 1e10 Msun / (kpc / (km / s)) = 10.227 Msun / yr)
    assert np.allclose(holder.bhar, [2e-3 * 10.2271, 1e-3 * 10.2271])

    # A star formed at a=0.11 and seen at z=7 should be 135.7 Myr old
    assert np.isclose(holder.gen_SFT_to_age(0.11), 135.7e6, rtol=1e-3)


def test_load_bluetides(bluetides_folder):
    """Test a galaxy loads with ages in Myr and smoothing lengths in kpc."""
    galaxy = load_BlueTides(
        "7",
        bluetides_data_folder=bluetides_folder,
        end_arr=2,
        galaxy_bhid=[10],
    )[0]
    stars = galaxy.stars

    # We should have the 3 stars from the first FOF group
    assert stars.nparticles == 3
    assert np.allclose(stars.ages.to("Myr").value, 135.7, rtol=1e-3)
    assert np.allclose(
        stars.smoothing_lengths.to("kpc").value,
        1.5 / 0.697 / 8.0,
    )


def test_load_bluetides_last_group(bluetides_folder):
    """Test the galaxy in the last FOF group gets all of its stars."""
    galaxy = load_BlueTides(
        "7",
        bluetides_data_folder=bluetides_folder,
        end_arr=2,
        galaxy_bhid=[20],
    )[0]
    stars = galaxy.stars

    # We should have the 2 stars from the second (and last) FOF group, which
    # are the last 2 rows of the positions (in proper kpc)
    assert stars.nparticles == 2
    assert np.allclose(
        stars.coordinates.to("kpc").value,
        np.arange(15.0).reshape(5, 3)[3:] / 0.697 / 8.0,
    )
    assert np.allclose(stars.metallicities, 0.01)
