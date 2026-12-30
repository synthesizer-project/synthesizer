"""A script to test the strong scaling of the spectral data cube calculation.

Usage:
    python spectral_cube_strong_scaling.py --basename test --max_threads 8
       --nstars 10**4 --type smoothed
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import Planck18
from unyt import Msun, Myr, kpc

from synthesizer import Grid, set_default_out_dtype
from synthesizer.emission_models import IncidentEmission
from synthesizer.instruments import IntegratedFieldUnit
from synthesizer.kernel_functions import Kernel
from synthesizer.parametric import SFH, ZDist
from synthesizer.parametric import Stars as ParametricStars
from synthesizer.particle.particles import CoordinateGenerator
from synthesizer.particle.stars import sample_sfzh
from synthesizer.particle.utils import calculate_smoothing_lengths
from synthesizer.utils.operation_timers import timer
from synthesizer.utils.profiling_utils import run_scaling_test

plt.rcParams["font.family"] = "DeJavu Serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

# Set the seed
np.random.seed(42)


def cube_strong_scaling(
    basename,
    out_dir,
    max_threads,
    nstars,
    average_over,
    low_thresh,
    paper_style,
    grid_precision,
    cube_type,
):
    """Profile the cpu time usage of the spectral data cube calculation.

    Args:
        basename (str):
            The basename of the output files.
        out_dir (str):
            The directory to write the log and plot to.
        max_threads (int):
            The maximum number of threads to test.
        nstars (int):
            The number of star particles to make the data cube from.
        average_over (int):
            The number of times to average each thread count over.
        low_thresh (float):
            The lower threshold on the time for an operation to be plotted.
        paper_style (bool):
            Whether to make the paper sized version of the plot.
        grid_precision (str):
            The precision to load the grid with (float32 or float64).
        cube_type (str):
            The type of data cube to make (smoothed or hist).
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # Define the grid
    grid_name = "test_grid"

    grid = Grid(grid_name, use_precision=grid_precision)

    # Get the emission model
    model = IncidentEmission(grid)
    model.set_per_particle(True)

    # Define the IFU (here we arbitrarily make the cube 100 pixels along an
    # axis, on the grid's own wavelengths)
    fov = 30 * kpc
    ifu = IntegratedFieldUnit(
        label="profile_ifu",
        lam=grid.lam,
        resolution=fov / 100,
    )

    # Generate the star formation metallicity history
    mass = 10**10 * Msun
    param_stars = ParametricStars(
        grid.log10ages,
        grid.metallicities,
        sf_hist=SFH.Constant(100 * Myr),
        metal_dist=ZDist.Normal(0.005, 0.01),
        initial_mass=mass,
    )

    # Generate some random coordinates
    coords = (
        CoordinateGenerator.generate_3D_gaussian(
            nstars,
            mean=np.array([50, 50, 50]),
            cov=np.array([[10, 0, 0], [0, 10, 0], [0, 0, 10]]),
        )
        * kpc
    )

    # Calculate the smoothing lengths
    smls = calculate_smoothing_lengths(coords, num_neighbours=56)

    # Sample the SFZH, producing a Stars object
    # we will also pass some keyword arguments for attributes
    # we will need for the data cube
    stars = sample_sfzh(
        param_stars.sfzh,
        param_stars.log10ages,
        param_stars.log10metallicities,
        nstars,
        coordinates=coords,
        smoothing_lengths=smls,
        redshift=1,
        centre=np.array([50, 50, 50]) * kpc,
    )

    # Get the spectra
    stars.get_spectra(
        model,
        nthreads=max_threads,
    )

    # Get the kernel
    kernel = Kernel().get_kernel()

    # Get a data cube first to get over any overhead due to linking the
    # first time the function is called
    print("Initial data cube calculation")
    stars.get_data_cube(
        "incident",
        fov=fov,
        instrument=ifu,
        cube_type=cube_type,
        kernel=kernel,
        cosmo=Planck18,
        nthreads=max_threads,
    )
    print()

    # Define the log and plot output paths
    log_outpath = (
        f"{out_dir}/{basename}_{cube_type}_data_cube_"
        f"totThreads{max_threads}_nstars{nstars}.log"
    )
    plot_outpath = (
        f"{out_dir}/{basename}_{cube_type}_data_cube_"
        f"totThreads{max_threads}_nstars{nstars}.png"
    )

    def get_data_cube(**kwargs):
        """Make the data cube, then free it.

        Giving the cube's memory back is not free (for a big cube it rivals
        making a histogram cube). The stars keep hold of their latest cube,
        so left alone it would be freed, untimed, when the next call
        replaces it. We drop it here instead, where the timers can see it.

        Args:
            **kwargs (dict):
                Keyword arguments passed to get_data_cube by the scaling
                test (the number of threads).
        """
        # Make the data cube
        cube = stars.get_data_cube(
            "incident",
            fov=fov,
            instrument=ifu,
            cube_type=cube_type,
            kernel=kernel,
            cosmo=Planck18,
            **kwargs,
        )

        # Free it (the stars cache it too, so let go of both)
        with timer("Freeing the data cube"):
            stars.data_cubes_lnu.clear()
            stars.data_cubes_fnu.clear()
            del cube

    # Run the scaling test
    run_scaling_test(
        max_threads,
        average_over,
        log_outpath,
        plot_outpath,
        get_data_cube,
        {},
        total_msg="Generating data cube",
        low_thresh=low_thresh,
        paper_style=paper_style,
    )


if __name__ == "__main__":
    # Get the command line args
    args = argparse.ArgumentParser()

    args.add_argument(
        "--basename",
        type=str,
        default="test",
        help="The basename of the output files.",
    )

    args.add_argument(
        "--out_dir",
        type=str,
        default="./",
        help="The output directory for the log and plot files."
        " Defaults to the current directory.",
    )

    args.add_argument(
        "--max_threads",
        type=int,
        default=8,
        help="The maximum number of threads to use.",
    )

    args.add_argument(
        "--nstars",
        type=int,
        default=10**5,
        help="The number of stars to use in the simulation.",
    )

    args.add_argument(
        "--average_over",
        type=int,
        default=10,
        help="The number of times to average over.",
    )

    args.add_argument(
        "--low_thresh",
        type=float,
        default=0.01,
        help="the lower threshold on time for an operation to "
        "be included in the scaling test plot.",
    )
    args.add_argument(
        "--paper_style",
        action="store_true",
        help="Use the paper style for the plot (legend below the plot and "
        "smaller proportions).",
    )

    args.add_argument(
        "--grid-precision",
        choices=("float32", "float64"),
        default="float64",
        help="Precision to load the grid arrays at. float32 halves the grid "
        "read traffic in the extraction kernels.",
    )

    args.add_argument(
        "--out-dtype",
        choices=("float32", "float64"),
        default=None,
        help="Requested output precision. Defaults to the global default.",
    )
    args.add_argument(
        "--type",
        type=str,
        default="smoothed",
        choices=["smoothed", "hist"],
        help="What type of spectral data cube to make, smoothed or hist.",
    )
    args = args.parse_args()

    # Set the global output precision if one was requested
    if args.out_dtype is not None:
        set_default_out_dtype(np.dtype(args.out_dtype))

    # Check for atomic timing
    from synthesizer import check_atomic_timing

    if not check_atomic_timing():
        raise RuntimeError(
            "Atomic timing not available. Recompile with: "
            "ATOMIC_TIMING=1 pip install -e ."
        )

    cube_strong_scaling(
        args.basename,
        args.out_dir,
        args.max_threads,
        args.nstars,
        args.average_over,
        args.low_thresh,
        args.paper_style,
        args.grid_precision,
        args.type,
    )
