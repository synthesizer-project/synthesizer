"""Profile parametric runtime scaling with the number of galaxies.

This script generates four separate plots (Construction, Spectra, Photometry,
Imaging) showing how parametric operations scale from a single galaxy to
10,000 galaxies, where each galaxy is a bulge+disk (a single Stars combining
two populations, each with its own morphology) and every operation loops over
the galaxies.
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from unyt import kpc

from synthesizer import set_default_out_dtype
from synthesizer.emission_models import IncidentEmission, PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.grid import Grid
from synthesizer.instruments import Instrument
from synthesizer.utils.operation_timers import OperationTimers

# Add pipeline profiling to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))
from parametric_test_data import NGALS, make_galaxies
from pipeline_test_data import get_test_instrument

# Set style
plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.titlesize"] = 0  # Force no titles


def profile_ngals(
    nthreads=1,
    n_averages=3,
    output_dir=Path("profiling/plots"),
    grid_precision="float64",
):
    """Run the profiling and save the plots.

    Args:
        nthreads (int):
            The number of threads to use.
        n_averages (int):
            The number of repeats each measurement is averaged over.
        output_dir (Path):
            The directory the plots are saved in.
        grid_precision (str):
            The precision the grid arrays are loaded at.
    """
    print(
        f"Initializing Grid and Models (nthreads={nthreads}, "
        f"n_averages={n_averages})..."
    )
    timers = OperationTimers()
    timers.reset()

    grid = Grid("test_grid", use_precision=np.dtype(grid_precision))
    n_lam = grid.nlam

    # --- Setup Models ---
    model_incident = IncidentEmission(grid, label="int")
    model_pacman = PacmanEmission(
        grid,
        tau_v=0.3,
        dust_curve=Calzetti2000(),
        fesc=0.1,
        fesc_ly_alpha=0.1,
    )

    # The emission of each population (needed for imaging populations with
    # their own morphologies)
    model_per_pop = IncidentEmission(grid, label="int", per_population=True)

    # --- Setup Instrument and Filters ---
    # Get cached instrument from pipeline_test_data (no network access)
    instrument = get_test_instrument(grid)
    filters_small = instrument.filters.select(
        *instrument.filters.filter_codes[:3]
    )
    filters_large = instrument.filters
    nfilt_small = len(filters_small.filter_codes)
    nfilt_large = len(filters_large.filter_codes)

    # --- Setup Imaging ---
    # Only the low resolution, a 1000x1000 image of every galaxy would
    # dominate the run time at 10,000 galaxies
    fov = 30 * kpc
    npix = 100
    inst = Instrument(
        "low_res",
        filters=filters_small,
        resolution=fov / npix,
    )

    # Storage for results
    labels = {
        "construction": ["Bulge+disk (SFH, ZDist)"],
        "spectra": ["Incident", "Pacman", "Incident per population"],
        "photometry": [
            f"{nfilt_small} filters",
            f"{nfilt_large} filters",
        ],
        "imaging": [f"{npix}x{npix}"],
    }
    times = {cat: {lab: [] for lab in labs} for cat, labs in labels.items()}

    for n in NGALS:
        print(f"Profiling ngals={n}...")

        # Local storage for averages
        iter_times = {
            cat: {lab: [] for lab in labs} for cat, labs in labels.items()
        }

        for i in range(n_averages):
            # --- 1. Construction Profiling ---
            start = time.perf_counter()
            gals = make_galaxies(grid, n, seed=i)
            iter_times["construction"]["Bulge+disk (SFH, ZDist)"].append(
                time.perf_counter() - start
            )

            # --- 2. Spectra Profiling ---
            for name, model in (
                ("Incident", model_incident),
                ("Pacman", model_pacman),
                ("Incident per population", model_per_pop),
            ):
                # The grid weights are cached on each Stars, clear them
                # so every timing includes computing them
                for gal in gals:
                    gal.stars.clear_weights()

                start = time.perf_counter()
                for gal in gals:
                    gal.stars.get_spectra(model, nthreads=nthreads)
                iter_times["spectra"][name].append(time.perf_counter() - start)

            # --- 3. Photometry Profiling ---
            for filters, nfilt in (
                (filters_small, nfilt_small),
                (filters_large, nfilt_large),
            ):
                start = time.perf_counter()
                for gal in gals:
                    gal.stars.spectra["int"].get_photo_lnu(
                        filters, nthreads=nthreads
                    )
                iter_times["photometry"][f"{nfilt} filters"].append(
                    time.perf_counter() - start
                )

            # --- 4. Imaging Profiling ---
            # Imaging needs the photometry of each population, since the
            # populations have their own morphologies
            for gal in gals:
                gal.stars.get_photo_lnu(filters_small)
                gal.stars.get_population_photo_lnu(filters_small)

            start = time.perf_counter()
            for gal in gals:
                gal.stars.get_images_luminosity(
                    "int",
                    fov=fov,
                    instrument=inst,
                    img_type="smoothed",
                    nthreads=nthreads,
                )
            iter_times["imaging"][f"{npix}x{npix}"].append(
                time.perf_counter() - start
            )

            # Force garbage collection
            del gals
            gc.collect()

        # Store averages
        for cat in iter_times:
            for label in iter_times[cat]:
                times[cat][label].append(np.mean(iter_times[cat][label]))

    # --- Plotting ---
    output_dir.mkdir(parents=True, exist_ok=True)

    def make_plot(category_name):
        """Plot every measurement of a category and save the figure.

        Args:
            category_name (str):
                The category of measurements to plot.
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        data = times[category_name]

        # Style cycle
        markers = ["o", "s", "d", "v", "^", "<", ">"]

        for i, (label, values) in enumerate(data.items()):
            ax.loglog(
                NGALS,
                values,
                marker=markers[i % len(markers)],
                label=label,
                linewidth=2,
            )

        ax.set_xlabel("Number of Galaxies")
        ax.set_ylabel("Time (s)")
        ax.grid(True, alpha=0.3, which="major")
        ax.legend()

        plt.tight_layout()
        filename = (
            f"parametric_ngals_performance_{category_name}_"
            f"nlam{n_lam}_nt{nthreads}.png"
        )
        out_path = output_dir / filename
        plt.savefig(out_path, dpi=300)
        print(f"Plot saved to {out_path}")
        plt.close()

    for category_name in labels:
        make_plot(category_name)
    print("Operation timing table:")
    OperationTimers.print_table()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nthreads", type=int, default=1)
    parser.add_argument("--n_averages", type=int, default=3)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("profiling/plots"),
    )
    parser.add_argument(
        "--grid-precision",
        choices=("float32", "float64"),
        default="float64",
        help="Precision to load the grid arrays at.",
    )
    parser.add_argument(
        "--out-dtype",
        choices=("float32", "float64"),
        default=None,
        help="Requested output precision. Defaults to the global default.",
    )
    args = parser.parse_args()

    # Set the global output precision if one was requested
    if args.out_dtype is not None:
        set_default_out_dtype(np.dtype(args.out_dtype))

    profile_ngals(
        nthreads=args.nthreads,
        n_averages=args.n_averages,
        output_dir=args.output_dir,
        grid_precision=args.grid_precision,
    )
