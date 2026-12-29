"""Profile parametric memory scaling with the number of galaxies.

This script generates two separate plots (Spectra, Photometry) showing how
the size of the result objects scales from a single galaxy to 10,000
galaxies, where each galaxy is a bulge+disk (a single Stars combining two
populations).
"""

import argparse
import gc
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from synthesizer import set_default_out_dtype
from synthesizer.emission_models import IncidentEmission, PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.grid import Grid
from synthesizer.utils.operation_timers import OperationTimers

# Add pipeline profiling to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "pipeline"))
from parametric_test_data import NGALS, get_obj_size_manual, make_galaxies
from pipeline_test_data import get_test_instrument

# Set style
plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.titlesize"] = 0  # Force no titles


def measure_gals(gals, func, attr):
    """Run func on every galaxy's Stars and return the result size in GB.

    Args:
        gals (list of Galaxy):
            The galaxies.
        func (callable):
            Called with each galaxy's Stars, populating attr on it.
        attr (callable):
            Returns the object to measure from each galaxy's Stars.

    Returns:
        float:
            The size of the results in GB.
    """
    # Anything the galaxies share (e.g. the wavelength array) is only
    # counted once. The measured objects are kept alive so a temporary
    # (e.g. a tuple) can't free its id for the next galaxy's to reuse,
    # which would make seen skip it
    size = 0
    seen = set()
    measured = []
    for gal in gals:
        func(gal.stars)
        measured.append(attr(gal.stars))
        size += get_obj_size_manual(measured[-1], seen)
    return size / 1024 / 1024 / 1024  # Convert Bytes to GB


def profile_ngals_memory(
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
    model_per_pop = IncidentEmission(grid, label="int", per_population=True)

    # --- Setup Filters ---
    # Get cached instrument from pipeline_test_data (no network access)
    instrument = get_test_instrument(grid)
    filters_small = instrument.filters.select(
        *instrument.filters.filter_codes[:3]
    )
    filters_large = instrument.filters
    nfilt_small = len(filters_small.filter_codes)
    nfilt_large = len(filters_large.filter_codes)

    # Storage for results
    labels = {
        "spectra": ["Incident", "Pacman", "Incident per population"],
        "photometry": [
            f"{nfilt_small} filters",
            f"{nfilt_large} filters",
        ],
    }
    mems = {cat: {lab: [] for lab in labs} for cat, labs in labels.items()}

    for n in NGALS:
        print(f"Profiling Memory ngals={n}...")

        # Local storage for averages
        iter_mems = {
            cat: {lab: [] for lab in labs} for cat, labs in labels.items()
        }

        for i in range(n_averages):
            gals = make_galaxies(grid, n, seed=i)

            # --- 1. Spectra Profiling ---
            for name, model in (
                ("Incident", model_incident),
                ("Pacman", model_pacman),
            ):
                for gal in gals:
                    gal.stars.spectra = {}
                iter_mems["spectra"][name].append(
                    measure_gals(
                        gals,
                        lambda s, m=model: s.get_spectra(m, nthreads=nthreads),
                        lambda s: s.spectra,
                    )
                )

            # The emission of each population (kept like per particle
            # emission, alongside the integrated emission)
            for gal in gals:
                gal.stars.spectra = {}
            iter_mems["spectra"]["Incident per population"].append(
                measure_gals(
                    gals,
                    lambda s: s.get_spectra(model_per_pop, nthreads=nthreads),
                    lambda s: (s.spectra, s.population_spectra),
                )
            )

            # --- 2. Photometry Profiling ---
            # Only the photometry itself is measured, not the filters the
            # collection also holds
            for filters, nfilt in (
                (filters_small, nfilt_small),
                (filters_large, nfilt_large),
            ):
                for gal in gals:
                    gal.stars.spectra["int"].photo_lnu = {}
                iter_mems["photometry"][f"{nfilt} filters"].append(
                    measure_gals(
                        gals,
                        lambda s, f=filters: s.spectra["int"].get_photo_lnu(f),
                        lambda s: s.spectra["int"].photo_lnu.photo_lnu,
                    )
                )

            # Force garbage collection
            del gals
            gc.collect()

        # Store averages
        for cat in iter_mems:
            for label in iter_mems[cat]:
                mems[cat][label].append(np.mean(iter_mems[cat][label]))

    # --- Plotting ---
    output_dir.mkdir(parents=True, exist_ok=True)

    def make_plot(category_name):
        """Plot every measurement of a category and save the figure.

        Args:
            category_name (str):
                The category of measurements to plot.
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        data = mems[category_name]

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
        ax.set_ylabel("Result Object Size (GB)")
        ax.grid(True, alpha=0.3, which="major")
        ax.legend()

        plt.tight_layout()
        filename = (
            f"parametric_ngals_performance_memory_{category_name}_"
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

    profile_ngals_memory(
        nthreads=args.nthreads,
        n_averages=args.n_averages,
        output_dir=args.output_dir,
        grid_precision=args.grid_precision,
    )
