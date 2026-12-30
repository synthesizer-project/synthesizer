"""Run all parametric profiling scripts and collect their plots.

This script executes the following profiling scripts:
1. profile_ngals_scaling.py (Time vs N_galaxies)
2. profile_ngals_memory.py (Memory vs N_galaxies)
3. profile_npops_scaling.py (Time vs N_populations)
4. profile_npops_memory.py (Memory vs N_populations)
5. profile_wavelength_scaling.py (Time vs Wavelengths)
6. profile_wavelength_memory.py (Memory vs Wavelengths)

Generated plots are saved to the requested output directory.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_script(
    script_name,
    project_root,
    nthreads=1,
    n_averages=3,
    output_dir=Path("profiling/plots"),
    grid_precision="float64",
    out_dtype=None,
):
    """Run a profiling script, exiting if it fails.

    Args:
        script_name (str):
            The script to run (relative to profiling/parametric).
        project_root (Path):
            The root of the repository, which the script is run from.
        nthreads (int):
            The number of threads to use.
        n_averages (int):
            The number of repeats each measurement is averaged over.
        output_dir (Path):
            The directory the plots are saved in.
        grid_precision (str):
            The precision the grid arrays are loaded at.
        out_dtype (str):
            The output precision, or None for the global default.
    """
    print(
        f"Running {script_name} (nthreads={nthreads}, "
        f"n_averages={n_averages})..."
    )
    # script_name is relative to profiling/parametric dir
    script_path = Path("profiling/parametric") / script_name
    try:
        cmd = [
            sys.executable,
            str(script_path),
            "--nthreads",
            str(nthreads),
            "--n_averages",
            str(n_averages),
            "--output_dir",
            str(output_dir),
            "--grid-precision",
            grid_precision,
        ]
        if out_dtype is not None:
            cmd += ["--out-dtype", out_dtype]

        subprocess.run(
            cmd,
            check=True,
            cwd=project_root,
        )
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
        sys.exit(1)


def make_all_plots(
    nthreads=1,
    n_averages=3,
    output_dir=Path("profiling/plots"),
    grid_precision="float64",
    out_dtype=None,
):
    """Run all profiling scripts and collect plots in one directory.

    Args:
        nthreads (int):
            The number of threads to use.
        n_averages (int):
            The number of repeats each measurement is averaged over.
        output_dir (Path):
            The directory the plots are saved in (relative to the root of
            the repository).
        grid_precision (str):
            The precision the grid arrays are loaded at.
        out_dtype (str):
            The output precision, or None for the global default.
    """
    # Define directories
    parametric_dir = Path(__file__).parent  # profiling/parametric/
    profiling_dir = parametric_dir.parent  # profiling/
    project_root = profiling_dir.parent  # repo root
    output_dir = (project_root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # List of scripts to run (relative to profiling dir)
    scripts = [
        "profile_ngals_scaling.py",
        "profile_ngals_memory.py",
        "profile_npops_scaling.py",
        "profile_npops_memory.py",
        "profile_wavelength_scaling.py",
        "profile_wavelength_memory.py",
    ]

    # Run each script
    for script in scripts:
        run_script(
            script,
            project_root,
            nthreads=nthreads,
            n_averages=n_averages,
            output_dir=output_dir,
            grid_precision=grid_precision,
            out_dtype=out_dtype,
        )

    print(f"\nAll plots generated in {output_dir}.")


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

    make_all_plots(
        nthreads=args.nthreads,
        n_averages=args.n_averages,
        output_dir=args.output_dir,
        grid_precision=args.grid_precision,
        out_dtype=args.out_dtype,
    )
