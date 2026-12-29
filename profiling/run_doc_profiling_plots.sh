#!/bin/bash
#
# Generate ALL profiling plots for documentation
#
# This script runs the complete profiling suite and generates all plots used in
# the performance documentation:
#   - Pipeline profiling (timing and memory)
#   - Particle and wavelength scaling
#   - Parametric population and wavelength scaling
#   - Strong scaling (thread count)
#
# Can be run from anywhere:
#     bash profiling/run_doc_profiling_plots.sh  (from repo root)
#     ./run_doc_profiling_plots.sh               (from profiling/ directory)
#
# Requirements:
#   - Test grids downloaded (synthesizer-download --test-grids)
#   - Python environment with synthesizer installed
#   - Synthesizer compiled with ATOMIC_TIMING flag:
#       ATOMIC_TIMING=1 pip install -e .
#   - At least 16 GB RAM recommended for larger particle counts
#   - HPC system with 32+ threads recommended for strong scaling tests
#
# Runtime: ~30-45 minutes on AMD EPYC 7542 (8-32 threads)
#   - Pipeline profiling: ~15-20 minutes
#   - Particle/wavelength scaling: ~10-15 minutes
#   - Strong scaling: ~5-10 minutes
#

set -e # Exit on error

# Default values
PIPELINE_THREADS=8
SCALING_THREADS=8
STRONG_THREADS=32
STRONG_AVERAGES=10
GRID_PRECISION=float64
STRONG_NUMA_INTERLEAVE=0
OUTPUT_ROOT="profiling/outputs"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
	case $1 in
	--pipeline-threads)
		PIPELINE_THREADS="$2"
		shift 2
		;;
	--scaling-threads)
		SCALING_THREADS="$2"
		shift 2
		;;
	--strong-threads)
		STRONG_THREADS="$2"
		shift 2
		;;
	--strong-averages)
		STRONG_AVERAGES="$2"
		shift 2
		;;
	--grid-precision)
		GRID_PRECISION="$2"
		shift 2
		;;
	--output-dir)
		OUTPUT_ROOT="$2"
		shift 2
		;;
	--strong-numa-interleave)
		STRONG_NUMA_INTERLEAVE=1
		shift
		;;
	-h | --help)
		echo "Usage: $0 [OPTIONS]"
		echo ""
		echo "Options:"
		echo "  --pipeline-threads N    Number of threads for pipeline profiling (default: 8)"
		echo "  --scaling-threads N     Number of threads for particle/wavelength scaling (default: 8)"
		echo "  --strong-threads N      Max threads for strong scaling tests (default: 32)"
		echo "  --strong-averages N     Number of averages for strong scaling (default: 10)"
		echo "  --grid-precision DTYPE  Precision to load the grid at, float32 or"
		echo "                          float64 (default: float64)"
		echo "  --output-dir PATH       Output root directory (default: profiling/outputs)"
		echo "  --strong-numa-interleave"
		echo "                          Interleave memory across NUMA domains for the"
		echo "                          strong scaling tests only"
		echo "  -h, --help             Show this help message"
		echo ""
		echo "Examples:"
		echo "  # Run with default settings (8 threads for pipeline, 32 for strong scaling)"
		echo "  bash profiling/run_doc_profiling_plots.sh"
		echo ""
		echo "  # Run with 16 threads for pipeline profiling"
		echo "  bash profiling/run_doc_profiling_plots.sh --pipeline-threads 16"
		echo ""
		echo "  # Run with 32 threads everywhere"
		echo "  bash profiling/run_doc_profiling_plots.sh --pipeline-threads 32 --scaling-threads 32"
		exit 0
		;;
	*)
		echo "Unknown option: $1"
		echo "Use --help for usage information"
		exit 1
		;;
	esac
done

# Determine the script directory and repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Change to repository root
cd "$REPO_ROOT"

echo "========================================"
echo "Configuration"
echo "========================================"
echo "Working directory: $REPO_ROOT"
echo "Pipeline threads: $PIPELINE_THREADS"
echo "Scaling threads: $SCALING_THREADS"
echo "Strong scaling max threads: $STRONG_THREADS"
echo "Strong scaling averages: $STRONG_AVERAGES"
echo "Output root: $OUTPUT_ROOT"
echo "Strong scaling NUMA interleave: $STRONG_NUMA_INTERLEAVE"
echo ""

# Check we're in the right place
if [ ! -d "profiling" ] || [ ! -d "docs" ]; then
	echo "Error: Cannot find profiling/ and docs/ directories"
	echo "This script must be in the profiling/ directory of the synthesizer repository"
	exit 1
fi

echo "========================================"
echo "Pipeline Profiling - Timing"
echo "========================================"

TIMING_DIR="$OUTPUT_ROOT/timing"
MEMORY_DIR="$OUTPUT_ROOT/memory"
TIMING_ANALYSIS_DIR="$OUTPUT_ROOT/timing_analysis"
MEMORY_ANALYSIS_DIR="$OUTPUT_ROOT/memory_analysis"
# The final plots, grouped as they are in synventory
PIPELINE_PLOTS_DIR="$OUTPUT_ROOT/pipeline"
PROBLEM_SIZE_DIR="$OUTPUT_ROOT/problem_size"
PARAMETRIC_DIR="$OUTPUT_ROOT/parametric"
THREAD_SCALING_DIR="$OUTPUT_ROOT/thread_scaling"

mkdir -p "$TIMING_DIR" "$MEMORY_DIR" "$TIMING_ANALYSIS_DIR" "$MEMORY_ANALYSIS_DIR" "$PIPELINE_PLOTS_DIR" "$PROBLEM_SIZE_DIR" "$PARAMETRIC_DIR" "$THREAD_SCALING_DIR"

# Run Pipeline timing profiling for different particle counts
for npart in 100 500 1000 5000 10000 100000; do
	echo "Running timing profiling for ${npart} particles..."
	python profiling/pipeline/profile_timing.py \
		--basename "npart_${npart}" \
		--nparticles ${npart} \
		--ngalaxies 10 \
		--nthreads $PIPELINE_THREADS \
		--out_dir "$TIMING_DIR" \
		--grid-precision $GRID_PRECISION \
		--out-dtype $GRID_PRECISION \
		--include-observer-frame
done

echo ""
echo "========================================"
echo "Pipeline Profiling - Memory"
echo "========================================"

# Run Pipeline memory profiling with appropriate sampling frequencies
# Higher frequencies for shorter runs to get good temporal resolution
python profiling/pipeline/profile_memory.py \
	--basename "npart_100" \
	--nparticles 100 \
	--ngalaxies 10 \
	--nthreads $PIPELINE_THREADS \
	--out_dir "$MEMORY_DIR" \
	--sample-freq 5000 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION \
	--include-observer-frame

python profiling/pipeline/profile_memory.py \
	--basename "npart_500" \
	--nparticles 500 \
	--ngalaxies 10 \
	--nthreads $PIPELINE_THREADS \
	--out_dir "$MEMORY_DIR" \
	--sample-freq 3000 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION \
	--include-observer-frame

python profiling/pipeline/profile_memory.py \
	--basename "npart_1000" \
	--nparticles 1000 \
	--ngalaxies 10 \
	--nthreads $PIPELINE_THREADS \
	--out_dir "$MEMORY_DIR" \
	--sample-freq 2000 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION \
	--include-observer-frame

python profiling/pipeline/profile_memory.py \
	--basename "npart_5000" \
	--nparticles 5000 \
	--ngalaxies 10 \
	--nthreads $PIPELINE_THREADS \
	--out_dir "$MEMORY_DIR" \
	--sample-freq 1000 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION \
	--include-observer-frame

python profiling/pipeline/profile_memory.py \
	--basename "npart_10000" \
	--nparticles 10000 \
	--ngalaxies 10 \
	--nthreads $PIPELINE_THREADS \
	--out_dir "$MEMORY_DIR" \
	--sample-freq 500 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION \
	--include-observer-frame

python profiling/pipeline/profile_memory.py \
	--basename "npart_100000" \
	--nparticles 100000 \
	--ngalaxies 10 \
	--nthreads $PIPELINE_THREADS \
	--out_dir "$MEMORY_DIR" \
	--sample-freq 250 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION \
	--include-observer-frame

echo ""
echo "========================================"
echo "Analysing Results and Generating Plots"
echo "========================================"

# Analyse timing results
echo "Generating timing analysis plots..."
python profiling/pipeline/analyse_timing.py \
	--inputs \
	"$TIMING_DIR/npart_100/timing.csv" \
	"$TIMING_DIR/npart_500/timing.csv" \
	"$TIMING_DIR/npart_1000/timing.csv" \
	"$TIMING_DIR/npart_5000/timing.csv" \
	"$TIMING_DIR/npart_10000/timing.csv" \
	"$TIMING_DIR/npart_100000/timing.csv" \
	--labels "100" "500" "1000" "5000" "10000" "100000" \
	--output-dir "$TIMING_ANALYSIS_DIR"

# Analyse memory results
echo "Generating memory analysis plots..."
python profiling/pipeline/analyse_memory.py \
	--inputs \
	"$MEMORY_DIR/npart_100/memory.csv" \
	"$MEMORY_DIR/npart_500/memory.csv" \
	"$MEMORY_DIR/npart_1000/memory.csv" \
	"$MEMORY_DIR/npart_5000/memory.csv" \
	"$MEMORY_DIR/npart_10000/memory.csv" \
	"$MEMORY_DIR/npart_100000/memory.csv" \
	--labels "100" "500" "1000" "5000" "10000" "100000" \
	--output-dir "$MEMORY_ANALYSIS_DIR"

python profiling/pipeline/analyse_memory_scaling.py \
	--inputs \
	"$MEMORY_DIR/npart_100/memory.csv" \
	"$MEMORY_DIR/npart_500/memory.csv" \
	"$MEMORY_DIR/npart_1000/memory.csv" \
	"$MEMORY_DIR/npart_5000/memory.csv" \
	"$MEMORY_DIR/npart_10000/memory.csv" \
	"$MEMORY_DIR/npart_100000/memory.csv" \
	--labels 100 500 1000 5000 10000 100000 \
	--output-dir "$MEMORY_ANALYSIS_DIR"

echo ""
echo "========================================"
echo "Particle and Wavelength Scaling"
echo "========================================"

# Run the general profiling scripts using make_all_plots.py
echo "Running particle and wavelength scaling profiling..."
python profiling/general/make_all_plots.py --nthreads $SCALING_THREADS --n_averages 3 --output_dir "$PROBLEM_SIZE_DIR" \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION

echo ""
echo "========================================"
echo "Parametric Galaxy, Population and Wavelength Scaling"
echo "========================================"

# Run the parametric profiling scripts using make_all_plots.py
echo "Running parametric galaxy, population and wavelength scaling profiling..."
python profiling/parametric/make_all_plots.py --nthreads $SCALING_THREADS --n_averages 3 --output_dir "$PARAMETRIC_DIR" \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION

echo ""
echo "========================================"
echo "Strong Scaling (Thread Count)"
echo "========================================"

# Only the strong scaling tests use the NUMA interleave policy, everything
# above runs with the default first-touch placement
if [ "$STRONG_NUMA_INTERLEAVE" = 1 ]; then
	export SYNTHESIZER_NUMA_INTERLEAVE=1
fi

# Run strong scaling tests
echo "Running integrated spectra strong scaling..."
python profiling/scaling/strong_scaling_int_spectra.py \
	--basename exclusive_docs \
	--out_dir "$THREAD_SCALING_DIR" \
	--max_threads $STRONG_THREADS \
	--nstars 1000000 \
	--average_over $STRONG_AVERAGES \
	--low_thresh 0.01 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION

echo "Running particle spectra strong scaling..."
python profiling/scaling/strong_scaling_part_spectra.py \
	--basename exclusive_docs \
	--out_dir "$THREAD_SCALING_DIR" \
	--max_threads $STRONG_THREADS \
	--nstars 10000 \
	--average_over $STRONG_AVERAGES \
	--low_thresh 0.01 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION

echo "Running LOS column density strong scaling..."
python profiling/scaling/strong_scaling_los_col_den.py \
	--basename exclusive_docs \
	--out_dir "$THREAD_SCALING_DIR" \
	--max_threads $STRONG_THREADS \
	--nstars 1000000 \
	--ngas 1000000 \
	--average_over $STRONG_AVERAGES \
	--low_thresh 0.01 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION

echo "Running imaging strong scaling..."
python profiling/scaling/strong_scaling_images.py \
	--basename exclusive_docs \
	--out_dir "$THREAD_SCALING_DIR" \
	--max_threads $STRONG_THREADS \
	--nstars 10000 \
	--average_over $STRONG_AVERAGES \
	--low_thresh 0.01 \
	--grid-precision $GRID_PRECISION \
	--out-dtype $GRID_PRECISION

cp "$TIMING_ANALYSIS_DIR/timing_comparison.png" \
	"$PIPELINE_PLOTS_DIR/pipeline_timing_scaling.png"

cp "$MEMORY_ANALYSIS_DIR/memory_comparison_normalized.png" \
	"$PIPELINE_PLOTS_DIR/pipeline_memory_normalized.png"

cp "$MEMORY_ANALYSIS_DIR/memory_comparison_scaling.png" \
	"$PIPELINE_PLOTS_DIR/pipeline_memory_scaling.png"

echo ""
echo "========================================"
echo "All Profiling Complete!"
echo "========================================"
echo ""
echo "Generated plots:"
echo "  Output directories: $PIPELINE_PLOTS_DIR, $PROBLEM_SIZE_DIR, $PARAMETRIC_DIR, $THREAD_SCALING_DIR"
echo "  Pipeline Profiling ($PIPELINE_THREADS threads):"
echo "    - pipeline_timing_scaling.png"
echo "    - pipeline_memory_normalized.png"
echo "    - pipeline_memory_scaling.png"
echo "  Particle/Wavelength Scaling ($SCALING_THREADS threads):"
echo "    - nparticles_performance_*.png (5 plots)"
echo "    - wavelength_performance_*.png (2 plots)"
echo "  Parametric Scaling ($SCALING_THREADS threads):"
echo "    - parametric_ngals_performance_*.png (6 plots)"
echo "    - parametric_npops_performance_*.png (6 plots)"
echo "    - parametric_wavelength_performance_*.png (2 plots)"
echo "  Thread Scaling (up to $STRONG_THREADS threads, $STRONG_AVERAGES averages):"
echo "    - exclusive_docs_int_spectra_cic_totThreads${STRONG_THREADS}_nstars1000000.png"
echo "    - exclusive_docs_part_spectra_cic_totThreads${STRONG_THREADS}_nstars10000_${GRID_PRECISION}.png"
echo "    - exclusive_docs_los_column_density_totThreads${STRONG_THREADS}_nstars1000000_ngas1000000.png"
echo "    - exclusive_docs_images_totThreads${STRONG_THREADS}_nstars10000.png"
echo ""
echo "Copy them to synventory with profiling/move_profiling_to_synventory.sh."
echo ""
