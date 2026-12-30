Thread Scaling
==============

Thread scaling tests measure how performance improves when using more OpenMP threads within a single process on a **fixed problem size**. These benchmarks show the parallel efficiency of Synthesizer's OpenMP implementation for computationally intensive operations. For scaling the Pipeline across processes with MPI, see :doc:`mpi_scaling`.

The performance should scale with the number of threads used, up to the number of physical cores on your machine. Beyond the physical core count, you may see diminishing returns due to hyperthreading overhead.

Note that super-linear scaling can appear in low-cost operations due to run-to-run variance, cache effects, and scheduling overheads becoming less dominant. These cases should be interpreted as measurement noise around near-linear scaling, not as true algorithmic better-than-linear scaling. We use averaging and a low-threshold filter to reduce clutter, but small operations remain noisier than dominant kernels.

All tests were run on a COSMA8 node (two AMD EPYC 7763 processors) with up to 32 threads, with the NUMA interleave policy enabled (see :doc:`performance`).


Integrated Spectra Scaling
---------------------------

Generating integrated (galaxy-level) spectra from 1,000,000 stellar particles with varying thread counts.

.. code-block:: bash

    python strong_scaling_int_spectra.py --basename exclusive_docs --nstars 1000000 \
        --max_threads=32 --average_over 10 --low_thresh 0.01

.. image:: https://raw.githubusercontent.com/synthesizer-project/synventory/main/profiling/thread_scaling/exclusive_docs_int_spectra_cic_totThreads32_nstars1000000.png
    :width: 75%
    :align: center

Particle Spectra Scaling
-------------------------

Generating per-particle spectra from 10,000 stellar particles with varying thread counts.

.. code-block:: bash

    python strong_scaling_part_spectra.py --basename exclusive_docs --nstars 10000 \
        --max_threads=32 --average_over 10 --low_thresh 0.01

.. image:: https://raw.githubusercontent.com/synthesizer-project/synventory/main/profiling/thread_scaling/exclusive_docs_part_spectra_cic_totThreads32_nstars10000_float64.png
   :width: 75%
   :align: center

Line-Of-Sight (LOS) Column Density Scaling
-------------------------------------------

Computing LOS column densities for 1,000,000 star and 1,000,000 gas particles with varying thread counts.

.. code-block:: bash

    python strong_scaling_los_col_den.py --basename exclusive_docs --nstars 1000000 \
        --ngas 1000000 --max_threads=32 --average_over 10 --low_thresh 0.01

.. image:: https://raw.githubusercontent.com/synthesizer-project/synventory/main/profiling/thread_scaling/exclusive_docs_los_column_density_totThreads32_nstars1000000_ngas1000000.png
   :width: 75%
   :align: center

Smoothed Imaging Scaling
-------------------------

Generating smoothed images from 1,000,000 stellar particles with varying thread counts.

.. code-block:: bash

    python strong_scaling_images.py --basename exclusive_docs --nstars 1000000 \
        --max_threads=32 --average_over 10 --low_thresh 0.01

.. image:: https://raw.githubusercontent.com/synthesizer-project/synventory/main/profiling/thread_scaling/exclusive_docs_images_totThreads32_nstars1000000.png
   :width: 75%
   :align: center

Spectral Data Cube Scaling
--------------------------

Generating a smoothed spectral data cube (100 x 100 pixels) from 10,000 stellar particles with varying thread counts. Pass ``--type hist`` for a histogram cube.

.. code-block:: bash

    python spectral_cube_strong_scaling.py --basename exclusive_docs --nstars 10000 \
        --max_threads=32 --average_over 10 --low_thresh 0.01 --type smoothed

.. image:: https://raw.githubusercontent.com/synthesizer-project/synventory/main/profiling/thread_scaling/exclusive_docs_smoothed_data_cube_totThreads32_nstars10000.png
   :width: 75%
   :align: center

Considerations
--------------

**Ideal Thread Scaling**: With N threads, the runtime should be 1/N of the single-threaded time (i.e., perfect linear speedup). In practice, parallel overhead and serial portions of the code limit this ideal scaling.

**Practical Considerations**:

- **Physical cores matter**: Performance typically plateaus after using all physical cores
- **Hyperthreading**: Using more threads than physical cores may provide marginal improvements but can introduce overhead
- **Operation-dependent**: Different operations have different parallel efficiencies
  
  - Spectra generation: Excellent scaling (compute-bound, minimal communication)
  - LOS column density: Good scaling (some spatial dependency)
  - Imaging: Good scaling (the image is cut into tiles so threads never share pixels; with few particles the fixed cost of a call limits the total)
  - Spectral data cubes: Good scaling with the NUMA interleave policy enabled, moderate without it (memory-bound, the particle spectra and the cube are each far bigger than the caches)

- **Memory bandwidth**: Very high thread counts may be limited by memory bandwidth rather than compute

**Recommended Thread Counts**:

For most use cases, use **4-8 threads** for good performance without excessive resource consumption. For dedicated analysis on HPC systems, you can use up to the number of **physical cores** (typically 16-64 on modern HPC nodes).

Profiling Scripts
-----------------

The thread scaling tests can be reproduced using the scripts in the `profiling/scaling directory <https://github.com/synthesizer-project/synthesizer/tree/main/profiling/scaling>`_. See the repository for the full set of thread scaling profiling scripts.
