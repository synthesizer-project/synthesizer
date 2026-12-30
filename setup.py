"""Setup file for synthesizer.

Most of the build is defined in pyproject.toml but C extensions are not
supported in pyproject.toml yet. To enable the compilation of the C extensions
we use the legacy setup.py. This is ONLY used for the C extensions.

This script enables the user to override the CFLAGS and LDFLAGS environment
variables to pass custom flags to the compiler and linker. It also enables the
definition of preprocessing flags that can then be used in the C code.

Example:
    To build the C extensions with debugging checks enabled, run the following
    command:

    ```bash
    WITH_DEBUGGING_CHECKS=1 pip install .
    ```

    To build the C extensions with custom compiler flags, run the following
    command:

    ```bash
    CFLAGS="-O3 -march=native" pip install .
    ```

    To build for the instruction set of the machine doing the build, which is
    worth roughly a doubling of vector width on any current HPC CPU, run:

    ```bash
    NATIVE=1 pip install .
    ```

    The resulting binary will not run on an older CPU, so only use it when the
    build machine and the run machine have the same architecture.
"""

import logging
import os
import sys
import tempfile
from datetime import datetime
from distutils.ccompiler import new_compiler

import numpy as np
from setuptools import Extension, find_packages, setup
from setuptools.errors import CompileError


def has_flags(compiler, flags):
    """Check whether the C compiler allows for a flag to be passed.

    This is tested by compiling a small temporary test program.

    Args:
        compiler (distutils.ccompiler.CCompiler):
            The loaded C compiler.
        flags (list):
            A list of compiler flags to test the compiler with.

    Returns:
        bool
            Success/Failure
    """
    # Attempt to compile a temporary C file
    with tempfile.NamedTemporaryFile("w", suffix=".c") as f:
        f.write("int main (int argc, char **argv) { return 0; }")
        try:
            compiler.compile([f.name], extra_postargs=flags)
        except CompileError:
            return False
    return True


def create_extension(
    name,
    sources,
    compile_flags=[],
    links=[],
    include_dirs=[],
):
    """Create a C extension module.

    Args:
        name (str):
            The name of the extension module.
        sources (list):
            A list of source files to compile.
        compile_flags (list):
            A list of compiler flags to pass to the compiler.
        links (list):
            A list of linker flags to pass to the linker.
        include_dirs (list):
            A list of directories to search for header files.

    Returns:
        Extension:
            The extension module.
    """
    logger.info(
        f"### Creating extension {name} with compile args: "
        f"{compile_flags} and link args: {links}"
    )
    return Extension(
        name,
        sources=sources,
        include_dirs=[np.get_include()] + include_dirs,
        extra_compile_args=compile_flags + ["-std=c++17"],
        extra_link_args=links,
        language="c++",
    )


# Get environment variables we'll need for optional features and flags
CFLAGS = os.environ.get("CFLAGS", "")
LDFLAGS = os.environ.get("LDFLAGS", "")
INCLUDES = os.environ.get("EXTRA_INCLUDES", "")
WITH_OPENMP = os.environ.get("WITH_OPENMP", "")
WITH_DEBUGGING_CHECKS = "ENABLE_DEBUGGING_CHECKS" in os.environ
RUTHLESS = "RUTHLESS" in os.environ
NATIVE = os.environ.get("NATIVE", "0").lower() in ("1", "true", "yes", "on")
ATOMIC_TIMING = "ATOMIC_TIMING" in os.environ

# Define the log file
LOG_FILE = "build_synth.log"

# Set up logging (this allows us to log messages directly to a file during
# the build)
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger()
file_handler = logging.FileHandler(LOG_FILE)
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(message)s")
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Include a log message for the start of the build
logger.info("\n")
logger.info("### Building synthesizer C extensions")

# Log the Python version
logger.info(f"### Python version: {sys.version}")

# Log the time and date the build started
current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
logger.info(f"### Build started: {current_time}")

# Tell the user lines starting with '###' are log messages from setup.py
logger.info(
    "### Log messages starting with '###' are from setup.py, "
    "other messages are from the build process."
)

# Log the system platform
logger.info(f"### System platform: {sys.platform}")

# Report the environment variable
logger.info(f"### CFLAGS: {CFLAGS}")
logger.info(f"### LDFLAGS: {LDFLAGS}")
logger.info(f"### WITH_OPENMP: {WITH_OPENMP}")
logger.info(f"### NATIVE: {NATIVE}")
logger.info(f"### EXTRA_INCLUDES: {INCLUDES}")
if WITH_DEBUGGING_CHECKS:
    logger.info(f"### WITH_DEBUGGING_CHECKS: {WITH_DEBUGGING_CHECKS}")

# Create a compiler instance
compiler = new_compiler()

# Determine the platform-specific default compiler and linker flags
if sys.platform == "darwin":  # macOS
    default_compile_flags = [
        "-Wall",
        "-O3",
        "-ffast-math",
        "-g",
    ]
    default_link_args = ["-L/usr/local/lib"]
    include_dirs = ["/usr/local/include"]
elif sys.platform == "win32":  # windows
    default_compile_flags = [
        "/Ox",
        "/fp:fast",
    ]
    default_link_args = []
    include_dirs = []
else:  # Unix-like systems (Linux)
    default_compile_flags = [
        "-Wall",
        "-O3",
        "-ffast-math",
        "-g",
    ]
    default_link_args = [
        "-L/usr/lib/",
        "-L/usr/lib64/",
    ]
    include_dirs = ["/usr/include"]

# Add OpenMP flags if requested
if len(WITH_OPENMP) > 0:
    # If WITH_OPENMP is a path add it to the includes and link args
    if os.path.exists(WITH_OPENMP):
        include_dirs.append(f"{WITH_OPENMP}/include")
        default_link_args.append(f"-L{WITH_OPENMP}/lib")
    if sys.platform == "darwin":
        default_compile_flags.append("-Xpreprocessor")
        default_compile_flags.append("-fopenmp")
        default_link_args.append("-lomp")
    elif sys.platform == "win32":
        default_compile_flags.append("/openmp")
    else:
        default_compile_flags.append("-fopenmp")
        default_link_args.append("-lgomp")
    default_compile_flags.append("-DWITH_OPENMP")

# If RUTHLESS is set, add all the flags to convert warnings to errors and
# enable all warnings
if RUTHLESS:
    if sys.platform == "darwin":
        default_compile_flags.append("-Werror")
        default_compile_flags.append("-Wall")
        default_compile_flags.append("-Wextra")
    elif sys.platform == "win32":
        default_compile_flags.append("/WX")
        default_compile_flags.append("/Wall")
    else:
        default_compile_flags.append("-Werror")
        default_compile_flags.append("-Wall")
        default_compile_flags.append("-Wextra")

# Target the build machine's own instruction set when asked. Without this the
# compiler emits the baseline for the architecture, which on x86-64 means SSE2
# only: 128-bit vectors, half the width of the AVX2 every current HPC CPU has.
# The flag is opt-in because the resulting binary will not run on an older CPU,
# which matters when the login node and the compute nodes differ or when a
# wheel is being built.
if NATIVE:
    if sys.platform == "win32":
        arch_flags = ["/arch:AVX2"]
    elif sys.platform == "darwin":
        arch_flags = ["-mcpu=native"]
    else:
        arch_flags = ["-march=native", "-mtune=native"]
    if has_flags(compiler, arch_flags):
        default_compile_flags.extend(arch_flags)
    else:
        logger.info(f"### NATIVE requested but {arch_flags} not supported")

# Extensions are shared libraries, so by default the compiler must assume any
# global function can be interposed at load time and routes internal calls
# through the PLT. Nothing here is meant to be interposed, and switching it off
# lets those calls inline.
if sys.platform not in ("win32", "darwin"):
    if has_flags(compiler, ["-fno-semantic-interposition"]):
        default_compile_flags.append("-fno-semantic-interposition")

# Warn when the build is left on the baseline target, since that halves the
# usable vector width on every kernel.
if not NATIVE and not any(
    f.startswith(("-march", "-mcpu", "-mavx", "/arch")) for f in CFLAGS.split()
):
    logger.info(
        "### No architecture flag set: building for the baseline target of "
        "this architecture, so machine-specific vector instructions are "
        "unused. Set NATIVE=1, or an explicit target in CFLAGS, to enable "
        "them."
    )

# Get user specified flags
compile_flags = CFLAGS.split()
link_args = LDFLAGS.split()

# If no flags are specified, use the default flags
compile_flags.extend(default_compile_flags)
link_args.extend(default_link_args)

# Add the extra include directories
include_dirs += INCLUDES.split()

# Add preprocessor flags
if WITH_DEBUGGING_CHECKS:
    compile_flags.append("-DWITH_DEBUGGING_CHECKS")
if ATOMIC_TIMING:
    compile_flags.append("-DATOMIC_TIMING")

# Report the flags we will use
logger.info(f"### Using compile flags: {compile_flags}")
logger.info(f"### Using link args: {link_args}")
logger.info(f"### Using include directories: {include_dirs}")

# Define the extension modules
extensions = [
    create_extension(
        "synthesizer.extensions.timers",
        ["src/synthesizer/extensions/timers.cpp"],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.openmp_check",
        ["src/synthesizer/extensions/openmp_check.cpp"],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.atomic_timing_check",
        ["src/synthesizer/extensions/atomic_timing_check.cpp"],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.kernel",
        [
            "src/synthesizer/extensions/kernel_extensions/kernel_bindings.cpp",
            "src/synthesizer/extensions/kernel_extensions/projected_kernel.cpp",
            "src/synthesizer/extensions/kernel_extensions/truncated_kernel.cpp",
            "src/synthesizer/extensions/kernel_extensions/overlap_kernel.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs + ["src/synthesizer/extensions"],
    ),
    create_extension(
        "synthesizer.extensions.grid_interpolation",
        [
            "src/synthesizer/extensions/grid_interpolation.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.reductions",
        [
            "src/synthesizer/extensions/reductions.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/timers.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.spectra_operations",
        [
            "src/synthesizer/extensions/spectra_operations.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/timers.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.observed_spectra",
        [
            "src/synthesizer/extensions/observed_spectra.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/timers.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.integrated_spectra",
        [
            "src/synthesizer/extensions/integrated_spectra.cpp",
            "src/synthesizer/extensions/weights.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.parametric_spectra",
        [
            "src/synthesizer/extensions/parametric_spectra.cpp",
            "src/synthesizer/extensions/pop_props.cpp",
            "src/synthesizer/extensions/weights.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.particle_spectra",
        [
            "src/synthesizer/extensions/particle_spectra.cpp",
            "src/synthesizer/extensions/weights.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/reductions.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.doppler_particle_spectra",
        [
            "src/synthesizer/extensions/doppler_particle_spectra.cpp",
            "src/synthesizer/extensions/weights.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/reductions.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.imaging.extensions.image",
        [
            "src/synthesizer/imaging/extensions/image.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/octree.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.imaging.extensions.spectral_cube",
        [
            "src/synthesizer/imaging/extensions/spectral_cube.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/octree.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.sfzh",
        [
            "src/synthesizer/extensions/sfzh.cpp",
            "src/synthesizer/extensions/weights.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.column_density",
        [
            "src/synthesizer/extensions/column_density.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/octree.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.integration",
        [
            "src/synthesizer/extensions/integration_py.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.extensions.photometry",
        [
            "src/synthesizer/extensions/photometry.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/cpp_to_python.cpp",
            "src/synthesizer/extensions/part_props.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/grid_props.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.imaging.extensions.parametric_image",
        [
            "src/synthesizer/imaging/extensions/parametric_image.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
    create_extension(
        "synthesizer.imaging.extensions.circular_aperture",
        [
            "src/synthesizer/imaging/extensions/circular_aperture.cpp",
            "src/synthesizer/extensions/property_funcs.cpp",
            "src/synthesizer/extensions/numpy_init.cpp",
            "src/synthesizer/extensions/python_to_cpp.cpp",
        ],
        compile_flags=compile_flags,
        links=link_args,
        include_dirs=include_dirs,
    ),
]

# Setup configuration
setup(
    ext_modules=extensions,
    # --- add these lines ---
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    package_data={
        "synthesizer": ["default_units.yml", "units_changelog.yml"],
        "synthesizer.downloader": ["_data_ids.yml"],
    },
    install_requires=[
        "platformdirs>=2.0",
        "PyYAML>=5.1",
    ],
)
