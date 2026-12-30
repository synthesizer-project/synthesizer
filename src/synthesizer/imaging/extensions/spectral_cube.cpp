/******************************************************************************
 * C functions for smoothing particle spectra into a spectral cube.
 *
 * This uses the same tiles as the image extension (see tiling.h), but a
 * spectral cube can have far more wavelengths than an image has filters, so
 * a pixel's spectrum alone can overflow the cache. Each tile therefore first
 * records the weights of the kernel pixels it contains, then applies those
 * weights one block of wavelengths at a time, keeping the working buffer
 * cache sized however many wavelengths there are. The weights are applied
 * whenever the list of them fills up, so it stays a fixed size however many
 * kernels reach a tile.
 *****************************************************************************/

/* C includes. */
#include <algorithm>
#include <cmath>
#include <vector>

/* Python includes. */
#define PY_ARRAY_UNIQUE_SYMBOL SYNTHESIZER_ARRAY_API
#define NO_IMPORT_ARRAY
#include "../../extensions/numpy_init.h"

#include <Python.h>

/* Local includes. */
#include "../../extensions/cpp_to_python.h"
#include "../../extensions/octree.h"
#include "../../extensions/property_funcs.h"
#include "../../extensions/python_to_cpp.h"
#include "../../extensions/timers.h"
#ifdef ATOMIC_TIMING
#include "../../extensions/timers_init.h"
#endif
#include "kernel_smoothing_funcs.h"
#include "tiling.h"

#ifdef WITH_OPENMP
#include <omp.h>
#endif

/* The number of wavelengths applied at once. With the tile buffer budget
 * (TILE_BUFFER_BYTES) this sets the tile size. */
#define WAVELENGTH_BLOCK 256

/* The number of kernel weights a tile records before applying them (4 MB
 * per thread). This is many more than a tile has pixels, so applying them
 * costs next to nothing extra. */
#define MAX_TILE_WEIGHTS 262144

/**
 * @brief The weight of one particle's kernel in one pixel of a tile.
 */
struct kernel_weight {

  /*! The index of the particle in the original arrays. */
  int index;

  /*! The pixel's index within the tile. */
  int pix;

  /*! The fraction of the particle's kernel in the pixel. */
  double weight;
};

/**
 * @brief Add a tile's recorded kernel weights to the spectral cube.
 *
 * The weights are applied to one block of wavelengths at a time in a cache
 * sized buffer, which is then added to the cube.
 *
 * @param weights The weights to apply.
 * @param tile The tile.
 * @param spectra The particle spectra (npart x nlam).
 * @param cube The spectral cube to populate (npix_x x npix_y x nlam).
 * @param buf The thread's accumulation buffer (tile pixels x block).
 * @param nlam The number of wavelengths.
 * @param block The number of wavelengths applied at once.
 * @param npix_y The number of pixels along the y axis.
 */
template <typename SigReal>
static void apply_tile_weights(const std::vector<kernel_weight> &weights,
                               const image_tile &tile, const SigReal *spectra,
                               SigReal *cube, std::vector<double> &buf,
                               const int nlam, const int block,
                               const int npix_y) {

  /* Get the tile's size. */
  const int tile_height = tile.j_max - tile.j_min;
  const int tile_pix = (tile.i_max - tile.i_min) * tile_height;

  /* Apply the weights one block of wavelengths at a time. */
  for (int lam0 = 0; lam0 < nlam; lam0 += block) {
    const int nb = std::min(block, nlam - lam0);

    /* Accumulate this block for every weight. */
    std::fill(buf.begin(), buf.begin() + (size_t)tile_pix * nb, 0.0);
    for (const kernel_weight &w : weights) {
      const SigReal *spec = &spectra[(size_t)w.index * nlam + lam0];
      double *pix = &buf[(size_t)w.pix * nb];
      for (int k = 0; k < nb; k++) {
        pix[k] += w.weight * static_cast<double>(spec[k]);
      }
    }

    /* Add the block to the cube (no other tile touches these pixels). */
    for (int iii = tile.i_min; iii < tile.i_max; iii++) {
      for (int jjj = tile.j_min; jjj < tile.j_max; jjj++) {
        SigReal *out = &cube[((size_t)iii * npix_y + jjj) * nlam + lam0];
        const double *pix = &buf[(size_t)((iii - tile.i_min) * tile_height +
                                          (jjj - tile.j_min)) *
                                 nb];
        for (int k = 0; k < nb; k++) {
          out[k] += static_cast<SigReal>(pix[k]);
        }
      }
    }
  }
}

/**
 * @brief Recursively record the kernel weights falling in a tile.
 *
 * Particles in a leaf are recorded together, so each particle's weights are
 * contiguous and its spectrum is reused across its pixels. Whenever the list
 * of weights fills up it is flushed (applied to the cube and emptied).
 *
 * @param c The cell to record.
 * @param tile The tile.
 * @param weights The weights recorded so far (appended to).
 * @param flush The function applying the weights and emptying the list.
 * @param threshold The threshold for the kernel.
 * @param kdim The dimension of the kernel.
 * @param kernel The kernel to use for the calculation.
 * @param norm_factor The normalisation conserving flux when truncating.
 * @param res The pixel resolution.
 */
template <typename GeomReal, typename Flush>
static void record_tile_weights(const cell<GeomReal> *c,
                                const image_tile &tile,
                                std::vector<kernel_weight> &weights,
                                Flush &flush, double threshold, int kdim,
                                const double *kernel, double norm_factor,
                                double res) {

  /* Skip cells whose kernels can't reach the tile. */
  if (!cell_reaches_tile(c, tile, threshold, res)) {
    return;
  }

  /* Recurse through split cells. */
  if (c->split) {
    for (int ip = 0; ip < 8; ip++) {
      const cell<GeomReal> *cp = &c->progeny[ip];
      if (cp->part_count > 0) {
        record_tile_weights(cp, tile, weights, flush, threshold, kdim, kernel,
                            norm_factor, res);
      }
    }
    return;
  }

  /* In a leaf, record each particle's kernel pixels inside the tile. */
  int tile_height = tile.j_max - tile.j_min;
  for (int p = 0; p < c->part_count; p++) {
    const particle<GeomReal> *part = &c->particles[p];

    /* Get the kernel's pixels in this tile (if any). */
    int i_lo, i_hi, j_lo, j_hi;
    if (!kernel_pixels_in_tile(part, tile, threshold, res, i_lo, i_hi, j_lo,
                               j_hi)) {
      continue;
    }

    /* Record the weight of every pixel the kernel reaches. */
    for (int iii = i_lo; iii <= i_hi; iii++) {
      for (int jjj = j_lo; jjj <= j_hi; jjj++) {
        double kvalue = pixel_kernel_weight(part, iii, jjj, kernel, kdim,
                                            threshold, norm_factor, res);
        if (kvalue == 0.0) {
          continue;
        }
        weights.push_back(
            {part->index,
             (iii - tile.i_min) * tile_height + (jjj - tile.j_min), kvalue});
      }
    }

    /* Is the list full? Then apply what we have and start again. */
    if (weights.size() >= MAX_TILE_WEIGHTS) {
      flush();
    }
  }
}

/**
 * @brief Populate the spectral cube tile by tile.
 *
 * The threads take the tiles in turn. For each tile the kernel weights are
 * recorded, then applied to one block of wavelengths at a time in a cache
 * sized buffer, which is added to the cube (see apply_tile_weights). A
 * tile's pixels belong to it alone, so no thread ever writes where another
 * does.
 *
 * @param spectra The particle spectra (npart x nlam).
 * @param kernel The kernel data (integrated along the z axis and softed by
 *               impact parameter).
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param threshold The threshold of the SPH kernel.
 * @param kdim The number of elements in the kernel.
 * @param norm_factor The normalisation conserving flux when truncating.
 * @param cube The spectral cube to populate (npix_x x npix_y x nlam).
 * @param nlam The number of wavelengths.
 * @param root The root of the tree.
 * @param nthreads The number of threads to use.
 */
template <typename GeomReal, typename SigReal>
static void populate_spectral_cube(const SigReal *spectra,
                                   const double *kernel, const double res,
                                   const int npix_x, const int npix_y,
                                   const double threshold, const int kdim,
                                   double norm_factor, SigReal *cube,
                                   const int nlam, cell<GeomReal> *root,
                                   const int nthreads) {

  tic("populate_spectral_cube");

  /* Size the tiles for one block of wavelengths. */
  const int block = std::min(nlam, WAVELENGTH_BLOCK);
  std::vector<image_tile> tiles =
      build_image_tiles(root, threshold, res, npix_x, npix_y, block, nthreads);

  /* The largest tile sets the size of each thread's buffer. */
  size_t max_tile_pix = 0;
  for (const image_tile &t : tiles) {
    max_tile_pix = std::max(max_tile_pix,
                            (size_t)(t.i_max - t.i_min) * (t.j_max - t.j_min));
  }

#ifdef WITH_OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
    /* Each thread reuses one buffer and one weight list for all its tiles. */
    std::vector<double> buf(max_tile_pix * block);
    std::vector<kernel_weight> weights;

#ifdef WITH_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (size_t t = 0; t < tiles.size(); t++) {
      const image_tile &tile = tiles[t];

      /* Applying the weights adds them to the cube and empties the list. */
      auto flush = [&]() {
        apply_tile_weights(weights, tile, spectra, cube, buf, nlam, block,
                           npix_y);
        weights.clear();
      };

      /* Record the tile's kernel weights (applying them whenever the list
       * fills up) and apply whatever is left at the end. */
      record_tile_weights(root, tile, weights, flush, threshold, kdim, kernel,
                          norm_factor, res);
      flush();
    }
  }

  toc("populate_spectral_cube");
}

/**
 * @brief Smooth particle spectra into a spectral cube.
 *
 * The SPH kernel of a particle (integrated along the z axis) is used to
 * calculate the weight of each pixel within its kernel, and the particle's
 * spectrum is added to those pixels multiplied by those weights.
 *
 * @param np_spectra: The particle spectra (npart x nlam).
 * @param np_smoothing_lengths: The particle smoothing lengths.
 * @param np_pos: The coordinates of the particles.
 * @param np_kernel: The kernel data (integrated along the z axis and
 *                   softed by impact parameter).
 * @param res: The pixel resolution.
 * @param npix_x: The number of pixels along the x axis.
 * @param npix_y: The number of pixels along the y axis.
 * @param npart: The number of particles.
 * @param threshold: The threshold of the SPH kernel.
 * @param kdim: The number of elements in the kernel.
 * @param nlam: The number of wavelengths.
 * @param nthreads: The number of threads to use.
 */
PyObject *make_spectral_cube(PyObject *self, PyObject *args) {

  tic("make_spectral_cube");

  tic("make_spectral_cube.extract_python_data");

  /* We don't need the self argument but it has to be there. Tell the
   * compiler we don't care. */
  (void)self;

  double res, threshold;
  int npix_x, npix_y, npart, kdim, nthreads, nlam;
  PyArrayObject *np_spectra, *np_kernel;
  PyArrayObject *np_smoothing_lengths, *np_pos;

  if (!PyArg_ParseTuple(args, "OOOOdiiidiii", &np_spectra,
                        &np_smoothing_lengths, &np_pos, &np_kernel, &res,
                        &npix_x, &npix_y, &npart, &threshold, &kdim, &nlam,
                        &nthreads))
    return NULL;

  /* The geometry arrays (positions and smoothing lengths) must share one
   * floating-point family; the spectra have their own independent family.
   * The kernel lookup table is generated internally and always float64. */
  PyArrayObject *geom_arrays[] = {np_pos, np_smoothing_lengths};
  const char *geom_names[] = {"pos", "smoothing_lengths"};
  int geom_typenum = -1;
  if (!is_matching_float_dtypes(geom_arrays, geom_names, 2, &geom_typenum)) {
    return NULL;
  }

  const int sig_typenum = PyArray_TYPE(np_spectra);
  if (!is_float32_or_float64(np_spectra, "spectra") ||
      !is_c_contiguous(np_spectra, "spectra")) {
    return NULL;
  }

  const double *kernel = extract_data<double>(np_kernel, "kernel");
  if (kernel == NULL) {
    return NULL;
  }

  toc("make_spectral_cube.extract_python_data");

  /* Build the tree at the geometry dtype, allocate the cube at the spectra
   * dtype, and populate it. Accumulation happens in double internally. */
  npy_intp np_cube_dims[3] = {npix_x, npix_y, nlam};
  PyObject *result = dispatch_float(geom_typenum, [&](auto g) -> PyObject * {
    return dispatch_float(sig_typenum, [&](auto s) -> PyObject * {
      using GeomReal = decltype(g);
      using SigReal = decltype(s);

      const GeomReal *pos = data_ptr<const GeomReal>(np_pos);
      const GeomReal *smoothing_lengths =
          data_ptr<const GeomReal>(np_smoothing_lengths);
      const SigReal *spectra = data_ptr<const SigReal>(np_spectra);

      tic("make_spectral_cube.construct_cell_tree");

      /* Allocate cells array. The first cell will be the root and then we
       * will dynamically nibble off cells for the progeny. */
      int ncells = 1;
      cell<GeomReal> *root = new cell<GeomReal>;

      /* Construct the cell tree. */
      construct_cell_tree<GeomReal>(pos, smoothing_lengths, smoothing_lengths,
                                    npart, root, ncells, MAX_DEPTH, 100,
                                    nthreads);

      toc("make_spectral_cube.construct_cell_tree");

      tic("make_spectral_cube.create_output_array");

      /* Create the zeroed cube numpy array at the spectra dtype. */
      PyArrayObject *np_cube =
          (PyArrayObject *)PyArray_ZEROS(3, np_cube_dims, sig_typenum, 0);
      if (np_cube == NULL) {
        cleanup_cell_tree<GeomReal>(root);
        return NULL;
      }
      SigReal *cube = (SigReal *)PyArray_DATA(np_cube);

      toc("make_spectral_cube.create_output_array");

      /* Compute normalization to conserve flux when truncating kernel. */
      double norm_factor = compute_kernel_norm(kernel, kdim, threshold);

      /* Populate the cube. */
      populate_spectral_cube<GeomReal, SigReal>(
          spectra, kernel, res, npix_x, npix_y, threshold, kdim, norm_factor,
          cube, nlam, root, nthreads);

      /* Cleanup the cell tree. */
      cleanup_cell_tree<GeomReal>(root);

      return Py_BuildValue("N", np_cube);
    });
  });

  toc("make_spectral_cube");

  return result;
}

static PyMethodDef SpectralCubeMethods[] = {
    {"make_spectral_cube", (PyCFunction)make_spectral_cube, METH_VARARGS,
     "Method for smoothing particle spectra into a spectral cube."},
    {NULL, NULL, 0, NULL},
};

/* Make this importable. */
static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "spectral_cube",                                  /* m_name */
    "A module to make spectral cubes from particles", /* m_doc */
    -1,                                               /* m_size */
    SpectralCubeMethods,                              /* m_methods */
    NULL,                                             /* m_reload */
    NULL,                                             /* m_traverse */
    NULL,                                             /* m_clear */
    NULL,                                             /* m_free */
};

PyMODINIT_FUNC PyInit_spectral_cube(void) {
  PyObject *m = PyModule_Create(&moduledef);
  if (m == NULL) return NULL;
  /* Declare the module safe to use without the GIL so importing it doesn't
   * re-enable the GIL on free-threaded builds of Python. */
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif
  if (numpy_import() < 0) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to import numpy.");
    Py_DECREF(m);
    return NULL;
  }
#ifdef ATOMIC_TIMING
  if (import_toc_capsule() < 0) {
    Py_DECREF(m);
    return NULL;
  }
#endif
  return m;
}
