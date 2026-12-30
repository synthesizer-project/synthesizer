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
 *
 * The spectra need not be on the cube's wavelengths. If they aren't, each
 * particle's spectrum is rebinned onto the block of cube wavelengths being
 * applied just before it is added to its pixels, so the rebinned spectra
 * never exist in full.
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

/* The stride (in bytes) used to touch every page of a new cube. This is the
 * smallest page there is, with bigger pages we just touch each a few times
 * over. */
#define CUBE_PAGE_BYTES 4096

/**
 * @brief The weights rebinning spectra onto the cube's wavelengths.
 *
 * These are stored by cube wavelength: the weights of cube wavelength k are
 * entries start[k] to start[k + 1], each multiplying the spectrum at the
 * wavelength in in.
 */
struct rebinning {

  /*! The first entry of each cube wavelength (nlam_out + 1 values, NULL if
   * the spectra are already on the cube's wavelengths). */
  const int *start;

  /*! The wavelength of the spectra each entry draws from. */
  const int *in;

  /*! The weight of each entry. */
  const double *weight;

  /*! The number of cube wavelengths. */
  int nlam_out;
};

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
 * The weights are applied to one block of the cube's wavelengths at a time
 * in a cache sized buffer, which is then added to the cube. If the spectra
 * aren't on the cube's wavelengths, each particle's spectrum is rebinned
 * onto the block first.
 *
 * @param weights The weights to apply.
 * @param tile The tile.
 * @param spectra The particle spectra (npart x nlam).
 * @param cube The spectral cube to populate (npix_x x npix_y x
 *             rebin.nlam_out).
 * @param buf The thread's accumulation buffer (tile pixels x block).
 * @param rebinned The thread's buffer for a rebinned spectrum (block).
 * @param nlam The number of wavelengths the spectra are on.
 * @param block The number of wavelengths applied at once.
 * @param npix_y The number of pixels along the y axis.
 * @param rebin The weights rebinning the spectra onto the cube's
 *              wavelengths.
 */
template <typename SigReal>
static void apply_tile_weights(const std::vector<kernel_weight> &weights,
                               const image_tile &tile, const SigReal *spectra,
                               SigReal *cube, std::vector<double> &buf,
                               std::vector<double> &rebinned, const int nlam,
                               const int block, const int npix_y,
                               const rebinning &rebin) {

  /* Get the tile's size. */
  const int tile_height = tile.j_max - tile.j_min;
  const int tile_pix = (tile.i_max - tile.i_min) * tile_height;

  /* Apply the weights one block of the cube's wavelengths at a time. */
  for (int lam0 = 0; lam0 < rebin.nlam_out; lam0 += block) {
    const int nb = std::min(block, rebin.nlam_out - lam0);

    /* Accumulate this block for every weight. */
    std::fill(buf.begin(), buf.begin() + (size_t)tile_pix * nb, 0.0);
    int last = -1;
    for (const kernel_weight &w : weights) {
      const SigReal *spec = &spectra[(size_t)w.index * nlam];

      /* Nothing below overlaps the pixel's block of the buffer, and the
       * weight can't change under us (telling the compiler so keeps these
       * loops vectorised, they are where all the time goes). */
      double *__restrict pix = &buf[(size_t)w.pix * nb];
      const double weight = w.weight;

      /* Already on the cube's wavelengths? Then add the spectrum as it
       * is. */
      if (rebin.start == NULL) {
        const SigReal *__restrict chunk = spec + lam0;
        for (int k = 0; k < nb; k++) {
          pix[k] += weight * static_cast<double>(chunk[k]);
        }
        continue;
      }

      /* A new particle? Then rebin its spectrum onto this block (a
       * particle's weights are contiguous so this is done once for all
       * its pixels). */
      if (w.index != last) {
        for (int k = 0; k < nb; k++) {
          double sum = 0.0;
          for (int e = rebin.start[lam0 + k]; e < rebin.start[lam0 + k + 1];
               e++) {
            sum += rebin.weight[e] * static_cast<double>(spec[rebin.in[e]]);
          }
          rebinned[k] = sum;
        }
        last = w.index;
      }

      /* Add the rebinned spectrum. */
      const double *__restrict rebinned_spec = rebinned.data();
      for (int k = 0; k < nb; k++) {
        pix[k] += weight * rebinned_spec[k];
      }
    }

    /* Add the block to the cube (no other tile touches these pixels). */
    for (int iii = tile.i_min; iii < tile.i_max; iii++) {
      for (int jjj = tile.j_min; jjj < tile.j_max; jjj++) {
        SigReal *out =
            &cube[((size_t)iii * npix_y + jjj) * rebin.nlam_out + lam0];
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
 * @brief Record the kernel weights falling in a tile.
 *
 * Each particle's weights are recorded together, so they are contiguous and
 * its spectrum is reused across its pixels. Whenever the list of weights
 * fills up it is flushed (applied to the cube and emptied).
 *
 * @param tile_parts The particles that may reach the tile.
 * @param ntile_parts The number of those particles.
 * @param tile The tile.
 * @param weights The weights recorded so far (appended to).
 * @param flush The function applying the weights and emptying the list.
 * @param threshold The threshold for the kernel.
 * @param table The kernel integral table.
 * @param res The pixel resolution.
 */
template <typename GeomReal, typename Flush>
static void record_tile_weights(const image_particle<GeomReal> *tile_parts,
                                size_t ntile_parts, const image_tile &tile,
                                std::vector<kernel_weight> &weights,
                                Flush &flush, double threshold,
                                const double *table, double res) {

  /* Record each particle's kernel pixels inside the tile. */
  int tile_height = tile.j_max - tile.j_min;
  for (size_t p = 0; p < ntile_parts; p++) {
    const image_particle<GeomReal> *part = &tile_parts[p];

    /* Get the kernel's pixels in this tile (if any). */
    int i_lo, i_hi, j_lo, j_hi;
    if (!kernel_pixels_in_tile(part, tile, threshold, res, i_lo, i_hi, j_lo,
                               j_hi)) {
      continue;
    }

    /* Record the weight of every pixel the kernel reaches. */
    for (int iii = i_lo; iii <= i_hi; iii++) {
      for (int jjj = j_lo; jjj <= j_hi; jjj++) {
        double kvalue =
            pixel_kernel_weight(part, iii, jjj, table, threshold, res);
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
 * @param table The kernel integral table (see build_kernel_integral_table).
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param threshold The threshold of the SPH kernel.
 * @param cube The spectral cube to populate (npix_x x npix_y x
 *             rebin.nlam_out).
 * @param nlam The number of wavelengths the spectra are on.
 * @param geom The particle geometry.
 * @param nthreads The number of threads to use.
 * @param rebin The weights rebinning the spectra onto the cube's
 *              wavelengths.
 * @param bounds The extent of the positions (output, see sum_block_costs).
 */
template <typename GeomReal, typename SigReal>
static void populate_spectral_cube(const SigReal *spectra, const double *table,
                                   const double res, const int npix_x,
                                   const int npix_y, const double threshold,
                                   SigReal *cube, const int nlam,
                                   const particle_geometry<GeomReal> &geom,
                                   const int nthreads, const rebinning &rebin,
                                   double *bounds) {

  tic("populate_spectral_cube");

  /* Size the tiles for one block of the cube's wavelengths. */
  const int block = std::min(rebin.nlam_out, WAVELENGTH_BLOCK);
  particle_cells<GeomReal> cells;
  std::vector<image_tile> tiles = build_image_tiles(
      geom, threshold, res, npix_x, npix_y, block, nthreads, bounds, cells);

  /* Sort the particles into their cells. */
  sort_particles_into_cells(geom, cells);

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
    /* Each thread reuses one buffer and one weight list for all its tiles
     * (and one more buffer to rebin spectra in). */
    std::vector<double> buf(max_tile_pix * block);
    std::vector<double> rebinned(block);
    std::vector<kernel_weight> weights;

#ifdef WITH_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (size_t t = 0; t < tiles.size(); t++) {
      const image_tile &tile = tiles[t];

      /* Applying the weights adds them to the cube and empties the list. */
      auto flush = [&]() {
        apply_tile_weights(weights, tile, spectra, cube, buf, rebinned, nlam,
                           block, npix_y, rebin);
        weights.clear();
      };

      /* Record the tile's kernel weights (applying them whenever the list
       * fills up) and apply whatever is left at the end. */
      for_each_cell_reaching_tile(
          cells, tile,
          [&](const image_particle<GeomReal> *cell_parts, size_t n) {
            record_tile_weights(cell_parts, n, tile, weights, flush, threshold,
                                table, res);
          });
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
 * @param nlam: The number of wavelengths the spectra are on.
 * @param nthreads: The number of threads to use.
 * @param np_rebin_start: The first rebinning weight of each of the cube's
 *                        wavelengths (nlam_out + 1 int32 values, or None if
 *                        the spectra are already on the cube's wavelengths).
 * @param np_rebin_in: The wavelength of the spectra each rebinning weight
 *                     draws from (int32).
 * @param np_rebin_weight: The rebinning weights (float64).
 * @param nlam_out: The number of wavelengths in the cube (nlam if not
 *                  given).
 * @param pos_scale: The factor converting the positions into the units of
 *                   res (optional, 1 if not given).
 * @param sml_scale: The same for the smoothing lengths.
 * @param offset_x: The offset (in the units of res) putting the scaled x
 *                  positions on the image (optional, 0 if not given).
 * @param offset_y: The same along y.
 * @param np_bounds: An array of 6 float64 to report the minimum then the
 *                   maximum of the positions (as given) along each axis in
 *                   (optional).
 */
PyObject *make_spectral_cube(PyObject *self, PyObject *args) {

  tic("make_spectral_cube");

  tic("make_spectral_cube.extract_python_data");

  /* We don't need the self argument but it has to be there. Tell the
   * compiler we don't care. */
  (void)self;

  double res, threshold;
  int npix_x, npix_y, npart, kdim, nthreads, nlam;
  int nlam_out = -1;
  PyArrayObject *np_spectra, *np_kernel;
  PyArrayObject *np_smoothing_lengths, *np_pos;
  PyObject *np_rebin_start = Py_None, *np_rebin_in = Py_None;
  PyObject *np_rebin_weight = Py_None;

  /* How to get the positions and smoothing lengths onto the cube (by
   * default they are already there), and where to report the extent of the
   * positions. */
  double pos_scale = 1.0, sml_scale = 1.0, offset_x = 0.0, offset_y = 0.0;
  PyObject *np_bounds = NULL;

  if (!PyArg_ParseTuple(args, "OOOOdiiidiii|OOOiddddO", &np_spectra,
                        &np_smoothing_lengths, &np_pos, &np_kernel, &res,
                        &npix_x, &npix_y, &npart, &threshold, &kdim, &nlam,
                        &nthreads, &np_rebin_start, &np_rebin_in,
                        &np_rebin_weight, &nlam_out, &pos_scale, &sml_scale,
                        &offset_x, &offset_y, &np_bounds))
    return NULL;

  /* Get the array to report the extent of the positions in (if any). */
  double *bounds = NULL;
  if (np_bounds != NULL && np_bounds != Py_None) {
    bounds = extract_data<double>((PyArrayObject *)np_bounds, "bounds");
    if (bounds == NULL) {
      return NULL;
    }
  }

  /* Without rebinning the cube is on the spectra's wavelengths. */
  rebinning rebin = {NULL, NULL, NULL, nlam};

  /* Are we rebinning the spectra onto the cube's wavelengths? */
  if (np_rebin_start != Py_None) {

    /* The weights are indexed by 32 bit integers. */
    PyArrayObject *np_start = (PyArrayObject *)np_rebin_start;
    PyArrayObject *np_in = (PyArrayObject *)np_rebin_in;
    if (!PyArray_Check(np_rebin_start) || !PyArray_Check(np_rebin_in) ||
        !PyArray_Check(np_rebin_weight) ||
        PyArray_TYPE(np_start) != NPY_INT32 ||
        PyArray_TYPE(np_in) != NPY_INT32 ||
        !PyArray_IS_C_CONTIGUOUS(np_start) ||
        !PyArray_IS_C_CONTIGUOUS(np_in) || nlam_out < 0 ||
        PyArray_SIZE(np_start) != nlam_out + 1) {
      PyErr_SetString(PyExc_ValueError,
                      "The rebinning weights need C-contiguous int32 arrays "
                      "of their starts (one per wavelength of the cube, "
                      "plus 1) and of the wavelengths of the spectra they "
                      "draw from, along with the number of wavelengths in "
                      "the cube.");
      return NULL;
    }

    /* Attach the weights. */
    rebin.start = (const int *)PyArray_DATA(np_start);
    rebin.in = (const int *)PyArray_DATA(np_in);
    rebin.weight =
        extract_data<double>((PyArrayObject *)np_rebin_weight, "rebin_weight");
    if (rebin.weight == NULL) {
      return NULL;
    }
    rebin.nlam_out = nlam_out;
  }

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

  /* Read the geometry at its dtype, allocate the cube at the spectra
   * dtype, and populate it. Accumulation happens in double internally. */
  npy_intp np_cube_dims[3] = {npix_x, npix_y, rebin.nlam_out};
  PyObject *result = dispatch_float(geom_typenum, [&](auto g) -> PyObject * {
    return dispatch_float(sig_typenum, [&](auto s) -> PyObject * {
      using GeomReal = decltype(g);
      using SigReal = decltype(s);

      const GeomReal *pos = data_ptr<const GeomReal>(np_pos);
      const GeomReal *smoothing_lengths =
          data_ptr<const GeomReal>(np_smoothing_lengths);
      const SigReal *spectra = data_ptr<const SigReal>(np_spectra);
      const particle_geometry<GeomReal> geom = {
          pos,       smoothing_lengths, npart,
          pos_scale, sml_scale,         {offset_x, offset_y}};

      tic("make_spectral_cube.create_output_array");

      /* Create the zeroed cube numpy array at the spectra dtype. */
      PyArrayObject *np_cube =
          (PyArrayObject *)PyArray_ZEROS(3, np_cube_dims, sig_typenum, 0);
      if (np_cube == NULL) {
        return NULL;
      }
      SigReal *cube = (SigReal *)PyArray_DATA(np_cube);

      /* Touch every page of the cube now, each thread taking one run of
       * pages. The memory only really arrives when it is first touched, and
       * leaving that to the tile loop has the threads queueing on the
       * operating system (touching the pages here instead more than halves
       * the time to populate a big cube on many threads). */
      char *cube_bytes = (char *)cube;
      const long long cube_nbytes = (long long)PyArray_NBYTES(np_cube);
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(static) \
    num_threads(nthreads) if (nthreads > 1)
#endif
      for (long long b = 0; b < cube_nbytes; b += CUBE_PAGE_BYTES) {
        cube_bytes[b] = 0;
      }

      toc("make_spectral_cube.create_output_array");

      /* Integrate the kernel over rectangles once, so the weight of a
       * pixel is a few look ups (normalised to conserve flux, truncated or
       * not). */
      tic("make_spectral_cube.build_kernel_integral_table");
      const std::shared_ptr<const std::vector<double>> table =
          get_kernel_integral_table(kernel, kdim, threshold);
      toc("make_spectral_cube.build_kernel_integral_table");

      /* Populate the cube. */
      populate_spectral_cube<GeomReal, SigReal>(
          spectra, table->data(), res, npix_x, npix_y, threshold, cube, nlam,
          geom, nthreads, rebin, bounds);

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
