/******************************************************************************
 * C functions for smoothing particles into images with their SPH kernels.
 *****************************************************************************/

/* C includes. */
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <math.h>
#include <numeric>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

/**
 * @brief Add the kernels reaching a tile to its buffer.
 *
 * Only the pixels of each kernel inside the tile are evaluated, so a kernel
 * spanning several tiles has each of its pixels evaluated exactly once.
 *
 * @param tile_parts The particles that may reach the tile.
 * @param ntile_parts The number of those particles.
 * @param tile The tile.
 * @param buf The tile's accumulation buffer (tile pixels x nimgs).
 * @param threshold The threshold for the kernel.
 * @param table The kernel integral table.
 * @param nimgs The number of images to populate.
 * @param pix_values The pixel values to use for each image.
 * @param res The pixel resolution.
 */
template <typename GeomReal, typename SigReal>
static void populate_tile(const image_particle<GeomReal> *tile_parts,
                          size_t ntile_parts, const image_tile &tile,
                          double *buf, double threshold, const double *table,
                          int nimgs, const SigReal *pix_values, double res) {

  /* Add each particle's kernel pixels inside the tile. */
  int tile_height = tile.j_max - tile.j_min;
  for (size_t p = 0; p < ntile_parts; p++) {
    const image_particle<GeomReal> *part = &tile_parts[p];

    /* Get the kernel's pixels in this tile (if any). */
    int i_lo, i_hi, j_lo, j_hi;
    if (!kernel_pixels_in_tile(part, tile, threshold, res, i_lo, i_hi, j_lo,
                               j_hi)) {
      continue;
    }

    /* Loop over those pixels adding the particle's contribution. */
    const SigReal *values = &pix_values[(size_t)part->index * nimgs];
    for (int iii = i_lo; iii <= i_hi; iii++) {
      for (int jjj = j_lo; jjj <= j_hi; jjj++) {
        double kvalue =
            pixel_kernel_weight(part, iii, jjj, table, threshold, res);
        if (kvalue == 0.0) {
          continue;
        }

        /* Add the contribution to every image. */
        double *pix =
            &buf[((iii - tile.i_min) * tile_height + (jjj - tile.j_min)) *
                 nimgs];
        for (int nimg = 0; nimg < nimgs; nimg++) {
          pix[nimg] += kvalue * static_cast<double>(values[nimg]);
        }
      }
    }
  }
}

/**
 * @brief Populate the image tile by tile.
 *
 * The image is cut into tiles (see build_image_tiles) which the threads take
 * in turn. Each tile takes the particles whose kernels reach it and
 * accumulates them in a cache sized buffer, which is then added to the image.
 * Since a tile's pixels belong to it alone, no thread ever writes where
 * another does.
 *
 * @param pix_values: The particle data to be sorted into pixels
 *                    (luminosity/flux/mass etc.).
 * @param table: The kernel integral table (see
 *               build_kernel_integral_table).
 * @param res: The pixel resolution.
 * @param npix_x: The number of pixels along the x axis.
 * @param npix_y: The number of pixels along the y axis.
 * @param threshold: The threshold of the SPH kernel.
 * @param img: The image to be populated.
 * @param nimgs: The number of images to populate.
 * @param geom The particle geometry.
 * @param nthreads: The number of threads to use.
 * @param bounds: The extent of the positions (output, see sum_block_costs).
 */
template <typename GeomReal, typename SigReal>
static void populate_smoothed_image(const SigReal *pix_values,
                                    const double *table, const double res,
                                    const int npix_x, const int npix_y,
                                    const double threshold, SigReal *img,
                                    const int nimgs,
                                    const particle_geometry<GeomReal> &geom,
                                    const int nthreads, double *bounds) {

  tic("populate_smoothed_image");

  /* Cut the image into tiles. */
  particle_cells<GeomReal> cells;
  std::vector<image_tile> tiles = build_image_tiles(
      geom, threshold, res, npix_x, npix_y, nimgs, nthreads, bounds, cells);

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
    /* Each thread reuses one buffer for all its tiles. */
    std::vector<double> buf(max_tile_pix * nimgs);

#ifdef WITH_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (size_t t = 0; t < tiles.size(); t++) {
      const image_tile &tile = tiles[t];
      int tile_height = tile.j_max - tile.j_min;
      size_t nbuf = (size_t)(tile.i_max - tile.i_min) * tile_height * nimgs;

      /* Accumulate the tile's kernels (from the cells around it). */
      std::fill(buf.begin(), buf.begin() + nbuf, 0.0);
      for_each_cell_reaching_tile(
          cells, tile,
          [&](const image_particle<GeomReal> *cell_parts, size_t n) {
            populate_tile(cell_parts, n, tile, buf.data(), threshold, table,
                          nimgs, pix_values, res);
          });

      /* Add the tile to the image, one contiguous row of pixels at a time
       * (no other tile touches these pixels). */
      for (int iii = tile.i_min; iii < tile.i_max; iii++) {
        SigReal *row = &img[((size_t)iii * npix_y + tile.j_min) * nimgs];
        const double *brow =
            &buf[(size_t)(iii - tile.i_min) * tile_height * nimgs];
        for (int k = 0; k < tile_height * nimgs; k++) {
          row[k] += static_cast<SigReal>(brow[k]);
        }
      }
    }
  }

  toc("populate_smoothed_image");
}

/**
 * @brief Function to compute an image from particle data and a kernel.
 *
 * The SPH kernel of a particle (integrated along the z axis) is used to
 * calculate the pixel weight for all pixels within a stellar particles
 * kernel. Once the kernel value is found at a pixels position the pixel
 * value is added multiplied by the kernels weight.
 *
 * @param np_pix_values: The particle data to be sorted into pixels
 *                       (luminosity/flux/mass etc.).
 * @param np_smoothing_lengths: The stellar particle smoothing lengths.
 * @param np_pos: The coordinates of the particles.
 * @param np_kernel: The kernel data (integrated along the z axis and
 * softed by impact parameter).
 * @param res: The pixel resolution.
 * @param npix_x: The number of pixels along the x axis.
 * @param npix_y: The number of pixels along the y axis.
 * @param npart: The number of particles.
 * @param threshold: The threshold of the SPH kernel.
 * @param kdim: The number of elements in the kernel.
 * @param nimgs: The number of images to populate.
 * @param nthreads: The number of threads to use.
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
PyObject *make_img(PyObject *self, PyObject *args) {

  tic("make_img");

  tic("make_img.extract_python_data");

  /* We don't need the self argument but it has to be there. Tell the
   * compiler we don't care. */
  (void)self;

  double res, threshold;
  int npix_x, npix_y, npart, kdim, nthreads, nimgs;
  PyArrayObject *np_pix_values, *np_kernel;
  PyArrayObject *np_smoothing_lengths, *np_pos;

  /* How to get the positions and smoothing lengths onto the image (by
   * default they are already there), and where to report the extent of the
   * positions. */
  double pos_scale = 1.0, sml_scale = 1.0, offset_x = 0.0, offset_y = 0.0;
  PyObject *np_bounds = NULL;

  if (!PyArg_ParseTuple(args, "OOOOdiiidiii|ddddO", &np_pix_values,
                        &np_smoothing_lengths, &np_pos, &np_kernel, &res,
                        &npix_x, &npix_y, &npart, &threshold, &kdim, &nimgs,
                        &nthreads, &pos_scale, &sml_scale, &offset_x,
                        &offset_y, &np_bounds))
    return NULL;

  /* Get the array to report the extent of the positions in (if any). */
  double *bounds = NULL;
  if (np_bounds != NULL && np_bounds != Py_None) {
    bounds = extract_data<double>((PyArrayObject *)np_bounds, "bounds");
    if (bounds == NULL) {
      return NULL;
    }
  }

  /* The geometry arrays (positions and smoothing lengths) must share one
   * floating-point family; the signal array has its own independent family.
   * The kernel lookup table is generated internally and always float64. */
  PyArrayObject *geom_arrays[] = {np_pos, np_smoothing_lengths};
  const char *geom_names[] = {"pos", "smoothing_lengths"};
  int geom_typenum = -1;
  if (!is_matching_float_dtypes(geom_arrays, geom_names, 2, &geom_typenum)) {
    return NULL;
  }

  const int sig_typenum = PyArray_TYPE(np_pix_values);
  if (!is_float32_or_float64(np_pix_values, "pix_values") ||
      !is_c_contiguous(np_pix_values, "pix_values")) {
    return NULL;
  }

  const double *kernel = extract_data<double>(np_kernel, "kernel");
  if (kernel == NULL) {
    return NULL;
  }

  toc("make_img.extract_python_data");

  /* Read the geometry at its dtype, allocate the image at the signal
   * dtype, and populate it. Accumulation happens in double internally. */
  npy_intp np_img_dims[3] = {npix_x, npix_y, nimgs};
  PyObject *result = dispatch_float(geom_typenum, [&](auto g) -> PyObject * {
    return dispatch_float(sig_typenum, [&](auto s) -> PyObject * {
      using GeomReal = decltype(g);
      using SigReal = decltype(s);

      const GeomReal *pos = data_ptr<const GeomReal>(np_pos);
      const GeomReal *smoothing_lengths =
          data_ptr<const GeomReal>(np_smoothing_lengths);
      const SigReal *pix_values = data_ptr<const SigReal>(np_pix_values);
      const particle_geometry<GeomReal> geom = {
          pos,       smoothing_lengths, npart,
          pos_scale, sml_scale,         {offset_x, offset_y}};

      tic("make_img.create_output_array");

      /* Create the zeroed image numpy array at the signal dtype. */
      PyArrayObject *np_img =
          (PyArrayObject *)PyArray_ZEROS(3, np_img_dims, sig_typenum, 0);
      if (np_img == NULL) {
        return NULL;
      }
      SigReal *img = (SigReal *)PyArray_DATA(np_img);

      toc("make_img.create_output_array");

      /* Integrate the kernel over rectangles once, so the weight of a
       * pixel is a few look ups (normalised to conserve flux, truncated or
       * not). */
      tic("make_img.build_kernel_integral_table");
      const std::shared_ptr<const std::vector<double>> table =
          get_kernel_integral_table(kernel, kdim, threshold);
      toc("make_img.build_kernel_integral_table");

      /* Populate the image. */
      populate_smoothed_image<GeomReal, SigReal>(
          pix_values, table->data(), res, npix_x, npix_y, threshold, img,
          nimgs, geom, nthreads, bounds);

      return Py_BuildValue("N", np_img);
    });
  });

  toc("make_img");

  return result;
}

static PyMethodDef ImageMethods[] = {
    {"make_img", (PyCFunction)make_img, METH_VARARGS,
     "Method for smoothing particles into an image."},
    {NULL, NULL, 0, NULL},
};

/* Make this importable. */
static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "image",                                  /* m_name */
    "A module to make images from particles", /* m_doc */
    -1,                                       /* m_size */
    ImageMethods,                             /* m_methods */
    NULL,                                     /* m_reload */
    NULL,                                     /* m_traverse */
    NULL,                                     /* m_clear */
    NULL,                                     /* m_free */
};

PyMODINIT_FUNC PyInit_image(void) {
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
