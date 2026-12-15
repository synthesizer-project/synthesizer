/******************************************************************************
 * C functions for calculating the value of a stellar particles SPH kernel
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
#include "../../extensions/octree.h"
#include "../../extensions/property_funcs.h"
#include "../../extensions/python_to_cpp.h"
#include "../../extensions/timers.h"
#ifdef ATOMIC_TIMING
#include "../../extensions/timers_init.h"
#endif
#include "kernel_smoothing_funcs.h"

#ifdef WITH_OPENMP
#include <omp.h>
#endif

/* The most memory (bytes) a tile's accumulation buffer should use, so it
 * stays in a core's L2 cache. This sets the starting tile size. */
#define TILE_BUFFER_BYTES 262144

/* The smallest and largest tile side (pixels). */
#define MIN_TILE_SIDE 4
#define MAX_TILE_SIDE 128

/* How many tiles per thread we aim for when splitting expensive tiles, so
 * the dynamic schedule can balance them. */
#define TILES_PER_THREAD 8

/**
 * @brief A rectangle of image pixels populated by a single task.
 *
 * The tile covers pixels [i_min, i_max) along x and [j_min, j_max) along y.
 * Only the task processing a tile writes to its pixels, so no atomics are
 * needed when it adds its contributions to the image.
 */
struct image_tile {

  /*! The pixel bounds of the tile. */
  int i_min, i_max, j_min, j_max;

  /*! The estimated cost of the tile (particle-pixel pairs to evaluate). */
  double cost;
};

/**
 * @brief Calculate the weight of a particle's kernel in one pixel.
 *
 * @param part The particle.
 * @param iii The pixel's index along x.
 * @param jjj The pixel's index along y.
 * @param kernel The kernel to use for the calculation.
 * @param kdim The dimension of the kernel.
 * @param threshold The threshold for the kernel.
 * @param norm_factor The normalisation conserving flux when truncating.
 * @param res The pixel resolution.
 *
 * @return The fraction of the particle's kernel in the pixel (0 if the
 *         kernel doesn't reach it).
 */
template <typename GeomReal>
static inline double pixel_kernel_weight(const particle<GeomReal> *part,
                                         int iii, int jjj,
                                         const double *kernel, int kdim,
                                         double threshold, double norm_factor,
                                         double res) {

  /* Calculate the pixel bounds. */
  double pix_x_min = iii * res;
  double pix_x_max = (iii + 1) * res;
  double pix_y_min = jjj * res;
  double pix_y_max = (jjj + 1) * res;

  /* Calculate kernel support radius */
  double kernel_radius = part->sml * threshold;

  /* Fast path: kernel wholly inside this pixel. */
  double kvalue;
  if (kernel_fully_inside_pixel(part, pix_x_min, pix_x_max, pix_y_min,
                                pix_y_max, kernel_radius)) {
    kvalue = 1.0; /* Entire kernel mass inside this pixel */
  } else {
    /* Determine overlap of kernel and pixel. */
    double q_min, q_max, q_center;
    calculate_pixel_kernel_overlap(part->pos[0], part->pos[1], pix_x_min,
                                   pix_x_max, pix_y_min, pix_y_max, part->sml,
                                   q_min, q_max, q_center);

    /* Pixels that don't overlap with the kernel at all get nothing. */
    if (q_min >= threshold) {
      return 0.0;
    }

    if (q_max < threshold) {
      /* Pixel wholly inside kernel: center-sample with SPH
       * normalization (fast path). */
      kvalue = pixel_inside_kernel_contribution(pix_x_min, pix_y_min, res,
                                                part, kernel, kdim, threshold);
    } else {
      /* Partial overlap: integrate over pixel area. */
      kvalue = pixel_kernel_partial_overlap_contribution(
          part, pix_x_min, pix_y_min, kernel, kdim, threshold, res);
    }
  }

  /* Apply kernel normalization to conserve flux when truncated. */
  return kvalue * norm_factor;
}

/**
 * @brief Get the range of a particle's kernel pixels inside a tile.
 *
 * @param part The particle.
 * @param tile The tile.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param i_lo The first pixel along x (output).
 * @param i_hi The last pixel along x, inclusive (output).
 * @param j_lo The first pixel along y (output).
 * @param j_hi The last pixel along y, inclusive (output).
 *
 * @return Whether the kernel reaches the tile at all.
 */
template <typename GeomReal>
static inline bool kernel_pixels_in_tile(const particle<GeomReal> *part,
                                         const image_tile &tile,
                                         double threshold, double res,
                                         int &i_lo, int &i_hi, int &j_lo,
                                         int &j_hi) {

  /* Get the particle position in terms of pixels. */
  int i = (int)floor(part->pos[0] / res);
  int j = (int)floor(part->pos[1] / res);

  /* How many pixels do we need to walk out in the kernel? (with a
   * buffer of 1 pixel to ensure we cover the kernel). */
  int delta_pix = (int)ceil(part->sml * threshold / res) + 1;

  /* Clip the kernel's pixels to the tile. */
  i_lo = std::max(i - delta_pix, tile.i_min);
  i_hi = std::min(i + delta_pix, tile.i_max - 1);
  j_lo = std::max(j - delta_pix, tile.j_min);
  j_hi = std::min(j + delta_pix, tile.j_max - 1);

  return i_lo <= i_hi && j_lo <= j_hi;
}

/**
 * @brief Check whether any kernel in a cell can reach a tile.
 *
 * @param c The cell.
 * @param tile The tile.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 *
 * @return Whether the cell's area of influence overlaps the tile.
 */
template <typename GeomReal>
static inline bool cell_reaches_tile(const cell<GeomReal> *c,
                                     const image_tile &tile, double threshold,
                                     double res) {

  /* The cell's area of influence is the cell plus its widest kernel (and a
   * pixel to match the kernel walk). */
  double reach = sqrt(c->max_sml_squ) * threshold + res;

  return c->loc[0] - reach < tile.i_max * res &&
         c->loc[0] + c->width + reach > tile.i_min * res &&
         c->loc[1] - reach < tile.j_max * res &&
         c->loc[1] + c->width + reach > tile.j_min * res;
}

/**
 * @brief Recursively count the particle-pixel pairs falling in a tile.
 *
 * This is the tile's cost, used to split expensive tiles and to schedule
 * the most expensive tiles first.
 *
 * @param c The cell to count.
 * @param tile The tile.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 *
 * @return The number of particle-pixel pairs in the tile.
 */
template <typename GeomReal>
static double count_tile_pairs(const cell<GeomReal> *c, const image_tile &tile,
                               double threshold, double res) {

  /* Skip cells whose kernels can't reach the tile. */
  if (!cell_reaches_tile(c, tile, threshold, res)) {
    return 0.0;
  }

  /* Recurse through split cells. */
  double cost = 0.0;
  if (c->split) {
    for (int ip = 0; ip < 8; ip++) {
      const cell<GeomReal> *cp = &c->progeny[ip];
      if (cp->part_count > 0) {
        cost += count_tile_pairs(cp, tile, threshold, res);
      }
    }
    return cost;
  }

  /* In a leaf, add up the pixels each kernel covers in the tile. */
  for (int p = 0; p < c->part_count; p++) {
    int i_lo, i_hi, j_lo, j_hi;
    if (kernel_pixels_in_tile(&c->particles[p], tile, threshold, res, i_lo,
                              i_hi, j_lo, j_hi)) {
      cost += (double)(i_hi - i_lo + 1) * (j_hi - j_lo + 1);
    }
  }
  return cost;
}

/**
 * @brief Estimate the cost of a set of tiles.
 *
 * @param tiles The tiles to estimate (their costs are set in place).
 * @param start The first tile to estimate.
 * @param root The root of the tree.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param nthreads The number of threads to use.
 */
template <typename GeomReal>
static void estimate_tile_costs(std::vector<image_tile> &tiles, size_t start,
                                const cell<GeomReal> *root, double threshold,
                                double res, int nthreads) {
  (void)nthreads;

#ifdef WITH_OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 16)
#endif
  for (size_t t = start; t < tiles.size(); t++) {
    tiles[t].cost = count_tile_pairs(root, tiles[t], threshold, res);
  }
}

/**
 * @brief Build the tiles to populate the image with.
 *
 * The image is first cut into square tiles whose accumulation buffers fit in
 * a core's cache. Tiles much more expensive than the average are then
 * split into quarters (down to MIN_TILE_SIDE) until the work is spread
 * evenly enough for the threads. Tiles with nothing to do are dropped, and
 * the rest are sorted most expensive first for the dynamic schedule.
 *
 * @param root The root of the tree.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param nimgs The number of images to populate.
 * @param nthreads The number of threads to use.
 *
 * @return The tiles to populate.
 */
template <typename GeomReal>
static std::vector<image_tile> build_image_tiles(const cell<GeomReal> *root,
                                                 double threshold, double res,
                                                 int npix_x, int npix_y,
                                                 int nimgs, int nthreads) {

  tic("build_image_tiles");

  /* Choose a starting tile side so its buffer fits in the cache. */
  int side = (int)sqrt((double)TILE_BUFFER_BYTES / (sizeof(double) * nimgs));
  side = std::min(std::max(side, MIN_TILE_SIDE), MAX_TILE_SIDE);

  /* Cut the image into tiles of that side. */
  std::vector<image_tile> tiles;
  for (int i = 0; i < npix_x; i += side) {
    for (int j = 0; j < npix_y; j += side) {
      tiles.push_back(
          {i, std::min(i + side, npix_x), j, std::min(j + side, npix_y), 0.0});
    }
  }
  estimate_tile_costs(tiles, 0, root, threshold, res, nthreads);

  /* Drop the tiles with nothing to do. */
  tiles.erase(
      std::remove_if(tiles.begin(), tiles.end(),
                     [](const image_tile &t) { return t.cost == 0.0; }),
      tiles.end());

  /* Split any tile costing more than its share of the work into quarters,
   * repeating until no tile is too expensive (or too small to split). */
  double total = 0.0;
  for (const image_tile &t : tiles) total += t.cost;
  double target = total / (TILES_PER_THREAD * std::max(nthreads, 1));
  bool split_any = true;
  while (split_any) {
    split_any = false;

    /* Replace each expensive tile by its quarters. */
    std::vector<image_tile> next;
    size_t nkept = 0;
    std::vector<image_tile> quarters;
    for (const image_tile &t : tiles) {
      int w = t.i_max - t.i_min, h = t.j_max - t.j_min;
      if (t.cost > target && w >= 2 * MIN_TILE_SIDE &&
          h >= 2 * MIN_TILE_SIDE) {
        int i_mid = t.i_min + w / 2, j_mid = t.j_min + h / 2;
        quarters.push_back({t.i_min, i_mid, t.j_min, j_mid, 0.0});
        quarters.push_back({t.i_min, i_mid, j_mid, t.j_max, 0.0});
        quarters.push_back({i_mid, t.i_max, t.j_min, j_mid, 0.0});
        quarters.push_back({i_mid, t.i_max, j_mid, t.j_max, 0.0});
        split_any = true;
      } else {
        next.push_back(t);
        nkept++;
      }
    }

    /* Cost the new quarters, keeping only those with work to do. */
    next.insert(next.end(), quarters.begin(), quarters.end());
    estimate_tile_costs(next, nkept, root, threshold, res, nthreads);
    next.erase(
        std::remove_if(next.begin() + nkept, next.end(),
                       [](const image_tile &t) { return t.cost == 0.0; }),
        next.end());
    tiles.swap(next);
  }

  /* Most expensive first, so the cheap tiles fill in at the end. */
  std::sort(tiles.begin(), tiles.end(),
            [](const image_tile &a, const image_tile &b) {
              return a.cost > b.cost;
            });

  toc("build_image_tiles");

  return tiles;
}

/**
 * @brief Recursively add the kernels reaching a tile to its buffer.
 *
 * Only the pixels of each kernel inside the tile are evaluated, so a kernel
 * spanning several tiles has each of its pixels evaluated exactly once.
 *
 * @param c The cell to add.
 * @param tile The tile.
 * @param buf The tile's accumulation buffer (tile pixels x nimgs).
 * @param threshold The threshold for the kernel.
 * @param kdim The dimension of the kernel.
 * @param kernel The kernel to use for the calculation.
 * @param norm_factor The normalisation conserving flux when truncating.
 * @param nimgs The number of images to populate.
 * @param pix_values The pixel values to use for each image.
 * @param res The pixel resolution.
 */
template <typename GeomReal, typename SigReal>
static void populate_tile_recursive(const cell<GeomReal> *c,
                                    const image_tile &tile, double *buf,
                                    double threshold, int kdim,
                                    const double *kernel, double norm_factor,
                                    int nimgs, const SigReal *pix_values,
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
        populate_tile_recursive(cp, tile, buf, threshold, kdim, kernel,
                                norm_factor, nimgs, pix_values, res);
      }
    }
    return;
  }

  /* In a leaf, add each particle's kernel pixels inside the tile. */
  int tile_height = tile.j_max - tile.j_min;
  for (int p = 0; p < c->part_count; p++) {
    const particle<GeomReal> *part = &c->particles[p];

    /* Get the kernel's pixels in this tile (if any). */
    int i_lo, i_hi, j_lo, j_hi;
    if (!kernel_pixels_in_tile(part, tile, threshold, res, i_lo, i_hi, j_lo,
                               j_hi)) {
      continue;
    }

    /* Loop over those pixels adding the particle's contribution. */
    const SigReal *values = &pix_values[part->index * nimgs];
    for (int iii = i_lo; iii <= i_hi; iii++) {
      for (int jjj = j_lo; jjj <= j_hi; jjj++) {
        double kvalue = pixel_kernel_weight(part, iii, jjj, kernel, kdim,
                                            threshold, norm_factor, res);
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
 * in turn. Each tile walks the tree for the kernels reaching it and
 * accumulates them in a cache sized buffer, which is then added to the image.
 * Since a tile's pixels belong to it alone, no thread ever writes where
 * another does.
 *
 * @param pix_values: The particle data to be sorted into pixels
 *                    (luminosity/flux/mass etc.).
 * @param kernel: The kernel data (integrated along the z axis and softed by
 *                impact parameter).
 * @param res: The pixel resolution.
 * @param npix_x: The number of pixels along the x axis.
 * @param npix_y: The number of pixels along the y axis.
 * @param threshold: The threshold of the SPH kernel.
 * @param kdim: The number of elements in the kernel.
 * @param norm_factor: The normalisation conserving flux when truncating.
 * @param img: The image to be populated.
 * @param nimgs: The number of images to populate.
 * @param root: The root of the tree.
 * @param nthreads: The number of threads to use.
 */
template <typename GeomReal, typename SigReal>
static void populate_smoothed_image_tiled(
    const SigReal *pix_values, const double *kernel, const double res,
    const int npix_x, const int npix_y, const double threshold, const int kdim,
    double norm_factor, SigReal *img, const int nimgs, cell<GeomReal> *root,
    const int nthreads) {

  /* Cut the image into tiles. */
  std::vector<image_tile> tiles =
      build_image_tiles(root, threshold, res, npix_x, npix_y, nimgs, nthreads);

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

      /* Accumulate the tile's kernels. */
      std::fill(buf.begin(), buf.begin() + nbuf, 0.0);
      populate_tile_recursive(root, tile, buf.data(), threshold, kdim, kernel,
                              norm_factor, nimgs, pix_values, res);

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
}

/**
 * @brief Populate the image.
 *
 * This is a wrapper which will call the correct version of the function to
 * populate the image based on whether or not OpenMP is available and the
 * number of threads to use.
 *
 * @param pix_values: The particle data to be sorted into pixels
 *                    (luminosity/flux/mass etc.).
 * @param kernel: The kernel data (integrated along the z axis and softed by
 *                impact parameter).
 * @param res: The pixel resolution.
 * @param npix_x: The number of pixels along the x axis.
 * @param npix_y: The number of pixels along the y axis.
 * @param npart: The number of particles.
 * @param threshold: The threshold of the SPH kernel.
 * @param kdim: The number of elements in the kernel.
 * @param img: The image to be populated.
 * @param nimgs: The number of images to populate.
 * @param root: The root of the tree.
 * @param nthreads: The number of threads to use.
 */
template <typename GeomReal, typename SigReal>
void populate_smoothed_image(const SigReal *pix_values, const double *kernel,
                             const double res, const int npix_x,
                             const int npix_y, const int npart,
                             const double threshold, const int kdim,
                             SigReal *img, const int nimgs,
                             cell<GeomReal> *root, const int nthreads) {
  tic("populate_smoothed_image");
  (void)npart;

  /* Compute normalization to conserve flux when truncating kernel. */
  double norm_factor = compute_kernel_norm(kernel, kdim, threshold);

  /* Populate the image tile by tile. */
  populate_smoothed_image_tiled(pix_values, kernel, res, npix_x, npix_y,
                                threshold, kdim, norm_factor, img, nimgs, root,
                                nthreads);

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
 * @param npix: The number of pixels along an axis.
 * @param npart: The number of particles.
 * @param threshold: The threshold of the SPH kernel.
 * @param kdim: The number of elements in the kernel.
 * @param nthreads: The number of threads to use.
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

  if (!PyArg_ParseTuple(args, "OOOOdiiidiii", &np_pix_values,
                        &np_smoothing_lengths, &np_pos, &np_kernel, &res,
                        &npix_x, &npix_y, &npart, &threshold, &kdim, &nimgs,
                        &nthreads))
    return NULL;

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

  /* Build the tree at the geometry dtype, allocate the image at the signal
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

      tic("make_img.construct_cell_tree");

      /* Allocate cells array. The first cell will be the root and then we
       * will dynamically nibble off cells for the progeny. */
      int ncells = 1;
      cell<GeomReal> *root = new cell<GeomReal>;

      /* Construct the cell tree. */
      construct_cell_tree<GeomReal>(pos, smoothing_lengths, smoothing_lengths,
                                    npart, root, ncells, MAX_DEPTH, 100,
                                    nthreads);

      toc("make_img.construct_cell_tree");

      tic("make_img.create_output_array");

      /* Create the zeroed image numpy array at the signal dtype. */
      PyArrayObject *np_img =
          (PyArrayObject *)PyArray_ZEROS(3, np_img_dims, sig_typenum, 0);
      if (np_img == NULL) {
        cleanup_cell_tree<GeomReal>(root);
        return NULL;
      }
      SigReal *img = (SigReal *)PyArray_DATA(np_img);

      toc("make_img.create_output_array");

      /* Populate the image. */
      populate_smoothed_image<GeomReal, SigReal>(
          pix_values, kernel, res, npix_x, npix_y, npart, threshold, kdim, img,
          nimgs, root, nthreads);

      /* Cleanup the cell tree. */
      cleanup_cell_tree<GeomReal>(root);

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
