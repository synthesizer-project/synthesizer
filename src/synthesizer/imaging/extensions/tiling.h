/******************************************************************************
 * Tiling of images and spectral cubes for populating them with SPH kernels.
 *
 * The image is cut into tiles, each populated by a single task, so no thread
 * ever writes where another does. These are shared by the image and
 * spectral cube extensions.
 *****************************************************************************/
#ifndef TILING_H
#define TILING_H

/* C includes. */
#include <algorithm>
#include <cmath>
#include <vector>

/* Local includes. */
#include "../../extensions/octree.h"
#include "../../extensions/timers.h"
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

#endif  // TILING_H
