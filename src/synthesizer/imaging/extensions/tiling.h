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

/*! The most memory (bytes) a tile's accumulation buffer should use, so it
 * stays in a core's L2 cache. This sets the starting tile size. */
#define TILE_BUFFER_BYTES 262144

/*! The smallest and largest tile side (pixels). */
#define MIN_TILE_SIDE 4
#define MAX_TILE_SIDE 128

/*! How many tiles per thread we aim for when splitting expensive tiles, so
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

  /*! The estimated cost of the tile (the kernels reaching each of its blocks
   * of MIN_TILE_SIDE pixels, summed). */
  double cost;
};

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
 * @brief Count the kernels reaching each block of pixels.
 *
 * The image is cut into blocks of MIN_TILE_SIDE pixels (the smallest a tile
 * can be) and every kernel is counted in the blocks it reaches, in a single
 * pass over the particles. The counts are returned summed over all the
 * blocks below and to the left of each block corner (a summed area table),
 * so the cost of any tile can be read off its 4 corners (see tile_cost).
 *
 * @param root The root of the tree (which holds every particle).
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param nblock_x The number of blocks along the x axis.
 * @param nblock_y The number of blocks along the y axis.
 *
 * @return The summed counts at each block corner, (nblock_x + 1) x
 *         (nblock_y + 1).
 */
template <typename GeomReal>
static std::vector<double> sum_block_costs(const cell<GeomReal> *root,
                                           double threshold, double res,
                                           int npix_x, int npix_y,
                                           int nblock_x, int nblock_y) {

  /* The corners of the blocks (there's one more than there are blocks). */
  const size_t ncorner_y = (size_t)nblock_y + 1;
  std::vector<double> counts(((size_t)nblock_x + 1) * ncorner_y, 0.0);

  /* Mark the corners of the rectangle of blocks each kernel reaches. Summing
   * these along both axes then gives the number of kernels in each block. */
  const image_tile image = {0, npix_x, 0, npix_y, 0.0};
  for (int p = 0; p < root->part_count; p++) {

    /* Get the kernel's pixels in the image (if any). */
    int i_lo, i_hi, j_lo, j_hi;
    if (!kernel_pixels_in_tile(&root->particles[p], image, threshold, res,
                               i_lo, i_hi, j_lo, j_hi)) {
      continue;
    }

    /* Which blocks are those pixels in? */
    const size_t bi_lo = i_lo / MIN_TILE_SIDE;
    const size_t bi_hi = i_hi / MIN_TILE_SIDE + 1;
    const size_t bj_lo = j_lo / MIN_TILE_SIDE;
    const size_t bj_hi = j_hi / MIN_TILE_SIDE + 1;

    /* Mark the rectangle's corners. */
    counts[bi_lo * ncorner_y + bj_lo] += 1.0;
    counts[bi_hi * ncorner_y + bj_lo] -= 1.0;
    counts[bi_lo * ncorner_y + bj_hi] -= 1.0;
    counts[bi_hi * ncorner_y + bj_hi] += 1.0;
  }

  /* Sum the marks along y then x to get the kernels in each block. */
  for (size_t bi = 0; bi <= (size_t)nblock_x; bi++) {
    for (size_t bj = 1; bj < ncorner_y; bj++) {
      counts[bi * ncorner_y + bj] += counts[bi * ncorner_y + bj - 1];
    }
  }
  for (size_t bi = 1; bi <= (size_t)nblock_x; bi++) {
    for (size_t bj = 0; bj < ncorner_y; bj++) {
      counts[bi * ncorner_y + bj] += counts[(bi - 1) * ncorner_y + bj];
    }
  }

  /* Now sum the blocks below and to the left of each corner. */
  std::vector<double> sums(counts.size(), 0.0);
  for (size_t bi = 0; bi < (size_t)nblock_x; bi++) {
    for (size_t bj = 0; bj < (size_t)nblock_y; bj++) {
      sums[(bi + 1) * ncorner_y + bj + 1] =
          counts[bi * ncorner_y + bj] + sums[bi * ncorner_y + bj + 1] +
          sums[(bi + 1) * ncorner_y + bj] - sums[bi * ncorner_y + bj];
    }
  }

  return sums;
}

/**
 * @brief Get the cost of a tile (the kernels reaching each of its blocks).
 *
 * This is how much work the tile is, used to split expensive tiles and to
 * schedule the most expensive tiles first.
 *
 * @param tile The tile (its edges must lie on block edges or the image's).
 * @param sums The summed block counts (see sum_block_costs).
 * @param nblock_y The number of blocks along the y axis.
 *
 * @return The cost of the tile (0 if no kernel reaches it).
 */
static inline double tile_cost(const image_tile &tile,
                               const std::vector<double> &sums, int nblock_y) {

  /* Get the block corners at the tile's edges (the image's edge can cut the
   * last block short). */
  const size_t ncorner_y = (size_t)nblock_y + 1;
  const size_t bi_lo = tile.i_min / MIN_TILE_SIDE;
  const size_t bi_hi = (tile.i_max + MIN_TILE_SIDE - 1) / MIN_TILE_SIDE;
  const size_t bj_lo = tile.j_min / MIN_TILE_SIDE;
  const size_t bj_hi = (tile.j_max + MIN_TILE_SIDE - 1) / MIN_TILE_SIDE;

  return sums[bi_hi * ncorner_y + bj_hi] - sums[bi_lo * ncorner_y + bj_hi] -
         sums[bi_hi * ncorner_y + bj_lo] + sums[bi_lo * ncorner_y + bj_lo];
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
 * The cost of a tile comes from a table of the kernels reaching each block
 * of MIN_TILE_SIDE pixels, so every tile edge is kept on a block edge.
 *
 * @param root The root of the tree.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param nimgs The number of images to populate.
 * @param nthreads The number of threads the tiles will be shared between.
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
  side -= side % MIN_TILE_SIDE;

  /* Count the kernels reaching each block of pixels, which gives us the
   * cost of any tile. */
  const int nblock_x = (npix_x + MIN_TILE_SIDE - 1) / MIN_TILE_SIDE;
  const int nblock_y = (npix_y + MIN_TILE_SIDE - 1) / MIN_TILE_SIDE;
  const std::vector<double> sums = sum_block_costs(
      root, threshold, res, npix_x, npix_y, nblock_x, nblock_y);

  /* Cut the image into tiles of that side, dropping those with nothing to
   * do. */
  std::vector<image_tile> tiles;
  for (int i = 0; i < npix_x; i += side) {
    for (int j = 0; j < npix_y; j += side) {
      image_tile tile = {i, std::min(i + side, npix_x), j,
                         std::min(j + side, npix_y), 0.0};
      tile.cost = tile_cost(tile, sums, nblock_y);
      if (tile.cost > 0.0) {
        tiles.push_back(tile);
      }
    }
  }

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
    for (const image_tile &t : tiles) {
      int w = t.i_max - t.i_min, h = t.j_max - t.j_min;

      /* Cheap enough (or too small to split)? Then keep it as it is. */
      if (t.cost <= target || w < 2 * MIN_TILE_SIDE || h < 2 * MIN_TILE_SIDE) {
        next.push_back(t);
        continue;
      }

      /* Split it down the middle (on a block edge), keeping only the
       * quarters with work to do. */
      int i_mid = t.i_min + (w / 2) - (w / 2) % MIN_TILE_SIDE;
      int j_mid = t.j_min + (h / 2) - (h / 2) % MIN_TILE_SIDE;
      image_tile quarters[4] = {{t.i_min, i_mid, t.j_min, j_mid, 0.0},
                                {t.i_min, i_mid, j_mid, t.j_max, 0.0},
                                {i_mid, t.i_max, t.j_min, j_mid, 0.0},
                                {i_mid, t.i_max, j_mid, t.j_max, 0.0}};
      for (image_tile &q : quarters) {
        q.cost = tile_cost(q, sums, nblock_y);
        if (q.cost > 0.0) {
          next.push_back(q);
        }
      }
      split_any = true;
    }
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

#endif /* TILING_H */
