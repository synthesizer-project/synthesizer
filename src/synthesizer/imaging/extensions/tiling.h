/******************************************************************************
 * Tiling of images and spectral cubes for populating them with SPH kernels.
 *
 * The image is cut into tiles, each populated by a single task, so no thread
 * ever writes where another does. The particles are sorted into a grid of
 * cells by where they are, so each tile just reads the particles in the cells
 * next to it. These are shared by the image and spectral cube extensions.
 *****************************************************************************/
#ifndef TILING_H
#define TILING_H

/* C includes. */
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

/* Local includes. */
#include "../../extensions/property_funcs.h"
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

/*! The fewest particles a thread should have to itself when we cost and
 * sort the particles. With fewer, starting the threads takes longer than
 * the work does. */
#define MIN_PARTS_PER_THREAD 1024

/*! The most cells we split the image into on the finest level of the particle
 * grid (each thread counts its particles in every cell, so we don't want
 * silly numbers of them). */
#define MAX_GRID_CELLS 16384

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
static inline bool kernel_pixels_in_tile(const image_particle<GeomReal> *part,
                                         const image_tile &tile,
                                         double threshold, double res,
                                         int &i_lo, int &i_hi, int &j_lo,
                                         int &j_hi) {

  /* Get the pixels the edges of the kernel fall in (the kernel is exactly
   * zero beyond its radius so these are all the pixels it can reach, any
   * more would just be wasted work). */
  const double reach = part->sml * threshold;
  const double i_first = floor((part->pos[0] - reach) / res);
  const double i_last = floor((part->pos[0] + reach) / res);
  const double j_first = floor((part->pos[1] - reach) / res);
  const double j_last = floor((part->pos[1] + reach) / res);

  /* Does the kernel reach the tile at all? This is asked before the pixels
   * become integers, a particle far enough off the image would overflow
   * them (and a particle with a NaN position or smoothing length fails
   * every comparison here, so it reaches nothing). */
  if (!(i_last >= tile.i_min && i_first < tile.i_max && j_last >= tile.j_min &&
        j_first < tile.j_max)) {
    return false;
  }

  /* Clip the kernel's pixels to the tile. */
  i_lo = (int)std::max(i_first, (double)tile.i_min);
  i_hi = (int)std::min(i_last, (double)(tile.i_max - 1));
  j_lo = (int)std::max(j_first, (double)tile.j_min);
  j_hi = (int)std::min(j_last, (double)(tile.j_max - 1));

  return true;
}

/**
 * @brief The particle positions and smoothing lengths as Python gave them
 *        to us, and how to get them onto the image.
 *
 * Centring the particles, converting their units and shifting them onto the
 * image are all a scale and an offset, so rather than making converted
 * copies of the arrays (in serial, in Python) we apply them as we read each
 * particle.
 */
template <typename GeomReal>
struct particle_geometry {

  /*! The particle positions (npart x 3) and smoothing lengths. */
  const GeomReal *pos;
  const GeomReal *sml;

  /*! The number of particles. */
  int npart;

  /*! The factors converting the positions and smoothing lengths into the
   * image's units. */
  double pos_scale, sml_scale;

  /*! The x and y offsets (in the image's units) putting the positions on the
   * image. */
  double offset[2];
};

/**
 * @brief Get the array the extent of the positions is reported in.
 *
 * @param np_bounds The array of 6 float64 Python gave us (NULL or None if
 *                  it doesn't want the extent).
 *
 * @return The array, or NULL if there isn't one (or it isn't float64, in
 *         which case a Python error is set).
 */
static inline double *get_bounds_array(PyObject *np_bounds) {
  if (np_bounds == NULL || np_bounds == Py_None) {
    return NULL;
  }
  return extract_data<double>((PyArrayObject *)np_bounds, "bounds");
}

/**
 * @brief Get a particle in the image's frame.
 *
 * @param geom The particle geometry.
 * @param p The index of the particle.
 *
 * @return The particle.
 */
template <typename GeomReal>
static inline image_particle<GeomReal> get_tile_particle(
    const particle_geometry<GeomReal> &geom, int p) {
  const GeomReal *pos = &geom.pos[(size_t)p * 3];
  image_particle<GeomReal> part;
  part.pos[0] =
      static_cast<GeomReal>(pos[0] * geom.pos_scale + geom.offset[0]);
  part.pos[1] =
      static_cast<GeomReal>(pos[1] * geom.pos_scale + geom.offset[1]);
  part.sml = static_cast<GeomReal>(geom.sml[p] * geom.sml_scale);
  part.index = p;
  return part;
}

/**
 * @brief The particles sorted into a grid of cells by where they are.
 *
 * Every particle sits in exactly one cell, the one its centre is in, and
 * the particles of a cell sit side by side in one array. So finding a
 * particle's cell is a division, the sort writes each particle once, and
 * anything wanting the particles in some part of the image reads them in
 * order rather than jumping around the particle arrays.
 *
 * To find the kernels reaching a tile from the cells around it we need to
 * know how far a cell's kernels can reach, so there are several levels of
 * grid, each with cells twice the side of the last. A particle goes on the
 * finest level whose cells are at least as wide as its kernel, so it can
 * only ever reach half a cell beyond its own. The coarsest level is a single
 * cell holding everything too big for the others.
 */
template <typename GeomReal>
struct particle_cells {

  /*! The side of a cell (in pixels) and the number of cells along each axis
   * on each level. */
  std::vector<int> side, nx, ny;

  /*! The index of the first cell on each level. */
  std::vector<int> first;

  /*! The total number of cells (on all levels). */
  int ncells;

  /*! The number of runs the particles are cut into for the threads. */
  int nchunks;

  /*! The cell of each particle (-1 if its kernel never reaches the image). */
  std::unique_ptr<int[]> keys;

  /*! How many particles each run of particles has in each cell (nchunks x
   * ncells), which the sort turns into where each run writes its next
   * particle in each cell. */
  std::unique_ptr<size_t[]> counts;

  /*! The first particle of each cell in parts (one more than there are
   * cells). */
  std::vector<size_t> start;

  /*! The particles, in the image's frame, cell after cell. */
  std::unique_ptr<image_particle<GeomReal>[]> parts;
};

/**
 * @brief Lay out the levels of the particle grid for an image.
 *
 * @param cells The particle cells to lay out.
 * @param npart The number of particles.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param nthreads The number of threads that will be sorting the particles.
 */
template <typename GeomReal>
static void init_particle_cells(particle_cells<GeomReal> &cells, int npart,
                                int npix_x, int npix_y, int nthreads) {

  /* Start with cells the size of the smallest tile, unless that makes too
   * many of them. */
  int side = MIN_TILE_SIDE;
  while (((size_t)(npix_x + side - 1) / side) * ((npix_y + side - 1) / side) >
         MAX_GRID_CELLS) {
    side *= 2;
  }

  /* Double the cells until a single one covers the whole image. */
  cells.ncells = 0;
  while (true) {
    const int nx = (npix_x + side - 1) / side;
    const int ny = (npix_y + side - 1) / side;
    cells.side.push_back(side);
    cells.nx.push_back(nx);
    cells.ny.push_back(ny);
    cells.first.push_back(cells.ncells);
    cells.ncells += nx * ny;
    if (nx == 1 && ny == 1) {
      break;
    }
    side *= 2;
  }

  /* Each thread gets one run of particles, as long as there are enough
   * particles to be worth waking the threads for. It's all the threads or
   * just the one, a team of any other size would have OpenMP resizing its
   * team on the way into and out of the tile loop on every call (none of
   * this is zeroed here, the threads do that as they first touch their own
   * bit). */
  cells.nchunks = 1;
  if (nthreads > 1 && npart / nthreads >= MIN_PARTS_PER_THREAD) {
    cells.nchunks = nthreads;
  }
  cells.keys.reset(new int[std::max(npart, 1)]);
  cells.counts.reset(new size_t[(size_t)cells.nchunks * cells.ncells]);
}

/**
 * @brief Get the cell a particle belongs in.
 *
 * @param cells The particle cells.
 * @param part The particle (in the image's frame).
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 *
 * @return The index of the cell.
 */
template <typename GeomReal>
static inline int get_particle_cell(const particle_cells<GeomReal> &cells,
                                    const image_particle<GeomReal> &part,
                                    double threshold, double res) {

  /* Find the finest level with cells at least as wide as the kernel (the
   * coarsest level takes whatever is left). */
  const double diameter = 2.0 * part.sml * threshold / res;
  size_t level = 0;
  while (level + 1 < cells.side.size() && cells.side[level] < diameter) {
    level++;
  }

  /* Which cell is the particle in? Particles off the edge of the image go
   * in the cell at the edge. */
  const double cell_res = res * cells.side[level];
  const double ci = std::min(std::max(floor(part.pos[0] / cell_res), 0.0),
                             (double)(cells.nx[level] - 1));
  const double cj = std::min(std::max(floor(part.pos[1] / cell_res), 0.0),
                             (double)(cells.ny[level] - 1));

  return cells.first[level] + (int)ci * cells.ny[level] + (int)cj;
}

/**
 * @brief Count the kernels reaching each block of pixels.
 *
 * The image is cut into blocks of MIN_TILE_SIDE pixels (the smallest a tile
 * can be) and every kernel is counted in the blocks it reaches, in a single
 * (threaded) pass over the particles. The counts are returned summed over all
 * the blocks below and to the left of each block corner (a summed area table),
 * so the cost of any tile can be read off its 4 corners (see tile_cost).
 *
 * Since we are looking at every particle anyway, this is also where we find
 * the cell each belongs in and count the particles in each cell, ready for
 * them to be sorted (see sort_particles_into_cells).
 *
 * @param geom The particle geometry.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param nblock_x The number of blocks along the x axis.
 * @param nblock_y The number of blocks along the y axis.
 * @param bounds The minimum then maximum of the positions along each axis,
 *               as they were given to us (output, 6 values, can be NULL).
 * @param cells The particle cells (the cell of each particle and the counts
 *              are set here).
 *
 * @return The summed counts at each block corner, (nblock_x + 1) x
 *         (nblock_y + 1).
 */
template <typename GeomReal>
static std::vector<double> sum_block_costs(
    const particle_geometry<GeomReal> &geom, double threshold, double res,
    int npix_x, int npix_y, int nblock_x, int nblock_y, double *bounds,
    particle_cells<GeomReal> &cells) {

  /* The corners of the blocks (there's one more than there are blocks). */
  const size_t ncorner_y = (size_t)nblock_y + 1;
  std::vector<double> counts(((size_t)nblock_x + 1) * ncorner_y, 0.0);

  /* Mark the corners of the rectangle of blocks each kernel reaches. Summing
   * these along both axes then gives the number of kernels in each block.
   * Each run of particles marks its own copy, which are added together at
   * the end. */
  const image_tile image = {0, npix_x, 0, npix_y, 0.0};
  for (int d = 0; d < 3 && bounds != NULL; d++) {
    bounds[d] = HUGE_VAL;
    bounds[3 + d] = -HUGE_VAL;
  }
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(static, 1) \
    num_threads(cells.nchunks) if (cells.nchunks > 1)
#endif
  for (int chunk = 0; chunk < cells.nchunks; chunk++) {
    std::vector<double> marks(counts.size(), 0.0);

    /* This run of particles counts its own particles in each cell. */
    size_t *cell_counts = &cells.counts[(size_t)chunk * cells.ncells];
    std::fill(cell_counts, cell_counts + cells.ncells, 0);

    /* While we are here, find the extent of the positions (the Python side
     * uses it to check they are centred). */
    double lo[3] = {HUGE_VAL, HUGE_VAL, HUGE_VAL};
    double hi[3] = {-HUGE_VAL, -HUGE_VAL, -HUGE_VAL};

    /* Loop over this run of particles. */
    const int p_begin = (int)((long long)geom.npart * chunk / cells.nchunks);
    const int p_end =
        (int)((long long)geom.npart * (chunk + 1) / cells.nchunks);
    for (int p = p_begin; p < p_end; p++) {

      /* Update the extent of the positions. */
      for (int d = 0; d < 3; d++) {
        const double x = geom.pos[(size_t)p * 3 + d];
        lo[d] = std::min(lo[d], x);
        hi[d] = std::max(hi[d], x);
      }

      /* Get the kernel's pixels in the image (if any). */
      const image_particle<GeomReal> part = get_tile_particle(geom, p);
      int i_lo, i_hi, j_lo, j_hi;
      if (!kernel_pixels_in_tile(&part, image, threshold, res, i_lo, i_hi,
                                 j_lo, j_hi)) {
        cells.keys[p] = -1;
        continue;
      }

      /* Find the particle's cell and count it. */
      const int cell = get_particle_cell(cells, part, threshold, res);
      cells.keys[p] = cell;
      cell_counts[cell]++;

      /* Which blocks are those pixels in? */
      const size_t bi_lo = i_lo / MIN_TILE_SIDE;
      const size_t bi_hi = i_hi / MIN_TILE_SIDE + 1;
      const size_t bj_lo = j_lo / MIN_TILE_SIDE;
      const size_t bj_hi = j_hi / MIN_TILE_SIDE + 1;

      /* Mark the rectangle's corners. */
      marks[bi_lo * ncorner_y + bj_lo] += 1.0;
      marks[bi_hi * ncorner_y + bj_lo] -= 1.0;
      marks[bi_lo * ncorner_y + bj_hi] -= 1.0;
      marks[bi_hi * ncorner_y + bj_hi] += 1.0;
    }

    /* Add this run's marks (and extent) to the rest. */
#ifdef WITH_OPENMP
#pragma omp critical
#endif
    {
      for (size_t i = 0; i < counts.size(); i++) {
        counts[i] += marks[i];
      }
      for (int d = 0; d < 3 && bounds != NULL; d++) {
        bounds[d] = std::min(bounds[d], lo[d]);
        bounds[3 + d] = std::max(bounds[3 + d], hi[d]);
      }
    }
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
 * @param geom The particle geometry.
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 * @param npix_x The number of pixels along the x axis.
 * @param npix_y The number of pixels along the y axis.
 * @param nimgs The number of images to populate.
 * @param nthreads The number of threads the tiles will be shared between.
 * @param bounds The extent of the positions (output, see sum_block_costs).
 * @param cells The particle cells (laid out here, with the cell of each
 *              particle found ready for sort_particles_into_cells).
 *
 * @return The tiles to populate.
 */
template <typename GeomReal>
static std::vector<image_tile> build_image_tiles(
    const particle_geometry<GeomReal> &geom, double threshold, double res,
    int npix_x, int npix_y, int nimgs, int nthreads, double *bounds,
    particle_cells<GeomReal> &cells) {

  tic("build_image_tiles");

  /* Choose a starting tile side so its buffer fits in the cache. */
  int side = (int)sqrt((double)TILE_BUFFER_BYTES / (sizeof(double) * nimgs));
  side = std::min(std::max(side, MIN_TILE_SIDE), MAX_TILE_SIDE);
  side -= side % MIN_TILE_SIDE;

  /* Lay out the grid of cells the particles will be sorted into. */
  init_particle_cells(cells, geom.npart, npix_x, npix_y, nthreads);

  /* Count the kernels reaching each block of pixels, which gives us the
   * cost of any tile (and find the cell of each particle on the way). */
  const int nblock_x = (npix_x + MIN_TILE_SIDE - 1) / MIN_TILE_SIDE;
  const int nblock_y = (npix_y + MIN_TILE_SIDE - 1) / MIN_TILE_SIDE;
  const std::vector<double> sums = sum_block_costs(
      geom, threshold, res, npix_x, npix_y, nblock_x, nblock_y, bounds, cells);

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

/**
 * @brief Sort the particles into their cells.
 *
 * The cell of each particle and the number of particles each run has in
 * each cell were found with the tile costs (see sum_block_costs). All that
 * is left is to turn the counts into where each run's particles go in each
 * cell, and write each particle (in the image's frame) into its place. Every
 * particle is written exactly once, and no run writes where another does.
 *
 * @param geom The particle geometry.
 * @param cells The particle cells.
 */
template <typename GeomReal>
static void sort_particles_into_cells(const particle_geometry<GeomReal> &geom,
                                      particle_cells<GeomReal> &cells) {

  tic("sort_particles_into_cells");

  /* Turn the counts into where each run's particles start in each cell (the
   * cells one after another, and within a cell the runs one after another). */
  cells.start.assign((size_t)cells.ncells + 1, 0);
  for (int cell = 0; cell < cells.ncells; cell++) {
    size_t count = 0;
    for (int chunk = 0; chunk < cells.nchunks; chunk++) {
      size_t &cursor = cells.counts[(size_t)chunk * cells.ncells + cell];
      const size_t mine = cursor;
      cursor = cells.start[cell] + count;
      count += mine;
    }
    cells.start[cell + 1] = cells.start[cell] + count;
  }

  /* Allocate the particles (without zeroing them, every one is about to be
   * written). */
  cells.parts.reset(new image_particle<GeomReal>[cells.start[cells.ncells]]);

  /* Each run writes its particles into their cells. */
#ifdef WITH_OPENMP
#pragma omp parallel for schedule(static, 1) \
    num_threads(cells.nchunks) if (cells.nchunks > 1)
#endif
  for (int chunk = 0; chunk < cells.nchunks; chunk++) {
    size_t *cursor = &cells.counts[(size_t)chunk * cells.ncells];

    /* Loop over this run of particles. */
    const int p_begin = (int)((long long)geom.npart * chunk / cells.nchunks);
    const int p_end =
        (int)((long long)geom.npart * (chunk + 1) / cells.nchunks);
    for (int p = p_begin; p < p_end; p++) {

      /* Skip particles that never reach the image. */
      const int cell = cells.keys[p];
      if (cell < 0) {
        continue;
      }
      cells.parts[cursor[cell]++] = get_tile_particle(geom, p);
    }
  }

  toc("sort_particles_into_cells");
}

/**
 * @brief Call a function with the particles of every cell that can reach a
 *        tile.
 *
 * On each level a kernel reaches no further than half a cell from its
 * centre, so these are the cells within half a cell of the tile. Not every
 * particle in them will reach the tile, that is for the function to check.
 *
 * @param cells The particle cells.
 * @param tile The tile.
 * @param func The function to call with each cell's particles and how many
 *             there are.
 */
template <typename GeomReal, typename Func>
static inline void for_each_cell_reaching_tile(
    const particle_cells<GeomReal> &cells, const image_tile &tile,
    Func &&func) {

  /* Loop over the levels of the grid. */
  for (size_t level = 0; level < cells.side.size(); level++) {

    /* Get the cells within half a cell of the tile. */
    const int side = cells.side[level];
    const int ci_lo = std::max(tile.i_min - side / 2, 0) / side;
    const int ci_hi =
        std::min((tile.i_max + side / 2) / side, cells.nx[level] - 1);
    const int cj_lo = std::max(tile.j_min - side / 2, 0) / side;
    const int cj_hi =
        std::min((tile.j_max + side / 2) / side, cells.ny[level] - 1);

    /* Hand over the particles of each (that has any). */
    for (int ci = ci_lo; ci <= ci_hi; ci++) {
      for (int cj = cj_lo; cj <= cj_hi; cj++) {
        const size_t cell = cells.first[level] + ci * cells.ny[level] + cj;
        const size_t count = cells.start[cell + 1] - cells.start[cell];
        if (count > 0) {
          func(&cells.parts[cells.start[cell]], count);
        }
      }
    }
  }
}

#endif /* TILING_H */
