/******************************************************************************
 * Shared kernel functions for SPH imaging
 *
 * This header contains reusable functions for SPH kernel interpolation and
 * pixel-kernel overlap calculations that are used by both 2D imaging and
 * spectral cube generation.
 *****************************************************************************/

#ifndef KERNEL_SMOOTHING_FUNCS_H
#define KERNEL_SMOOTHING_FUNCS_H

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

/*! The number of cells along each axis of the kernel integral table (see
 * build_kernel_integral_table). The table's cells are far smaller than a
 * smoothing length, so the weight of a pixel is good to much better than
 * 0.1% of the kernel however big or small the kernel is next to the pixel
 * (130 kB of table, built in well under a millisecond). */
#define KERNEL_INTEGRAL_CELLS 128

/**
 * @brief Inline function for kernel interpolation.
 *
 * This function interpolates the value of the kernel at a given distance
 * from the center, `q`, it starts from the precomputed kernel look up table
 * and refines this value using linear interpolation.
 *
 * @param q The distance from the center, normalized by the smoothing length.
 * @param kernel The precomputed kernel look up table.
 * @param kdim The dimension of the kernel (number of entries in the kernel
 * array, which span q in [0, 1] inclusive, i.e. kdim - 1 bins).
 * @param threshold The threshold value for the kernel, above which the kernel
 * value is zero.
 *
 * @return The interpolated kernel value at distance `q`.
 */
inline double interpolate_kernel(double q, const double *kernel, int kdim,
                                 double threshold) {

  /* Early exit if q is above the threshold */
  if (q >= threshold) {
    return 0.0;
  }

  /* Convert q to a fraction of the kernel dimension (the kdim entries span
   * [0, 1] so there are kdim - 1 bins) */
  double q_scaled = q * (kdim - 1);

  /* Return the maximum kernel value if q is beyond the last entry */
  if (q_scaled >= kdim - 1) {
    return kernel[kdim - 1];
  }

  /* Linear interpolation between the two nearest kernel values */
  int kindex_low = static_cast<int>(q_scaled);
  double frac = q_scaled - kindex_low;
  return kernel[kindex_low] * (1.0 - frac) + kernel[kindex_low + 1] * frac;
}

/**
 * @brief Build the table of the kernel integrated over rectangles.
 *
 * Entry (i, j) holds the integral of the kernel over the rectangle from the
 * kernel's centre out to i cells along x and j cells along y (the cells
 * split the kernel's radius into KERNEL_INTEGRAL_CELLS). The kernel is the
 * same in every quadrant, so the integral over any rectangle is a
 * combination of 4 entries (see kernel_integral), which makes the weight of
 * a pixel cost the same however many smoothing lengths it spans.
 *
 * The table is normalised so the whole kernel (inside the threshold)
 * integrates to exactly 1. The weights of a particle's pixels therefore sum
 * to exactly 1 too, whatever the pixel size and with or without truncation.
 *
 * @param kernel The precomputed kernel look up table.
 * @param kdim The dimension of the kernel array.
 * @param threshold The threshold value for kernel truncation.
 *
 * @return The table ((KERNEL_INTEGRAL_CELLS + 1)^2 entries, x major).
 */
inline std::vector<double> build_kernel_integral_table(const double *kernel,
                                                       int kdim,
                                                       double threshold) {

  /* The 2 Gauss-Legendre points of a cell (as fractions of its width). */
  const double gauss[2] = {0.21132486540518713, 0.78867513459481287};

  /* Set up the table (the first row and column are rectangles with no
   * area, so stay 0). */
  const int n = KERNEL_INTEGRAL_CELLS;
  const int dim = n + 1;
  const double width = threshold / n;
  std::vector<double> table((size_t)dim * dim, 0.0);

  /* Integrate the kernel over each cell (sampling it at the Gauss-Legendre
   * points) and sum the cells up along y as we go. */
  for (int i = 0; i < n; i++) {
    double column_sum = 0.0;
    for (int j = 0; j < n; j++) {

      /* Sum the kernel over the cell's 4 sample points. */
      for (int si = 0; si < 2; si++) {
        const double x = (i + gauss[si]) * width;
        for (int sj = 0; sj < 2; sj++) {
          const double y = (j + gauss[sj]) * width;
          column_sum +=
              interpolate_kernel(sqrt(x * x + y * y), kernel, kdim, threshold);
        }
      }

      /* Everything out to this cell is the rectangle one cell narrower
       * plus this strip of cells. */
      table[(size_t)(i + 1) * dim + j + 1] =
          table[(size_t)i * dim + j + 1] + column_sum;
    }
  }

  /* Normalise so each quadrant holds a quarter of the kernel (an empty
   * kernel is left as it is, it weights nothing). */
  const double total = table[(size_t)dim * dim - 1];
  if (total > 0.0) {
    for (double &entry : table) {
      entry *= 0.25 / total;
    }
  }

  return table;
}

/**
 * @brief Get the table of the kernel integrated over rectangles.
 *
 * Building the table is quick, but next to a small image it is not nothing,
 * and the same kernel is used call after call. So we hold on to the last
 * table we built (and the kernel it was built from) and hand that back
 * whenever we are given the same kernel again (the table itself, not a
 * copy of it).
 *
 * @param kernel The precomputed kernel look up table.
 * @param kdim The dimension of the kernel array.
 * @param threshold The threshold value for kernel truncation.
 *
 * @return The table (see build_kernel_integral_table).
 */
inline std::shared_ptr<const std::vector<double>> get_kernel_integral_table(
    const double *kernel, int kdim, double threshold) {

  /* The last kernel we saw and its table (shared by every thread calling
   * in from Python, hence the lock). */
  static std::mutex lock;
  static std::vector<double> last_kernel;
  static std::shared_ptr<const std::vector<double>> last_table;
  static double last_threshold = -1.0;
  std::lock_guard<std::mutex> guard(lock);

  /* A new kernel? Then build its table. */
  if (!last_table || last_threshold != threshold ||
      last_kernel.size() != (size_t)kdim ||
      !std::equal(kernel, kernel + kdim, last_kernel.begin())) {
    last_table = std::make_shared<const std::vector<double>>(
        build_kernel_integral_table(kernel, kdim, threshold));
    last_kernel.assign(kernel, kernel + kdim);
    last_threshold = threshold;
  }

  return last_table;
}

/**
 * @brief Get the kernel integrated from its centre out to a point.
 *
 * This is the integral over the rectangle with the kernel's centre and the
 * point as opposite corners, signed so that the integral over any rectangle
 * [x0, x1] x [y0, y1] is
 *
 *   I(x1, y1) - I(x0, y1) - I(x1, y0) + I(x0, y0).
 *
 * The table is interpolated linearly, i.e. the kernel is taken to be flat
 * across each of the table's (tiny) cells.
 *
 * @param table The kernel integral table (see build_kernel_integral_table).
 * @param x The x offset from the kernel's centre (in smoothing lengths).
 * @param y The y offset from the kernel's centre (in smoothing lengths).
 * @param threshold The threshold value for kernel truncation.
 *
 * @return The signed integral of the kernel.
 */
inline double kernel_integral(const double *table, double x, double y,
                              double threshold) {

  /* Where is the point in the table? (nothing lies beyond the threshold) */
  const int n = KERNEL_INTEGRAL_CELLS;
  const int dim = n + 1;
  const double u = std::min(fabs(x) / threshold, 1.0) * n;
  const double v = std::min(fabs(y) / threshold, 1.0) * n;

  /* Get the cell holding the point and where the point is within it. */
  const int i = std::min(static_cast<int>(u), n - 1);
  const int j = std::min(static_cast<int>(v), n - 1);
  const double fu = u - i;
  const double fv = v - j;

  /* Interpolate between the cell's 4 corners. */
  const double *row = &table[(size_t)i * dim + j];
  const double value = (1.0 - fu) * ((1.0 - fv) * row[0] + fv * row[1]) +
                       fu * ((1.0 - fv) * row[dim] + fv * row[dim + 1]);

  /* Quadrants either side of an axis have opposite signs. */
  return ((x < 0.0) != (y < 0.0)) ? -value : value;
}

/**
 * @brief A particle on the image.
 *
 * This is all the image needs of a particle: where it is on the image, its
 * smoothing length (both in the image's units) and which particle it is.
 * The sorted particles are an array of these, so we keep them small.
 */
template <typename GeomReal>
struct image_particle {

  /*! The x and y position on the image. */
  GeomReal pos[2];

  /*! The smoothing length. */
  GeomReal sml;

  /*! The index of the particle in the original arrays. */
  int index;
};

/**
 * @brief Check if the entire kernel support lies within the pixel.
 *
 * @param part Pointer to the particle.
 * @param pix_x_min Pixel minimum x coordinate.
 * @param pix_x_max Pixel maximum x coordinate.
 * @param pix_y_min Pixel minimum y coordinate.
 * @param pix_y_max Pixel maximum y coordinate.
 * @param kernel_radius Kernel support radius (sml * threshold).
 *
 * @return True if kernel is fully inside pixel, false otherwise.
 */
template <typename GeomReal>
inline bool kernel_fully_inside_pixel(const image_particle<GeomReal> *part,
                                      double pix_x_min, double pix_x_max,
                                      double pix_y_min, double pix_y_max,
                                      double kernel_radius) {
  /* Particle must be inside the pixel, and the kernel radius must not cross
   * any pixel edge. */
  double dx_left = part->pos[0] - pix_x_min;
  double dx_right = pix_x_max - part->pos[0];
  double dy_bottom = part->pos[1] - pix_y_min;
  double dy_top = pix_y_max - part->pos[1];

  return (dx_left >= 0.0 && dx_right >= 0.0 && dy_bottom >= 0.0 &&
          dy_top >= 0.0 && dx_left >= kernel_radius &&
          dx_right >= kernel_radius && dy_bottom >= kernel_radius &&
          dy_top >= kernel_radius);
}

/**
 * @brief Calculate the weight of a particle's kernel in one pixel.
 *
 * @param part The particle.
 * @param iii The pixel's index along x.
 * @param jjj The pixel's index along y.
 * @param table The kernel integral table (see build_kernel_integral_table).
 * @param threshold The threshold for the kernel.
 * @param res The pixel resolution.
 *
 * @return The fraction of the particle's kernel in the pixel (0 if the
 *         kernel doesn't reach it).
 */
template <typename GeomReal>
inline double pixel_kernel_weight(const image_particle<GeomReal> *part,
                                  int iii, int jjj, const double *table,
                                  double threshold, double res) {

  /* Calculate the pixel bounds. */
  double pix_x_min = iii * res;
  double pix_x_max = (iii + 1) * res;
  double pix_y_min = jjj * res;
  double pix_y_max = (jjj + 1) * res;

  /* Calculate kernel support radius */
  double kernel_radius = part->sml * threshold;

  /* Fast path: kernel wholly inside this pixel. */
  if (kernel_fully_inside_pixel(part, pix_x_min, pix_x_max, pix_y_min,
                                pix_y_max, kernel_radius)) {
    return 1.0; /* Entire kernel mass inside this pixel */
  }

  /* Pixels the kernel doesn't reach get nothing (exactly nothing, rounding
   * in the integral below would otherwise leave them a stray weight to
   * carry around). */
  const double dx_min =
      std::max(pix_x_min, std::min((double)part->pos[0], pix_x_max)) -
      part->pos[0];
  const double dy_min =
      std::max(pix_y_min, std::min((double)part->pos[1], pix_y_max)) -
      part->pos[1];
  if (dx_min * dx_min + dy_min * dy_min >= kernel_radius * kernel_radius) {
    return 0.0;
  }

  /* Get the pixel's edges relative to the particle (in smoothing
   * lengths). */
  const double x_lo = (pix_x_min - part->pos[0]) / part->sml;
  const double x_hi = (pix_x_max - part->pos[0]) / part->sml;
  const double y_lo = (pix_y_min - part->pos[1]) / part->sml;
  const double y_hi = (pix_y_max - part->pos[1]) / part->sml;

  /* Integrate the kernel over the pixel (rounding can take a pixel on the
   * kernel's very edge a hair below nothing). */
  return std::max(0.0, kernel_integral(table, x_hi, y_hi, threshold) -
                           kernel_integral(table, x_lo, y_hi, threshold) -
                           kernel_integral(table, x_hi, y_lo, threshold) +
                           kernel_integral(table, x_lo, y_lo, threshold));
}

#endif /* KERNEL_SMOOTHING_FUNCS_H */
