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

/* Include octree header for particle struct definition. */
#include "../../extensions/octree.h"

/*! The sample points per smoothing length (along each axis) used when
 * integrating a kernel over a pixel. The points are those of 2 point
 * Gauss-Legendre quadrature. With this many a kernel of any size next to the
 * pixels has its total conserved to better than 0.1% and each pixel good to
 * 0.3% of the brightest. */
#define KERNEL_SAMPLES_PER_SML 6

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
 * @brief Calculate pixel-kernel overlap distances.
 *
 * This function calculates the minimum and maximum distances from a particle
 * to a pixel, which are used to determine if/how the pixel overlaps with the
 * particle's kernel.
 *
 * @param part_x Particle x position.
 * @param part_y Particle y position.
 * @param pix_x_min Pixel minimum x coordinate.
 * @param pix_x_max Pixel maximum x coordinate.
 * @param pix_y_min Pixel minimum y coordinate.
 * @param pix_y_max Pixel maximum y coordinate.
 * @param sml Particle smoothing length.
 * @param q_min Output: minimum distance (to closest point in pixel) / sml.
 * @param q_max Output: maximum distance (to farthest corner) / sml.
 * @param q_center Output: distance to pixel center / sml.
 */
inline void calculate_pixel_kernel_overlap(double part_x, double part_y,
                                           double pix_x_min, double pix_x_max,
                                           double pix_y_min, double pix_y_max,
                                           double sml, double &q_min,
                                           double &q_max, double &q_center) {

  /* Find the closest point in the pixel to the particle. */
  double closest_x = std::max(pix_x_min, std::min(part_x, pix_x_max));
  double closest_y = std::max(pix_y_min, std::min(part_y, pix_y_max));
  double dx_min = closest_x - part_x;
  double dy_min = closest_y - part_y;
  double b_min = sqrt(dx_min * dx_min + dy_min * dy_min);
  q_min = b_min / sml;

  /* Find the farthest corner from the particle. */
  q_max = 0.0;
  for (int ci = 0; ci <= 1; ci++) {
    for (int cj = 0; cj <= 1; cj++) {
      double corner_x = (ci == 0) ? pix_x_min : pix_x_max;
      double corner_y = (cj == 0) ? pix_y_min : pix_y_max;
      double dx_c = corner_x - part_x;
      double dy_c = corner_y - part_y;
      double b_corner = sqrt(dx_c * dx_c + dy_c * dy_c);
      double q_corner = b_corner / sml;
      if (q_corner > q_max) {
        q_max = q_corner;
      }
    }
  }

  /* Calculate pixel center distance. */
  double pix_x_center = (pix_x_min + pix_x_max) / 2.0;
  double pix_y_center = (pix_y_min + pix_y_max) / 2.0;
  double dx_center = pix_x_center - part_x;
  double dy_center = pix_y_center - part_y;
  double b_center = sqrt(dx_center * dx_center + dy_center * dy_center);
  q_center = b_center / sml;
}

/**
 * @brief Compute normalization factor so truncated kernels conserve flux.
 *
 * This function calculates the ratio between the full kernel integral and
 * the truncated kernel integral (up to threshold), allowing us to rescale
 * kernel values to ensure flux conservation when using a finite support.
 *
 * @param kernel The precomputed kernel look up table.
 * @param kdim The dimension of the kernel array.
 * @param threshold The threshold value for kernel truncation.
 *
 * @return Normalization factor to multiply kernel values by.
 */
inline double compute_kernel_norm(const double *kernel, int kdim,
                                  double threshold) {
  double dq = 1.0 / (kdim - 1);
  double full_integral = 0.0;
  double partial_integral = 0.0;

  int max_idx = kdim - 1;
  double integral = 0.0;

  for (int i = 0; i < max_idx; i++) {
    double q0 = i * dq;
    double q1 = (i + 1) * dq;
    double w0 = kernel[i];
    double w1 = kernel[i + 1];
    double avg = 0.5 * (w0 + w1);
    /* Integrate 2π q K(q) dq via trapezoid; ∫q dq over [q0,q1] =
     * 0.5(q1^2-q0^2) */
    double seg = 2.0 * M_PI * avg * 0.5 * (q1 * q1 - q0 * q0);
    integral += seg;
    if (q0 < threshold) {
      double q1c = q1;
      double w1c = w1;
      if (q1c > threshold) {
        q1c = threshold;
        double frac = (q1c - q0) / dq;
        w1c = w0 * (1.0 - frac) + kernel[i + 1] * frac;
      }
      double avgt = 0.5 * (w0 + w1c);
      double segt = 2.0 * M_PI * avgt * 0.5 * (q1c * q1c - q0 * q0);
      partial_integral += segt;
    }
  }

  full_integral = integral;

  if (partial_integral <= 0.0) {
    return 1.0;
  }
  /* Rescale so total integral over [0,1] is unity, and partial region
   * matches. */
  return full_integral / partial_integral;
}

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
inline bool kernel_fully_inside_pixel(const particle<GeomReal> *part,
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
 * @brief Integrate a particle's kernel over a rectangle.
 *
 * The rectangle is cut into cells, each sampled at the points of 2 point
 * Gauss-Legendre quadrature along each axis. The number of cells follows the
 * size of the rectangle next to the smoothing length, so however big or small
 * the kernel is next to a pixel it is sampled at the same density (and no
 * more): a pixel well inside a wide kernel gets a single cell, while a
 * narrow kernel gets enough cells to resolve it.
 *
 * @param part Pointer to the particle.
 * @param x_lo Rectangle minimum x coordinate.
 * @param y_lo Rectangle minimum y coordinate.
 * @param width_x Rectangle width along x.
 * @param width_y Rectangle width along y.
 * @param kernel Pointer to kernel interpolation table.
 * @param kdim Dimension of kernel table.
 * @param threshold Kernel threshold value.
 *
 * @return The kernel contribution value (normalized).
 */
template <typename GeomReal>
inline double integrate_kernel_over_rectangle(const particle<GeomReal> *part,
                                              double x_lo, double y_lo,
                                              double width_x, double width_y,
                                              const double *kernel, int kdim,
                                              double threshold) {

  /* The 2 Gauss-Legendre points of a cell (as fractions of its width). */
  const double gauss[2] = {0.21132486540518713, 0.78867513459481287};

  /* How many cells do we need to resolve the kernel? (each holds 2 sample
   * points per axis) */
  const double cells_per_sml = 0.5 * KERNEL_SAMPLES_PER_SML;
  const int ncell_x =
      std::max(1, static_cast<int>(ceil(cells_per_sml * width_x / part->sml)));
  const int ncell_y =
      std::max(1, static_cast<int>(ceil(cells_per_sml * width_y / part->sml)));
  const double cell_x = width_x / ncell_x;
  const double cell_y = width_y / ncell_y;

  /* Sum the kernel over every sample point (the points are equally
   * weighted). */
  double kvalue_sum = 0.0;
  for (int si = 0; si < 2 * ncell_x; si++) {

    /* Get this sample's offset from the particle along x. */
    const double dx = x_lo + (si / 2 + gauss[si % 2]) * cell_x - part->pos[0];

    for (int sj = 0; sj < 2 * ncell_y; sj++) {

      /* Get this sample's offset from the particle along y. */
      const double dy =
          y_lo + (sj / 2 + gauss[sj % 2]) * cell_y - part->pos[1];

      /* Add the kernel contribution from this sample point. */
      const double q = sqrt(dx * dx + dy * dy) / part->sml;
      kvalue_sum += interpolate_kernel(q, kernel, kdim, threshold);
    }
  }

  /* Average the kernel value over the sample points. */
  const double kvalue =
      kvalue_sum / static_cast<double>(4 * ncell_x * ncell_y);

  /* Apply SPH normalization: kernel value / h^2 * rectangle area */
  return kvalue / (part->sml * part->sml) * width_x * width_y;
}

/**
 * @brief Calculate contribution when entire pixel is inside the kernel.
 *
 * When the pixel is wholly contained within the kernel support, we integrate
 * the kernel over the whole pixel (see integrate_kernel_over_rectangle).
 *
 * @param pix_x_min Pixel minimum x coordinate.
 * @param pix_y_min Pixel minimum y coordinate.
 * @param res Pixel resolution.
 * @param part Pointer to the particle.
 * @param kernel Pointer to kernel interpolation table.
 * @param kdim Dimension of kernel table.
 * @param threshold Kernel threshold value.
 *
 * @return The kernel contribution value (normalized).
 */
template <typename GeomReal>
inline double pixel_inside_kernel_contribution(double pix_x_min,
                                               double pix_y_min, double res,
                                               const particle<GeomReal> *part,
                                               const double *kernel, int kdim,
                                               double threshold) {

  /* The whole pixel is inside the kernel, so integrate over all of it. */
  return integrate_kernel_over_rectangle(part, pix_x_min, pix_y_min, res, res,
                                         kernel, kdim, threshold);
}

/**
 * @brief Calculate contribution when pixel is partially inside the kernel.
 *
 * When the pixel straddles the kernel boundary, we integrate the kernel over
 * the part of the pixel the kernel can reach (the pixel's overlap with the
 * square bounding the kernel). Sampling only the overlap keeps the cost
 * bounded however small the kernel is next to the pixel.
 *
 * @param part Pointer to the particle.
 * @param pix_x_min Pixel minimum x coordinate.
 * @param pix_y_min Pixel minimum y coordinate.
 * @param kernel Pointer to kernel interpolation table.
 * @param kdim Dimension of kernel table.
 * @param threshold Kernel threshold value.
 * @param res Pixel resolution.
 *
 * @return The kernel contribution value (normalized).
 */
template <typename GeomReal>
inline double pixel_kernel_partial_overlap_contribution(
    const particle<GeomReal> *part, double pix_x_min, double pix_y_min,
    const double *kernel, int kdim, double threshold, double res) {

  /* Get the part of the pixel the kernel can reach. */
  double kernel_radius = part->sml * threshold;
  double x_lo = std::max(pix_x_min, part->pos[0] - kernel_radius);
  double x_hi = std::min(pix_x_min + res, part->pos[0] + kernel_radius);
  double y_lo = std::max(pix_y_min, part->pos[1] - kernel_radius);
  double y_hi = std::min(pix_y_min + res, part->pos[1] + kernel_radius);
  double width_x = x_hi - x_lo;
  double width_y = y_hi - y_lo;

  /* The kernel may only touch the pixel's edge. */
  if (width_x <= 0.0 || width_y <= 0.0) {
    return 0.0;
  }

  /* Integrate the kernel over the overlap. */
  return integrate_kernel_over_rectangle(part, x_lo, y_lo, width_x, width_y,
                                         kernel, kdim, threshold);
}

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
inline double pixel_kernel_weight(const particle<GeomReal> *part, int iii,
                                  int jjj, const double *kernel, int kdim,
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
      /* Pixel wholly inside kernel: integrate over the whole pixel. */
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

#endif /* KERNEL_SMOOTHING_FUNCS_H */
