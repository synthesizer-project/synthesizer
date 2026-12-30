#ifndef INTEGRATION_H_
#define INTEGRATION_H_

#include <cstddef>

/**
 * @brief Integrate one pair of intervals with Simpson's rule.
 *
 * The two intervals may have different widths. A pair with a zero width
 * interval contributes nothing rather than dividing by zero.
 *
 * @tparam T The floating-point type of the calculation.
 *
 * @param h0 Width of the first interval.
 * @param h1 Width of the second interval.
 * @param f0 Integrand at the first sample.
 * @param f1 Integrand at the middle sample.
 * @param f2 Integrand at the last sample.
 *
 * @return The integral over the pair.
 */
template <typename T>
inline T simps_pair(T h0, T h1, T f0, T f1, T f2) {
  /* Skip degenerate intervals rather than dividing by zero. */
  if (h0 == T(0) || h1 == T(0)) {
    return T(0);
  }

  return (h0 + h1) / T(6) *
         ((T(2) - h1 / h0) * f0 + ((h0 + h1) * (h0 + h1)) / (h0 * h1) * f1 +
          (T(2) - h0 / h1) * f2);
}

/**
 * @brief Integrate one 1D function using composite Simpson's rule.
 *
 * The abscissae are supplied explicitly so this helper can be reused by both
 * generic array integrations and specialised kernel builders. The spacing
 * need not be uniform.
 *
 * @tparam XReal The floating-point type of the x array.
 * @tparam YReal The floating-point type of the y array.
 * @tparam OutT The floating-point type of the returned integral.
 *
 * @param x 1D array of x values.
 * @param y 1D array of y values.
 * @param n Number of samples.
 *
 * @return The integrated value.
 */
template <typename XReal, typename YReal, typename OutT = YReal>
inline OutT simps_1d(const XReal *x, const YReal *y, size_t n) {
  /* Accumulate in double so reduced precision outputs don't degrade the
   * summation over many samples. */
  double integral = 0.0;

  if (n < 2) {
    return static_cast<OutT>(integral);
  }

  /* Apply Simpson's rule over pairs of intervals. */
  for (size_t j = 0; j < (n - 1) / 2; ++j) {
    const size_t k = 2 * j;
    integral += simps_pair(
        static_cast<double>(x[k + 1] - x[k]),
        static_cast<double>(x[k + 2] - x[k + 1]), static_cast<double>(y[k]),
        static_cast<double>(y[k + 1]), static_cast<double>(y[k + 2]));
  }

  /* Finish with a trapezoidal tail when the sample count leaves one interval
   * uncovered by the Simpson pairs. */
  if ((n - 1) % 2 != 0) {
    integral +=
        0.5 * static_cast<double>(x[n - 1] - x[n - 2]) *
        (static_cast<double>(y[n - 1]) + static_cast<double>(y[n - 2]));
  }

  return static_cast<OutT>(integral);
}

/**
 * @brief Integrate one 1D function using the trapezoidal rule.
 *
 * @tparam XReal The floating-point type of the x array.
 * @tparam YReal The floating-point type of the y array.
 * @tparam OutT The floating-point type of the returned integral.
 *
 * @param x 1D array of x values.
 * @param y 1D array of y values.
 * @param n Number of samples.
 *
 * @return The integrated value.
 */
template <typename XReal, typename YReal, typename OutT = YReal>
inline OutT trapz_1d(const XReal *x, const YReal *y, size_t n) {
  /* Accumulate in double so reduced precision outputs don't degrade the
   * summation over many samples. */
  double integral = 0.0;

  if (n < 2) {
    return static_cast<OutT>(integral);
  }

  /* Sum the trapezoidal contribution from every interval. */
  for (size_t j = 0; j < n - 1; ++j) {
    integral += 0.5 * static_cast<double>(x[j + 1] - x[j]) *
                (static_cast<double>(y[j + 1]) + static_cast<double>(y[j]));
  }

  return static_cast<OutT>(integral);
}

#endif  // INTEGRATION_H_
