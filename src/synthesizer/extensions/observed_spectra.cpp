/* ****************************************************************************
 * C extension to convert rest-frame luminosity density spectra into
 * observer-frame flux density spectra.
 *
 * This fills observer-frame wavelength, frequency, and flux buffers in place
 * so Python callers can avoid large temporary array allocations on the hot
 * path.
 * **************************************************************************
 */
/* Standard includes */
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <new>

/* Python includes */
#include <Python.h>

/* Local includes */
#include "cpp_to_python.h"
#include "python_to_cpp.h"
#include "timers.h"
#ifdef ATOMIC_TIMING
#include "timers_init.h"
#endif

/**
 * @brief Populate observer-frame wavelength, frequency, and flux arrays.
 *
 * This expects preallocated NumPy output buffers provided by the Python layer
 * and fills them in place. The flux conversion is applied to the full spectra
 * array, while the observer-frame wavelength and frequency grids are populated
 * from the one-dimensional emitted grids.
 *
 * @tparam Real The floating-point type for computation.
 * @tparam OutT The floating-point type stored in the output.
 * @tparam GridT The floating-point type of the grid data.
 *
 * @param lnu: The input rest-frame luminosity density spectra, shape (...,
 *     nlam).
 * @param lam: The input rest-frame wavelength grid, shape (nlam).
 * @param nu: The input rest-frame frequency grid, shape (nlam).
 * @param one_plus_z: The redshift factor (1 + z) to apply to the wavelength
 * and frequency grids.
 * @param conversion: The flux conversion factor to apply to the luminosity
 *     density spectra to convert to flux density. This should already include
 *     the (1 + z) factor for the bandwidth compression, so the kernel just
 *     applies it as a simple scaling.
 * @param nthreads: The number of threads to use for the flux conversion. If
 *     less than 1, the conversion is done in a single thread. The wavelength
 *     and frequency grid population is not parallelised since it's typically
 *     much smaller than the spectra arrays.
 * @param fnu_out: The preallocated output array for the observer-frame flux
 *     density spectra, shape (..., nlam). Must be writable and have the same
 * shape and memory layout as lnu.
 * @param obslam_out: The preallocated output array for the observer-frame
 *     wavelength grid, shape (nlam). Must be writable and have the same length
 *     as lam. Can be NULL if the caller does not need this output.
 * @param obsnu_out: The preallocated output array for the observer-frame
 *     frequency grid, shape (nlam). Must be writable and have the same length
 *     as nu. Can be NULL if the caller does not need this output.
 * @param nelem: The total number of elements in the spectra arrays (the
 * product of all dimensions of lnu). This is used to drive the parallel loop
 * for the flux conversion.
 * @param nlam: The number of wavelength/frequency bins (the size of the last
 *     dimension of lnu and the length of lam/nu). This is used to drive the
 *     loops for populating the observer-frame grids.
 */
template <typename Real, typename OutT, typename GridT>
static void compute_fnu_kernel(const Real *lnu, const GridT *lam,
                               const GridT *nu, GridT one_plus_z,
                               Real conversion, int nthreads, OutT *fnu_out,
                               GridT *obslam_out, GridT *obsnu_out,
                               npy_intp nelem, npy_intp nlam) {
#ifdef WITH_OPENMP
#pragma omp parallel for if (nthreads > 1) num_threads(nthreads) \
    schedule(static)
#endif
  for (npy_intp idx = 0; idx < nelem; idx++) {
    fnu_out[idx] = static_cast<OutT>(lnu[idx] * conversion);
  }

  if (obslam_out != NULL && obsnu_out != NULL) {
    for (npy_intp ilam = 0; ilam < nlam; ilam++) {
      obslam_out[ilam] = lam[ilam] * one_plus_z;
      obsnu_out[ilam] = nu[ilam] / one_plus_z;
    }
  }
}

/*
 * @brief Python wrapper for compute_fnu_kernel with dtype dispatch and
 * validation.
 *
 * This parses the Python-level inputs, validates them, and dispatches to the
 * correct typed kernel based on the input/output dtypes. The output arrays
 * must already be allocated by the caller and have the correct shape and
 * memory layout; no copying or allocation is done in Python.
 */
PyObject *compute_fnu(PyObject *self, PyObject *args) {
  /* We do not need the module instance argument. */
  (void)self;

  /* Declare the Python-level inputs. The caller owns the output buffers and we
   * fill them in place. */
  PyObject *lnu_obj;
  PyObject *lam_obj;
  PyObject *nu_obj;
  double one_plus_z;
  double conversion;
  int nthreads;
  PyObject *fnu_out_obj;
  PyObject *obslam_out_obj;
  PyObject *obsnu_out_obj;
  PyObject *out_dtype_obj = NULL;

  /* Parse the Python arguments. The expected signature is
   * compute_fnu(lnu, lam, nu, one_plus_z, conversion, nthreads,
   *             fnu_out, obslam_out, obsnu_out[, out_dtype]). */
  if (!PyArg_ParseTuple(args, "OOOddiOOO|O", &lnu_obj, &lam_obj, &nu_obj,
                        &one_plus_z, &conversion, &nthreads, &fnu_out_obj,
                        &obslam_out_obj, &obsnu_out_obj, &out_dtype_obj)) {
    return NULL;
  }

  /* Convert the required inputs to NumPy array views and hold references while
   * we validate shapes and execute the kernel.
   * TODO: Remove coercion by default. */
  PyArrayObject *np_lnu = (PyArrayObject *)PyArray_FromAny(
      lnu_obj, NULL, 0, 0, NPY_ARRAY_ENSUREARRAY, NULL);
  PyArrayObject *np_lam = (PyArrayObject *)PyArray_FromAny(
      lam_obj, NULL, 0, 0, NPY_ARRAY_ENSUREARRAY, NULL);
  PyArrayObject *np_nu = (PyArrayObject *)PyArray_FromAny(
      nu_obj, NULL, 0, 0, NPY_ARRAY_ENSUREARRAY, NULL);
  PyArrayObject *np_fnu_out = (PyArrayObject *)PyArray_FromAny(
      fnu_out_obj, NULL, 0, 0, NPY_ARRAY_ENSUREARRAY, NULL);
  if (!np_lnu || !np_lam || !np_nu || !np_fnu_out) {
    Py_XDECREF(np_lnu);
    Py_XDECREF(np_lam);
    Py_XDECREF(np_nu);
    Py_XDECREF(np_fnu_out);
    return NULL;
  }

  /* The observer-frame wavelength and frequency outputs are optional because
   * some call paths only need the flux conversion, while others reuse the
   * emitted grids directly. */
  PyArrayObject *np_obslam_out = array_or_none(obslam_out_obj, "obslam_out");
  PyArrayObject *np_obsnu_out = array_or_none(obsnu_out_obj, "obsnu_out");
  if (PyErr_Occurred()) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    return NULL;
  }
  Py_XINCREF(np_obslam_out);
  Py_XINCREF(np_obsnu_out);

  /* Validate that the emitted wavelength/frequency grids are one-dimensional
   * and that the spectra array has at least one dimension. */
  if (PyArray_NDIM(np_lnu) < 1 || PyArray_NDIM(np_lam) != 1 ||
      PyArray_NDIM(np_nu) != 1) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    PyErr_SetString(PyExc_ValueError,
                    "lnu must be at least 1D and lam/nu must be 1D.");
    return NULL;
  }

  const int lnu_ndim = PyArray_NDIM(np_lnu);
  const npy_intp *lnu_dims = PyArray_DIMS(np_lnu);
  const npy_intp nlam = PyArray_DIMS(np_lam)[0];

  /* The wavelength axis of lnu must match the emitted grids. */
  if (lnu_dims[lnu_ndim - 1] != nlam) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    PyErr_SetString(PyExc_ValueError,
                    "lam/nu length must match the last axis of lnu.");
    return NULL;
  }

  /* Resolve output typenum if provided. */
  int out_typenum = -1;
  if (out_dtype_obj != NULL && out_dtype_obj != Py_None) {
    out_typenum = resolve_output_typenum(out_dtype_obj, "out_dtype");
    if (out_typenum < 0) {
      Py_DECREF(np_lnu);
      Py_DECREF(np_lam);
      Py_DECREF(np_nu);
      Py_DECREF(np_fnu_out);
      Py_XDECREF(np_obslam_out);
      Py_XDECREF(np_obsnu_out);
      return NULL;
    }
  }

  /* Validate that the spectra array is float32 or float64. */
  PyArrayObject *spectra_arrays[1] = {np_lnu};
  const char *spectra_names[1] = {"lnu"};
  int input_typenum = -1;
  if (!is_matching_float_dtypes(spectra_arrays, spectra_names, 1,
                                &input_typenum)) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    return NULL;
  }

  /* Validate that the emitted grids share a float32/float64 dtype family. */
  PyArrayObject *grid_arrays[2] = {np_lam, np_nu};
  const char *grid_names[2] = {"lam", "nu"};
  int grid_typenum = -1;
  if (!is_matching_float_dtypes(grid_arrays, grid_names, 2, &grid_typenum)) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    return NULL;
  }

  if (out_typenum < 0) out_typenum = input_typenum;

  /* Ensure the provided outputs match the requested dtype and memory layout so
   * the typed kernels can use raw pointer arithmetic safely. */
  if (PyArray_Check((PyObject *)np_fnu_out)) {
    if (PyArray_TYPE(np_fnu_out) != out_typenum ||
        !PyArray_ISCARRAY(np_fnu_out)) {
      Py_DECREF(np_lnu);
      Py_DECREF(np_lam);
      Py_DECREF(np_nu);
      Py_DECREF(np_fnu_out);
      Py_XDECREF(np_obslam_out);
      Py_XDECREF(np_obsnu_out);
      PyErr_SetString(
          PyExc_ValueError,
          "fnu_out must be a C-contiguous array with requested out_dtype.");
      return NULL;
    }
  }
  if (np_obslam_out && (PyArray_TYPE(np_obslam_out) != grid_typenum ||
                        !PyArray_ISCARRAY(np_obslam_out))) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    PyErr_SetString(
        PyExc_ValueError,
        "obslam_out must be a C-contiguous array with lam's dtype.");
    return NULL;
  }
  if (np_obsnu_out && (PyArray_TYPE(np_obsnu_out) != grid_typenum ||
                       !PyArray_ISCARRAY(np_obsnu_out))) {
    Py_DECREF(np_lnu);
    Py_DECREF(np_lam);
    Py_DECREF(np_nu);
    Py_DECREF(np_fnu_out);
    Py_XDECREF(np_obslam_out);
    Py_XDECREF(np_obsnu_out);
    PyErr_SetString(PyExc_ValueError,
                    "obsnu_out must be a C-contiguous array with nu's dtype.");
    return NULL;
  }

  /* Count the total number of spectral elements once so the hot loop can run
   * over a flat contiguous buffer. */
  const npy_intp nelem = PyArray_SIZE(np_lnu);
  tic("compute_fnu");

  /* Dispatch: call the matching typed kernel for the lnu/grid/output dtypes.
   * Note one_plus_z is applied to the wavelength/frequency arrays so it
   * follows the grid dtype, while the flux conversion factor scales lnu and
   * follows the lnu dtype. */
  dispatch_float(input_typenum, [&](auto in) {
    dispatch_float(grid_typenum, [&](auto g) {
      dispatch_float(out_typenum, [&](auto o) {
        using LnuReal = decltype(in);
        using GridReal = decltype(g);
        using OutT = decltype(o);
        compute_fnu_kernel<LnuReal, OutT, GridReal>(
            data_ptr<LnuReal>(np_lnu), data_ptr<GridReal>(np_lam),
            data_ptr<GridReal>(np_nu), static_cast<GridReal>(one_plus_z),
            static_cast<LnuReal>(conversion), nthreads,
            data_ptr<OutT>(np_fnu_out),
            np_obslam_out ? data_ptr<GridReal>(np_obslam_out) : nullptr,
            np_obsnu_out ? data_ptr<GridReal>(np_obsnu_out) : nullptr, nelem,
            nlam);
      });
    });
  });

  toc("compute_fnu");

  /* Release the temporary array references now that the kernel has finished.
   */
  Py_DECREF(np_lnu);
  Py_DECREF(np_lam);
  Py_DECREF(np_nu);
  Py_DECREF(np_fnu_out);
  Py_XDECREF(np_obslam_out);
  Py_XDECREF(np_obsnu_out);
  Py_RETURN_NONE;
}

/**
 * @brief Redshift one rest-frame spectrum onto the shared observed grid.
 *
 * This is the row routine shared by every per-spectrum redshift kernel. It
 * shifts the rest-frame bins by the row's shift factor, applies the row's
 * flux factor and averages the result over the bins of the observed grid, all
 * in one merge pass over the two sorted sets of bin edges.
 *
 * Bins are described by their edges in inverse wavelength, which are
 * proportional to frequency and so decrease along each array. Each observed
 * bin holds the frequency-weighted average of the shifted rest-frame bins
 * overlapping it, so the frequency integral of the binned spectrum (the sum
 * of value times bin width) is conserved wherever the observed bins cover
 * the shifted spectrum. Observed bins the shifted spectrum does not reach are
 * set to zero. Any contiguous run of observed bins can be passed, the
 * rest-frame bins outside it are skipped.
 *
 * Rather than shifting every rest-frame edge, the observed edges are moved
 * into the rest frame (one multiplication per observed bin) and the overlaps
 * are measured there. The observed bins the row reaches are found by
 * bisection, so the merge only walks the part of the observed grid the row
 * covers.
 *
 * The sum is accumulated in double precision and stored in the output type.
 *
 * @tparam Real The floating-point type of the rest-frame spectrum.
 * @tparam OutT The floating-point type stored in the output.
 *
 * @param lnu_row: The rest-frame spectrum, shape (nsrc).
 * @param src_inv_edges: The rest-frame bin edges in inverse wavelength,
 *     strictly decreasing, shape (nsrc + 1).
 * @param nsrc: The number of rest-frame bins.
 * @param tgt_inv_edges: The observed bin edges in inverse wavelength,
 *     strictly decreasing, shape (ntgt + 1).
 * @param tgt_inv_widths: One over the width of each observed bin in inverse
 *     wavelength, shape (ntgt).
 * @param ntgt: The number of observed bins.
 * @param shift: The factor multiplying this row's wavelengths (1 + z, times
 *     1 + v / c if the row has a line of sight velocity).
 * @param factor: The factor converting this row's luminosity density into
 *     flux density.
 * @param transmission: This row's transmission in each rest-frame bin (e.g.
 *     of the IGM at this row's redshift), shape (nsrc), applied before the
 *     bins are averaged. NULL for no attenuation.
 * @param src_lam: The rest-frame wavelengths the transmission is sampled
 *     at, strictly increasing, shape (nsrc). Only used (and can otherwise be
 *     NULL) when transmission_shift is not 1.
 * @param transmission_shift: The factor (1 + v / c) between the wavelength
 *     a bin is emitted at and the wavelength the transmission acts on it
 *     at. A row moving along the line of sight meets the absorbers at the
 *     Doppler shifted wavelength, so each bin takes the transmission
 *     interpolated linearly at src_lam * transmission_shift (held at the end
 *     values beyond the sampled wavelengths). Exactly 1 uses each bin's own
 *     transmission.
 * @param out_row: The output observed spectrum, shape (ntgt).
 */
template <typename Real, typename OutT>
static inline void rebin_shifted_row(
    const Real *lnu_row, const double *src_inv_edges, npy_intp nsrc,
    const double *tgt_inv_edges, const double *tgt_inv_widths, npy_intp ntgt,
    double shift, double factor, const double *transmission,
    const double *src_lam, double transmission_shift, OutT *out_row) {
  /* Is the transmission wanted at Doppler shifted wavelengths? */
  const bool shifted_transmission = transmission != nullptr &&
                                    src_lam != nullptr &&
                                    transmission_shift != 1.0 && nsrc > 1;

  /* The sample at or blueward of the last wavelength the transmission was
   * interpolated at. The bins are visited in order, so this only ever walks
   * a few samples between them. */
  npy_intp iwalk = 0;

  /* The last bin a transmission was interpolated for and its value, kept
   * because a bin is asked for once for every observed bin it overlaps. */
  npy_intp ilast = -1;
  double tlast = 1.0;

  /* The value of a rest-frame bin, attenuated if there is a transmission. */
  const auto value = [lnu_row, transmission, src_lam, transmission_shift,
                      shifted_transmission, nsrc, &iwalk, &ilast,
                      &tlast](npy_intp ibin) {
    const double lnu = static_cast<double>(lnu_row[ibin]);

    /* No attenuation, or attenuation at the bin's own wavelength. */
    if (transmission == nullptr) return lnu;
    if (!shifted_transmission) return lnu * transmission[ibin];

    /* We may already have this bin's transmission. */
    if (ibin == ilast) return lnu * tlast;
    ilast = ibin;

    /* The wavelength the transmission acts on this bin at, beyond the
     * samples the end values are held. */
    const double lam = src_lam[ibin] * transmission_shift;
    if (!(lam > src_lam[0])) {
      tlast = transmission[0];
    } else if (!(lam < src_lam[nsrc - 1])) {
      tlast = transmission[nsrc - 1];
    } else {

      /* Walk to the pair of samples either side of it. */
      while (src_lam[iwalk] > lam) iwalk--;
      while (src_lam[iwalk + 1] <= lam) iwalk++;

      /* Interpolate linearly between them. */
      const double frac =
          (lam - src_lam[iwalk]) / (src_lam[iwalk + 1] - src_lam[iwalk]);
      tlast = transmission[iwalk] +
              frac * (transmission[iwalk + 1] - transmission[iwalk]);
    }
    return lnu * tlast;
  };

  /* The blue and red ends of the rest-frame bins. */
  const double src_blue = src_inv_edges[0];
  const double src_red = src_inv_edges[nsrc];

  /* An observed edge at inverse wavelength u sits at u * shift in the rest
   * frame. Find the first observed bin whose red edge is redward of the
   * spectrum's blue end... */
  npy_intp first =
      std::upper_bound(tgt_inv_edges, tgt_inv_edges + ntgt + 1, src_blue,
                       [shift](double value, double edge) {
                         return value > edge * shift;
                       }) -
      tgt_inv_edges;
  first = first > 0 ? first - 1 : 0;

  /* ...and the first observed bin whose blue edge is at or redward of the
   * spectrum's red end. */
  npy_intp last =
      std::lower_bound(tgt_inv_edges, tgt_inv_edges + ntgt + 1, src_red,
                       [shift](double edge, double value) {
                         return edge * shift > value;
                       }) -
      tgt_inv_edges;
  last = last < ntgt ? last : ntgt;

  /* The spectrum may not reach these observed bins at all. */
  if (first >= last) {
    std::fill(out_row, out_row + ntgt, static_cast<OutT>(0));
    return;
  }

  /* Nothing lands in the observed bins either side of the spectrum. */
  std::fill(out_row, out_row + first, static_cast<OutT>(0));
  std::fill(out_row + last, out_row + ntgt, static_cast<OutT>(0));

  /* The overlaps are measured in the rest frame, so they need shifting back
   * along with the flux conversion. */
  const double scale = factor / shift;

  /* Start from the blue edge of the first observed bin (or of the spectrum
   * if that is redder) and find the rest-frame bin holding it. */
  double blue = tgt_inv_edges[first] * shift;
  blue = blue < src_blue ? blue : src_blue;
  npy_intp isrc = std::upper_bound(src_inv_edges, src_inv_edges + nsrc + 1,
                                   blue, std::greater<double>()) -
                  src_inv_edges - 1;
  isrc = isrc < nsrc - 1 ? isrc : nsrc - 1;

  /* The transmission walk starts from the same bin. */
  iwalk = isrc;

  /* Walk the observed bins, consuming the rest-frame bins as we pass them. */
  for (npy_intp itgt = first; itgt < last; itgt++) {

    /* The red edge of this observed bin (or of the spectrum if that is
     * bluer). */
    double red = tgt_inv_edges[itgt + 1] * shift;
    red = red > src_red ? red : src_red;

    /* Add every rest-frame bin ending inside this observed bin, weighted by
     * the width of the overlap. */
    double sum = 0.0;
    while (src_inv_edges[isrc + 1] > red) {
      sum += value(isrc) * (blue - src_inv_edges[isrc + 1]);
      blue = src_inv_edges[isrc + 1];
      isrc++;
    }

    /* The rest-frame bin running past the red edge is shared with the next
     * observed bin. */
    sum += value(isrc) * (blue - red);

    /* Average over the observed bin and convert to a flux. */
    out_row[itgt] = static_cast<OutT>(sum * (scale * tgt_inv_widths[itgt]));

    /* The next observed bin starts where this one ended. */
    blue = red;
  }
}

/**
 * @brief Redshift every spectrum onto the shared observed grid.
 *
 * Each row has its own shift, flux factor and (optionally) transmission and
 * is written to the matching row of the output by rebin_shifted_row.
 *
 * @tparam Real The floating-point type of the rest-frame spectra.
 * @tparam OutT The floating-point type stored in the output.
 *
 * @param lnu: The rest-frame spectra, shape (nrows, nsrc).
 * @param src_inv_edges: The rest-frame bin edges in inverse wavelength,
 *     strictly decreasing, shape (nsrc + 1).
 * @param tgt_inv_edges: The observed bin edges in inverse wavelength,
 *     strictly decreasing, shape (ntgt + 1).
 * @param shifts: The wavelength shift factor of each row, shape (nrows).
 * @param factors: The luminosity to flux factor of each row, shape (nrows).
 * @param transmission: The transmission of each row in each rest-frame bin,
 *     shape (nrows, nsrc), or NULL for no attenuation.
 * @param src_lam: The rest-frame wavelengths the transmission is sampled
 *     at, shape (nsrc), or NULL if no row's transmission is shifted.
 * @param transmission_shifts: The factor (1 + v / c) shifting the
 *     wavelengths each row's transmission acts at, shape (nrows), or NULL
 *     if no row's transmission is shifted.
 * @param nthreads: The number of threads to use. If less than 2 the rows
 *     are done in a single thread.
 * @param fnu_out: The preallocated output observed spectra, shape (nrows,
 *     ntgt).
 * @param nrows: The number of spectra.
 * @param nsrc: The number of rest-frame bins.
 * @param ntgt: The number of observed bins.
 *
 * @return True on success, false if the scratch array could not be
 *     allocated.
 */
template <typename Real, typename OutT>
static bool compute_fnu_per_row_kernel(
    const Real *lnu, const double *src_inv_edges, const double *tgt_inv_edges,
    const double *shifts, const double *factors, const double *transmission,
    const double *src_lam, const double *transmission_shifts, int nthreads,
    OutT *fnu_out, npy_intp nrows, npy_intp nsrc, npy_intp ntgt) {

  /* The widths of the observed bins are the same for every row, so invert
   * them once to keep the division out of the row routine. */
  std::unique_ptr<double[]> tgt_inv_widths(
      new (std::nothrow) double[(size_t)ntgt]);
  if (tgt_inv_widths == nullptr) {
    return false;
  }
  for (npy_intp itgt = 0; itgt < ntgt; itgt++) {
    tgt_inv_widths[itgt] =
        1.0 / (tgt_inv_edges[itgt] - tgt_inv_edges[itgt + 1]);
  }

#ifdef WITH_OPENMP
#pragma omp parallel for if (nthreads > 1) num_threads(nthreads) \
    schedule(static)
#endif
  for (npy_intp irow = 0; irow < nrows; irow++) {
    rebin_shifted_row<Real, OutT>(
        lnu + irow * nsrc, src_inv_edges, nsrc, tgt_inv_edges,
        tgt_inv_widths.get(), ntgt, shifts[irow], factors[irow],
        transmission != nullptr ? transmission + irow * nsrc : nullptr,
        src_lam,
        transmission_shifts != nullptr ? transmission_shifts[irow] : 1.0,
        fnu_out + irow * ntgt);
  }

  return true;
}

/*
 * @brief Python wrapper for compute_fnu_per_row_kernel with dtype dispatch
 * and validation.
 *
 * This parses the Python-level inputs, validates them, and dispatches to the
 * correct typed kernel based on the input/output dtypes. The output array
 * must already be allocated by the caller and have the correct shape and
 * memory layout; no copying or allocation is done here.
 */
PyObject *compute_fnu_per_row(PyObject *self, PyObject *args) {
  /* We do not need the module instance argument. */
  (void)self;

  /* Declare the Python-level inputs. The caller owns the output buffer and we
   * fill it in place. */
  PyObject *lnu_obj;
  PyObject *src_inv_edges_obj;
  PyObject *tgt_inv_edges_obj;
  PyObject *shifts_obj;
  PyObject *factors_obj;
  int nthreads;
  PyObject *fnu_out_obj;
  PyObject *out_dtype_obj = NULL;
  PyObject *transmission_obj = NULL;
  PyObject *src_lam_obj = NULL;
  PyObject *transmission_shifts_obj = NULL;

  /* Parse the Python arguments. The expected signature is
   * compute_fnu_per_row(lnu, src_inv_edges, tgt_inv_edges, shifts, factors,
   *                     nthreads, fnu_out[, out_dtype[, transmission[,
   *                     src_lam, transmission_shifts]]]). */
  if (!PyArg_ParseTuple(args, "OOOOOiO|OOOO", &lnu_obj, &src_inv_edges_obj,
                        &tgt_inv_edges_obj, &shifts_obj, &factors_obj,
                        &nthreads, &fnu_out_obj, &out_dtype_obj,
                        &transmission_obj, &src_lam_obj,
                        &transmission_shifts_obj)) {
    return NULL;
  }

  /* Every input must already be a NumPy array, nothing is coerced or
   * copied. */
  if (!PyArray_Check(lnu_obj) || !PyArray_Check(src_inv_edges_obj) ||
      !PyArray_Check(tgt_inv_edges_obj) || !PyArray_Check(shifts_obj) ||
      !PyArray_Check(factors_obj) || !PyArray_Check(fnu_out_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "lnu, src_inv_edges, tgt_inv_edges, shifts, factors and "
                    "fnu_out must be NumPy arrays.");
    return NULL;
  }
  PyArrayObject *np_lnu = (PyArrayObject *)lnu_obj;
  PyArrayObject *np_src = (PyArrayObject *)src_inv_edges_obj;
  PyArrayObject *np_tgt = (PyArrayObject *)tgt_inv_edges_obj;
  PyArrayObject *np_shifts = (PyArrayObject *)shifts_obj;
  PyArrayObject *np_factors = (PyArrayObject *)factors_obj;
  PyArrayObject *np_fnu_out = (PyArrayObject *)fnu_out_obj;

  /* The edges and the per row factors are always double precision. */
  PyArrayObject *double_arrays[4] = {np_src, np_tgt, np_shifts, np_factors};
  for (int iarr = 0; iarr < 4; iarr++) {
    if (PyArray_NDIM(double_arrays[iarr]) != 1 ||
        PyArray_TYPE(double_arrays[iarr]) != NPY_FLOAT64 ||
        !PyArray_ISCARRAY_RO(double_arrays[iarr])) {
      PyErr_SetString(PyExc_ValueError,
                      "src_inv_edges, tgt_inv_edges, shifts and factors must "
                      "be 1D C-contiguous float64 arrays.");
      return NULL;
    }
  }

  /* The spectra are two-dimensional, one row per shift and factor. */
  if (PyArray_NDIM(np_lnu) != 2 || PyArray_NDIM(np_fnu_out) != 2) {
    PyErr_SetString(PyExc_ValueError, "lnu and fnu_out must be 2D.");
    return NULL;
  }

  /* Unpack the sizes. */
  const npy_intp nrows = PyArray_DIMS(np_lnu)[0];
  const npy_intp nsrc = PyArray_DIMS(np_lnu)[1];
  const npy_intp ntgt = PyArray_DIMS(np_fnu_out)[1];

  /* Every array must agree with those sizes. */
  if (PyArray_DIMS(np_fnu_out)[0] != nrows ||
      PyArray_DIMS(np_shifts)[0] != nrows ||
      PyArray_DIMS(np_factors)[0] != nrows ||
      PyArray_DIMS(np_src)[0] != nsrc + 1 ||
      PyArray_DIMS(np_tgt)[0] != ntgt + 1) {
    PyErr_SetString(PyExc_ValueError,
                    "Inconsistent shapes: lnu is (nrows, nsrc), fnu_out is "
                    "(nrows, ntgt), shifts and factors are (nrows), "
                    "src_inv_edges is (nsrc + 1) and tgt_inv_edges is "
                    "(ntgt + 1).");
    return NULL;
  }

  /* The transmission is optional, but if given it must be double precision
   * with one value for every element of the spectra. */
  PyArrayObject *np_transmission = NULL;
  if (transmission_obj != NULL && transmission_obj != Py_None) {
    if (!PyArray_Check(transmission_obj)) {
      PyErr_SetString(PyExc_TypeError,
                      "transmission must be a NumPy array or None.");
      return NULL;
    }
    np_transmission = (PyArrayObject *)transmission_obj;
    if (PyArray_NDIM(np_transmission) != 2 ||
        PyArray_TYPE(np_transmission) != NPY_FLOAT64 ||
        !PyArray_ISCARRAY_RO(np_transmission) ||
        PyArray_DIMS(np_transmission)[0] != nrows ||
        PyArray_DIMS(np_transmission)[1] != nsrc) {
      PyErr_SetString(PyExc_ValueError,
                      "transmission must be a C-contiguous float64 array "
                      "with shape (nrows, nsrc).");
      return NULL;
    }
  }

  /* The transmission can be shifted in wavelength row by row, which needs
   * the wavelengths it is sampled at and a shift for each row (both double
   * precision), and a transmission to shift. */
  PyArrayObject *np_src_lam = NULL;
  PyArrayObject *np_transmission_shifts = NULL;
  const bool have_src_lam = src_lam_obj != NULL && src_lam_obj != Py_None;
  const bool have_transmission_shifts =
      transmission_shifts_obj != NULL && transmission_shifts_obj != Py_None;
  if (have_src_lam || have_transmission_shifts) {
    if (np_transmission == NULL || !have_src_lam ||
        !have_transmission_shifts) {
      PyErr_SetString(PyExc_ValueError,
                      "src_lam and transmission_shifts must be passed "
                      "together, with a transmission.");
      return NULL;
    }
    if (!PyArray_Check(src_lam_obj) ||
        !PyArray_Check(transmission_shifts_obj)) {
      PyErr_SetString(PyExc_TypeError,
                      "src_lam and transmission_shifts must be NumPy arrays "
                      "or None.");
      return NULL;
    }
    np_src_lam = (PyArrayObject *)src_lam_obj;
    np_transmission_shifts = (PyArrayObject *)transmission_shifts_obj;
    if (PyArray_NDIM(np_src_lam) != 1 ||
        PyArray_TYPE(np_src_lam) != NPY_FLOAT64 ||
        !PyArray_ISCARRAY_RO(np_src_lam) ||
        PyArray_DIMS(np_src_lam)[0] != nsrc ||
        PyArray_NDIM(np_transmission_shifts) != 1 ||
        PyArray_TYPE(np_transmission_shifts) != NPY_FLOAT64 ||
        !PyArray_ISCARRAY_RO(np_transmission_shifts) ||
        PyArray_DIMS(np_transmission_shifts)[0] != nrows) {
      PyErr_SetString(PyExc_ValueError,
                      "src_lam and transmission_shifts must be 1D "
                      "C-contiguous float64 arrays with shapes (nsrc) and "
                      "(nrows).");
      return NULL;
    }
  }

  /* Resolve output typenum if provided. */
  int out_typenum = -1;
  if (out_dtype_obj != NULL && out_dtype_obj != Py_None) {
    out_typenum = resolve_output_typenum(out_dtype_obj, "out_dtype");
    if (out_typenum < 0) {
      return NULL;
    }
  }

  /* Validate that the spectra array is contiguous float32 or float64. */
  PyArrayObject *spectra_arrays[1] = {np_lnu};
  const char *spectra_names[1] = {"lnu"};
  int input_typenum = -1;
  if (!is_matching_float_dtypes(spectra_arrays, spectra_names, 1,
                                &input_typenum)) {
    return NULL;
  }

  if (out_typenum < 0) out_typenum = input_typenum;

  /* Ensure the provided output matches the requested dtype and memory layout
   * so the typed kernels can use raw pointer arithmetic safely. */
  if (PyArray_TYPE(np_fnu_out) != out_typenum ||
      !PyArray_ISCARRAY(np_fnu_out)) {
    PyErr_SetString(
        PyExc_ValueError,
        "fnu_out must be a C-contiguous array with requested out_dtype.");
    return NULL;
  }

  tic("compute_fnu_per_row");

  /* Dispatch: call the matching typed kernel for the lnu/output dtypes. */
  const bool success = dispatch_float(input_typenum, [&](auto in) {
    return dispatch_float(out_typenum, [&](auto o) {
      using LnuReal = decltype(in);
      using OutT = decltype(o);
      return compute_fnu_per_row_kernel<LnuReal, OutT>(
          data_ptr<LnuReal>(np_lnu), data_ptr<double>(np_src),
          data_ptr<double>(np_tgt), data_ptr<double>(np_shifts),
          data_ptr<double>(np_factors),
          np_transmission ? data_ptr<double>(np_transmission) : nullptr,
          np_src_lam ? data_ptr<double>(np_src_lam) : nullptr,
          np_transmission_shifts ? data_ptr<double>(np_transmission_shifts)
                                 : nullptr,
          nthreads, data_ptr<OutT>(np_fnu_out), nrows, nsrc, ntgt);
    });
  });

  toc("compute_fnu_per_row");

  /* The only failure is running out of memory for the scratch array. */
  if (!success) {
    PyErr_SetString(PyExc_MemoryError,
                    "Failed to allocate the observed bin widths.");
    return NULL;
  }

  Py_RETURN_NONE;
}

/* Below is all the gubbins needed to make the module importable in Python. */
static PyMethodDef ObservedSpectraMethods[] = {
    {"compute_fnu", (PyCFunction)compute_fnu, METH_VARARGS,
     "Populate observer-frame wavelength, frequency, and flux arrays."},
    {"compute_fnu_per_row", (PyCFunction)compute_fnu_per_row, METH_VARARGS,
     "Redshift every spectrum onto a shared observed wavelength grid."},
    {NULL, NULL, 0, NULL}};

/* Make this importable. */
static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "observed_spectra",
    "Observer-frame spectra helper kernels",
    -1,
    ObservedSpectraMethods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit_observed_spectra(void) {
  PyObject *m = PyModule_Create(&moduledef);
  if (m == NULL) return NULL;
  /* Declare the module safe to use without the GIL so importing it doesn't
   * re-enable the GIL on free-threaded builds of Python. */
#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif

  /* Import the NumPy C API before any ndarray helpers are used. */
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
