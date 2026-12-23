/******************************************************************************
 * The Populations class used by the parametric extensions (see pop_props.h).
 *****************************************************************************/
/* Standard includes */
#include <array>
#include <limits>
#include <string>
#include <vector>

/* Local includes */
#include "pop_props.h"
#include "property_funcs.h"
#include "python_to_cpp.h"
#include "timers.h"

/**
 * @brief Constructor for the Populations class.
 *
 * This validates the Python population inputs. On failure a Python error is
 * set, which the caller must check for.
 *
 * The masses and mask are ordered by the populations' own (input) bin axes,
 * while edges_tuple, log_flags, bin_axes and unit_scales have one entry per
 * grid axis. The populations can have input axes the grid doesn't have,
 * their edges and bin axes follow the grid axes' and the masses are summed
 * over them (see marginalise_).
 *
 * @param edges_tuple: A tuple of 1D bin edge arrays, one per grid axis (in
 *                     linear units), then one per input axis the grid
 *                     doesn't have. A grid axis can instead have a 2D
 *                     (npop, nbins + 1) array, giving each population its
 *                     own edges along it.
 * @param np_masses: The masses with shape (npop, nbins_0, ..., nbins_N) in
 *                   the input axis order.
 * @param log_flags: A sequence of booleans, one per grid axis, flagging
 *                   axes whose grid coordinates are log10 values.
 * @param bin_axes: A sequence of ints giving the input axis matching each
 *                  grid axis, then any input axes the grid doesn't have (a
 *                  permutation of the input axes).
 * @param unit_scales: A sequence of floats, one per grid axis, converting the
 *                     matching input axis' edges into the grid axis' units.
 * @param mask_obj: The mask, a float64 array of shape (nmask, 2) holding the
 *                  allowed [lo, hi] range (linear units, inclusive) along
 *                  the first nmask input axes, or None. Input axes
 *                  without a row are left open. The bounds must be finite
 *                  (use the largest finite float for an open bound).
 * @param prop_names: The names of the grid axes (for error messages).
 * @param ndim_: The number of grid axes.
 * @param need_masses: Will the masses be read? They aren't when precomputed
 *                     weights are used, so we can skip summing them over
 *                     the input axes the grid doesn't have.
 */
Populations::Populations(PyObject *edges_tuple, PyArrayObject *np_masses,
                         PyObject *log_flags, PyObject *bin_axes,
                         PyObject *unit_scales, PyObject *mask_obj,
                         PyObject *prop_names, int ndim_, bool need_masses)
    : npop(0), ndim(ndim_), ncells(0), masses_(nullptr) {

  tic("Populations.__init__");

  /* Validate and unpack the inputs (any failure sets a Python error). */
  init_(edges_tuple, np_masses, log_flags, bin_axes, unit_scales, mask_obj,
        prop_names, need_masses);

  toc("Populations.__init__");
}

/**
 * @brief Validate and unpack the Python population inputs.
 *
 * This does the work of the constructor, in its own method so the
 * constructor's timer is stopped however the validation ends. On failure a
 * Python error is set and the method returns early.
 *
 * @param edges_tuple: A tuple of 1D bin edge arrays, one per grid axis (in
 *                     linear units), then one per input axis the grid
 *                     doesn't have. A grid axis can instead have a 2D
 *                     (npop, nbins + 1) array, giving each population its
 *                     own edges along it.
 * @param np_masses: The masses with shape (npop, nbins_0, ..., nbins_N) in
 *                   the input axis order.
 * @param log_flags: A sequence of booleans, one per grid axis, flagging
 *                   axes whose grid coordinates are log10 values.
 * @param bin_axes: A sequence of ints giving the input axis matching each
 *                  grid axis, then any input axes the grid doesn't have (a
 *                  permutation of the input axes).
 * @param unit_scales: A sequence of floats, one per grid axis, converting the
 *                     matching input axis' edges into the grid axis' units.
 * @param mask_obj: The mask, a float64 array of shape (nmask, 2), or None
 *                  (see the constructor).
 * @param prop_names: The names of the grid axes (for error messages).
 * @param need_masses: Will the masses be read? (see the constructor)
 */
void Populations::init_(PyObject *edges_tuple, PyArrayObject *np_masses,
                        PyObject *log_flags, PyObject *bin_axes,
                        PyObject *unit_scales, PyObject *mask_obj,
                        PyObject *prop_names, bool need_masses) {

  /* Start with a range covering every finite value along every axis (the
   * mask, if any, narrows these below). */
  mask_lo_.fill(-std::numeric_limits<double>::max());
  mask_hi_.fill(std::numeric_limits<double>::max());

  /* We need one set of edges per grid axis, and can be given more for
   * input axes the grid doesn't have (which the masses are summed over). */
  if (!PyTuple_Check(edges_tuple) || PyTuple_Size(edges_tuple) < ndim ||
      PyTuple_Size(edges_tuple) > MAX_GRID_NDIM) {
    PyErr_Format(PyExc_ValueError,
                 "[Populations.__init__]: edges must be a tuple with one "
                 "array per grid axis (%d), plus one per input axis the "
                 "grid doesn't have (at most %d in total).",
                 ndim, MAX_GRID_NDIM);
    return;
  }
  const int ninput = static_cast<int>(PyTuple_Size(edges_tuple));

  /* We need a bin axis for every input axis. */
  if (!PySequence_Check(bin_axes) || PySequence_Size(bin_axes) != ninput) {
    PyErr_Format(PyExc_ValueError,
                 "[Populations.__init__]: bin_axes must be a sequence with "
                 "one entry per set of edges (%d).",
                 ninput);
    return;
  }

  /* We need one log flag and unit scale per grid axis. */
  PyObject *per_axis[2] = {log_flags, unit_scales};
  const char *per_axis_names[2] = {"log_flags", "unit_scales"};
  for (int i = 0; i < 2; i++) {
    if (!PySequence_Check(per_axis[i]) ||
        PySequence_Size(per_axis[i]) != ndim) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: %s must be a sequence with one "
                   "entry per grid axis (%d).",
                   per_axis_names[i], ndim);
      return;
    }
  }

  /* The masses must have a leading population axis then one per axis. */
  if (!PyArray_Check(reinterpret_cast<PyObject *>(np_masses)) ||
      PyArray_NDIM(np_masses) != ninput + 1) {
    PyErr_Format(PyExc_ValueError,
                 "[Populations.__init__]: masses must be an array of shape "
                 "(npop, nbins_0, ..., "
                 "nbins_%d).",
                 ninput - 1);
    return;
  }
  npop = static_cast<int>(PyArray_DIM(np_masses, 0));

  /* Collect the float arrays so we can check they share one dtype. */
  PyArrayObject *float_arrays[MAX_GRID_NDIM + 1] = {NULL};
  const char *float_names[MAX_GRID_NDIM + 1] = {NULL};
  float_arrays[0] = np_masses;
  float_names[0] = "masses";

  /* Storage for the edge labels, since float_names only holds pointers. */
  std::array<std::string, MAX_GRID_NDIM> edge_labels;

  /* Validate each axis (the grid's first, then any the grid doesn't have),
   * counting the bins a single population has on the grid's axes. */
  std::array<bool, MAX_GRID_NDIM> seen = {};
  ncells = 1;
  for (int idim = 0; idim < ninput; idim++) {

    /* Extract the axis name (if given) so errors can name the axis. A
     * missing or invalid name is not fatal, we just fall back to the axis
     * index. */
    axis_names_[idim] = (idim < ndim ? "grid axis " : "marginalised axis ") +
                        std::to_string(idim);
    if (prop_names != NULL && PySequence_Check(prop_names) &&
        !PyUnicode_Check(prop_names)) {
      PyObject *name_obj = PySequence_GetItem(prop_names, idim);
      if (name_obj != NULL) {
        if (PyUnicode_Check(name_obj)) {
          const char *name = PyUnicode_AsUTF8(name_obj);
          if (name != NULL) {
            axis_names_[idim] = name;
          } else {
            PyErr_Clear();
          }
        }
        Py_DECREF(name_obj);
      } else {
        PyErr_Clear();
      }
    }
    const char *axis_name = axis_names_[idim].c_str();

    /* Get the input axis matching this grid axis, each must be used once. */
    PyObject *axis_obj = PySequence_GetItem(bin_axes, idim);
    if (axis_obj == NULL) {
      return;
    }
    const long axis = PyLong_AsLong(axis_obj);
    Py_DECREF(axis_obj);
    if (PyErr_Occurred()) {
      return;
    }
    if (axis < 0 || axis >= ninput || seen[axis]) {
      PyErr_SetString(PyExc_ValueError,
                      "[Populations.__init__]: bin_axes must be a permutation "
                      "of the input axes.");
      return;
    }
    seen[axis] = true;
    bin_axis_[idim] = static_cast<int>(axis);

    /* Get the edges along this axis. */
    PyObject *edges_obj = PyTuple_GetItem(edges_tuple, idim);
    if (edges_obj == NULL || !PyArray_Check(edges_obj)) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: The bin edges along the %s "
                   "axis must be an array.",
                   axis_name);
      return;
    }
    PyArrayObject *np_edges = reinterpret_cast<PyArrayObject *>(edges_obj);

    /* The edges are shared by every population (1D), or along a grid axis
     * each population can have its own (a row each). */
    const int edges_ndim = PyArray_NDIM(np_edges);
    per_pop_[idim] = edges_ndim == 2;
    if (edges_ndim != 1 &&
        !(per_pop_[idim] && idim < ndim && PyArray_DIM(np_edges, 0) == npop)) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: The bin edges along the %s "
                   "axis must be a 1D array (or, for a grid axis, a 2D "
                   "array with a row per population).",
                   axis_name);
      return;
    }
    float_arrays[idim + 1] = np_edges;
    edge_labels[idim] = axis_names_[idim] + " bin edges";
    float_names[idim + 1] = edge_labels[idim].c_str();

    /* There is one fewer bin than there are edges. */
    const npy_intp nedges = PyArray_DIM(np_edges, edges_ndim - 1);
    if (nedges < 2) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: The bin edges along the %s "
                   "axis must define at least one bin.",
                   axis_name);
      return;
    }
    nbins[idim] = static_cast<int>(nedges - 1);
    input_nbins_[axis] = nbins[idim];

    /* The masses must have one entry per bin along this axis. */
    if (PyArray_DIM(np_masses, axis + 1) != nbins[idim]) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: masses has %ld bins along the %s "
                   "axis but the bin edges define %d.",
                   static_cast<long>(PyArray_DIM(np_masses, axis + 1)),
                   axis_name, nbins[idim]);
      return;
    }

    /* An axis the grid doesn't have is summed over, so it has no cells of
     * its own, log flag or unit scale. */
    if (idim >= ndim) {
      continue;
    }
    ncells *= nbins[idim];

    /* Get the log flag for this axis. */
    PyObject *flag = PySequence_GetItem(log_flags, idim);
    if (flag == NULL) {
      return;
    }
    const int is_log = PyObject_IsTrue(flag);
    Py_DECREF(flag);
    if (is_log < 0) {
      return;
    }
    log_axis_[idim] = is_log == 1;

    /* Get the unit scale for this axis, which must be positive. */
    PyObject *scale_obj = PySequence_GetItem(unit_scales, idim);
    if (scale_obj == NULL) {
      return;
    }
    unit_scale_[idim] = PyFloat_AsDouble(scale_obj);
    Py_DECREF(scale_obj);
    if (PyErr_Occurred()) {
      return;
    }
    if (!(unit_scale_[idim] > 0.0)) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: The unit scale for the %s axis "
                   "must be positive.",
                   axis_name);
      return;
    }
  }

  /* Check the dtypes match and the arrays are contiguous. */
  if (!is_matching_float_dtypes(float_arrays, float_names, ninput + 1,
                                &float_typenum_)) {
    return;
  }
  if (PyArray_TYPE(np_masses) != float_typenum_) {
    PyErr_SetString(PyExc_TypeError,
                    "[Populations.__init__]: masses and bin edges must share "
                    "the same dtype.");
    return;
  }

  /* Store the pointers and check the edges are non-decreasing. */
  masses_ = PyArray_DATA(np_masses);
  for (int idim = 0; idim < ninput; idim++) {
    PyArrayObject *np_edges =
        reinterpret_cast<PyArrayObject *>(PyTuple_GetItem(edges_tuple, idim));
    if (PyArray_TYPE(np_edges) != float_typenum_) {
      PyErr_SetString(PyExc_TypeError,
                      "[Populations.__init__]: masses and bin edges must "
                      "share the same dtype.");
      return;
    }
    edges_[idim] = PyArray_DATA(np_edges);

    /* Check the edges are non-decreasing at their dtype (the negated
     * comparison also rejects NaNs), within each population's row if they
     * have their own. */
    const int nrows = per_pop_[idim] ? npop : 1;
    bool sorted = dispatch_float(float_typenum_, [&](auto r) {
      using Real = decltype(r);
      const Real *edges = get_edges<Real>(idim);
      for (int irow = 0; irow < nrows; irow++) {
        const Real *row = edges + irow * (nbins[idim] + 1);
        for (int i = 0; i < nbins[idim]; i++) {
          if (!(row[i + 1] >= row[i])) {
            return false;
          }
        }
      }
      return true;
    });
    if (!sorted) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: The bin edges along the %s "
                   "axis must be non-decreasing.",
                   axis_names_[idim].c_str());
      return;
    }
  }

  /* Read the mask's range along each axis if we have one (the struct
   * starts with ranges covering every finite value). */
  if (mask_obj != NULL && mask_obj != Py_None) {
    PyArrayObject *np_mask = array_or_none(mask_obj, "mask");
    if (np_mask == NULL) {
      return;
    }

    /* The mask must be a contiguous (nmask, 2) float64 array with at most
     * one row per axis. */
    if (PyArray_TYPE(np_mask) != NPY_FLOAT64 || PyArray_NDIM(np_mask) != 2 ||
        PyArray_DIM(np_mask, 0) > ninput || PyArray_DIM(np_mask, 1) != 2) {
      PyErr_Format(PyExc_ValueError,
                   "[Populations.__init__]: mask must be a float64 array of "
                   "shape (nmask, 2), with nmask <= %d, holding the allowed "
                   "range along each axis.",
                   ninput);
      return;
    }
    if (!is_c_contiguous(np_mask, "mask")) {
      return;
    }

    /* The mask's rows follow the input axes, store them by grid axis
     * (input axes without a row stay open). */
    const int nmask = static_cast<int>(PyArray_DIM(np_mask, 0));
    const double *ranges = static_cast<const double *>(PyArray_DATA(np_mask));
    for (int idim = 0; idim < ninput; idim++) {
      if (bin_axis_[idim] < nmask) {
        mask_lo_[idim] = ranges[2 * bin_axis_[idim]];
        mask_hi_[idim] = ranges[2 * bin_axis_[idim] + 1];
      }
    }
  }

  /* Sum the masses over any input axes the grid doesn't have, from here on
   * we only have the grid's axes (nothing to do if the masses are never
   * read). */
  if (ninput > ndim && need_masses) {
    marginalise_(ninput);
  }
}

/**
 * @brief Sum the masses over the input axes the grid doesn't have.
 *
 * The grid can't tell bins along these axes apart, so their masses are
 * summed into a copy of the masses with only the grid's axes (in the grid's
 * axis order). The mask is applied along them here, each bin only
 * contributes the fraction of it inside the mask's range, so a mask on an
 * axis the grid doesn't have still works.
 *
 * NOTE: This is a single serial pass over the masses, done once per
 * extraction. Thread it over the populations if it ever shows up in a
 * profile.
 *
 * @param ninput: The number of input axes (grid axes plus those the grid
 *                doesn't have).
 */
void Populations::marginalise_(int ninput) {

  /* Get the fraction of every bin along the marginalised axes that is
   * inside the mask's range (1 without a mask). */
  std::array<std::vector<double>, MAX_GRID_NDIM> scales;
  for (int idim = ndim; idim < ninput; idim++) {
    scales[idim].resize(nbins[idim]);
    dispatch_float(float_typenum_, [&](auto r) {
      using Real = decltype(r);
      const Real *edges = get_edges<Real>(idim);
      for (int ibin = 0; ibin < nbins[idim]; ibin++) {
        double lo = static_cast<double>(edges[ibin]);
        double hi = static_cast<double>(edges[ibin + 1]);
        scales[idim][ibin] = clip_bin_to_mask(idim, lo, hi);
      }
      return true;
    });
  }

  /* Count the bins a single population has across every input axis. */
  int ninput_cells = 1;
  for (int idim = 0; idim < ninput; idim++) {
    ninput_cells *= nbins[idim];
  }

  /* Make somewhere to sum the masses into (zeroed, at the masses' dtype). */
  const size_t item_size = float_typenum_ == NPY_FLOAT64 ? 8 : 4;
  marginal_masses_.reset(
      std::calloc(static_cast<size_t>(npop) * ncells, item_size));
  if (marginal_masses_ == nullptr) {
    PyErr_NoMemory();
    return;
  }

  /* Sum each input bin into the bin holding it on the grid's axes. */
  dispatch_float(float_typenum_, [&](auto r) {
    using Real = decltype(r);
    const Real *in = static_cast<const Real *>(masses_);
    Real *out = static_cast<Real *>(marginal_masses_.get());
    std::array<int, MAX_GRID_NDIM> input_inds;
    for (int icell = 0; icell < ninput_cells; icell++) {

      /* Unravel the index in the masses' (input axis) layout. */
      get_indices_from_flat(icell, ninput, input_nbins_, input_inds);

      /* Get the fraction of this bin inside the mask along the
       * marginalised axes, there is nothing to add if it is outside. */
      double scale = 1.0;
      for (int idim = ndim; idim < ninput; idim++) {
        scale *= scales[idim][input_inds[bin_axis_[idim]]];
      }
      if (scale <= 0.0) {
        continue;
      }

      /* Get the flat index of the bin holding it on the grid's axes. */
      int iout = 0;
      for (int idim = 0; idim < ndim; idim++) {
        iout = iout * nbins[idim] + input_inds[bin_axis_[idim]];
      }

      /* Add this bin's mass for every population. */
      for (int ipop = 0; ipop < npop; ipop++) {
        out[static_cast<size_t>(ipop) * ncells + iout] += static_cast<Real>(
            in[static_cast<size_t>(ipop) * ninput_cells + icell] * scale);
      }
    }
    return true;
  });

  /* The masses are now our copy, laid out in the grid's axis order. */
  masses_ = marginal_masses_.get();
  for (int idim = 0; idim < ndim; idim++) {
    bin_axis_[idim] = idim;
    input_nbins_[idim] = nbins[idim];
  }
}
