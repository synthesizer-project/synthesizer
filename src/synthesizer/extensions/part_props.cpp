// Standard includes
#include <array>
#include <limits>
#include <vector>

#ifdef WITH_OPENMP
#include <omp.h>
#endif

// Local includes
#include "grid_props.h"
#include "part_props.h"
#include "timers.h"
#include "weights.h"

// Declare the GridProps class to avoid circular dependency.
class GridProps;

/**
 * @brief Constructor for the particles class.
 *
 * @param np_weights: The numpy array holding the particle weights.
 * @param np_velocities: The numpy array holding the particle velocities.
 * @param np_mask: The numpy array holding the particle mask.
 * @param part_tuple: The tuple of numpy arrays holding the particle
 * properties.
 * @param part_names_tuple: The names of the particle properties (for error
 * messages). An optional extra trailing entry names the weights array.
 */
Particles::Particles(PyArrayObject *np_weights, PyArrayObject *np_velocities,
                     PyArrayObject *np_mask, PyObject *part_tuple,
                     PyObject *part_names_tuple, int npart_)
    : np_weights_(np_weights),
      np_velocities_(np_velocities),
      velocity_ndim_(0),
      velocity_ncomp_(0),
      np_mask_(np_mask),
      part_tuple_(part_tuple) {

  tic("Particles.__init__");

  /* Assign the number of particles. */
  npart = npart_;

  /* Extract the property names first so dtype errors can name arrays. A
   * missing or invalid name is not fatal, we just store an empty name and
   * fall back to a generic label below. */
  if (part_names_tuple != NULL && PySequence_Check(part_names_tuple) &&
      !PyUnicode_Check(part_names_tuple)) {
    Py_ssize_t n_names = PySequence_Size(part_names_tuple);
    if (n_names < 0) {
      PyErr_Clear();
    } else {
      part_names_.reserve(n_names);
      for (Py_ssize_t i = 0; i < n_names; ++i) {
        PyObject *name_obj = PySequence_GetItem(part_names_tuple, i);
        if (name_obj == NULL) {
          PyErr_Clear();
          part_names_.emplace_back("");
          continue;
        }

        if (PyUnicode_Check(name_obj)) {
          const char *name = PyUnicode_AsUTF8(name_obj);
          if (name != NULL) {
            part_names_.emplace_back(name);
          } else {
            PyErr_Clear();
            part_names_.emplace_back("");
          }
        } else {
          part_names_.emplace_back("");
        }

        Py_DECREF(name_obj);
      }
    }
  }

  /* Validate that all floating-point particle inputs are contiguous and share
   * one supported dtype family before any typed kernels use raw pointers. */
  PyArrayObject *float_arrays[MAX_GRID_NDIM + 2] = {NULL};
  const char *float_names[MAX_GRID_NDIM + 2] = {NULL};
  int float_count = 0;

  if (np_weights_ != NULL &&
      reinterpret_cast<PyObject *>(np_weights_) != Py_None) {
    /* The weights name (if given) is the extra entry after the property
     * names. */
    const size_t n_props = part_tuple_ != NULL && PyTuple_Check(part_tuple_)
                               ? static_cast<size_t>(PyTuple_Size(part_tuple_))
                               : 0;
    float_arrays[float_count] = np_weights_;
    float_names[float_count] =
        (n_props < part_names_.size() && !part_names_[n_props].empty())
            ? part_names_[n_props].c_str()
            : "weights";
    float_count++;
  }

  if (np_velocities_ != NULL &&
      reinterpret_cast<PyObject *>(np_velocities_) != Py_None) {
    float_arrays[float_count] = np_velocities_;
    float_names[float_count] = "velocities";
    float_count++;
  }

  if (part_tuple_ != NULL && PyTuple_Check(part_tuple_)) {
    const Py_ssize_t n_props = PyTuple_Size(part_tuple_);
    for (Py_ssize_t i = 0; i < n_props; i++) {
      PyObject *item = PyTuple_GetItem(part_tuple_, i);
      if (item == NULL) {
        PyErr_SetString(PyExc_ValueError,
                        "[Particles::Particles]: Failed to extract particle "
                        "property array.");
        return;
      }
      if (!PyArray_Check(item)) {
        PyErr_SetString(PyExc_TypeError,
                        "[Particles::Particles]: Particle properties must be "
                        "numpy arrays.");
        return;
      }
      PyArrayObject *np_part_arr = reinterpret_cast<PyArrayObject *>(item);
      /* Name the property if we have its name, otherwise use a generic
       * label. */
      float_arrays[float_count] = np_part_arr;
      float_names[float_count] =
          (static_cast<size_t>(i) < part_names_.size() &&
           !part_names_[i].empty())
              ? part_names_[i].c_str()
              : "particle property";
      float_count++;
    }
  }

  if (float_count > 0 &&
      !is_matching_float_dtypes(float_arrays, float_names, float_count,
                                &float_typenum_)) {
    return;
  }

  /* Make sure the weights and properties are long enough to be read for every
   * particle. A property (but not the weights) can instead hold a single value
   * shared by every particle. The velocities are checked separately below. */
  for (int i = 0; i < float_count; i++) {
    const npy_intp size = PyArray_SIZE(float_arrays[i]);
    const bool is_shared = size == 1 && float_arrays[i] != np_weights_;
    if (float_arrays[i] == np_velocities_ || is_shared || size >= npart) {
      continue;
    }
    PyErr_Format(PyExc_IndexError,
                 "[Particles.__init__]: Array '%s' has %ld entries but %d "
                 "particles were requested.",
                 float_names[i], static_cast<long>(size), npart);
    toc("Particles.__init__");
    return;
  }

  if (np_velocities_ != NULL &&
      reinterpret_cast<PyObject *>(np_velocities_) != Py_None) {
    velocity_ndim_ = PyArray_NDIM(np_velocities_);

    if (velocity_ndim_ == 1) {
      if (PyArray_DIM(np_velocities_, 0) < npart) {
        PyErr_Format(PyExc_IndexError,
                     "[Particles.__init__]: Array 'velocities' has %ld "
                     "entries but %d particles were requested.",
                     static_cast<long>(PyArray_DIM(np_velocities_, 0)), npart);
        toc("Particles.__init__");
        return;
      }
      velocity_ncomp_ = 1;
    } else if (velocity_ndim_ == 2) {
      if (PyArray_DIM(np_velocities_, 0) < npart) {
        PyErr_Format(PyExc_IndexError,
                     "[Particles.__init__]: Array 'velocities' has %ld "
                     "particles but %d particles were requested.",
                     static_cast<long>(PyArray_DIM(np_velocities_, 0)), npart);
        toc("Particles.__init__");
        return;
      }

      velocity_ncomp_ = PyArray_DIM(np_velocities_, 1);
      if (velocity_ncomp_ != 3) {
        PyErr_Format(PyExc_ValueError,
                     "[Particles.__init__]: Array 'velocities' must have "
                     "shape (npart, 3) or (npart,), got second dimension %ld.",
                     static_cast<long>(velocity_ncomp_));
        toc("Particles.__init__");
        return;
      }
    } else {
      PyErr_Format(PyExc_ValueError,
                   "[Particles.__init__]: Array 'velocities' must have shape "
                   "(npart, 3) or (npart,), got %d dimensions.",
                   velocity_ndim_);
      toc("Particles.__init__");
      return;
    }
  }

  toc("Particles.__init__");
}

/**
 * @brief Destructor for the particles class.
 */
Particles::~Particles() {
  /* We don't own the numpy arrays, so we don't need to free them. */
  np_weights_ = NULL;
  np_velocities_ = NULL;
  np_mask_ = NULL;

  /* The part_tuple is a tuple of numpy arrays, we don't own it either. */
  part_tuple_ = NULL;
  part_names_.clear();

  /* We don't need to do anything else here, the numpy arrays will be freed
   * automatically when the Python objects are destroyed. */
  /* Note: If we had allocated any memory in this class, we would free it here,
   * but we don't own the numpy arrays, so we don't need to do anything. */
}

/**
 * @brief Get the resolved floating-point dtype used by particle arrays.
 *
 * @return The resolved NumPy typenum, or -1 if no float arrays were provided.
 */
int Particles::get_float_typenum() const { return float_typenum_; }

/**
 * @brief Check if a particle is masked.
 *
 * @param pind: The index of the particle.
 * @return True if the particle is masked, false otherwise.
 */
bool Particles::part_is_masked(int pind) const {
  /* If the mask is NULL, return false (i.e. not masked). */
  if (np_mask_ == NULL) {
    return false;
  }

  /* If the mask is Py_None, return false (i.e. not masked). */
  if (reinterpret_cast<PyObject *>(np_mask_) == Py_None) {
    return false;
  }

  /* Otherwise, is this element masked? */
  return !get_bool_at(np_mask_, pind, "mask");
}
