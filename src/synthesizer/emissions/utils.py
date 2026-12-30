"""A submodule containing utility functions for working with emissions.

This module contains functions for converting between different line
identifiers, calculating attenuation and transmission, and
flattening lists of lines. It also includes functions for working with
spectral energy distributions (SEDs) and calculating attenuation at
specific wavelengths.

Example usage::

    # Example usage of the functions
    line_id = ["H 1 4861.32A", "H 1 6562.80A"]
    composite_line_id = get_composite_line_id_from_list(line_id)
    print(composite_line_id)  # Output: "H 1 4861.32A, H 1 6562.80A"

    # Example usage of the get_line_label function
    line_label = get_line_label(line_id)
    print(line_label)  # Output: "HII4861.32A+HII6562.80A"

    # Example usage of the flatten_linelist function
    list_to_flatten = [["H 1 4861.32A"], ["H 1 6562.80A"]]
    flattened_list = flatten_linelist(list_to_flatten)
    print(flattened_list)  # Output: ["H 1 4861.32A", "H 1 6562.80A"]

    # Example usage of the get_transmission function
    intrinsic_sed = Sed(...)
    attenuated_sed = Sed(...)
    transmission = get_transmission(intrinsic_sed, attenuated_sed)

    # Example usage of the get_attenuation function
    intrinsic_sed = Sed(...)
    attenuated_sed = Sed(...)
    attenuation = get_attenuation(intrinsic_sed, attenuated_sed)

    # Example usage of the get_attenuation_at_lam function
    lam = 5500.0 * angstrom
    intrinsic_sed = Sed(...)
    attenuated_sed = Sed(...)
    attenuation_at_lam = get_attenuation_at_lam(
        lam, intrinsic_sed, attenuated_sed
    )

"""

import os
from collections import deque
from functools import lru_cache
from types import MappingProxyType

import numpy as np
from unyt import angstrom, unyt_array

from synthesizer import exceptions
from synthesizer.extensions.reductions import reduce_particle_spectra
from synthesizer.units import accepts, get_quantity_unit
from synthesizer.utils.util_funcs import as_contiguous


def get_composite_line_id_from_list(id):
    """Convert a list of line ids to a string describing a composite line.

    A composite line is a line that is made up of multiple lines, e.g.
    a doublet or triplet. This function takes a list of line ids and converts
    them to a single string.

    e.g. ["H 1 4861.32A", "H 1 6562.80A"] -> "H 1 4861.32A, H 1 6562.80A"

    Args:
        id (list, tuple):
            a str, list, or tuple containing the id(s) of the lines

    Returns:
        id (str):
            string representation of the id
    """
    if isinstance(id, list):
        return ", ".join(id)
    else:
        return id


# Dictionary of common line labels to use by default
line_labels = {
    "C 4 1548.19A, C 4 1550.77A": (
        r"[\mathrm{C\,IV}]\,\lambda\lambda1548,1551"
    ),
    "O 3 1660.81A, O 3 1666.15A": (
        r"\mathrm{O\,III}]\,\lambda\lambda1661,1666"
    ),
    "C 3 1906.68A, C 3 1908.73A": (
        r"\mathrm{C\,III}]\,\lambda\lambda1907,1909"
    ),
    "He 2 1640.41A": r"\mathrm{He\,II}\,\lambda1640",
    "O 2 3726.03A, O 2 3728.81A": (
        r"[\mathrm{O\,II}]\,\lambda\lambda3726,3729"
    ),
    "Ne 3 3868.76A": r"[\mathrm{Ne\,III}]\,\lambda3869",
    "H 1 4101.73A": r"\mathrm{H}\delta",
    "H 1 4340.46A": r"\mathrm{H}\gamma",
    "H 1 4861.32A": r"\mathrm{H}\beta",
    "O 3 5006.84A": r"[\mathrm{O\,III}]\,\lambda5007",
    "O 3 4958.91A, O 3 5006.84A": (
        r"[\mathrm{O\,III}]\,\lambda\lambda4959,5007"
    ),
    "H 1 6562.80A": r"\mathrm{H}\alpha",
    "N 2 6583.45A": r"[\mathrm{N\,II}]\,\lambda6583",
    "O 1 6300.30A": r"[\mathrm{O\,I}]\,\lambda6300",
    "S 2 6716.44A, S 2 6730.82A": (
        r"[\mathrm{S\,II}]\,\lambda\lambda6716,6731"
    ),
    "S 2 6730.82A": r"[\mathrm{S\,II}]\,\lambda6731",
    "S 2 6716.44A": r"[\mathrm{S\,II}]\,\lambda6716",
}


def get_line_label(line_id):
    """Get a line label for a given line_id, ratio, or diagram.

    Where the line_id is one of several predifined lines in line_labels this
    label is used, otherwise the label is constructed from the line_id.

    Argumnents
        line_id (str):
            The line_id either as a list of individual lines or a string. If
            provided as a list this is automatically converted to a single
            string so it can be used as a key.

    Returns:
        line_label (str):
            A nicely formatted line label.
    """
    # if the line_id is a list (denoting a doublet or higher)
    if isinstance(line_id, list):
        line_id = ", ".join(line_id)

    if line_id in line_labels.keys():
        line_label = line_labels[line_id]
    else:
        line_id = [li.strip() for li in line_id.split(",")]
        _line_labels = []
        for line_id_ in line_id:
            # get the element, ion, and wavelength
            element, ion, wavelength = line_id_.split(" ")

            # extract unit and convert to latex str
            unit = wavelength[-1]

            if unit == "A":
                unit = r"\AA"
            if unit == "m":
                unit = r"\mu m"
            wavelength = wavelength[:-1] + unit

            _line_labels.append(
                f"{element}{get_roman_numeral(int(ion))}{wavelength}"
            )

        line_label = "+".join(_line_labels)

    return line_label


def flatten_linelist(list_to_flatten):
    """Flatten a mixed list of lists and strings and remove duplicates.

    Used when converting a line list which may contain single lines
    and doublets.

    Args:
        list_to_flatten (list):
            list containing lists and/or strings and integers

    Returns:
        (list):
            flattened list
    """
    flattened_list = []
    for lst in list_to_flatten:
        if isinstance(lst, list) or isinstance(lst, tuple):
            for ll in lst:
                flattened_list.append(ll)

        elif isinstance(lst, str):
            # If the line is a doublet, resolve it and add each line
            # individually
            if len(lst.split(",")) > 1:
                flattened_list += lst.split(",")
            else:
                flattened_list.append(lst)

        else:
            raise Exception(
                (
                    "Unrecognised type provided. Please provide"
                    "a list of lists and strings"
                )
            )

    return list(set(flattened_list))


@lru_cache(maxsize=1)
def get_ratio_requirements():
    """Precompute required line ids for each ratio definition.

    Returns:
        dict:
            A mapping from ratio id to the frozen set of required line ids.
    """
    # Import lazily to avoid a module cycle: line_ratios imports alias helpers
    # from this module while LineCollection imports these cached requirements.
    from synthesizer.emissions import line_ratios

    # Build a mapping from ratio id to the full set of line ids required to
    # evaluate that ratio.
    requirements = {}
    for ratio_id, ratio in line_ratios.ratios.items():
        # Collect the individual constituent line ids for this ratio.
        ratio_line_ids = set()

        # Expand any composite entries so each ratio maps to the individual
        # line ids that must be present in a LineCollection.
        for line_ids in ratio:
            ratio_line_ids.update(
                line_id.strip() for line_id in line_ids.split(",")
            )

        # Freeze the required-id set so it is safe to cache and reuse.
        requirements[ratio_id] = frozenset(ratio_line_ids)

    # Return the full ratio requirement lookup for module-level reuse.
    return requirements


@lru_cache(maxsize=1)
def get_diagram_requirements():
    """Precompute required line ids for each diagram definition.

    Returns:
        dict:
            A mapping from diagram id to the frozen set of required line ids.
    """
    # Import lazily to avoid a module cycle: line_ratios imports alias helpers
    # from this module while LineCollection imports these cached requirements.
    from synthesizer.emissions import line_ratios

    # Build a mapping from diagram id to the full set of line ids required to
    # evaluate all ratios in that diagnostic diagram.
    requirements = {}
    for diagram_id, diagram in line_ratios.diagrams.items():
        # Collect the individual constituent line ids used anywhere in this
        # diagram's component ratios.
        diagram_line_ids = set()

        # Diagrams are defined in terms of ratios, so flatten both the ratio
        # pairs and any composite line entries into one required-id set.
        for ratio in diagram:
            for line_ids in ratio:
                diagram_line_ids.update(
                    line_id.strip() for line_id in line_ids.split(",")
                )

        # Freeze the required-id set so it is safe to cache and reuse.
        requirements[diagram_id] = frozenset(diagram_line_ids)

    # Return the full diagram requirement lookup for module-level reuse.
    return requirements


def get_line_id_signature(line_ids):
    """Return the canonical cache key for a line-id sequence.

    Args:
        line_ids (array-like):
            The ordered sequence of line ids describing the collection.

    Returns:
        tuple:
            The ordered line ids converted into a hashable cache key.
    """
    # Use the exact ordered line-id tuple as the cache key. This preserves the
    # collection ordering used by LineCollection and any array-based lookups.
    return tuple(line_ids)


@lru_cache(maxsize=100)
def get_line2index(signature):
    """Get a cached line-id to index mapping.

    Args:
        signature (tuple):
            The ordered tuple of line ids describing the collection.

    Returns:
        MappingProxyType:
            A mapping from each stored line id to its array index.
    """
    # Build the mapping from each stored line id to its array index.
    line2index = {line_id: index for index, line_id in enumerate(signature)}

    # Wrap the mapping in a read-only proxy so callers cannot mutate the
    # shared cached object by accident.
    return MappingProxyType(line2index)


@lru_cache(maxsize=100)
def get_available_ratio_ids(signature):
    """Get the cached ratio ids for a line-id signature.

    Args:
        signature (tuple):
            The ordered tuple of line ids describing the collection.

    Returns:
        tuple:
            The tuple of predefined ratio ids available for these lines.
    """
    # Split any composite entries such as doublets into their individual
    # constituent line ids
    individual_line_ids = {
        line_id.strip()
        for line_ids in signature
        for line_id in line_ids.split(",")
    }

    # Determine which predefined ratios are available by checking whether each
    # ratio's required constituent ids are present
    return tuple(
        ratio_id
        for ratio_id, ratio_line_ids in get_ratio_requirements().items()
        if ratio_line_ids.issubset(individual_line_ids)
    )


@lru_cache(maxsize=100)
def get_available_diagram_ids(signature):
    """Get the cached diagram ids for a line-id signature.

    Args:
        signature (tuple):
            The ordered tuple of line ids describing the collection.

    Returns:
        tuple:
            The tuple of predefined diagram ids available for these lines.
    """
    # Expand any composite stored ids such as doublets into their individual
    # constituent line ids so diagrams can match against the atomic
    # requirements defined in line_ratios.
    expanded_line_id_set = {
        line_id.strip()
        for line_ids in signature
        for line_id in line_ids.split(",")
    }

    # Determine which predefined diagrams are available by checking whether
    # each diagram's required line ids are present in the collection
    return tuple(
        diagram_id
        for diagram_id, diagram_line_ids in get_diagram_requirements().items()
        if diagram_line_ids.issubset(expanded_line_id_set)
    )


def get_roman_numeral(number):
    """Convert an integer into a roman numeral str.

    Used for renaming emission lines from the cloudy defaults.

    Args:
        number (int):
            The number to convert into a roman numeral.

    Returns:
        number_representation (str):
            String reprensentation of the roman numeral.
    """
    num = [1, 4, 5, 9, 10, 40, 50, 90, 100, 400, 500, 900, 1000]
    sym = [
        "I",
        "IV",
        "V",
        "IX",
        "X",
        "XL",
        "L",
        "XC",
        "C",
        "CD",
        "D",
        "CM",
        "M",
    ]
    i = 12

    roman = ""
    while number:
        div = number // num[i]
        number %= num[i]

        while div:
            roman += sym[i]
            div -= 1
        i -= 1
    return roman


# Shorthand for common lines
aliases = {
    "Hb": "H 1 4861.32A",
    "Ha": "H 1 6562.80A",
    "Hg": "H 1 4340.46A",
    "O1": "O 1 6300.30A",
    "O2b": "O 2 3726.03A",
    "O2r": "O 2 3728.81A",
    "O2": "O 2 3726.03A, O 2 3728.81A",
    "O3b": "O 3 4958.91A",
    "O3r": "O 3 5006.84A",
    "O3": "O 3 4958.91A, O 3 5006.84A",
    "Ne3": "Ne 3 3868.76A",
    "N2": "N 2 6583.45A",
    "S2": "S 2 6730.82A, S 2 6716.44A",
}


# Standard names
Ha = aliases["Ha"]
Hb = aliases["Hb"]
O1 = aliases["O1"]
O2b = aliases["O2b"]
O2r = aliases["O2r"]
O2 = aliases["O2"]
O3b = aliases["O3b"]
O3r = aliases["O3r"]
O3 = aliases["O3"]
Ne3 = aliases["Ne3"]
N2 = aliases["N2"]
S2 = aliases["S2"]


def alias_to_line_id(alias):
    """Convert a line alias to a line id.

    Blended line ids (comma separated strings, e.g. "Ha, [NII]6583", or a
    list/tuple of ids) are canonicalised component-wise and rejoined with
    ", " so equivalent spellings of the same blend map to the same id.

    Args:
        alias (str/list):
            The line alias, or a list of aliases defining a blend.

    Returns:
        line_id (str):
            The line id.
    """
    if isinstance(alias, (list, tuple)):
        alias = ",".join(alias)
    if alias in aliases:
        return aliases[alias]
    if isinstance(alias, str) and "," in alias:
        return ", ".join(
            alias_to_line_id(li.strip()) for li in alias.split(",")
        )
    return alias


def get_transmission(intrinsic_sed, attenuated_sed):
    """Calculate transmission as a function of wavelength.

    The transmission is defined as the ratio between an attenuated and
    an intrinsic sed.

    Args:
        intrinsic_sed (Sed):
            The intrinsic spectra object.
        attenuated_sed (Sed):
            The attenuated spectra object.

    Returns:
        np.ndarray of float:
            The transmission array.
    """
    # Ensure wavelength arrays are equal
    if not np.array_equal(attenuated_sed._lam, intrinsic_sed._lam):
        raise exceptions.InconsistentArguments(
            "Wavelength arrays of input spectra must be the same!"
        )

    return attenuated_sed.lnu / intrinsic_sed.lnu


def get_attenuation(intrinsic_sed, attenuated_sed):
    """Calculate attenuation as a function of wavelength.

    Args:
        intrinsic_sed (Sed):
            The intrinsic spectra object.
        attenuated_sed (Sed):
            The attenuated spectra object.

    Returns:
        np.ndarray of float
            The attenuation array in magnitudes.
    """
    # Calculate the transmission array
    transmission = get_transmission(intrinsic_sed, attenuated_sed)

    return -2.5 * np.log10(transmission)


@accepts(lam=angstrom)
def get_attenuation_at_lam(lam, intrinsic_sed, attenuated_sed):
    """Calculate attenuation at a given wavelength.

    Args:
        lam (float/np.ndarray of float):
            The wavelength/s at which to evaluate the attenuation in
            the same units as sed.lam (by default angstrom).
        intrinsic_sed (Sed):
            The intrinsic spectra object.
        attenuated_sed (Sed):
            The attenuated spectra object.

    Returns:
        float/np.ndarray of float
            The attenuation at the passed wavelength/s in magnitudes.
    """
    # Ensure lam is in the same units as the sed
    lam_unit = get_quantity_unit(intrinsic_sed, "lam")
    if lam.units != lam_unit:
        lam = lam.to(lam_unit)

    # Calcilate the transmission array
    attenuation = get_attenuation(intrinsic_sed, attenuated_sed)

    return np.interp(lam.value, intrinsic_sed._lam, attenuation)


def get_attenuation_at_5500(intrinsic_sed, attenuated_sed):
    """Calculate rest-frame FUV attenuation at 5500 angstrom.

    Args:
        intrinsic_sed (Sed):
            The intrinsic spectra object.
        attenuated_sed (Sed):
            The attenuated spectra object.

    Returns:
         float
            The attenuation at rest-frame 5500 angstrom in magnitudes.
    """
    return get_attenuation_at_lam(
        5500.0 * angstrom,
        intrinsic_sed,
        attenuated_sed,
    )


def get_attenuation_at_1500(intrinsic_sed, attenuated_sed):
    """Calculate rest-frame FUV attenuation at 1500 angstrom.

    Args:
        intrinsic_sed (Sed):
            The intrinsic spectra object.
        attenuated_sed (Sed):
            The attenuated spectra object.

    Returns:
         float
            The attenuation at rest-frame 1500 angstrom in magnitudes.
    """
    return get_attenuation_at_lam(
        1500.0 * angstrom,
        intrinsic_sed,
        attenuated_sed,
    )


def combine_list_of_seds(sed_list):
    """Convert a list of Seds into a single Sed object.

    Combines a list of `Sed` objects (length `Ngal`) into a single
    `Sed` object, with dimensions `Ngal x Nlam`. Each `Sed` object
    in the list should have an identical wavelength range.

    Args:
        sed_list (list):
            list of `Sed` objects
    """
    out_sed = sed_list[0]
    for sed in sed_list[1:]:
        out_sed = out_sed.concat(sed)

    return out_sed


def _cast_curve_input(value, dtype):
    """Cast a dust curve input to the requested dtype.

    Only small 1D inputs (tau_v, lam) pass through here so the cast is
    cheap; the potentially large transmission result is then born at the
    right precision rather than computed at float64 and downcast.

    Args:
        value (object):
            The input value (array, unyt_array, scalar, or None).
        dtype (np.dtype):
            The dtype the dust curve should be evaluated at.

    Returns:
        The input cast to dtype where applicable.
    """
    if isinstance(value, unyt_array):
        if value.dtype != dtype:
            return unyt_array(
                value.ndview.astype(dtype),
                value.units,
                bypass_validation=True,
            )
        return value
    if isinstance(value, np.ndarray) and value.dtype != dtype:
        return value.astype(dtype)
    # Python floats (e.g. tau_v=0.3) would otherwise promote float32 inputs
    # to float64 inside unyt arithmetic
    if isinstance(value, (float, np.floating)):
        return np.dtype(dtype).type(value)
    return value


def evaluate_dust_curve_at_dtype(func, dtype, /, *args, **kwargs):
    """Evaluate a dust curve method at a requested floating-point dtype.

    Array arguments are cast to the target dtype before the call so the
    result is computed (and allocated) directly at that precision. Overflow
    during a reduced precision evaluation is trapped and converted into an
    actionable error instead of silently propagating infs into the spectra.

    Args:
        func (callable):
            The dust curve method to call (e.g. get_transmission).
        dtype (np.dtype):
            The dtype to evaluate at (the spectra dtype).
        *args:
            Positional arguments for func; arrays are cast to dtype.
        **kwargs:
            Keyword arguments for func, passed through unchanged.

    Returns:
        The result of func evaluated at the requested dtype.

    Raises:
        InconsistentArguments:
            If the result cannot be represented at the requested precision.
    """
    cast_args = [_cast_curve_input(arg, dtype) for arg in args]
    try:
        with np.errstate(over="raise"):
            result = func(*cast_args, **kwargs)
    except FloatingPointError:
        # An intermediate overflowed at reduced precision. Evaluate at
        # float64 instead, and only fail if the result itself cannot be
        # represented at the requested precision.
        args64 = [_cast_curve_input(arg, np.float64) for arg in args]
        result = func(*args64, **kwargs)
        with np.errstate(over="ignore"):
            cast = np.asarray(result).astype(dtype)
        if np.all(np.isfinite(cast) | ~np.isfinite(np.asarray(result))):
            return cast
        raise exceptions.InconsistentArguments(
            f"Overflow while evaluating the dust curve at {np.dtype(dtype)}. "
            "This attenuation model cannot be represented at reduced "
            "precision; use float64 spectra (e.g. leave out_dtype unset or "
            "pass out_dtype=np.float64) when applying it."
        )

    # Some curves compute internally at float64 regardless of their inputs
    # (e.g. interpolated tables), so make sure the result has the requested
    # precision
    if isinstance(result, np.ndarray) and result.dtype != dtype:
        result = result.astype(dtype)
    return result


def nansum_leading_axes(arr, nthreads=1):
    """Sum an emission array over all but its final axis, ignoring NaNs.

    This is the reduction behind ``Sed.sum`` and ``LineCollection.sum``.
    Per-particle arrays (shape ``(nparticle, nlam)`` or
    ``(nparticle, nline)``) are the hot path, so these are reduced with the
    threaded C++ particle reduction. Any other shape falls back to
    ``np.nansum``.

    Args:
        arr (np.ndarray):
            The raw (unitless) array to reduce.
        nthreads (int):
            The number of threads to use for the C++ reduction. If -1 all
            available CPU cores will be used.

    Returns:
        np.ndarray:
            The summed array, with the same dtype as ``arr``.
    """
    if arr.ndim != 2:
        return np.nansum(arr, axis=tuple(range(arr.ndim - 1)))

    if nthreads == -1:
        nthreads = os.cpu_count() or 1

    # The kernel walks the buffer directly, so strided views (e.g. from
    # subsetting) have to be made contiguous first. This is a no-op for a
    # freshly built array.
    arr = as_contiguous(arr)
    return reduce_particle_spectra(arr, nthreads, arr.dtype)


def get_shared_observed_lam(lam, z_min, z_max):
    """Derive one observed wavelength grid for a range of redshifts.

    Spectra on a single rest frame grid but at different redshifts land on
    different observed wavelengths. This returns one observed grid which can
    hold every one of them without undersampling any, by following the
    resolving power of the rest frame grid.

    Each rest frame element has a sampling step, the smaller of the
    logarithmic steps to its two neighbours. Redshift moves an element in
    wavelength without changing this step. At an observed wavelength the grid
    takes the finest step among the rest frame elements that can be
    redshifted there by a redshift in the range (plus the element either side
    of them, so that a window falling between two elements still sees their
    spacing). The grid starts at ``lam[0] * (1 + z_min)`` and steps in log
    wavelength by this local step until it reaches
    ``lam[-1] * (1 + z_max)``.

    For a single redshift on a logarithmically spaced rest frame grid this is
    the rest frame grid shifted by ``1 + z``. On an irregular grid it can be
    slightly finer than the shifted grid where the spacing changes.

    Args:
        lam (np.ndarray of float):
            The rest frame wavelengths (unitless), strictly increasing.
        z_min (float):
            The lowest redshift the grid must hold.
        z_max (float):
            The highest redshift the grid must hold.

    Returns:
        np.ndarray of float:
            The observed wavelengths (double precision), in the units of lam.

    Raises:
        InconsistentArguments
            If lam has fewer than two elements or is not strictly increasing,
            or if the redshift range is not ordered.
    """
    # We need at least one step and an ordered redshift range
    if lam.ndim != 1 or lam.size < 2:
        raise exceptions.InconsistentArguments(
            "A shared observed wavelength grid needs a 1D rest frame "
            f"wavelength array with at least 2 elements (got {lam.shape})."
        )
    if not -1 < z_min <= z_max:
        raise exceptions.InconsistentArguments(
            f"The redshift range must be ordered (got {z_min} -> {z_max})."
        )

    # Work with Python floats whatever the redshifts came as
    z_min = float(z_min)
    z_max = float(z_max)

    # Get the logarithmic steps between the rest frame wavelengths
    ln_lam = np.log(lam, dtype=np.float64)
    steps = np.diff(ln_lam)
    if not steps.min() > 0:
        raise exceptions.InconsistentArguments(
            "The rest frame wavelengths must be strictly increasing."
        )

    # The sampling step of each element is the smaller of its backward and
    # forward steps (the one available step at the two ends)
    nlam = lam.size
    elem_steps = np.empty(nlam, dtype=np.float64)
    elem_steps[0] = steps[0]
    elem_steps[-1] = steps[-1]
    np.minimum(steps[:-1], steps[1:], out=elem_steps[1:-1])

    # The stepping below is sequential, so work with Python floats
    ln_lam = ln_lam.tolist()
    elem_steps = elem_steps.tolist()

    # The logarithmic shifts bounding the redshift range, and the ends of
    # the observed grid
    shift_min = float(np.log1p(z_min))
    shift_max = float(np.log1p(z_max))
    this_ln_lam = ln_lam[0] + shift_min
    end_ln_lam = ln_lam[-1] + shift_max

    # The window of rest frame elements that can reach the current observed
    # wavelength runs from index low to index high. Both only ever move up,
    # so the window's smallest step comes from a queue of the indices which
    # can still be the minimum (their steps increase along the queue).
    low = 0
    high = 0
    candidates = deque((0,))

    # Step along the observed grid
    obs_ln_lam = [this_ln_lam]
    while True:
        # Take in the elements up to the first one redward of the lowest
        # redshift's rest frame wavelength
        while high < nlam - 1 and ln_lam[high] <= this_ln_lam - shift_min:
            high += 1
            while (
                candidates and elem_steps[candidates[-1]] >= elem_steps[high]
            ):
                candidates.pop()
            candidates.append(high)

        # Drop the elements before the last one blueward of the highest
        # redshift's rest frame wavelength
        while low < nlam - 1 and ln_lam[low + 1] < this_ln_lam - shift_max:
            low += 1
        while candidates[0] < low:
            candidates.popleft()

        # The finest sampling any redshift can bring here
        step = elem_steps[candidates[0]]

        # Are we done? (the tolerance stops rounding adding a sliver of a
        # step at the end)
        if this_ln_lam >= end_ln_lam - 1e-6 * step:
            break

        # Take the step
        this_ln_lam += step
        obs_ln_lam.append(this_ln_lam)

    # Convert back to wavelengths, pinning the ends so the grid spans the
    # redshifted rest frame grid exactly
    obs_lam = np.exp(obs_ln_lam)
    obs_lam[0] = float(lam[0]) * (1.0 + z_min)
    obs_lam[-1] = max(obs_lam[-1], float(lam[-1]) * (1.0 + z_max))

    return obs_lam


def get_inverse_lam_bin_edges(lam):
    """Get the edges of the bins around wavelength samples as 1 / lam.

    Inverse wavelength is proportional to frequency, so these are the bins a
    flux conserving rebin in frequency works with. Each interior edge lies
    midway in frequency between two samples, and the first and last edges are
    the first and last samples themselves (so the end bins are half bins and
    every edge is positive and finite, however coarse the grid). With these
    bins the sum of value times bin width is the trapezium rule integral over
    frequency.

    Args:
        lam (np.ndarray of float):
            The wavelengths (unitless), strictly increasing and positive.

    Returns:
        np.ndarray of float:
            The lam.size + 1 bin edges in inverse wavelength (double
            precision), strictly decreasing.
    """
    # Get the inverse wavelengths in double precision
    inv_lam = np.divide(1.0, lam, dtype=np.float64)

    # Put the interior edges midway between the samples and the outer edges
    # on the end samples
    edges = np.empty(lam.size + 1, dtype=np.float64)
    edges[0] = inv_lam[0]
    edges[-1] = inv_lam[-1]
    np.add(inv_lam[:-1], inv_lam[1:], out=edges[1:-1])
    edges[1:-1] *= 0.5

    return edges
