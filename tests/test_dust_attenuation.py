"""Tests for dust attenuation transformers."""

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pytest
from unyt import Msun, angstrom, cm, g, nm, pc, um
from unyt.exceptions import UnitConversionError

from synthesizer import exceptions
from synthesizer.emission_models.transformers.dust_attenuation import (
    MWN18,
    DraineLiGrainCurves,
    GrainModels,
    ParametricLi08,
)
from synthesizer.grid import Grid

LAMS = np.array([1000.0, 2000.0, 3000.0])
# Base mass opacity (cm^2/g) at the three wavelengths
KAPPA = np.array([3.0e4, 2.0e4, 1.0e4])


def _write_opacity_grid(
    path: Path,
    axes,
    kappa,
    materials=("silicate",),
    opacity_units="cm**2/g",
    lams=LAMS,
):
    """Write a minimal mass-opacity grid in the Grid layout.

    Args:
        path (Path): The output file.
        axes (dict): Axis name -> (values, units, log_on_read).
        kappa (np.ndarray): Extinction kappa, shape (*axes, nlam). The
            attenuation curves are half of it.
        materials (tuple): The materials (datasets) to write.
        opacity_units (str/None): The Model attribute opacity_units, or
            None to leave it out.
        lams (np.ndarray): The wavelengths in Angstrom.
    """
    with h5py.File(path, "w") as hdf:
        hdf.attrs["axes"] = np.array(list(axes), dtype=object)
        model = hdf.create_group("Model")
        if opacity_units is not None:
            model.attrs["opacity_units"] = opacity_units
        group = hdf.create_group("axes")
        for name, (values, units, log) in axes.items():
            dset = group.create_dataset(name, data=np.asarray(values))
            dset.attrs["Units"] = units
            dset.attrs["log_on_read"] = log
        wav = hdf.create_dataset("wavelength", data=lams)
        wav.attrs["Units"] = "Angstrom"
        for curve_type, scale in (("extinction", 1.0), ("attenuation", 0.5)):
            curves = hdf.create_group(f"{curve_type}_curves")
            curves["wavelength"] = h5py.SoftLink("/wavelength")
            for material in materials:
                dset = curves.create_dataset(material, data=scale * kappa)
                dset.attrs["Units"] = "cm**2/g"


def _lognormal_kappa():
    """Kappa on a 2x2 (grain_size, grain_size_sigma) grid.

    Linear in log10(grain_size) and grain_size_sigma.
    """
    # Indexed [grain_size, grain_size_sigma]
    factor = np.array([[1.0, 3.0], [2.0, 4.0]])
    return factor[..., None] * KAPPA


@pytest.fixture
def lognormal_grid(tmp_path):
    """A lognormal grid.

    grain_size is [0.01, 0.1] um and grain_size_sigma is [0.5, 1.0].
    """
    path = tmp_path / "lognormal_grid.hdf5"
    _write_opacity_grid(
        path,
        {
            "grain_size": ([0.01, 0.1], "um", True),
            "grain_size_sigma": ([0.5, 1.0], "dimensionless", False),
        },
        _lognormal_kappa(),
        materials=("silicate", "graphite"),
    )
    return path


@pytest.fixture
def powerlaw_grid(tmp_path):
    """A power-law grid with an empty (NaN) cell.

    The cell has grain_size_min = grain_size_max.
    """
    kappa = np.ones((2, 2))[..., None] * KAPPA
    kappa[1, 0] = np.nan  # grain_size_min = 0.01 >= grain_size_max = 0.01
    path = tmp_path / "powerlaw_grid.hdf5"
    _write_opacity_grid(
        path,
        {
            "grain_size_min": ([0.001, 0.01], "um", True),
            "grain_size_max": ([0.01, 0.1], "um", True),
        },
        kappa,
        materials=("silicate", "graphite"),
    )
    return path


def _tau(kappa, column):
    """Optical depth of kappa (cm^2/g) for a column in Msun/pc^2."""
    return kappa * (column * Msun / pc**2).to(g / cm**2).value


def _grid(path, **kwargs):
    """Load a test grid."""
    return Grid(path.stem, str(path.parent), ignore_lines=True, **kwargs)


def test_grid_reads_requested_spectra_group(lognormal_grid):
    """Grid(spectra_group=...) reads the requested curve group."""
    ext = _grid(lognormal_grid)
    att = _grid(lognormal_grid, spectra_group="attenuation_curves")
    np.testing.assert_allclose(
        att.spectra["silicate"], 0.5 * ext.spectra["silicate"]
    )
    with pytest.raises(exceptions.GridError):
        _grid(lognormal_grid, spectra_group="missing_curves")


def test_draine_li_required_params(lognormal_grid):
    """A column per population, then each distinct string once."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["small", "large"],
                "grain_size": [0.01, "sil_a"],
                "grain_size_sigma": "dust_sigma",
            },
            "graphite": {
                "names": ["small"],
                "grain_size": 0.01,
                "grain_size_sigma": "dust_sigma",
            },
        },
    )
    assert curve._required_params == [
        "sigmalos_silicate_small",
        "sigmalos_silicate_large",
        "sigmalos_graphite_small",
        "dust_sigma",
        "sil_a",
    ]
    assert curve.curve_type == "extinction_curves"
    assert repr(curve) == (
        "DraineLiGrainCurves(grid=lognormal_grid, "
        "curve_type=extinction_curves, populations=["
        "'sigmalos_silicate_small', 'sigmalos_silicate_large', "
        "'sigmalos_graphite_small'])"
    )


def test_draine_li_fixed_populations_at_grid_nodes(lognormal_grid):
    """Fixed populations give kappa times the dust column at grid nodes."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["small", "large"],
                "grain_size": [0.01, 0.1] * um,
                "grain_size_sigma": [1.0, 0.5],
            }
        },
    )
    kappa = _lognormal_kappa()
    tau = curve.get_tau_at_lam(
        LAMS * angstrom,
        sigmalos_silicate_small=np.array([0.1, 0.0]) * Msun / pc**2,
        sigmalos_silicate_large=np.array([0.0, 0.2]) * Msun / pc**2,
    )
    expected = np.vstack([_tau(kappa[0, 1], 0.1), _tau(kappa[1, 0], 0.2)])
    np.testing.assert_allclose(tau, expected, rtol=1e-6)


def test_draine_li_values_with_and_without_units(lognormal_grid):
    """Unitless values are in the axis units; others are converted."""
    grid = _grid(lognormal_grid)
    column = dict(sigmalos_silicate_s=0.1 * Msun / pc**2)
    expected = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["s"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    ).get_tau_at_lam(LAMS * angstrom, **column)
    for a in (0.01 * um, 100.0 * angstrom, [0.01 * um], np.array([0.01])):
        curve = DraineLiGrainCurves(
            grid,
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": a,
                    "grain_size_sigma": 0.5,
                }
            },
        )
        np.testing.assert_allclose(
            curve.get_tau_at_lam(LAMS * angstrom, **column), expected
        )


def test_draine_li_per_particle_sizes(lognormal_grid):
    """Strings read per-particle sizes, interpolated in log10(grain_size)."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": "sil_a",
                "grain_size_sigma": "sil_sigma",
            }
        },
    )
    kappa = _lognormal_kappa()
    tau = curve.get_tau_at_lam(
        LAMS * angstrom,
        sigmalos_silicate_main=np.array([0.1, 0.2, 0.1]) * Msun / pc**2,
        sil_a=np.array([0.01, 0.1, 10**-1.5]) * um,
        sil_sigma=np.array([1.0, 0.5, 0.75]),
    )
    expected = np.vstack(
        [
            _tau(kappa[0, 1], 0.1),
            _tau(kappa[1, 0], 0.2),
            _tau(2.5 * KAPPA, 0.1),
        ]
    )
    np.testing.assert_allclose(tau, expected, rtol=1e-6)


def test_draine_li_attenuation_curves(lognormal_grid):
    """A grid loaded from attenuation_curves gives attenuation opacities."""
    populations = {
        "silicate": {
            "names": ["main"],
            "grain_size": 0.01,
            "grain_size_sigma": 0.5,
        }
    }
    ext = DraineLiGrainCurves(_grid(lognormal_grid), populations)
    att = DraineLiGrainCurves(
        _grid(lognormal_grid, spectra_group="attenuation_curves"),
        populations,
    )
    assert att.curve_type == "attenuation_curves"
    column = dict(sigmalos_silicate_main=0.1 * Msun / pc**2)
    np.testing.assert_allclose(
        att.get_tau_at_lam(LAMS * angstrom, **column),
        0.5 * ext.get_tau_at_lam(LAMS * angstrom, **column),
    )


def test_draine_li_populations_sum_and_single_population_calls(lognormal_grid):
    """Populations add up, and one can be evaluated on its own."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["s"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            },
            "graphite": {
                "names": ["g"],
                "grain_size": "gra_a",
                "grain_size_sigma": 1.0,
            },
        },
    )
    sil = dict(sigmalos_silicate_s=0.1 * Msun / pc**2)
    gra = dict(sigmalos_graphite_g=0.3 * Msun / pc**2, gra_a=0.1 * um)
    lam = LAMS * angstrom
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam, **sil, **gra),
        curve.get_tau_at_lam(lam, **sil) + curve.get_tau_at_lam(lam, **gra),
    )

    # A column without the strings its population needs, unknown names
    # and no column at all
    with pytest.raises(exceptions.MissingArgument, match="gra_a"):
        curve.get_tau_at_lam(lam, sigmalos_graphite_g=0.3 * Msun / pc**2)
    with pytest.raises(exceptions.InconsistentArguments, match="Unknown"):
        curve.get_tau_at_lam(lam, **sil, silicate_s_a=0.1)
    with pytest.raises(exceptions.MissingArgument, match="at least one"):
        curve.get_tau_at_lam(lam, gra_a=0.1 * um)


def test_draine_li_masks_zero_nan_and_negative_columns(lognormal_grid):
    """Zero, NaN and negative columns contribute no optical depth."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    )
    tau = curve.get_tau_at_lam(
        LAMS * angstrom,
        sigmalos_silicate_main=np.array([0.1, 0.0, np.nan, -0.1])
        * Msun
        / pc**2,
    )
    np.testing.assert_allclose(tau[0], _tau(KAPPA, 0.1), rtol=1e-6)
    np.testing.assert_array_equal(tau[1:], 0.0)

    with pytest.raises(exceptions.InconsistentArguments, match="units"):
        curve.get_tau_at_lam(LAMS * angstrom, sigmalos_silicate_main=0.1)


def test_draine_li_warns_and_clamps_outside_axes(lognormal_grid):
    """Values outside the axes warn and are clamped to the axis edges."""
    grid = _grid(lognormal_grid)
    with pytest.warns(
        RuntimeWarning, match=r"grain_size=0.001,\s+grain_size_sigma=0.5"
    ):
        fixed = DraineLiGrainCurves(
            grid,
            {
                "silicate": {
                    "names": ["m"],
                    "grain_size": 0.001,
                    "grain_size_sigma": 0.5,
                }
            },
        )
    column = 0.1 * Msun / pc**2
    np.testing.assert_allclose(
        fixed.get_tau_at_lam(LAMS * angstrom, sigmalos_silicate_m=column),
        _tau(KAPPA, 0.1),
        rtol=1e-6,
    )

    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["m"],
                "grain_size": "sil_a",
                "grain_size_sigma": 0.5,
            }
        },
    )
    with pytest.warns(RuntimeWarning, match="50.00% of the particles"):
        tau = curve.get_tau_at_lam(
            LAMS * angstrom,
            sigmalos_silicate_m=np.array([0.1, 0.1]) * Msun / pc**2,
            sil_a=np.array([0.001, 0.01]) * um,
        )
    np.testing.assert_allclose(tau[0], tau[1])


def test_draine_li_raises_next_to_nan_cells(powerlaw_grid):
    """Sizes interpolating from empty (NaN) cells raise."""
    grid = _grid(powerlaw_grid)
    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["mrn"],
                "grain_size_min": 0.001,
                "grain_size_max": 0.1,
            }
        },
    )
    np.testing.assert_allclose(
        curve.get_tau_at_lam(
            LAMS * angstrom, sigmalos_silicate_mrn=0.1 * Msun / pc**2
        ),
        _tau(KAPPA, 0.1),
        rtol=1e-6,
    )

    # Fixed sizes are checked at construction, per-particle ones per call
    with pytest.raises(exceptions.InconsistentArguments, match="NaN"):
        DraineLiGrainCurves(
            grid,
            {
                "silicate": {
                    "names": ["m"],
                    "grain_size_min": 0.005,
                    "grain_size_max": 0.03,
                }
            },
        )
    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["m"],
                "grain_size_min": "lo",
                "grain_size_max": 0.03,
            }
        },
    )
    with pytest.raises(exceptions.InconsistentArguments, match="NaN"):
        curve.get_tau_at_lam(
            LAMS * angstrom,
            sigmalos_silicate_m=0.1 * Msun / pc**2,
            lo=0.005 * um,
        )


def test_draine_li_shared_parameter_in_each_axis_unit(tmp_path):
    """A parameter used by axes in different units is converted for each."""
    # grain_size_min in um and grain_size_max in nm (0.01 - 1 um)
    kappa = np.array([[1.0, 2.0], [np.nan, 4.0]])[..., None] * KAPPA
    path = tmp_path / "mixed_units_grid.hdf5"
    _write_opacity_grid(
        path,
        {
            "grain_size_min": ([0.001, 0.1], "um", True),
            "grain_size_max": ([10.0, 1000.0], "nm", True),
        },
        kappa,
    )
    grid = _grid(path)
    column = 0.1 * Msun / pc**2
    a = 0.05 * um
    shared = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["lo", "hi"],
                "grain_size_min": ["a", 0.001],
                "grain_size_max": [1000.0, "a"],
            }
        },
    )
    tau = shared.get_tau_at_lam(
        LAMS * angstrom,
        sigmalos_silicate_lo=column,
        sigmalos_silicate_hi=column,
        a=a,
    )

    # The same as each population on its own, where nothing is shared
    expected = 0.0
    for name, a_min, a_max in (("lo", "a", 1000.0), ("hi", 0.001, "a")):
        alone = DraineLiGrainCurves(
            grid,
            {
                "silicate": {
                    "names": [name],
                    "grain_size_min": a_min,
                    "grain_size_max": a_max,
                }
            },
        )
        expected = expected + alone.get_tau_at_lam(
            LAMS * angstrom, **{f"sigmalos_silicate_{name}": column, "a": a}
        )
    np.testing.assert_allclose(tau, expected, rtol=1e-6)


def test_draine_li_shared_parameter_needs_compatible_units(lognormal_grid):
    """A parameter used for a radius and for sigma is a unit error."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": "x",
                "grain_size_sigma": "x",
            }
        },
    )
    with pytest.raises(UnitConversionError):
        curve.get_tau_at_lam(
            LAMS * angstrom,
            sigmalos_silicate_main=0.1 * Msun / pc**2,
            x=0.05 * um,
        )


def test_draine_li_rejects_reversed_cutoffs(powerlaw_grid):
    """Reversed power-law cutoffs raise, even outside the axes."""
    grid = _grid(powerlaw_grid)
    column = 0.1 * Msun / pc**2

    # Outside the axes, reversed cutoffs would clamp onto the valid
    # (0.01, 0.1) um cell; fixed ones are rejected at construction
    for a_min, a_max in ((0.5, 0.3), (0.5, 0.5)):
        with pytest.raises(
            exceptions.InconsistentArguments,
            match="grain_size_min >= grain_size_max",
        ):
            DraineLiGrainCurves(
                grid,
                {
                    "silicate": {
                        "names": ["m"],
                        "grain_size_min": a_min,
                        "grain_size_max": a_max,
                    }
                },
            )

    # Per-particle cutoffs are compared in common units, and only where
    # the dust column is positive
    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["m"],
                "grain_size_min": "lo",
                "grain_size_max": "hi",
            }
        },
    )
    lo = np.array([0.001, 0.5, 0.5]) * um
    hi = np.array([100.0, 300.0, 300.0]) * nm
    tau = curve.get_tau_at_lam(
        LAMS * angstrom,
        sigmalos_silicate_m=np.array([1.0, 0.0, 0.0]) * column,
        lo=lo,
        hi=hi,
    )
    np.testing.assert_allclose(tau[0], _tau(KAPPA, 0.1), rtol=1e-6)
    np.testing.assert_array_equal(tau[1:], 0.0)
    with pytest.raises(
        exceptions.InconsistentArguments,
        match="1 particle\\(s\\) .* grain_size_min >= grain_size_max",
    ):
        curve.get_tau_at_lam(
            LAMS * angstrom,
            sigmalos_silicate_m=np.array([1.0, 0.0, 1.0]) * column,
            lo=lo,
            hi=hi,
        )

    # Ordered cutoffs outside the axes are still clamped, with a warning
    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["m"],
                "grain_size_min": "lo",
                "grain_size_max": "hi",
            }
        },
    )
    with pytest.warns(RuntimeWarning, match="clamped"):
        tau = curve.get_tau_at_lam(
            LAMS * angstrom,
            sigmalos_silicate_m=column,
            lo=0.0001 * um,
            hi=0.5 * um,
        )
    np.testing.assert_allclose(tau, _tau(KAPPA, 0.1), rtol=1e-6)


@pytest.mark.parametrize(
    "populations, message",
    [
        ({}, "Provide `populations`"),
        ({"pahionised": {"names": ["p"]}}, "has no pahionised"),
        ({"silicate": ["small"]}, "must be a dict"),
        (
            {"silicate": {"grain_size": 0.1, "grain_size_sigma": 0.5}},
            "non-empty list",
        ),
        (
            {
                "silicate": {
                    "names": "small",
                    "grain_size": 0.1,
                    "grain_size_sigma": 0.5,
                }
            },
            "non-empty list",
        ),
        (
            {
                "silicate": {
                    "names": ["s", "s"],
                    "grain_size": 0.1,
                    "grain_size_sigma": 0.5,
                }
            },
            "repeated",
        ),
        (
            {
                "silicate": {
                    "names": ["1st"],
                    "grain_size": 0.1,
                    "grain_size_sigma": 0.5,
                }
            },
            "identifier",
        ),
        (
            {"silicate": {"names": ["s"], "grain_size": 0.1}},
            "missing \\['grain_size_sigma'\\]",
        ),
        (
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": 0.1,
                    "grain_size_sigma": 0.5,
                    "b": 1,
                }
            },
            "unknown \\['b'\\]",
        ),
        (
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": [0.1, 0.2],
                    "grain_size_sigma": 0.5,
                }
            },
            "2 values for 1",
        ),
        (
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": -0.1,
                    "grain_size_sigma": 0.5,
                }
            },
            "finite and positive",
        ),
        (
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": 0.1,
                    "grain_size_sigma": [None],
                }
            },
            "must be a number",
        ),
        (
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": 0.1,
                    "grain_size_sigma": "grid",
                }
            },
            "attribute of DraineLiGrainCurves",
        ),
        (
            {
                "silicate": {
                    "names": ["s"],
                    "grain_size": 0.1,
                    "grain_size_sigma": "sigmalos_x",
                }
            },
            "looks like a dust column",
        ),
    ],
)
def test_draine_li_validates_populations(lognormal_grid, populations, message):
    """Malformed populations raise clear errors."""
    error = (exceptions.InconsistentArguments, exceptions.MissingArgument)
    with pytest.raises(error, match=message):
        DraineLiGrainCurves(_grid(lognormal_grid), populations)


def test_draine_li_needs_a_grid_object(lognormal_grid):
    """The grid must be a loaded Grid, not e.g. its path."""
    populations = {
        "silicate": {
            "names": ["s"],
            "grain_size": 0.1,
            "grain_size_sigma": 0.5,
        }
    }
    with pytest.raises(exceptions.InconsistentArguments, match="Grid"):
        DraineLiGrainCurves(str(lognormal_grid), populations)


@pytest.mark.parametrize("opacity_units", [None, "mag cm**2"])
def test_draine_li_needs_mass_opacity_units(tmp_path, opacity_units):
    """Grids must declare mass opacities (Model attribute opacity_units)."""
    path = tmp_path / "grid.hdf5"
    _write_opacity_grid(
        path,
        {
            "grain_size": ([0.01, 0.1], "um", True),
            "grain_size_sigma": ([0.5, 1.0], "dimensionless", False),
        },
        _lognormal_kappa(),
        opacity_units=opacity_units,
    )
    populations = {
        "silicate": {
            "names": ["s"],
            "grain_size": 0.1,
            "grain_size_sigma": 0.5,
        }
    }
    with pytest.raises(exceptions.InconsistentArguments, match="cm\\*\\*2/g"):
        DraineLiGrainCurves(_grid(path), populations)


def test_draine_li_parameters_from_the_emitter(lognormal_grid):
    """Columns and strings found by a model are applied to a copy."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": "sil_sigma",
            }
        },
    )
    lam = LAMS * angstrom
    params = dict(sigmalos_silicate_main=0.1 * Msun / pc**2, sil_sigma=0.5)
    tau = curve.get_tau_at_lam(lam, **params)
    np.testing.assert_allclose(tau, _tau(KAPPA, 0.1), rtol=1e-6)

    # As in an emission model: the parameters go to a copy of the curve
    np.testing.assert_allclose(
        curve.get_transmission(lam=lam, **params), np.exp(-tau)
    )
    assert not hasattr(curve, "sigmalos_silicate_main")
    assert not hasattr(curve, "sil_sigma")


def test_draine_li_resamples_wavelengths(lognormal_grid):
    """Non-native and scalar wavelengths are interpolated."""
    grid = _grid(lognormal_grid)
    lam = np.array([1500.0, 2500.0]) * angstrom
    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
        lam=lam,
    )
    column = dict(sigmalos_silicate_main=0.1 * Msun / pc**2)
    tau = curve.get_tau_at_lam(lam, **column)
    np.testing.assert_allclose(tau, _tau(np.array([2.5e4, 1.5e4]), 0.1))
    tau_1 = curve.get_tau_at_lam(1500.0 * angstrom, **column)
    np.testing.assert_allclose(tau_1, _tau(np.array([2.5e4]), 0.1))

    # The user's grid is left alone
    np.testing.assert_array_equal(grid.lam, LAMS)


def test_draine_li_interpolates_linearly_in_wavelength(lognormal_grid):
    """Scalar and array wavelengths agree, also on a fine wavelength grid."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    )
    column = dict(sigmalos_silicate_main=0.1 * Msun / pc**2)
    fine = np.linspace(1000.0, 3000.0, 2001) * angstrom
    tau = curve.get_tau_at_lam(fine, **column)
    np.testing.assert_allclose(
        tau, _tau(np.interp(fine.value, LAMS, KAPPA), 0.1), rtol=1e-6
    )
    for lam in (1234.0, 2500.0):
        np.testing.assert_allclose(
            curve.get_tau_at_lam(lam * angstrom, **column),
            tau[np.argmin(np.abs(fine.value - lam))],
            rtol=1e-6,
        )


@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_draine_li_grid_precision(lognormal_grid, precision):
    """Grids loaded at either precision work, keeping their precision."""
    grid = _grid(lognormal_grid, use_precision=precision)
    populations = {
        "silicate": {
            "names": ["fixed", "free"],
            "grain_size": [0.01, "a"],
            "grain_size_sigma": 0.5,
        }
    }
    column = 0.1 * Msun / pc**2
    params = dict(
        sigmalos_silicate_fixed=column,
        sigmalos_silicate_free=np.array([1.0, 1.0]) * column,
        a=np.array([0.01, 0.1]) * um,
    )
    # Fixed populations interpolate at construction, on the native
    # wavelengths, and both kinds at resampled ones
    for lam in (None, np.array([1500.0, 2500.0]) * angstrom):
        curve = DraineLiGrainCurves(grid, populations, lam=lam)
        for at in (LAMS * angstrom, np.array([1500.0, 2500.0]) * angstrom):
            kappa = np.interp(at.value, LAMS, KAPPA)
            tau = curve.get_tau_at_lam(at, **params)
            np.testing.assert_allclose(
                tau, [_tau(2 * kappa, 0.1), _tau(3 * kappa, 0.1)], rtol=1e-6
            )
            resampled, _ = curve._get_opacities_at_lam(at)
            assert all(
                spectra.dtype == precision
                for spectra in resampled.spectra.values()
            )


def test_draine_li_keeps_the_particle_dimension(lognormal_grid):
    """Length-one arrays give (1, nlam); only scalars give (nlam,)."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": "a",
                "grain_size_sigma": 0.5,
            }
        },
    )
    column = 0.1 * Msun / pc**2
    lam = LAMS * angstrom
    scalar = curve.get_tau_at_lam(
        lam, sigmalos_silicate_main=column, a=0.01 * um
    )
    assert scalar.shape == (LAMS.size,)
    np.testing.assert_allclose(scalar, _tau(KAPPA, 0.1))
    for params in (
        dict(sigmalos_silicate_main=np.array([1.0]) * column, a=0.01 * um),
        dict(sigmalos_silicate_main=column, a=np.array([0.01]) * um),
    ):
        tau = curve.get_tau_at_lam(lam, **params)
        assert tau.shape == (1, LAMS.size)
        np.testing.assert_allclose(tau[0], scalar)


def test_draine_li_zero_outside_wavelength_range(lognormal_grid):
    """Wavelengths outside the grid warn and get no optical depth."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    )
    lam = np.array([500.0, 2000.0, 4000.0]) * angstrom
    with pytest.warns(RuntimeWarning, match="2 of the 3 wavelengths"):
        tau = curve.get_tau_at_lam(
            lam, sigmalos_silicate_main=0.1 * Msun / pc**2
        )
    np.testing.assert_allclose(tau, [0.0, _tau(2.0e4, 0.1), 0.0])


def test_draine_li_ignores_later_in_place_grid_changes(lognormal_grid):
    """In-place changes to the grid do not change the curve."""
    grid = _grid(lognormal_grid)
    curve = DraineLiGrainCurves(
        grid,
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    )
    column = dict(sigmalos_silicate_main=0.1 * Msun / pc**2)
    expected = _tau(np.array([2.5e4, 1.0e4]), 0.1)

    # Cache one wavelength set before truncating the user's grid
    lam_cached = np.array([1500.0, 3000.0]) * angstrom
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam_cached, **column), expected
    )
    grid.reduce_rest_frame_range(
        1000.0 * angstrom, 2000.0 * angstrom, inplace=True
    )
    assert grid.lam.max() < 3000.0 * angstrom

    # Both the cached and an uncached wavelength set see the original grid
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam_cached, **column), expected
    )
    lam_new = np.array([1500.0, 2999.999999]) * angstrom
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam_new, **column), expected, rtol=1e-6
    )

    # Collapsing an axis of the user's grid in place leaves the curve's
    # axes alone, at cached and new wavelengths
    grid.collapse(
        "grain_size_sigma", method="nearest", value=1.0, inplace=True
    )
    assert curve.grid.axes == ["grain_size", "grain_size_sigma"]
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam_cached, **column), expected
    )
    lam_after = np.array([1500.0, 2999.99])
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam_after * angstrom, **column),
        _tau(np.interp(lam_after, LAMS, KAPPA), 0.1),
    )


def test_draine_li_wavelength_cache_is_bounded(lognormal_grid):
    """The wavelength cache is bounded but keeps the lam given at init."""
    lam_init = np.array([1500.0, 2500.0]) * angstrom
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
        lam=lam_init,
    )
    column = dict(sigmalos_silicate_main=0.1 * Msun / pc**2)
    init_key = curve._lam_key(lam_init)
    size = curve._LAM_CACHE_SIZE

    # More distinct wavelength sets than the cache holds
    lams = [np.array([1000.0 + i, 2000.0]) * angstrom for i in range(size + 3)]
    for lam in lams:
        tau = curve.get_tau_at_lam(lam, **column)
        np.testing.assert_allclose(
            tau, _tau(np.interp(lam.value, LAMS, KAPPA), 0.1)
        )
    assert len(curve._lam_cache) == size + 1
    assert init_key in curve._lam_cache

    # The oldest sets were evicted, the newest kept, and an evicted set
    # gives the same result when it is recomputed
    assert curve._lam_key(lams[0]) not in curve._lam_cache
    assert curve._lam_key(lams[-1]) in curve._lam_cache
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lams[0], **column),
        _tau(np.interp(lams[0].value, LAMS, KAPPA), 0.1),
    )

    # A hit refreshes an entry, so it survives the next eviction
    oldest, second_oldest = [k for k in curve._lam_cache if k != init_key][:2]
    curve.get_tau_at_lam(np.array(oldest) * angstrom, **column)
    curve.get_tau_at_lam(np.array([1200.0, 2000.0]) * angstrom, **column)
    assert oldest in curve._lam_cache
    assert second_oldest not in curve._lam_cache
    assert len(curve._lam_cache) == size + 1
    np.testing.assert_allclose(
        curve.get_tau_at_lam(lam_init, **column),
        _tau(np.array([2.5e4, 1.5e4]), 0.1),
    )


def test_draine_li_wavelength_cache_is_thread_safe(lognormal_grid):
    """The wavelength cache can be shared between threads."""
    curve = DraineLiGrainCurves(
        _grid(lognormal_grid),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    )

    # More distinct wavelength sets than the cache holds, so the threads
    # are constantly evicting entries while others look theirs up
    lams = [
        np.array([1000.0 + i, 2000.0]) * angstrom
        for i in range(curve._LAM_CACHE_SIZE + 3)
    ]

    def _lookup(ithread):
        """Look up every wavelength set many times over.

        Args:
            ithread (int): The index of the thread, used to stagger the
                wavelength sets between the threads.
        """
        for i in range(500):
            lam = lams[(i + ithread) % len(lams)]
            grid, _ = curve._get_opacities_at_lam(lam)
            np.testing.assert_array_equal(grid.lam, lam)

    # No lookup should fail, whatever the other threads are doing
    with ThreadPoolExecutor(8) as executor:
        list(executor.map(_lookup, range(8)))
    assert len(curve._lam_cache) <= curve._LAM_CACHE_SIZE


def test_draine_li_get_tau_needs_the_v_band(lognormal_grid):
    """get_tau raises without the V band; zero columns still give zero."""
    populations = {
        "silicate": {
            "names": ["main"],
            "grain_size": 0.01,
            "grain_size_sigma": 0.5,
        }
    }
    column = 0.1 * Msun / pc**2

    # The test grid covers 1000 - 3000 Angstrom, so not the V band, and
    # every call raises (not only the first, uncached one)
    curve = DraineLiGrainCurves(_grid(lognormal_grid), populations)
    for _ in range(2):
        with pytest.raises(exceptions.InconsistentArguments, match="V band"):
            curve.get_tau(LAMS * angstrom, sigmalos_silicate_main=column)
    np.testing.assert_allclose(
        curve.get_tau_at_lam(LAMS * angstrom, sigmalos_silicate_main=column),
        _tau(KAPPA, 0.1),
    )

    # With the V band, curves are normalised there and zero columns give
    # zero
    lams = np.array([1000.0, 5500.0, 10000.0])
    path = lognormal_grid.with_name("v_band_grid.hdf5")
    _write_opacity_grid(
        path,
        {
            "grain_size": ([0.01, 0.1], "um", True),
            "grain_size_sigma": ([0.5, 1.0], "dimensionless", False),
        },
        _lognormal_kappa(),
        lams=lams,
    )
    curve = DraineLiGrainCurves(_grid(path), populations)
    tau = curve.get_tau(
        lams * angstrom,
        sigmalos_silicate_main=np.array([1.0, 0.0]) * column,
    )
    np.testing.assert_allclose(tau[0], KAPPA / KAPPA[1])
    np.testing.assert_array_equal(tau[1], 0.0)


def test_draine_li_get_tau_needs_opacity_at_the_v_band(lognormal_grid):
    """Dust with zero opacity at V raises; zero columns still give zero."""
    lams = np.array([1000.0, 5500.0, 10000.0])
    path = lognormal_grid.with_name("no_v_opacity_grid.hdf5")
    _write_opacity_grid(
        path,
        {
            "grain_size": ([0.01, 0.1], "um", True),
            "grain_size_sigma": ([0.5, 1.0], "dimensionless", False),
        },
        np.ones((2, 2, 1)) * np.array([3.0e4, 0.0, 1.0e4]),
        lams=lams,
    )
    curve = DraineLiGrainCurves(
        _grid(path),
        {
            "silicate": {
                "names": ["main"],
                "grain_size": 0.01,
                "grain_size_sigma": 0.5,
            }
        },
    )
    column = 0.1 * Msun / pc**2
    with pytest.raises(
        exceptions.InconsistentArguments, match="zero opacity at the V band"
    ):
        curve.get_tau(lams * angstrom, sigmalos_silicate_main=column)
    np.testing.assert_array_equal(
        curve.get_tau(lams * angstrom, sigmalos_silicate_main=0.0 * column),
        0.0,
    )


class TestParameterApplicationIsIsolated:
    """Test parameters found on a model or emitter don't mutate the curve.

    A dust curve can be shared by many models, and the parameters it needs
    can come from each of those models rather than from the curve itself. They
    are applied to a copy so that one model's parameters cannot be seen by
    another, whether the two are transformed one after the other or at the
    same time.
    """

    def test_the_curve_is_left_alone(self):
        """Test a parameter passed for one call does not stick."""
        from synthesizer.emission_models.attenuation import PowerLaw

        curve = PowerLaw(slope=-1.0)
        lam = np.linspace(1000, 10000, 100) * angstrom

        curve.get_transmission(0.5, lam, slope=-0.5)

        assert curve.slope == -1.0

    def test_the_parameter_reaches_the_calculation(self):
        """Test the applied parameter is the one used."""
        from synthesizer.emission_models.attenuation import PowerLaw

        lam = np.linspace(1000, 10000, 100) * angstrom

        overridden = PowerLaw(slope=-1.0).get_transmission(
            0.5, lam, slope=-0.5
        )
        directly = PowerLaw(slope=-0.5).get_transmission(0.5, lam)

        assert np.allclose(overridden, directly)

    def test_concurrent_calls_do_not_interfere(self):
        """Test two threads sharing a curve each get their own answer.

        The threads are held inside the calculation by a barrier, so every
        one of them is between having its parameters applied and having read
        them. Applying them to the shared curve rather than to a copy would
        leave them all reading whichever thread wrote last.
        """
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from synthesizer.emission_models.attenuation import PowerLaw

        slopes = [-2.0, -1.5, -1.0, -0.5, -0.1]
        barrier = threading.Barrier(len(slopes))

        class BarrierPowerLaw(PowerLaw):
            """A power law which waits for its peers before reading slope."""

            def get_tau(self, lam):
                """Return the optical depth, once every thread is here."""
                barrier.wait(timeout=10)
                return super().get_tau(lam)

        shared = BarrierPowerLaw(slope=-1.0)
        lam = np.linspace(1000, 10000, 1000) * angstrom

        expected = {
            slope: PowerLaw(slope=slope).get_transmission(0.5, lam)
            for slope in slopes
        }

        with ThreadPoolExecutor(max_workers=len(slopes)) as pool:
            results = list(
                pool.map(
                    lambda slope: (
                        slope,
                        shared.get_transmission(0.5, lam, slope=slope),
                    ),
                    slopes,
                )
            )

        for slope, transmission in results:
            assert np.allclose(transmission, expected[slope])

        assert shared.slope == -1.0


def test_mwn18_can_be_deep_copied():
    """MWN18 must deep copy (e.g. inside an emission model)."""
    curve = MWN18()
    copied = copy.deepcopy(curve)

    # The copy should give the same optical depths
    lam = np.array([1000.0, 5500.0, 20000.0]) * angstrom
    np.testing.assert_array_equal(copied.get_tau(lam), curve.get_tau(lam))


def test_mwn18_holds_its_edge_values_outside_the_table():
    """MWN18 must not extrapolate its spline beyond the tabulated curve."""
    curve = MWN18()

    # Where does the table start and end?
    lam_min = curve.data["mw_df_lam"].min()
    lam_max = curve.data["mw_df_lam"].max()

    # Evaluate the curve at the table edges and well beyond them
    lam = np.array([lam_min / 10, lam_min, lam_max, lam_max * 3]) * angstrom
    tau = curve.get_tau(lam)
    tau_at_lam = curve.get_tau_at_lam(lam)

    # Beyond the table we should get the edge values, never a negative
    # optical depth
    np.testing.assert_allclose(tau[0], tau[1])
    np.testing.assert_allclose(tau[3], tau[2])
    np.testing.assert_allclose(tau_at_lam[0], tau_at_lam[1])
    np.testing.assert_allclose(tau_at_lam[3], tau_at_lam[2])
    assert np.all(tau >= 0)


def test_grain_models_zda04_can_be_built():
    """The ZDA04 grain model must be constructible with its listed submodel."""
    curve = GrainModels("ZDA04", "MWRV31")

    # The curve is normalised to the V band
    np.testing.assert_allclose(curve.get_tau(5500 * angstrom), 1.0)


def test_parametric_li08_uses_the_parameters_it_is_given():
    """ParametricLi08 must use its slopes and bump when no model is named."""
    lam = np.array([2175.0]) * angstrom

    # The MW parameters passed by hand should match the MW template
    custom = ParametricLi08(14.4, 6.52, 2.04, 0.0519)
    np.testing.assert_allclose(
        custom.get_tau(lam), ParametricLi08(model="MW").get_tau(lam)
    )

    # And with no arguments at all we still get the Calzetti template
    np.testing.assert_allclose(
        ParametricLi08().get_tau(lam),
        ParametricLi08(model="Calzetti").get_tau(lam),
    )
