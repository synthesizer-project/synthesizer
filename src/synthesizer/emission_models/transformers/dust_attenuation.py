"""A module containing dust attenuation functionality.

This module contains classes for dust attenuation laws. These classes
provide a way to calculate the optical depth and transmission curves
for a given dust model.

Example usage::

    # Create a power law dust model with a slope of -1.0
    dust_model = PowerLaw(slope=-1.0)

    # Calculate the transmission curve
    transmission = dust_model.get_transmission(
        0.33, np.linspace(1000, 10000, 1000)
    )
"""

import copy
import os
import threading
from collections import OrderedDict
from typing import Dict, Union

import matplotlib.pyplot as plt
import numpy as np
from dust_extinction import grain_models
from scipy import interpolate
from unyt import (
    Gyr,
    Msun,
    Unit,
    angstrom,
    cm,
    degree,
    g,
    kpc,
    pc,
    um,
    unyt_array,
    unyt_quantity,
    yr,
)

from synthesizer import exceptions
from synthesizer.emission_models.transformers.transformer import Transformer
from synthesizer.emission_models.utils import get_per_particle_params
from synthesizer.extensions.particle_spectra import compute_particle_seds
from synthesizer.grid import Grid
from synthesizer.synth_warnings import warn
from synthesizer.units import accepts
from synthesizer.utils.operation_timers import timed
from synthesizer.utils.precision import scalar_like

this_dir, this_filename = os.path.split(__file__)

__all__ = [
    "PowerLaw",
    "MWN18",
    "Calzetti2000",
    "GrainModels",
    "ParametricLi08",
    "SommovigoBartlett2026",
    "DraineLiGrainCurves",
]

# Optical depth per unit mass opacity (cm^2/g) per unit dust mass column
# (Msun/pc^2), used by DraineLiGrainCurves (tau = kappa * Sigma_dust)
_TAU_PER_KAPPA_SIGMA = float(
    ((cm**2 / g) * (Msun / pc**2)).to("dimensionless").d
)


class AttenuationLaw(Transformer):
    """The base class for all attenuation laws.

    A child of this class should define its own get_tau method with any
    model specific behaviours. This will be used by get_transmission (which
    itself can be overloaded by the child if needed).

    Attributes:
        description (str):
            A description of the type of model. Defined on children classes.
        required_params (tuple):
            The name of any required parameters needed by the transformer
            when transforming an emission. These should either be
            available from an emitter or from the EmissionModel itself.
            If they are missing an exception will be raised.
    """

    def __init__(
        self,
        description,
        required_params=("tau_v",),
        require_tau_v=True,
    ):
        """Initialise the parent and set common attributes.

        Args:
            description (str):
                A description of the type of model.
            required_params (tuple):
                List of required model attributes.
            require_tau_v (bool):
                Do we really need tau_v?
        """
        # Store the description of the model.
        self.description = description
        # Store user-supplied conversions between model arguments and parameter
        # names, e.g. allows the user to set e.g. slope = 'slope_young' on the
        # emitter or model and have that passed to the dust curve as slope
        self._name_transforms = {}
        if ("tau_v" not in required_params) and (require_tau_v is True):
            raise exceptions.InconsistentArguments(
                "AttenuationLaw requires 'tau_v' as a parameter."
            )
        # Call the parent constructor
        Transformer.__init__(self, required_params=required_params)

    def __repr__(self):
        """Return a string representation of the AttenuationLaw object."""
        return f"{self.__class__.__name__}({self.description})"

    def get_tau(self, *args):
        """Compute the V-band normalised optical depth."""
        raise exceptions.UnimplementedFunctionality(
            "AttenuationLaw should not be instantiated directly!"
            " Instead use one to child models (" + ", ".join(__all__) + ")"
        )

    def get_tau_at_lam(self, *args):
        """Compute the optical depth at wavelength."""
        raise exceptions.UnimplementedFunctionality(
            "AttenuationLaw should not be instantiated directly!"
            " Instead use one to child models (" + ", ".join(__all__) + ")"
        )

    @accepts(lam=angstrom)
    def get_transmission(self, tau_v, lam, **dust_curve_kwargs):
        """Compute the transmission curve.

        Returns the transmitted flux/luminosity fraction based on an optical
        depth at a range of wavelengths.

        Args:
            tau_v (float/np.ndarray of float):
                Optical depth in the V-band. Can either be a single float or
                array (one value per particle).
            lam (np.ndarray of float):
                The wavelengths (with units) at which to calculate
                transmission.
            **dust_curve_kwargs (dict):
                Additional keyword arguments to be passed to the dust curve
                which have been defined on the emitter or model. Each can be
                a single value or an array of one value per particle.

        Returns:
            np.ndarray of float:
                The transmission at each wavelength. Either (lam.size,) in
                shape for singular values or (nparticles, lam.size) if tau_v
                or any other parameter holds one value per particle.
        """
        # Get the optical depth at each wavelength, from a curve carrying any
        # parameters which were defined on the model or emitter (one row per
        # particle if any hold one value per particle)
        tau_x_v = self._get_tau_with_params(lam, **dust_curve_kwargs)

        # Include the V band optical depth in the exponent
        # For a scalar we can just multiply but for an array we need to
        # broadcast
        if np.ndim(tau_v) == 0:
            exponent = tau_v * tau_x_v
        else:
            if np.ndim(lam) == 0:
                exponent = tau_v[:] * tau_x_v
            else:
                exponent = tau_v[:, None] * tau_x_v

        return np.exp(-exponent)

    def _get_tau_with_params(self, lam, **params):
        """Compute the V-band normalised optical depth with some parameters.

        Parameters holding one value per particle give one curve per
        particle. The curves (get_tau) take single parameter values, so the
        curve is evaluated once for each distinct set of values.

        Args:
            lam (np.ndarray of float):
                The wavelengths (with units) at which to calculate the
                optical depth.
            **params (dict):
                The parameters defined on the model or emitter.

        Returns:
            np.ndarray of float:
                The optical depth relative to the V band, with shape
                lam.shape, or (nparticles, *lam.shape) if any parameter
                holds one value per particle.
        """
        per_particle = get_per_particle_params(params)
        if len(per_particle) == 0:
            return self._with_params(**params).get_tau(lam)

        # Find the distinct sets of values (indexing the original arrays
        # below keeps any units)
        values = np.column_stack(
            [
                np.ravel(getattr(value, "ndview", value))
                for value in per_particle.values()
            ]
        )
        _, first, inverse = np.unique(
            values, axis=0, return_index=True, return_inverse=True
        )

        # Evaluate the curve for each distinct set, then give each particle
        # its set's curve
        curves = np.stack(
            [
                np.asarray(
                    self._with_params(
                        **{
                            **params,
                            **{
                                key: value[index]
                                for key, value in per_particle.items()
                            },
                        }
                    ).get_tau(lam)
                )
                for index in first
            ]
        )
        return curves[np.ravel(inverse)]

    @accepts(lam=angstrom)
    def get_extinction_curve(self, lam, **dust_curve_kwargs):
        """Compute the normalised extinction curve tau(lambda)/tau(V).

        Returns the wavelength-dependent extinction curve from the underlying
        attenuation law at the requested wavelengths.  This is the ``tau_x_v``
        factor used in separable attenuation::

            transmission = exp(-tau_v * tau_x_v)

        where ``tau_v`` is the V-band optical depth supplied separately by the
        caller.  This method only returns the normalised curve; the caller is
        responsible for providing ``tau_v`` and computing the exponential.

        Args:
            lam (np.ndarray of float):
                The wavelengths (with units) at which to calculate the
                normalised extinction curve.
            **dust_curve_kwargs (dict):
                Additional keyword arguments to be passed to the dust curve
                which have been defined on the emitter or model.  These are
                applied to a copy of this curve for the computation,
                leaving this curve unchanged. Each can be a single value or
                an array of one value per particle.

        Returns:
            np.ndarray of float:
                The normalised extinction curve ``tau(lambda)/tau(V)``
                with shape ``lam.shape``, or ``(nparticles, *lam.shape)`` if
                any parameter holds one value per particle.
        """
        # The heavy lifting still lives in get_tau; this helper just gives
        # callers a clearer, attenuation-specific entry point. Any dynamically
        # set parameters are applied to a copy, leaving this curve alone for
        # anything else using it.
        return self._get_tau_with_params(lam, **dust_curve_kwargs)

    def _check_required_params(self):
        """Set up the required parameters for the transformer.

        Every declared parameter remains required so that the standard
        priority order (model -> emission -> emitter -> curve) applies to all
        of them. A parameter given a string at initialisation is treated as an
        alias, i.e. the value will be looked up under that name and passed to
        the curve under the original name.
        """
        param_values = [
            getattr(self, param, None) for param in self._required_params
        ]

        required_params = []
        for param, value in zip(self._required_params, param_values):
            if isinstance(value, str):
                required_params.append(value)
                self._name_transforms[value] = param
            else:
                required_params.append(param)

        self._required_params = required_params

    @timed("DustAttenuation._transform")
    def _transform(
        self,
        emission,
        emitter,
        model,
        mask,
        lam_mask,
        nthreads=1,
    ):
        """Apply the dust attenuation to the emission.

        Args:
            emission (Line/Sed): The emission to transform.
            emitter (Stars/Gas/BlackHole/Galaxy): The object emitting the
                emission.
            model (EmissionModel): The emission model generating the emission.
            mask (np.ndarray): The mask to apply to the emission.
            lam_mask (np.ndarray): We must define this parameter in the
                transformer method, but it is not used in this case. If not
                None an error will be raised.
            nthreads (int):
                The number of threads to use for compatible attenuation paths.

        Returns:
            Line/Sed: The transformed emission.
        """
        # Extract the required parameters, falling back to the values the
        # curve itself was constructed with (obj=self) if the model, emission
        # and emitter say nothing about them.
        params = self._extract_params(
            model,
            emission,
            emitter,
            obj=self,
            preserve_units=True,
        )

        # Ensure we aren't trying to use a wavelength mask
        if lam_mask is not None:
            raise exceptions.UnimplementedFunctionality(
                "Wavelength mask currently not supported in dust attenuation."
            )

        # Apply the transmission to the emission
        return emission.apply_attenuation(
            dust_curve=self,
            mask=mask,
            nthreads=nthreads,
            **params,
        )

    def _with_params(self, **params):
        """Return this dust curve with a set of parameters applied.

        The parameters a dust curve needs can be set on the model or the
        emitter rather than on the curve itself, in which case they are only
        known at the point the emission is transformed. They are applied to a
        copy rather than to the curve itself: one curve can be shared by many
        models, and mutating it for the duration of a transformation would not
        survive those models being transformed concurrently.

        Args:
            **params (dict):
                The parameters to apply, keyed by the name they were found
                under rather than by the attribute they set.

        Returns:
            AttenuationLaw:
                A copy of this dust curve with the parameters applied, or the
                curve itself when there are none to apply.
        """
        if len(params) == 0:
            return self

        curve = copy.copy(self)
        for key, value in params.items():
            setattr(curve, self._name_transforms.get(key, key), value)

        return curve

    @accepts(lam=angstrom)
    def plot_attenuation(
        self,
        lam,
        fig=None,
        ax=None,
        label=None,
        figsize=(8, 6),
        show=True,
        **kwargs,
    ):
        """Plot the attenuation curve.

        Args:
            lam (np.ndarray of float):
                The wavelengths (with units) at which to calculate
                transmission.
            fig (matplotlib.figure.Figure):
                The figure to plot on. If None, a new figure will be created.
            ax (matplotlib.axes.Axes):
                The axis to plot on. If None, a new axis will be created.
            label (str):
                The label to use for the plot.
            figsize (tuple):
                The size of the figure to create if fig is None.
            show (bool):
                Whether to show the plot.
            **kwargs (dict):
                Keyword arguments to be provided to the `plot` call.

        Returns:
            fig, ax:
                The figure and axis objects.
        """
        if fig is None:
            fig = plt.figure(figsize=figsize)
        if ax is None:
            ax = fig.add_subplot(111)

        # Get the attenuation curve
        a_V = self.get_tau(lam)

        # Plot the transmission curve
        ax.plot(lam, a_V, label=label, **kwargs)

        # Add labels
        ax.set_xlabel(r"$\lambda/(\AA)$")
        ax.set_ylabel(r"A$_{\lambda}/$A$_{V}$")

        ax.set_yticks(np.arange(0, 10))
        ax.set_xlim(np.min(lam), np.max(lam))
        ax.set_ylim(0.0, 10)

        # Add a legend if the ax has labels to plot
        if any(ax.get_legend_handles_labels()[1]):
            ax.legend()

        # Show the plot
        if show:
            plt.show()

        return fig, ax

    @accepts(lam=angstrom)
    def plot_transmission(
        self,
        tau_v,
        lam,
        fig=None,
        ax=None,
        label=None,
        figsize=(8, 6),
        show=True,
    ):
        """Plot the transmission curve.

        Args:
            tau_v (float/np.ndarray of float):
                Optical depth in the V-band. Can either be a single float or
                array.
            lam (np.ndarray of float):
                The wavelengths (with units) at which to calculate
                transmission.
            fig (matplotlib.figure.Figure):
                The figure to plot on. If None, a new figure will be created.
            ax (matplotlib.axes.Axes):
                The axis to plot on. If None, a new axis will be created.
            label (str):
                The label to use for the plot.
            figsize (tuple):
                The size of the figure to create if fig is None.
            show (bool):
                Whether to show the plot.

        Returns:
            fig, ax:
                The figure and axis objects.
        """
        if fig is None:
            fig = plt.figure(figsize=figsize)
        if ax is None:
            ax = fig.add_subplot(111)

        # Get the transmission curve
        transmission = self.get_transmission(tau_v, lam)

        # Plot the transmission curve
        ax.plot(lam, transmission, label=label)

        # Add labels
        ax.set_xlabel("Wavelength (Angstrom)")
        ax.set_ylabel("Transmission")

        # Add a legend if the ax has labels to plot
        if any(ax.get_legend_handles_labels()[1]):
            ax.legend()

        # Show the plot
        if show:
            plt.show()

        return fig, ax


class PowerLaw(AttenuationLaw):
    """Custom power law dust curve.

    Attributes:
        slope (float):
            The slope of the power law.
    """

    def __init__(self, slope=-1.0):
        """Initialise the power law slope of the dust curve.

        Args:
            slope (float):
                The slope of the power law dust curve.
        """
        description = "simple power law dust curve"
        AttenuationLaw.__init__(
            self, description, required_params=("tau_v", "slope")
        )
        self.slope = slope

        self._check_required_params()

    def __repr__(self):
        """Return a string representation of the PowerLaw object."""
        return f"PowerLaw(slope={self.slope})"

    @accepts(lam=angstrom)
    def get_tau_at_lam(self, lam):
        """Calculate optical depth at a wavelength.

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths.

        Returns:
            float/np.ndarray of float: The optical depth.
        """
        # The optical depth is dimensionless, so work on the raw wavelengths
        # (in Angstrom, courtesy of accepts) rather than paying for unyt
        # arithmetic on every call.
        lam = lam.ndview
        return (lam / scalar_like(5500.0, lam)) ** scalar_like(self.slope, lam)

    @accepts(lam=angstrom)
    def get_tau(self, lam):
        """Calculate V-band normalised optical depth.

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths.

        Returns:
            float/np.ndarray of float: The optical depth.
        """
        # The curve is normalised at 5500 Angstrom, where it is exactly 1, so
        # there is nothing to divide by.
        return self.get_tau_at_lam(lam)


@accepts(lam=angstrom, cent_lam=angstrom, gamma=angstrom)
def N09Tau(lam, slope, cent_lam, ampl, gamma):
    """Generate the transmission curve for the Noll+2009 attenuation curve.

    Attenuation curve using a modified version of the Calzetti
    attenuation (Calzetti+2000) law allowing for a varying UV slope
    and the presence of a UV bump; from Noll+2009

    References:
        https://ui.adsabs.harvard.edu/abs/2009A%26A...499...69N

    Args:
        lam (np.ndarray of float):
            The input wavelength array (expected in AA units,
            global unit).
        slope (float):
            The slope of the attenuation curve.
        cent_lam (float):
            The central wavelength of the UV bump, expected in AA.
        ampl (float):
            The amplitude of the UV-bump.
        gamma (float):
            The width (FWHM) of the UV bump, in AA.

    Returns:
        np.ndarray of float: V-band normalised optical depth for
            given wavelength
    """
    # Performing some unit conversions to match the
    # Calzetti curve units which are in um.
    #
    # The internal grid and the bump parameters are built at the wavelength
    # dtype and handled as plain arrays in um. The curve is evaluated on its
    # own fixed grid rather than on the caller's wavelengths, so building that
    # grid in double precision would hand back a double precision curve
    # whatever was asked for, and unyt arithmetic would widen it again even if
    # it did not.
    dtype = lam.dtype if lam.dtype.kind == "f" else np.dtype(np.float64)
    _lam = np.linspace(0.01, 3.0, 10000, endpoint=True, dtype=dtype)
    _cent_lam = dtype.type(cent_lam.to_value("um"))
    _gamma = dtype.type(gamma.to_value("um"))
    lam_v = dtype.type(0.55)  # in um

    k_lam = np.zeros_like(_lam)

    # Masking for different regimes in the Calzetti curve
    ok1 = (_lam >= 0.12) * (_lam < 0.63)  # 0.12um<=lam<0.63um
    ok2 = (_lam >= 0.63) * (_lam < 3.1)  # 0.63um<=lam<=3.10um
    ok3 = _lam < 0.12  # lam<0.12um
    if np.sum(ok1) > 0:  # equation 1
        k_lam[ok1] = (
            -2.156
            + (1.509 / _lam[ok1])
            - (0.198 / _lam[ok1] ** 2)
            + (0.011 / _lam[ok1] ** 3)
        )
        func = interpolate.interp1d(
            _lam[ok1], k_lam[ok1], fill_value="extrapolate"
        )
    else:
        func = None
    if np.sum(ok2) > 0:  # equation 2
        k_lam[ok2] = -1.857 + (1.040 / _lam[ok2])
    if np.sum(ok3) > 0:
        # This will never be none
        if func is None:
            raise exceptions.InconsistentArguments("No data in the UV-optical")
        # Extrapolating the 0.12um<=lam<0.63um regime
        k_lam[ok3] = func(_lam[ok3])

    # Using the Calzetti attenuation curve normalised
    # to Av=4.05
    k_lam = 4.05 + 2.659 * k_lam
    k_v = 4.05 + 2.659 * (
        -2.156 + (1.509 / lam_v) - (0.198 / lam_v**2) + (0.011 / lam_v**3)
    )

    # UV bump feature expression from Noll+2009
    D_lam = (
        ampl
        * ((_lam * _gamma) ** 2)
        / ((_lam**2 - _cent_lam**2) ** 2 + (_lam * _gamma) ** 2)
    )

    # Normalising with the value at 0.55um, to obtain
    # normalised optical depth
    tau_x_v = (k_lam + D_lam) / k_v
    tau_x = tau_x_v * (_lam / lam_v) ** slope

    func = interpolate.interp1d(
        _lam, tau_x, bounds_error=False, fill_value=(tau_x[0], tau_x[-1])
    )

    # Query at the wavelength dtype: unyt's own conversion widens, and a
    # widened query would pull a widened result back out of the interpolation.
    return func(np.asarray(lam.to_value("um"), dtype=dtype))


class Calzetti2000(AttenuationLaw):
    """Calzetti attenuation curve.

    This includes options for the slope and UV-bump implemented in
    Noll et al. 2009.

    Attributes:
        slope (float):
            The slope of the attenuation curve.

        cent_lam (float):
            The central wavelength of the UV bump, expected in AA.

        ampl (float):
            The amplitude of the UV-bump.

        gamma (float):
            The width (FWHM) of the UV bump, in AA.

    """

    @accepts(cent_lam=angstrom, gamma=angstrom)
    def __init__(
        self,
        slope=0,
        cent_lam=2175 * angstrom,
        ampl=0,
        gamma=350 * angstrom,
    ):
        """Initialise the dust curve.

        Args:
            slope (float):
                The slope of the attenuation curve.

            cent_lam (float):
                The central wavelength of the UV bump, expected in AA.

            ampl (float):
                The amplitude of the UV-bump.

            gamma (float):
                The width (FWHM) of the UV bump, in AA.
        """
        description = (
            "Calzetti attenuation curve; with option"
            "for the slope and UV-bump implemented"
            "in Noll et al. 2009"
        )

        required_params = ("tau_v", "slope", "cent_lam", "ampl", "gamma")

        AttenuationLaw.__init__(self, description, required_params)

        # Define the parameters of the model.
        self.slope = slope
        self.cent_lam = cent_lam
        self.ampl = ampl
        self.gamma = gamma

        self._check_required_params()

    def __repr__(self):
        """Return a string representation of the Calzetti2000 object."""
        parts = [
            f"slope={self.slope}",
            f"cent_lam={self.cent_lam}",
            f"ampl={self.ampl}",
            f"gamma={self.gamma}",
        ]
        return f"Calzetti2000({', '.join(parts)})"

    @accepts(lam=angstrom)
    def get_tau(self, lam):
        """Calculate V-band normalised optical depth.

        (Uses the N09Tau function defined above.)

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).

        Returns:
            float/array-like, float:
                The V-band noramlised optical depth.
        """
        return N09Tau(
            lam=lam,
            slope=self.slope,
            cent_lam=self.cent_lam,
            ampl=self.ampl,
            gamma=self.gamma,
        )

    @accepts(lam=angstrom)
    def get_tau_at_lam(self, lam):
        """Calculate optical depth at a wavelength.

        (Uses the N09Tau function defined above.)

        Args:
            lam (float/array-like, float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).

        Returns:
            float/array-like, float
                The optical depth.
        """
        tau_x_v = N09Tau(
            lam=lam,
            slope=self.slope,
            cent_lam=self.cent_lam,
            ampl=self.ampl,
            gamma=self.gamma,
        )

        # V-band wavelength in micron
        # Since N09Tau uses micron for calculations
        lam_v = 0.55

        k_v = 4.05 + 2.659 * (
            -2.156 + (1.509 / lam_v) - (0.198 / lam_v**2) + (0.011 / lam_v**3)
        )

        return k_v * tau_x_v


class MWN18(AttenuationLaw):
    """Milky Way attenuation curve used in Narayanan+2018.

    Attributes:
        data (dict of np.ndarray of float):
            The data describing the dust curve, loaded from MW_N18.npz.
        tau_lam_v (float):
            The V band optical depth.
    """

    def __init__(self):
        """Initialise the dust curve.

        This will load the data and get the V band optical depth by
        interpolation.
        """
        description = "MW extinction curve from Desika"
        AttenuationLaw.__init__(self, description)
        # Load the data eagerly, a lazy NpzFile keeps the file open which
        # stops the curve being deep copied (e.g. inside an emission model)
        with np.load(f"{this_dir}/../../data/MW_N18.npz") as data:
            self.data = dict(data)
        self.tau_lam_v = np.interp(
            5500.0, self.data["mw_df_lam"][::-1], self.data["mw_df_chi"][::-1]
        )

    def __repr__(self):
        """Return a string representation of the MWN18 object."""
        return "MWN18()"

    @accepts(lam=angstrom)
    def get_tau(self, lam, interp="cubic"):
        """Calculate V-band normalised optical depth.

        The result is returned at the dtype of ``lam``. Note that the spline
        interpolation kinds are evaluated in double precision inside SciPy
        whatever they are given, so a float32 request is computed in double
        and narrowed on return rather than being computed in float32
        throughout. The answer is therefore slightly more accurate than a true
        float32 evaluation would be, not less, and the tabulated curve is
        bounded well inside the float32 range so narrowing cannot overflow.

        Args:
            lam (float/array, float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).
            interp (str):
                The type of interpolation to use. Can be 'linear', 'nearest',
                'nearest-up', 'zero', 'slinear', 'quadratic', 'cubic',
                'previous', or 'next'. 'zero', 'slinear', 'quadratic' and
                'cubic' refer to a spline interpolation of zeroth, first,
                second or third order. Uses scipy.interpolate.interp1d.

        Returns:
            float/array, float: The optical depth, at ``lam``'s dtype.
        """
        # Build the interpolation at the wavelength dtype. The tabulated curve
        # is stored in double precision, and interpolating it would hand back a
        # double precision result whatever precision was asked for. The table
        # is 251 points, so typing it costs nothing, and the interpolator is
        # rebuilt on every call regardless.
        dtype = lam.dtype if lam.dtype.kind == "f" else np.dtype(np.float64)

        # Outside the tabulated wavelengths we hold the curve at its edge
        # values (extrapolating the spline sends the optical depth negative)
        func = interpolate.interp1d(
            np.asarray(self.data["mw_df_lam"][::-1], dtype=dtype),
            np.asarray(self.data["mw_df_chi"][::-1], dtype=dtype),
            kind=interp,
            bounds_error=False,
            fill_value=(
                self.data["mw_df_chi"][-1],
                self.data["mw_df_chi"][0],
            ),
        )
        out = func(np.asarray(lam, dtype=dtype)) / dtype.type(self.tau_lam_v)

        # SciPy evaluates spline interpolation in double whatever it is handed,
        # so unlike the analytic curves this one cannot be kept narrow all the
        # way through. Return it at the requested precision: the caller checks
        # that the curve matches the spectra dtype and will refuse a mismatch.
        return out.astype(dtype, copy=False)

    @accepts(lam=angstrom)
    def get_tau_at_lam(self, lam, interp="cubic"):
        """Calculate the optical depth at a wavelength.

        Args:
            lam (float/array, float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).
            interp (str):
                The type of interpolation to use. Can be 'linear', 'nearest',
                'nearest-up', 'zero', 'slinear', 'quadratic', 'cubic',
                'previous', or 'next'. 'zero', 'slinear', 'quadratic' and
                'cubic' refer to a spline interpolation of zeroth, first,
                second or third order. Uses scipy.interpolate.interp1d.

        Returns:
            float/array, float
                The optical depth.
        """
        # Outside the tabulated wavelengths we hold the curve at its edge
        # values (extrapolating the spline sends the optical depth negative)
        func = interpolate.interp1d(
            self.data["mw_df_lam"][::-1],
            self.data["mw_df_chi"][::-1],
            kind=interp,
            bounds_error=False,
            fill_value=(
                self.data["mw_df_chi"][-1],
                self.data["mw_df_chi"][0],
            ),
        )
        return func(lam)


class GrainModels(AttenuationLaw):
    """Grain model dust attenuation curves.

    These models are based on dust grain size, composition, and shape
    distributions constrained by observations of extinction, abundances,
    emission, and polarization. Some of these models can be used to
    estimate extinction at wavelengths inaccessible to observations
    (e.g., extreme UV below 912 Å). These models are taken from the
    astropy affiliated dust-extinction package
    (https://dust-extinction.readthedocs.io/en/latest/ for details).
    By default, we will use the Weingarter & Draine 2001 (WD01) models,
    and the submodel for the SMC bar.)

    Attributes:
        model (str):
            The dust grain model used.
            Available models are:

                - DBP90: Desert, Boulanger, & Puget 1990, A&A, 237, 215
                - WD01: Weingartner & Draine 2001, ApJ, 548, 296
                - D03: Draine 2003, ARA&A, 41, 241; Draine 2003, ApJ, 598, 1017
                - ZDA04: Zubko, Dwek, & Arendt 2004, ApJS, 152, 211
                - C11: Compiegne et al. 2011, A&A, 525, 103
                - J13: Jones et al. 2013, A&A, 558, 62
                - HD23: Hensley & Draine 2023, ApJ, 948, 55
                - Y24: Ysard et al. 2024, A&A, 684, 34
        submodel (str):
            The submodel to use within the main grain model.
            The submodels available for the different models
            listed below. All of them are self-explanatory with
            the RV defining the normalisation of the extinction
            curve, where RV = AV / E(B-V).

                - DBP90: MWRV31
                - WD01: MWRV31, MWRV40, MWRV55, LMCAvg, LMC2, SMCBar
                - D03: MWRV31, MWRV40, MWRV55
                - ZDA04: MWRV31
                - C11: MWRV31
                - J13: MWRV31
                - HD23: MWRV31
                - Y24: MWRV31
    """

    def __init__(self, model: str = "WD01", submodel: str = "SMCBar"):
        """Initialise the dust curve.

        Args:
            model (str):
                The dust grain model to use.
                Available models are:
                DBP90: Desert, Boulanger, & Puget 1990, A&A, 237, 215
                WD01: Weingartner & Draine 2001, ApJ, 548, 296
                D03: Draine 2003, ARA&A, 41, 241; Draine 2003, ApJ, 598, 1017
                ZDA04: Zubko, Dwek, & Arendt 2004, ApJS, 152, 211
                C11: Compiegne et al. 2011, A&A, 525, 103
                J13: Jones et al. 2013, A&A, 558, 62
                HD23: Hensley & Draine 2023, ApJ, 948, 55
                Y24: Ysard et al. 2024, A&A, 684, 34
            submodel (str):
                The submodel to use within the main grain model.
                The submodels available for the different models
                listed below. All of them are self-explanatory with
                the RV defining the normalisation of the extinction
                curve, where RV = AV / E(B-V).
                DBP90: MWRV31
                WD01 MWRV31, MWRV40, MWRV55, LMCAvg, LMC2, SMCBar
                D03: MWRV31, MWRV40, MWRV55
                ZDA04: MWRV31
                C11: MWRV31
                J13: MWRV31
                HD23: MWRV31
                Y24: MWRV31
        """
        AttenuationLaw.__init__(
            self,
            "Dust grain models from dust-extinction package",
        )
        available_models = {
            "DBP90": ["MWRV31"],
            "WD01": ["MWRV31", "MWRV40", "MWRV55", "LMCAvg", "LMC2", "SMCBar"],
            "D03": ["MWRV31", "MWRV40", "MWRV55"],
            "ZDA04": ["MWRV31"],
            "C11": ["MWRV31"],
            "J13": ["MWRV31"],
            "HD23": ["MWRV31"],
            "Y24": ["MWRV31"],
        }
        if model not in available_models:
            raise exceptions.InconsistentArguments(
                f"Model '{model}' not recognized. Available models are: "
                f"{', '.join(available_models.keys())}"
            )
        self.model = model
        # Get the correct model string if model is WD01
        if model == "WD01":
            alias_map = {
                "MW": "MWRV31",
                "LMC": "LMCAvg",
                "SMC": "SMCBar",
            }
            self.submodel = alias_map.get(submodel.upper(), submodel)
        else:
            self.submodel = submodel

        if self.submodel not in available_models[model]:
            raise exceptions.InconsistentArguments(
                f"Submodel '{submodel}' not recognized for model '{model}'. "
                f"Available submodels are: "
                f"{', '.join(available_models[model])}"
            )
        # Initialise the grain model and its submodel (dust_extinction only
        # knows the ZDA04 curve by its own name for it, BARE-GR-S)
        extname = "BARE-GR-S" if model == "ZDA04" else self.submodel
        self.extmodel = getattr(grain_models, self.model)(extname)

    def __repr__(self):
        """Return a string representation of the GrainModels object."""
        return f"GrainModels(model={self.model}, submodel={self.submodel})"

    @accepts(lam=angstrom)
    def get_tau(self, lam, interp="slinear"):
        """Calculate V-band normalised optical depth.

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).

            interp (str):
                The type of interpolation to use. Can be 'linear', 'nearest',
                'nearest-up', 'zero', 'slinear', 'quadratic', 'cubic',
                'previous', or 'next'. 'zero', 'slinear', 'quadratic' and
                'cubic' refer to a spline interpolation of zeroth, first,
                second or third order. Uses scipy.interpolate.interp1d.

        Returns:
            float/np.ndarray of float: The optical depth.
        """
        lam_v = 5500 * angstrom  # V-band wavelength
        out = self.get_tau_at_lam(lam, interp=interp) / self.get_tau_at_lam(
            lam_v, interp=interp
        )

        return out

    @accepts(lam=angstrom)
    def get_tau_at_lam(self, lam, interp="slinear"):
        """Calculate optical depth at a wavelength.

        Args:
            lam (float/array-like, float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).
            interp (str):
                The type of interpolation to use. Can be 'linear', 'nearest',
                'nearest-up', 'zero', 'slinear', 'quadratic', 'cubic',
                'previous', or 'next'. 'zero', 'slinear', 'quadratic' and
                'cubic' refer to a spline interpolation of zeroth, first,
                second or third order. Uses scipy.interpolate.interp1d.

        Returns:
            float/array-like, float
                The optical depth.
        """
        # Inverse wavelength range in 1/um
        _inverse_lam_range = self.extmodel.data_x * 1 / um
        _lam_range = (1 / _inverse_lam_range).to("angstrom")
        # Change to increasing order
        _lam_range = np.unique(_lam_range[::-1])
        _lam = np.atleast_1d(lam.to("angstrom").value) * angstrom
        if np.any((_lam < np.min(_lam_range)) | (_lam > np.max(_lam_range))):
            warn(
                f"Wavelengths outside the range "
                f"{np.min(_lam_range):.1f} - {np.max(_lam_range):.1f} "
                f"Values are being extrapolated.",
                RuntimeWarning,
            )
            # Remove the first and last points to avoid edge effects
            lower = self.extmodel(_lam_range[0].to_astropy())
            upper = self.extmodel(_lam_range[-1].to_astropy())
            func = interpolate.interp1d(
                _lam_range.to("Angstrom").value,
                self.extmodel(_lam_range.to_astropy()),
                kind=interp,
                bounds_error=False,
                fill_value=(lower, upper),
            )
            out = func(_lam.to("Angstrom").value)
        else:
            out = self.extmodel(lam.to_astropy())

        return out


@accepts(lam=angstrom)
def Li08(lam, UV_slope, OPT_NIR_slope, FUV_slope, bump, model):
    """Drude-like parametric expression for the attenuation curve from Li+08.

    Args:
        lam (np.ndarray of float):
            The wavelengths (AA units) at which to calculate transmission.
        UV_slope (float):
            Dimensionless parameter describing the UV-FUV slope
        OPT_NIR_slope (float):
            Dimensionless parameter describing the optical/NIR slope
        FUV_slope (float):
            Dimensionless parameter describing the FUV slope
        bump (float):
            Dimensionless parameter describing the UV bump
            strength (0< bump <1)
        model (str):
            Via this parameter one can choose one of the templates for
            extinction/attenuation curves from: Calzetti, SMC, MW (R_V=3.1),
            and LMC

    Returns:
            np.ndarray of float/float: tau/tau_v at each input wavelength (lam)
    """
    # Empirical templates (Calzetti, SMC, MW RV=3.1, LMC)
    if model == "Calzetti":
        UV_slope, OPT_NIR_slope, FUV_slope, bump = 44.9, 7.56, 61.2, 0.0
    if model == "SMC":
        UV_slope, OPT_NIR_slope, FUV_slope, bump = 38.7, 3.83, 6.34, 0.0
    if model == "MW":
        UV_slope, OPT_NIR_slope, FUV_slope, bump = 14.4, 6.52, 2.04, 0.0519
    if model == "LMC":
        UV_slope, OPT_NIR_slope, FUV_slope, bump = 4.47, 2.39, -0.988, 0.0221

    # Converting lam from AA to um for ease
    _lam = lam.to("um")

    # Attenuation curve (normalized to Av)
    term1 = UV_slope / (
        (_lam.value / 0.08) ** OPT_NIR_slope
        + (_lam.value / 0.08) ** -OPT_NIR_slope
        + FUV_slope
    )
    term2 = (
        233.0
        * (
            1
            - UV_slope
            / (6.88**OPT_NIR_slope + 0.145**OPT_NIR_slope + FUV_slope)
            - bump / 4.6
        )
    ) / ((_lam.value / 0.046) ** 2.0 + (_lam.value / 0.046) ** -2.0 + 90.0)
    term3 = bump / (
        (_lam.value / 0.2175) ** 2.0 + (_lam.value / 0.2175) ** -2.0 - 1.95
    )

    AlamAV = term1 + term2 + term3

    return AlamAV


class ParametricLi08(AttenuationLaw):
    """Parametric, empirical attenuation curve.

    Implemented in Li+08, Evolution of the parameters up to high-z
    (z=12) studied in: Markov+23a,b

    Attributes:
        UV_slope (float):
            Dimensionless parameter describing the UV-FUV slope (0, 50)
        OPT_NIR_slope (float):
            Dimensionless parameter describing the optical/NIR slope (0, 10)
        FUV_slope (float):
            Dimensionless parameter describing the FUV slope (-1, 75)
        bump (float):
            Dimensionless parameter describing the UV bump
            strength (-0.005< bump <0.06)
        model (str):
            Fixing attenuation/extinction curve to one of the known
            templates: MW, SMC, LMC, Calzetti

    """

    def __init__(
        self,
        UV_slope=44.9,
        OPT_NIR_slope=7.56,
        FUV_slope=61.2,
        bump=0.0,
        model=None,
    ):
        """Initialise the dust curve.

        Args:
            UV_slope (float):
                Dimensionless parameter describing the UV-FUV slope (0, 50)
            OPT_NIR_slope (float):
                Dimensionless parameter describing the optical/NIR
                slope (0, 10)
            FUV_slope (float):
                Dimensionless parameter describing the FUV slope (-1, 75)
            bump (float):
                Dimensionless parameter describing the UV bump
                strength (-0.005< bump <0.06)
            model (str):
                Fixing attenuation/extinction curve to one of the known
                templates: MW, SMC, LMC, Calzetti. A template replaces
                the slope and bump parameters above. Default is None, which
                uses the parameters as given (their defaults are the
                Calzetti template).
        """
        description = (
            "Parametric attenuation curve; with option"
            "for multiple slopes (UV_slope,OPT_NIR_slope,FUV_slope) and "
            "varying UV-bump strength (bump)."
            "Introduced in Li+08, see Markov+23,24 for application to "
            "a high-z dataset."
            "Empirical extinction/attenuation curves (MW, SMC, LMC, "
            "Calzetti) can be selected."
        )

        required_params = (
            "tau_v",
            "UV_slope",
            "OPT_NIR_slope",
            "FUV_slope",
            "bump",
        )

        AttenuationLaw.__init__(self, description, required_params)

        # Define the parameters of the model.
        self.UV_slope = UV_slope
        self.OPT_NIR_slope = OPT_NIR_slope
        self.FUV_slope = FUV_slope
        self.bump = bump

        # Get the correct model string
        if model == "MW":
            self.model = "MW"
        elif model == "LMC":
            self.model = "LMC"
        elif model == "SMC":
            self.model = "SMC"
        elif model == "Calzetti":
            self.model = "Calzetti"
        else:
            self.model = "Custom"

        self._check_required_params()

    def __repr__(self):
        """Return a string representation of the ParametricLi08 object."""
        return f"ParametricLi08(model={self.model})"

    @accepts(lam=angstrom)
    def get_tau(self, lam):
        """Calculate V-band normalised optical depth.

        (Uses the Li_08 function defined above.)

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).

        Returns:
            float/array-like, float: The V-band normalised optical depth.
        """
        return Li08(
            lam=lam,
            UV_slope=self.UV_slope,
            OPT_NIR_slope=self.OPT_NIR_slope,
            FUV_slope=self.FUV_slope,
            bump=self.bump,
            model=self.model,
        )

    @accepts(lam=angstrom)
    def get_tau_at_lam(self, lam):
        """Calculate optical depth at a wavelength.

        (Uses the Li_08 function defined above.)

        Args:
            lam (float/array-like, float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).

        Returns:
            float/array-like, float
                The optical depth.
        """
        raise exceptions.UnimplementedFunctionality(
            "ParametricLi08 form is fit to the normalised Alam/Av values"
            "for the different models, so does not make sense to have this"
            "function. Use other attenuation curve models to get tau_v or Av"
        )


# Small-grain fractions for each dust mixture used in the
# SommovigoBartlett2026 galaxy-property prediction pipeline.
_SB26_DUST_FRACTIONS = {
    "MW": 0.5968,
    "SMC": 0.7193,
    "stellar": 0.3064,
}


@accepts(lam=angstrom)
def sb26_tau(lam, B_0, B_1s, B_2s, B_3):
    """Compute V-band normalised optical depth for Sommovigo & Bartlett 2026.

    Four-parameter attenuation curve model calibrated on TNG50/TNG100
    radiative transfer simulations (SKIRT) across MW, SMC, and stellar
    dust models. The model consists of three additive components:
    a UV bump at ~2175 AA, a UV slope with exponential decay
    toward the optical, and a curvature term controlling far-UV and
    optical/IR behaviour.

    At the V-band wavelength (5542 AA), the curve evaluates to unity
    by construction.

    References:
        Sommovigo, Bartlett et al. 2026 (https://arxiv.org/abs/2606.10027)

    Args:
        lam (np.ndarray of float):
            The wavelengths (AA units) at which to calculate the
            normalised optical depth.
        B_0 (float):
            UV bump amplitude. Typical range (0, 2.5); strongly
            dust-model dependent: ~1.2 for MW, ~0 for SMC/stellar.
        B_1s (float):
            Linear slope term, scaled by 1e-3. Typical range
            (-0.15, 0.10).
        B_2s (float):
            Slope modulation term, scaled by 1e-3. Typical range
            (-2.5, 1.1).
        B_3 (float):
            Exponential/curvature parameter. Typical range
            (0.8, 5.1).

    Returns:
        np.ndarray of float:
            V-band normalised optical depth (A_lambda / A_V).
    """
    # Convert wavelength to microns and normalise to V-band
    x = lam.to("um").value / 0.5542

    # Unscale the slope parameters
    B_1 = 1e3 * B_1s
    B_2 = 1e3 * B_2s

    # Fixed constants from the model calibration
    c0, c1, c2, c3, c4 = 0.4002, 285.6, 0.2092, 9.223, 1.016

    return (
        B_0 * (np.exp(-c1 * (x - c0) ** 2) - np.exp(-c1 * (1.0 - c0) ** 2))
        + (B_1 + B_2 * (x - c2)) * (x - c2) * (np.exp(-c3 * x) - np.exp(-c3))
        + np.exp(B_3 * (np.tanh(c4) - np.tanh(c4 * x)))
    )


class SommovigoBartlett2026(AttenuationLaw):
    """Four-parameter attenuation curve from Sommovigo & Bartlett 2026.

    Attenuation curve model calibrated on TNG50/TNG100 SKIRT radiative
    transfer simulations (snapnum93, z=0.07) across three dust grain models:

    - **MW**: Weingartner & Draine 2001 (WD01), Milky Way (R_V=3.1)
    - **SMC**: Weingartner & Draine 2001 (WD01), SMC Bar
    - **stellar**: Hirashita & Aoyama 2019, log-normal grain size
      distribution (a0=0.1 um, sigma=0.47)

    The model consists of three additive components: a UV bump term,
    a UV slope with exponential decay, and a curvature/far-UV term.

    The curve parameters can be predicted from galaxy physical
    properties using the companion function
    ``SommovigoBartlett2026.predict``.

    References:
        Sommovigo, Bartlett et al. 2026 (https://arxiv.org/abs/2606.10027)
        Weingartner & Draine 2001, ApJ, 548, 296
        Hirashita & Aoyama 2019, MNRAS, 491, 3844

    Attributes:
        B_0 (float):
            UV bump amplitude. Typical range (0, 2.5); strongly
            dust-model dependent: ~1.2 for MW, ~0 for SMC/stellar.
        B_1s (float):
            Linear slope term, scaled by 1e-3. Typical range
            (-0.15, 0.10).
        B_2s (float):
            Slope modulation term, scaled by 1e-3. Typical range
            (-2.5, 1.1).
        B_3 (float):
            Exponential/curvature parameter. Typical range
            (0.8, 5.1).
    """

    def __init__(
        self,
        B_0="B_0",
        B_1s="B_1s",
        B_2s="B_2s",
        B_3="B_3",
    ):
        """Initialise the dust curve.

        Each parameter is set to a string by default to signal that the
        parameter should be extracted from an emitter (e.g., stars.B_0). This
        enables the extraction of different parameters for different galaxies
        when calling get_spectra. Fixed value defaults are detailed below.

        To populate the parameters on a galaxy call
        get_dust_curve_params_sommovigobartlett2026 on the galaxy object. This
        will populate the parameters on the galaxy using the predict method
        below and storing them on the galaxy's stars object. Then, when
        calling get_spectra, the parameters will be extracted from each stars
        object giving a unique attenuation curve for each galaxy.

        Alternatively, the predict method can be called with arbitrary input
        properties to generate a single attenuation curve with fixed
        parameters.

        Args:
            B_0 (float):
                UV bump amplitude. Typical range (0, 2.5); strongly
                dust-model dependent: ~1.2 for MW, ~0 for SMC/stellar. The
                default string states that B_0 should be extracted
                from an emitter, e.g. stars.B_0. For a fixed default value
                use B_0=0.025.
            B_1s (float):
                Linear slope term, scaled by 1e-3. The internal
                parameter B_1 = 1e3 * B_1s. Typical range
                (-0.15, 0.10). The default string states that B_1s should be
                extracted from an emitter, e.g. stars.B_1s. For a fixed default
                value use B_1s=-0.025.
            B_2s (float):
                Slope modulation term, scaled by 1e-3. The internal
                parameter B_2 = 1e3 * B_2s. Typical range
                (-2.5, 1.1). The default string states that B_2s should be
                extracted from an emitter, e.g. stars.B_2s. For a fixed default
                value use B_2s=-0.045.
            B_3 (float):
                Exponential/curvature parameter. Typical range
                (0.8, 5.1). The default string states that B_3 should be
                extracted from an emitter, e.g. stars.B_3. For a fixed default
                value use B_3=3.07.
        """
        description = (
            "Four-parameter attenuation curve calibrated on "
            "TNG50/TNG100 SKIRT radiative transfer simulations. "
            "Introduced in Sommovigo & Bartlett 2026."
        )

        required_params = ("tau_v", "B_0", "B_1s", "B_2s", "B_3")

        AttenuationLaw.__init__(self, description, required_params)

        self.B_0 = B_0
        self.B_1s = B_1s
        self.B_2s = B_2s
        self.B_3 = B_3

        self._check_required_params()

    def __repr__(self):
        """Return a string representation."""
        parts = [
            f"B_0={self.B_0}",
            f"B_1s={self.B_1s}",
            f"B_2s={self.B_2s}",
            f"B_3={self.B_3}",
        ]
        return f"SommovigoBartlett2026({', '.join(parts)})"

    @accepts(lam=angstrom)
    def get_tau(self, lam):
        """Calculate V-band normalised optical depth.

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which
                to calculate optical depths (in AA, global unit).

        Returns:
            float/np.ndarray of float:
                The V-band normalised optical depth (A_lambda / A_V).
        """
        return sb26_tau(
            lam=lam,
            B_0=self.B_0,
            B_1s=self.B_1s,
            B_2s=self.B_2s,
            B_3=self.B_3,
        )

    @accepts(lam=angstrom)
    def get_tau_at_lam(self, lam):
        """Calculate optical depth at a wavelength.

        Since the SB26 parametrisation is normalised to A_V by
        construction (A_lam/A_V = 1 at 5542 AA), this is identical
        to get_tau.

        Args:
            lam (float/np.ndarray of float):
                An array of wavelengths or a single wavelength at which
                to calculate optical depths (in AA, global unit).

        Returns:
            float/np.ndarray of float:
                The optical depth.
        """
        return self.get_tau(lam)

    @classmethod
    @accepts(
        sigma_sfr=Msun / yr / kpc**2,
        inclination=degree,
        ssfr=Gyr**-1,
    )
    def predict(
        cls,
        sigma_sfr,
        inclination,
        z_gas,
        log10_mstar,
        ssfr,
        dust_model="MW",
        add_noise=False,
    ):
        """Predict attenuation curve parameters from galaxy properties.

        Sequential prediction pipeline mapping galaxy physical properties
        to the SommovigoBartlett2026 attenuation curve parameters. The
        prediction chain is:

            A_V -> B_1s -> B_3 -> B_0 -> B_2s

        Each parameter depends on galaxy properties and/or previously
        predicted curve parameters. Calibrated on TNG50/TNG100 SKIRT
        radiative transfer simulations.

        References:
            Sommovigo, Bartlett et al. 2026
            (https://arxiv.org/abs/2606.10027)

        Args:
            sigma_sfr (unyt_quantity/unyt_array):
                Star formation rate surface density
                [Msun yr^-1 kpc^-2].
            inclination (unyt_quantity/unyt_array):
                Galaxy inclination angle [degrees].
            z_gas (float/np.ndarray of float):
                Gas-phase metallicity as absolute mass fraction
                (e.g. Zsun = 0.0142, Asplund et al. 2009).
            log10_mstar (float/np.ndarray of float):
                Log10 stellar mass [log10(Msun)].
            ssfr (unyt_quantity/unyt_array):
                Specific star formation rate [Gyr^-1].
            dust_model (str):
                Dust mixture model. One of 'MW', 'SMC', or
                'stellar'. Selects the small-grain fraction and
                the B_0 prediction formula.
            add_noise (bool):
                If True, add Gaussian scatter matching the intrinsic
                dispersion of the calibration sample. Default is
                False.

        Returns:
            dict:
                Dictionary with keys 'A_V', 'B_0', 'B_1s', 'B_2s',
                'B_3', and 'tau_v' (= A_V / 1.086).

        Examples:
            Get predicted parameters for a single galaxy::

                params = SommovigoBartlett2026.predict(
                    sigma_sfr=0.01 * Msun / yr / kpc**2,
                    inclination=60.0 * degree,
                    z_gas=0.02, log10_mstar=10.5,
                    ssfr=0.5 / Gyr, dust_model='MW',
                )
                curve = SommovigoBartlett2026(
                    B_0=params['B_0'],
                    B_1s=params['B_1s'],
                    B_2s=params['B_2s'],
                    B_3=params['B_3'],
                )
                transmission = curve.get_transmission(
                    params['tau_v'], lam,
                )
        """
        if dust_model not in _SB26_DUST_FRACTIONS:
            raise exceptions.InconsistentArguments(
                f"dust_model must be one of "
                f"{list(_SB26_DUST_FRACTIONS)}, "
                f"got '{dust_model}'."
            )

        f = _SB26_DUST_FRACTIONS[dust_model]

        # Check if all inputs are scalar before promotion
        scalar_input = all(
            np.ndim(x) == 0
            for x in (
                sigma_sfr,
                inclination,
                z_gas,
                log10_mstar,
                ssfr,
            )
        )

        # Promote all inputs to at least 1D arrays for broadcasting
        sigma_sfr = np.atleast_1d(np.asarray(sigma_sfr, dtype=float))
        inclination = np.atleast_1d(np.asarray(inclination, dtype=float))
        z_gas = np.atleast_1d(np.asarray(z_gas, dtype=float))
        log10_mstar = np.atleast_1d(np.asarray(log10_mstar, dtype=float))
        ssfr = np.atleast_1d(np.asarray(ssfr, dtype=float))

        # Broadcast all inputs to a common shape
        (
            sigma_sfr,
            inclination,
            z_gas,
            log10_mstar,
            ssfr,
        ) = np.broadcast_arrays(
            sigma_sfr, inclination, z_gas, log10_mstar, ssfr
        )

        # Check for negative values in sigma_sfr, which is physically invalid
        if np.any(sigma_sfr < 0):
            raise exceptions.InconsistentArguments(
                "sigma_sfr must be non-negative."
            )

        # Compute the sine of the inclination angle in radians
        sin_i = np.sin(inclination * np.pi / 180.0)

        # Floor small values to avoid log10(0) and 0**negative
        sin_i = np.clip(sin_i, 1e-10, None)
        sigma_sfr = np.clip(sigma_sfr, 1e-10, None)

        def _noise(sigma, shape):
            """Helper function to add Gaussian noise if requested."""
            if add_noise:
                return np.random.normal(0, sigma, size=shape)
            return 0.0

        # Step 1: Predict A_V
        c = [
            0.428,
            0.00967,
            0.953,
            0.00383,
            1.51,
            1.68,
            800.0,
            4.75,
        ]
        log10_av = (
            c[0]
            - c[1] / np.log10(c[2] * sin_i)
            - c[3] / np.log10(c[4] * f)
            - c[5] * (c[6] * sigma_sfr) ** (-c[7] * z_gas)
            + _noise(0.221, sigma_sfr.shape)
        )
        log10_av = np.clip(log10_av, -5.0, 2.0)
        A_V = 10.0**log10_av

        # Step 2: Predict B_1s
        c = [0.0324, 25.5, 2.36, 0.00411, 1.95]
        B_1s = c[0] / A_V * (
            (c[1] * z_gas) ** (c[2] * sin_i)
            - c[3] * log10_mstar / np.log10(c[4] * f)
        ) + _noise(0.058, A_V.shape)
        B_1s = np.clip(B_1s, -1.0, 1.0)

        # Step 3: Predict B_3
        c = [
            2.1,
            0.83,
            51.1,
            21.2,
            9.7,
            3.52,
            0.0417,
            0.17,
        ]
        B_3 = (
            -c[0]
            - c[1] * sin_i
            + c[2] * z_gas * (c[3] * A_V) ** (-c[4] * ssfr)
            + c[5] * (c[6] * A_V) ** (-c[7] * f)
            + _noise(0.728, A_V.shape)
        )
        B_3 = np.clip(B_3, 0.03, 10.0)

        # Step 4: Predict B_0 (dust-mixture-dependent formula)
        if dust_model == "MW":
            c = [
                0.662,
                0.224,
                0.327,
                13.8,
                1.53,
                23.7,
                0.112,
            ]
            log10_b0 = (
                c[0] * B_1s
                + c[1] * B_3
                - c[2]
                / B_3
                * (c[3] * B_1s + c[4] * B_3 + (c[5] * A_V) ** (c[6] * B_3))
                + _noise(0.072, A_V.shape)
            )
        else:
            c = [
                0.0413,
                5.79,
                10.2,
                3.78,
                5.13,
                7.2,
                0.379,
                0.127,
                2.91,
            ]
            log10_b0 = (
                c[0]
                * B_3
                * (
                    c[1] * A_V
                    + (c[2] * A_V) ** (c[3] * B_1s)
                    - c[4] * np.log10(c[5] * B_3)
                    + (c[6] * f) ** (-c[7] * B_3)
                )
                - c[8]
                + _noise(0.216, A_V.shape)
            )
        log10_b0 = np.clip(log10_b0, -5.0, 2.0)
        B_0 = 10.0**log10_b0

        # Step 5: Predict B_2s
        c = [
            0.264,
            0.129,
            0.00351,
            0.776,
            1.29,
            5.93,
            179.0,
        ]
        B_2s = (
            c[0] * B_0
            + c[1]
            - f
            * (
                c[2] * B_0 ** (-c[3])
                + c[4] * B_1s * (c[5] * B_1s + np.log10(c[6] * B_0))
            )
            + _noise(0.381, A_V.shape)
        )
        B_2s = np.clip(B_2s, -5.0, 5.0)

        # Squeeze scalar inputs back to scalars
        if scalar_input:
            A_V = A_V.item()
            B_0 = B_0.item()
            B_1s = B_1s.item()
            B_2s = B_2s.item()
            B_3 = B_3.item()

        return {
            "A_V": A_V,
            "tau_v": A_V / 1.086,
            "B_0": B_0,
            "B_1s": B_1s,
            "B_2s": B_2s,
            "B_3": B_3,
        }


class DraineLiGrainCurves(AttenuationLaw):
    """Draine and Li grain-size resolved dust attenuation.

    The optical depth along a line of sight is the sum over grain
    populations of each population's mass opacity times its dust mass
    column,

        tau(lam) = sum_pops kappa_pop(lam; size params) * Sigma_dust,pop.

    The mass opacities kappa (cm^2 per g of dust) are read from grids made
    with syncretize's 'dust/create_dustextcurve_draine_li.py', which compute
    them from Draine's optical tables on a grid of grain-size distribution
    parameters. Each grid holds the materials of one family (silicate and
    graphite, or ionised and neutral PAHs) and one size-distribution shape,
    with axes (grain_size, grain_size_sigma) for a lognormal (the
    mass-median radius and the width in ln a) or (grain_size_min,
    grain_size_max) for a power law (the radius cut-offs).

    The grid is loaded by the user and passed in; loading it with
    Grid(..., spectra_group="attenuation_curves") instead of the default
    "extinction_curves" gives attenuation (Q_abs + (1 - g) Q_sca) rather
    than extinction (Q_ext) opacities.

    A grain population is a named set of grains of one material with its
    own size distribution and dust mass column. The populations of one curve
    come from its grid; to combine grids (e.g. MRN and lognormal, or silicate,
    graphite, and PAHs) the extinction/attenuation can be chained, since
    the optical depth is additive.

    Every population needs its dust mass column, sigmalos_{material}_{name}
    (mass per area). Its size-distribution parameters are either fixed on
    the curve, or given as a string naming the attribute to read them from
    (e.g. on the emitter), in which case they can differ between particles.
    Like any attenuation law parameter, columns and strings are looked up on
    the emission model, the emission, the emitter and finally the curve.

    Attributes:
        grid (Grid):
            The grid to read the dust opacities from.
        populations (dict):
            The populations of each material, as passed in.
        curve_type (str):
            The grid group the opacities were read from,
            "extinction_curves" or "attenuation_curves".
    """

    # The most wavelength sets, besides the one given at initialisation,
    # whose resampled opacities are kept
    _LAM_CACHE_SIZE = 8

    # Guards the wavelength caches, which can be shared between threads (e.g.
    # the Pipeline's galaxy threads share an emission model). This lives on
    # the class, rather than each instance, so instances can still be copied
    # and pickled.
    _lam_cache_lock = threading.Lock()

    @timed("DraineLiGrainCurves.__init__")
    def __init__(
        self,
        grid: Grid,
        populations: Dict,
        lam: unyt_array = None,
    ):
        """Initialise the Draine and Li grain-size resolved curves.

        Args:
            grid (Grid):
                The grid to read the dust opacities from. The curve uses
                the grid's wavelengths and opacities as they are at
                initialisation; later in-place changes to the grid (e.g.
                reduce_rest_frame_range(..., inplace=True)) do not affect
                it.
            populations (dict):
                The grain populations of each material in the grid. Each
                material maps to a dict with "names", a list of population
                names, and one entry per axis of the grid. An axis entry is
                a single value used by every population or a list with one
                value per population. A value is a number (in the axis
                units, micron for radii, if it has none) or a string naming
                the attribute holding a per-particle value, e.g.
                {"silicate": {"names": ["small", "large"],
                    "grain_size": [0.01, 0.1],
                    "grain_size_sigma": [0.75, "silicate_sigma"]}}
                for a lognormal size distribution grid with axes
                (grain_size, grain_size_sigma).
            lam (unyt_array, optional):
                Wavelengths to resample the grids to once at initialisation,
                speeding up later calls at these wavelengths.
        """
        if not isinstance(grid, Grid):
            raise exceptions.InconsistentArguments(
                "grid must be a synthesizer Grid holding Draine and Li mass "
                f"opacities, not {type(grid).__name__}."
            )
        units = grid._model_metadata.get("opacity_units")
        if units != "cm**2/g":
            raise exceptions.InconsistentArguments(
                f"{grid.grid_name} is not a mass-opacity grid (Model "
                f"attribute opacity_units is {units!r}, expected "
                "'cm**2/g'). Remake it with syncretize's "
                "dust/create_dustextcurve_draine_li.py."
            )
        # Snapshot the grid, so in-place changes to the user's grid cannot
        # desynchronise the curve from its wavelength cache. Those changes
        # rebind arrays and add, remove or replace entries of the grid's
        # lists and dicts (spectra, axes and their metadata, e.g. collapse
        # pops axes) rather than writing into arrays, so the containers are
        # copied and the arrays are shared: no opacity data is copied.
        self.grid = copy.copy(grid)
        for name, value in vars(grid).items():
            if isinstance(value, (list, dict)):
                setattr(self.grid, name, copy.copy(value))
        self.populations = populations
        # Default is extinction curves, overriden at the grid level
        self.curve_type = grid._spectra_group or "extinction_curves"

        self._populations = self._parse_populations(populations)

        # The required parameters: every population's dust column, then
        # every distinct string naming a per-particle size parameter
        required_params = [pop["column"] for pop in self._populations]
        for pop in self._populations:
            for value in pop["values"].values():
                if isinstance(value, str) and value not in required_params:
                    required_params.append(value)
        self._param_names = tuple(required_params)

        description = (
            "DraineLiGrainCurves: Draine and Li dust attenuation from the "
            "mass opacities of grain populations with given size "
            f"distributions ({self.curve_type} of {grid.grid_name})."
        )
        AttenuationLaw.__init__(
            self,
            description=description,
            required_params=required_params,
            require_tau_v=False,
        )
        self._check_param_names()

        # Check the fixed populations once, on the grid's own wavelengths
        for pop in self._populations:
            if pop["fixed"]:
                values = {
                    axis: np.array([value])
                    for axis, value in pop["values"].items()
                }
                self._interpolate_opacities(
                    grid, pop, values, np.ones(1, dtype=bool)
                )

        # The resampled grid and the fixed populations' opacities, keyed by
        # wavelengths. This is a least recently used cache holding up to
        # _LAM_CACHE_SIZE entries, plus the entry for lam (if given), which
        # is never evicted
        self._lam_cache = OrderedDict()
        self._pinned_lam_key = None
        if lam is not None:
            self.lam = lam.to("Angstrom")
            self._get_opacities_at_lam(self.lam)
            self._pinned_lam_key = self._lam_key(self.lam)

    def __repr__(self):
        """Return a string representation of the DraineLiGrainCurves object."""
        names = [pop["column"] for pop in self._populations]
        return (
            f"DraineLiGrainCurves(grid={self.grid.grid_name}, "
            f"curve_type={self.curve_type}, populations={names})"
        )

    @staticmethod
    def _as_values(value, units):
        """Strip units (converting to units) and return a 1D float array."""
        if isinstance(value, (unyt_array, unyt_quantity)):
            if units in (None, "", "None"):
                units = "dimensionless"
            value = value.to(units)
            value = value.d if value.ndim == 0 else value.ndview
        return np.atleast_1d(np.asarray(value, dtype=float))

    @timed("DraineLiGrainCurves._parse_populations")
    def _parse_populations(self, populations: Dict):
        """Check the populations and convert fixed values to grid units.

        Args:
            populations (dict):
                The populations of each material in the grid, as passed in.

        Returns:
            list:
                A list of dicts, one per population, with keys:
                - "material": the material name (str)
                - "name": the population name (str)
                - "column": the dust column name (str)
                - "values": a dict mapping each axis to its value (float
                or str)
                - "fixed": True if all values are fixed numbers,
                False if any are strings naming attributes.
        """
        if not isinstance(populations, dict) or not populations:
            raise exceptions.MissingArgument(
                "Provide `populations`, mapping each material to its "
                "population names and size parameters, e.g. "
                "{'silicate': {'names': ['small'], "
                + ", ".join(f"'{axis}': ..." for axis in self.grid.axes)
                + "}}."
            )
        axes = list(self.grid.axes)
        parsed = []
        for material, spec in populations.items():
            where = f"populations[{material!r}]"
            if material not in self.grid.available_spectra_emissions:
                raise exceptions.InconsistentArguments(
                    f"{self.grid.grid_name} has no {material} curves; "
                    f"it holds {self.grid.available_spectra_emissions}."
                )
            if not isinstance(spec, dict):
                raise exceptions.InconsistentArguments(
                    f"{where} must be a dict with 'names' and the axes "
                    f"{axes}, not {spec!r}."
                )

            names = spec.get("names")
            if not isinstance(names, (list, tuple)) or not names:
                raise exceptions.InconsistentArguments(
                    f"{where}['names'] must be a non-empty list of "
                    f"population names, not {names!r}."
                )
            for name in names:
                if not isinstance(name, str) or not name.isidentifier():
                    raise exceptions.InconsistentArguments(
                        f"Population name {name!r} of {material} must be a "
                        "string that is a valid Python identifier."
                    )
            if len(set(names)) != len(names):
                raise exceptions.InconsistentArguments(
                    f"{where}['names'] has repeated names: {list(names)}"
                )

            given = set(spec) - {"names"}
            if given != set(axes):
                missing = [axis for axis in axes if axis not in given]
                extra = sorted(given - set(axes))
                raise exceptions.InconsistentArguments(
                    f"{where} must give the axes {axes} of "
                    f"{self.grid.grid_name}"
                    + (f"; missing {missing}" if missing else "")
                    + (f"; unknown {extra}" if extra else "")
                    + "."
                )

            # One value per population for every axis
            columns = {}
            for axis in axes:
                columns[axis] = self._axis_entries(
                    spec[axis], len(names), f"{where}[{axis!r}]", axis
                )

            for i, name in enumerate(names):
                values = {axis: columns[axis][i] for axis in axes}
                parsed.append(
                    {
                        "material": material,
                        "name": name,
                        "column": f"sigmalos_{material}_{name}",
                        "values": values,
                        "fixed": not any(
                            isinstance(v, str) for v in values.values()
                        ),
                    }
                )
        return parsed

    @timed("DraineLiGrainCurves._axis_entries")
    def _axis_entries(
        self,
        entry: Union[float, str, list, tuple, np.ndarray],
        npops: int,
        where: str,
        axis: str,
    ):
        """Expand an axis entry to one value (float or str) per population.

        Numbers are converted to the axis units of the grid and
        checked to be usable.

        Args:
            entry (float, str, list, tuple, np.ndarray):
                The axis entry to expand.
            npops (int):
                The number of populations to expand to.
            where (str):
                A string describing the location of the entry for error
                messages.
            axis (str):
                The name of the axis for error messages and unit conversion.

        Returns:
            list:
                A list of length npops with one value (float or str) per
                population.
        """
        units = self.grid._axes_units[axis]
        if isinstance(entry, unyt_array) and entry.ndim > 0:
            entry = list(self._as_values(entry, units))
        if isinstance(entry, (list, tuple)) or (
            isinstance(entry, np.ndarray) and entry.ndim > 0
        ):
            entries = list(entry)
            if len(entries) != npops:
                raise exceptions.InconsistentArguments(
                    f"{where} has {len(entries)} values for {npops} "
                    "populations; give one value per population or a "
                    "single value for all."
                )
        else:
            entries = [entry] * npops

        log_axis = axis not in self.grid._extract_axes
        out = []
        for value in entries:
            if isinstance(value, str):
                if not value.isidentifier():
                    raise exceptions.InconsistentArguments(
                        f"{where}: {value!r} must be a valid attribute name."
                    )
                out.append(value)
                continue
            try:
                if value is None or isinstance(value, bool):
                    raise TypeError
                value = float(self._as_values(value, units)[0])
            except (TypeError, ValueError):
                raise exceptions.InconsistentArguments(
                    f"{where}: {value!r} must be a number or a string "
                    "naming the attribute holding it."
                )
            if not np.isfinite(value) or (log_axis and value <= 0):
                raise exceptions.InconsistentArguments(
                    f"{where}: {value!r} must be finite"
                    + (" and positive." if log_axis else ".")
                )
            out.append(value)
        return out

    @timed("DraineLiGrainCurves._check_param_names")
    def _check_param_names(self):
        """Check the column and string names can be set on the curve.

        They are set as attributes on a copy of the curve when it is
        applied, so they must not shadow its own attributes.
        """
        columns = {pop["column"] for pop in self._populations}
        reserved = set(dir(self)) | set(vars(self)) | {"lam", "_lam_cache"}
        for name in self._param_names:
            if name in reserved:
                raise exceptions.InconsistentArguments(
                    f"{name!r} is an attribute of DraineLiGrainCurves; "
                    "choose another name."
                )
            if name not in columns and name.startswith("sigmalos_"):
                raise exceptions.InconsistentArguments(
                    f"{name!r} looks like a dust column; strings naming "
                    "size parameters must not start with 'sigmalos_'."
                )

    @timed("DraineLiGrainCurves._get_opacities_at_lam")
    def _get_opacities_at_lam(self, lam: unyt_array):
        """Get the grid and the fixed populations' opacities at lam.

        The opacities are interpolated linearly in wavelength (an opacity is
        not a flux density, so it is not rebinned). Outside the wavelength
        range of the grid the opacity is taken to be zero, with a warning.

        Args:
            lam (unyt_array):
                The target wavelengths (Angstrom).

        Returns:
            tuple:
                The grid at lam (a shallow copy with its own opacities; the
                user's grid is left alone) and a dict mapping the index of
                each fixed population to its opacity at lam, shape (nlam,).
        """
        lam_arr = np.atleast_1d(np.asarray(lam.ndview, dtype=float))
        key = self._lam_key(lam)
        with self._lam_cache_lock:
            if key in self._lam_cache:
                self._lam_cache.move_to_end(key)
                return self._lam_cache[key]

        grid_lam = np.asarray(self.grid.lam.to("Angstrom").ndview, float)
        outside = (lam_arr < grid_lam[0]) | (lam_arr > grid_lam[-1])
        if np.any(outside):
            warn(
                f"{np.sum(outside)} of the {lam_arr.size} wavelengths are "
                f"outside the range of {self.grid.grid_name} "
                f"({grid_lam[0]:g} - {grid_lam[-1]:g} Angstrom); the dust "
                "optical depth is set to zero there."
            )

        grid = copy.copy(self.grid)
        # Interpolate the grid's opacities to the requested wavelengths,
        # here we want to get the shape of the opacity arrays at the requested
        # wavelengths, so we use linear interpolation, not spectres. The
        # resampled opacities keep the grid's precision
        grid.spectra = {
            spectra_id: np.ascontiguousarray(
                interpolate.interp1d(
                    grid_lam,
                    spectra,
                    axis=-1,
                    kind="linear",
                    bounds_error=False,
                    fill_value=0.0,
                )(lam_arr),
                dtype=spectra.dtype,
            )
            for spectra_id, spectra in self.grid.spectra.items()
        }
        grid.lam = unyt_array(lam_arr, angstrom)

        kappa_fixed = {}
        for i, pop in enumerate(self._populations):
            if pop["fixed"]:
                values = {
                    axis: np.array([value])
                    for axis, value in pop["values"].items()
                }
                kappa_fixed[i] = self._interpolate_opacities(
                    grid, pop, values, np.ones(1, dtype=bool), check=False
                )[0]

        # Cache the result (another thread may have beaten us to it, in
        # which case its identical entry is simply replaced)
        with self._lam_cache_lock:
            self._lam_cache[key] = (grid, kappa_fixed)

            # Evict the least recently used entries beyond the cache size,
            # keeping the entry for the lam given at initialisation
            unpinned = [
                k for k in self._lam_cache if k != self._pinned_lam_key
            ]
            for old_key in unpinned[
                : max(0, len(unpinned) - self._LAM_CACHE_SIZE)
            ]:
                del self._lam_cache[old_key]

        return grid, kappa_fixed

    @staticmethod
    def _lam_key(lam: unyt_array):
        """Return the wavelength cache key of lam (Angstrom)."""
        return tuple(np.atleast_1d(np.asarray(lam.ndview, dtype=float)))

    @timed("DraineLiGrainCurves._interpolate_opacities")
    def _interpolate_opacities(
        self,
        grid: Grid,
        pop: Dict,
        values: Dict,
        valid: np.ndarray,
        check: bool = True,
    ):
        """Interpolate a population's opacity at each particle's sizes.

        Args:
            grid (Grid):
                The grid to interpolate (at the wanted wavelengths).
            pop (dict):
                The population.
            values (dict):
                The size parameters of each particle, in grid units, keyed
                by axis.
            valid (np.ndarray of bool):
                The particles to interpolate (the others are zero).
            check (bool):
                Whether to warn about values outside the axes and raise
                for empty grid cells.

        Returns:
            np.ndarray:
                The opacities in cm^2/g, shape (nparticles, nlam).
        """
        nparticles = valid.size
        label = f"{pop['material']} population {pop['name']}"

        # The axes, particle values and weights must match the precision
        # of the opacities (set by the grid's use_precision)
        dtype = grid.spectra[pop["material"]].dtype
        axis_values, part_values = [], []
        for axis, extract in zip(grid.axes, grid._extract_axes):
            vals = values[axis]
            log_axis = extract != axis
            ok = np.isfinite(vals) & ((vals > 0.0) if log_axis else True)
            if np.any(valid & ~ok):
                raise exceptions.InconsistentArguments(
                    f"The {axis} of {label} must be finite"
                    + (" and positive" if log_axis else "")
                    + " wherever its dust column is positive."
                )
            if log_axis:
                with np.errstate(divide="ignore", invalid="ignore"):
                    vals = np.log10(vals)
            axis_values.append(grid._extract_axes_values[extract])
            part_values.append(np.ascontiguousarray(vals, dtype=dtype))

        # Power-law cutoffs must be ordered. This is checked before the
        # interpolation, which would clamp reversed cutoffs outside the
        # axes onto a valid cell
        if "grain_size_min" in values and "grain_size_max" in values:
            units = grid._axes_units
            a_min = np.asarray(values["grain_size_min"], dtype=float)
            a_max = (
                unyt_array(
                    np.asarray(values["grain_size_max"], dtype=float),
                    Unit(units["grain_size_max"]),
                    bypass_validation=True,
                )
                .to(units["grain_size_min"])
                .ndview
            )
            reversed_cutoffs = valid & ~(a_min < a_max)
            if np.any(reversed_cutoffs):
                i = np.flatnonzero(reversed_cutoffs)[0]
                raise exceptions.InconsistentArguments(
                    f"{np.sum(reversed_cutoffs)} particle(s) of {label} have "
                    "grain_size_min >= grain_size_max, e.g. "
                    f"grain_size_min={a_min[i]:g}, "
                    f"grain_size_max={a_max[i]:g} "
                    f"{units['grain_size_min']}; grain_size_min must be "
                    "below grain_size_max wherever the dust column is "
                    "positive."
                )

        if check:
            # Values outside the axes are clamped to the axis edges by the
            # interpolation
            inside = np.ones(nparticles, dtype=bool)
            for axis_vals, vals in zip(axis_values, part_values):
                inside &= (vals >= axis_vals.min()) & (vals <= axis_vals.max())
            frac_outside = np.sum(valid & ~inside) / max(np.sum(valid), 1)
            if frac_outside > 0.0 and pop["fixed"]:
                given = ", ".join(
                    f"{axis}={val:g}" for axis, val in pop["values"].items()
                )
                warn(
                    f"The size parameters of {label} ({given}) are outside "
                    f"the axes of {grid.grid_name}; they are clamped to the "
                    "axis edges."
                )
            elif frac_outside > 0.0:
                warn(
                    f"{frac_outside * 100:.2f}% of the particles have "
                    f"{label} size parameters outside the axes of "
                    f"{grid.grid_name}; they are clamped to the axis edges."
                )

        kappa = compute_particle_seds(
            grid.spectra[pop["material"]],
            tuple(axis_values),
            tuple(part_values),
            np.ones(nparticles, dtype=dtype),
            np.array(grid.shape, dtype=np.int32),
            len(axis_values),
            nparticles,
            grid.nlam,
            "cic",
            1,
            valid,
            None,
            False,
            dtype,
            tuple(grid._extract_axes),
        )

        if check:
            # Cells with no valid size distribution (e.g. grain_size_min >=
            # grain_size_max in a power-law grid) are NaN in the grid
            bad = valid & ~np.all(np.isfinite(kappa), axis=1)
            if np.any(bad):
                i = np.flatnonzero(bad)[0]
                example = ", ".join(
                    f"{axis}={values[axis][i]:g}" for axis in grid.axes
                )
                raise exceptions.InconsistentArguments(
                    f"{np.sum(bad)} particle(s) of {label} fall next to "
                    f"empty (NaN) cells of {grid.grid_name}, e.g. "
                    f"{example}. Power-law grids have no curve where "
                    "grain_size_min >= grain_size_max."
                )
        return kappa

    @timed("DraineLiGrainCurves._resolve_params")
    def _resolve_params(self, params: Dict):
        """Combine call parameters with values set on the curve.

        The call's parameters are applied to a copy of the curve with
        _with_params, as get_transmission does for parameters found on an
        emission model or emitter, so they take precedence over values
        already set on the curve.

        Args:
            params (dict):
                The parameters passed to the call.

        Returns:
            dict:
                A dict mapping each required parameter name with a value,
                from the call or the curve, to that value.
        """
        # Check the names first, so a misspelt parameter raises rather than
        # being set on the copy and ignored
        unknown = set(params) - set(self._param_names)
        if unknown:
            raise exceptions.InconsistentArguments(
                f"Unknown parameters {sorted(unknown)}; expected some of "
                f"{list(self._param_names)}."
            )
        curve = self._with_params(**params)
        return {
            name: getattr(curve, name)
            for name in self._param_names
            if getattr(curve, name, None) is not None
        }

    @accepts(lam=angstrom)
    @timed("DraineLiGrainCurves.get_tau_at_lam")
    def get_tau_at_lam(self, lam: unyt_array, **params: unyt_array):
        """Calculate optical depth at a wavelength.

        Only the populations with a dust column (given here or set on the
        curve) contribute, so a single population can be evaluated on its
        own. A population with a column also needs the values of any of its
        size parameters given as strings.

        Args:
            lam (unyt_array, float):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).
            **params:
                Dust column density sigmalos_{material}_{name} (mass per
                area with units, e.g. Msun/pc**2) and the size parameters
                named by strings in populations (in the axis units if
                unitless), each a scalar or one value per particle.

        Returns:
            np.ndarray
                The (dimensionless) optical depth at the given wavelengths,
                shape (N_particles, N_lambda) if any parameter is array-like,
                otherwise (N_lambda,).
        """
        params = self._resolve_params(params)
        # Only all-scalar parameters give a single curve; any array, even of
        # length one, keeps the particle dimension
        squeeze = all(np.ndim(value) == 0 for value in params.values())
        active = [
            (i, pop)
            for i, pop in enumerate(self._populations)
            if pop["column"] in params
        ]
        if not active:
            raise exceptions.MissingArgument(
                "Provide the dust column of at least one population, e.g. "
                f"{self._populations[0]['column']}."
            )

        # Dust columns times the kappa-to-tau conversion, so that
        # tau = kappa * column
        columns = {}
        for _, pop in active:
            column = params[pop["column"]]
            if not isinstance(column, (unyt_array, unyt_quantity)):
                raise exceptions.InconsistentArguments(
                    f"Provide units for {pop['column']} (a dust mass column)."
                )
            columns[pop["column"]] = _TAU_PER_KAPPA_SIGMA * np.atleast_1d(
                np.asarray(column.to(Msun / pc**2).ndview, dtype=float)
            )

        # Per-particle size parameters, in grid units. A parameter can be
        # used by several axes, so it is converted to the units of each
        # (keyed by name and units, sharing a conversion where they agree)
        strings = {}
        for _, pop in active:
            for axis, value in pop["values"].items():
                if not isinstance(value, str):
                    continue
                key = (value, self.grid._axes_units[axis])
                if key in strings:
                    continue
                if value not in params:
                    raise exceptions.MissingArgument(
                        f"{pop['column']} was given but not {value}, the "
                        f"{axis} of {pop['material']} population "
                        f"{pop['name']}."
                    )
                strings[key] = self._as_values(params[value], key[1])

        sizes = {v.size for v in (*columns.values(), *strings.values())}
        nparticles = max(sizes)
        if not sizes <= {1, nparticles}:
            raise exceptions.InconsistentArguments(
                "All parameters must be scalars or have one value per "
                f"particle (found sizes {sorted(sizes)})."
            )

        grid, kappa_fixed = self._get_opacities_at_lam(lam)
        tau = np.zeros((nparticles, grid.nlam))
        for i, pop in active:
            column = np.broadcast_to(columns[pop["column"]], (nparticles,))
            valid = np.isfinite(column) & (column > 0.0)
            if not np.any(valid):
                continue
            column = np.where(valid, column, 0.0)

            if pop["fixed"]:
                tau += column[:, np.newaxis] * kappa_fixed[i][np.newaxis, :]
                continue

            values = {
                axis: np.broadcast_to(
                    strings[(value, self.grid._axes_units[axis])]
                    if isinstance(value, str)
                    else value,
                    (nparticles,),
                )
                for axis, value in pop["values"].items()
            }
            kappa = self._interpolate_opacities(grid, pop, values, valid)
            tau += column[:, np.newaxis] * kappa

        if squeeze:
            return tau[0]
        return tau

    @accepts(lam=angstrom)
    def get_tau(
        self,
        lam: unyt_array,
        **params: unyt_array,
    ):
        """Calculate optical depth normalised at V-band at a wavelength.

        Args:
            lam (unyt_array):
                An array of wavelengths or a single wavelength at which to
                calculate optical depths (in AA, global unit).
            **params:
                The dust columns and size parameters, as in get_tau_at_lam.

        Returns:
            np.ndarray
                tau(lam) / tau(V), shaped as in get_tau_at_lam.

        Raises:
            InconsistentArguments:
                If the grid does not cover the V band (5500 Angstrom).
        """
        # The normalisation needs the V band; outside the grid tau(V) would
        # be zero and every curve would come out as zero
        grid_lam = self.grid.lam.to("Angstrom").ndview
        if not grid_lam[0] <= 5500.0 <= grid_lam[-1]:
            raise exceptions.InconsistentArguments(
                f"{self.grid.grid_name} ({grid_lam[0]:g} - "
                f"{grid_lam[-1]:g} Angstrom) does not cover the V band "
                "(5500 Angstrom), so the curve cannot be normalised there. "
                "Use get_tau_at_lam for the unnormalised optical depth."
            )

        tau_lam = self.get_tau_at_lam(lam, **params)
        tau_V = self.get_tau_at_lam(5500 * angstrom, **params)

        # Zero columns give tau_V = 0; clean up the resulting NaNs and Infs
        with np.errstate(invalid="ignore", divide="ignore"):
            out = tau_lam / tau_V
        # 0/0 (no dust) is cleaned to zero below, but dust with no opacity
        # at the V band cannot be normalised
        if np.any(np.isinf(out)):
            raise exceptions.InconsistentArguments(
                f"{self.grid.grid_name} has zero opacity at the V band "
                "(5500 Angstrom) for a population with a positive dust "
                "column, so the curve cannot be normalised there."
            )
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    @accepts(lam=angstrom)
    @timed("DraineLiGrainCurves.get_transmission")
    def get_transmission(
        self,
        tau_v=None,
        lam: Union[np.ndarray, float] = None,
        **dust_curve_kwargs: Dict,
    ):
        """Compute the transmission curve.

        Returns the transmitted flux/luminosity fraction based on an optical
        depth at a range of wavelengths.

        Args:
            tau_v (None):
                Not used: the optical depth follows from the dust columns.
            lam (np.ndarray of float):
                The wavelengths (with units) at which to calculate the
                transmission.
            **dust_curve_kwargs (dict):
                The dust columns and size parameters found on the model or
                emitter.

        Returns:
            np.ndarray of float:
                The transmission at each wavelength.
        """
        if tau_v is not None:
            warn(
                "tau_v has been provided, but `DraineLiGrainCurves` does "
                "not use tau_v. Ignoring tau_v in the calculation."
            )

        # Apply the parameters to a copy, leaving this curve alone for
        # anything else using it, then evaluate with everything it holds
        curve = self._with_params(**dust_curve_kwargs)
        return np.exp(-curve.get_tau_at_lam(lam))
