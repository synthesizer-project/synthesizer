"""A submodule for creating and manipulating star formation histories.

NOTE: This module is imported as SFH in parametric.__init__ enabling the syntax
      shown below.

Example usage:

    from synthesizer.parametric import SFH

    print(SFH.parametrisations)

    sfh = SFH.Constant(...)
    sfh = SFH.Exponential(...)
    sfh = SFH.LogNormal(...)

    sfh.calculate_sfh()

"""

import inspect

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid as cumtrapz
from scipy.special import erf, hyp2f1
from unyt import Gyr, unyt_array, yr

from synthesizer import exceptions
from synthesizer.parametric import dist as _dist
from synthesizer.utils.stats import weighted_mean, weighted_median

# Define a list of the available parametrisations
parametrisations = (
    "Constant",
    "Gaussian",
    "Exponential",
    "TruncatedExponential",
    "DecliningExponential",
    "DelayedExponential",
    "LogNormal",
    "DoublePowerLaw",
    "DenseBasis",
    "Continuity",
    "ContinuityFlex",
    "Dirichlet",
    "ContinuityPSB",
    "CombinedSFH",
    "Stochastic",
)


# The number of log spaced panels the numerical CDF integrates the SFR over
# (spanning 8 decades below the oldest age needed) and the order of the
# Gauss-Legendre quadrature within each panel
NUMERICAL_CDF_PANELS = 1024
NUMERICAL_CDF_ORDER = 8


def _sample_multivariate_normal(cov, rng):
    """Draw a zero-mean multivariate normal sample via Cholesky decomposition.

    Args:
        cov (np.ndarray of float):
            An (N, N) covariance matrix.
        rng (np.random.Generator):
            The random number generator to use.

    Returns:
        np.ndarray of float:
            A length-N sample drawn from N(0, cov).
    """
    n = cov.shape[0]

    # Cholesky factor (lower triangular). A small jitter on the diagonal guards
    # against non-positive-definiteness arising from numerical error.
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        jitter = 1e-10 * np.trace(cov) / n
        chol = np.linalg.cholesky(cov + jitter * np.eye(n))

    return chol @ rng.standard_normal(n)


class Common:
    """The parent class for all SFH parametrisations.

    Attributes:
        name (str):
            The name of this SFH. This is set by the child and encodes
            the type of the SFH. Possible values are defined in
            parametrisations above.
        parameters (dict):
            A dictionary containing the parameters of the model.
    """

    def __init__(self, name, **kwargs):
        """Initialise the parent.

        Args:
            name (str):
                The name of this SFH. This is set by the child and encodes
                the type of the SFH. Possible values are defined in
                parametrisations above.
            **kwargs (dict):
                A dictionary containing the parameters of the model.
        """
        # Set the name string
        self.name = name

        # Store the model parameters (defined as kwargs)
        self.parameters = kwargs

    @classmethod
    def init_from_prior(cls, **kwargs):
        """Initialise the SFH from its prior distribution.

        Expects each parameter either as a single value or a length 2
        list/tuple/np.ndarray defining a uniform prior.

        Args:
            **kwargs (dict):
                Additional keyword arguments to pass to the child class
                initialiser.

        Returns:
            An instance of the child class.
        """
        # inspect the class to find the required arguments
        signature = inspect.signature(cls.__init__)
        init_args = {}
        for param in signature.parameters.values():
            if param.name == "self":
                continue
            if param.name in kwargs:
                if isinstance(kwargs[param.name], (list, tuple)) or (
                    isinstance(kwargs[param.name], np.ndarray)
                    and kwargs[param.name].ndim == 1
                ):
                    # if length 2, assume it's a uniform prior
                    if len(kwargs[param.name]) == 2:
                        init_args[param.name] = np.random.uniform(
                            kwargs[param.name][0], kwargs[param.name][1]
                        )
                        if isinstance(kwargs[param.name], unyt_array):
                            # Convert to unyt quantity if needed
                            init_args[param.name] = (
                                init_args[param.name]
                                * kwargs[param.name].units
                            )
                    else:
                        raise exceptions.InconsistentArguments(
                            f"Prior for parameter '{param.name}' must be "
                            "a length 2 list/tuple defining a uniform prior."
                        )
                else:
                    init_args[param.name] = kwargs[param.name]
            elif param.default != inspect.Parameter.empty:
                init_args[param.name] = param.default
            else:
                raise exceptions.InconsistentArguments(
                    f"Missing required argument '{param.name}' "
                    f"for {cls.__name__} initialisation."
                )

        return cls(**init_args)

    def _sfr(self, age):
        """Prototype for child defined SFR functions."""
        raise exceptions.UnimplementedFunctionality(
            "This should never be called from the parent."
            "How did you get here!?"
        )

    def get_sfr(self, age):
        """Calculate the star formation in each bin.

        Args:
            age (float):
                The age at which to calculate the SFR.

        Returns:
            sfr (float/np.ndarray of float)
                The SFR at the passed age. Either as a single value
                or an array for each age in age.
        """
        # If we have been handed an array we need to loop
        if isinstance(age, (np.ndarray, list, tuple)) or hasattr(age, "ndim"):
            if hasattr(self, "_sfrs"):
                # If the child has defined a vectorised version of _sfr
                return self._sfrs(age)
            else:
                return np.array([self._sfr(a) for a in age])

        return self._sfr(age)

    def _get_breakpoints(self):
        """Get the ages where the SFR changes abruptly.

        These are discontinuities (e.g. truncation ages) or sharp features
        (e.g. a peak). They are used both to resolve the SFR when integrating
        it numerically and as bin edges when binning the SFH, so a bin never
        straddles one.

        Returns:
            np.ndarray of float:
                The breakpoint ages (in years).
        """
        points = [
            getattr(self, name, None)
            for name in ("min_age", "max_age", "peak_age")
        ]
        return np.array(
            [p for p in points if p is not None and np.isfinite(p)],
            dtype=np.float64,
        )

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        This is the integral of the SFR from age 0 to each age, so the mass
        formed between two ages is the difference of their CDFs. Children
        with a closed form override this, the default integrates the SFR
        numerically with Gauss-Legendre quadrature over log spaced panels
        whose edges include every breakpoint (so a discontinuity is never
        inside a panel) and the requested ages themselves.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed (in the SFR's units times years) up to each
                age.
        """
        ages = np.asarray(ages, dtype=np.float64)
        breakpoints = self._get_breakpoints()
        top = max(
            np.max(ages, initial=0.0),
            np.max(breakpoints, initial=0.0),
        )
        if top <= 0.0:
            return np.zeros_like(ages)

        # The log panels start 8 decades below the top, or at the smallest
        # positive breakpoint if that's younger (e.g. a small min_age, where
        # a steep SFR would otherwise sit inside a single panel)
        positive = breakpoints[breakpoints > 0.0]
        bottom = min(
            np.log10(top) - 8, np.log10(np.min(positive, initial=top))
        )

        # Build the panel edges
        edges = np.concatenate(
            (
                [0.0],
                np.logspace(bottom, np.log10(top), NUMERICAL_CDF_PANELS),
                breakpoints,
                ages.ravel(),
            )
        )
        edges = np.unique(edges[(edges >= 0.0) & (edges <= top)])

        # Integrate the SFR over each panel with one vectorised evaluation
        nodes, weights = np.polynomial.legendre.leggauss(NUMERICAL_CDF_ORDER)
        half = 0.5 * np.diff(edges)
        mid = 0.5 * (edges[1:] + edges[:-1])
        sfrs = np.asarray(
            self.get_sfr((mid[:, None] + half[:, None] * nodes).ravel()),
            dtype=np.float64,
        ).reshape(half.size, NUMERICAL_CDF_ORDER)
        cdf = np.concatenate(([0.0], np.cumsum(half * (sfrs @ weights))))
        return np.interp(ages, edges, cdf)

    def get_bin_masses(self, edges):
        """Get the mass formed in each age bin.

        Args:
            edges (np.ndarray of float):
                The bin edges (in years).

        Returns:
            np.ndarray of float:
                The mass formed in each bin.
        """
        return np.diff(self.get_cdf(edges))

    def calculate_sfh(self, t_range=(0, 10**10), dt=10**6):
        """Calculate the star formation history over a specified time range.

        Args:
            t_range (tuple, float):
                The age limits over which to calculate the SFH.
            dt (float):
                The interval between age bins.

        Returns:
            tuple:
                t (np.ndarray of float):
                    The age bins.
                sfh (np.ndarray of float):
                    The SFH in units of 1 / yr.
        """
        # Define the age array
        t = np.arange(*t_range, dt, dtype=np.float64)

        # Evaluate the array
        sfh = self.get_sfr(t)

        return t, sfh

    def plot_sfh(self, t_range=(0, 10**10), dt=10**6, log=False):
        """Create a quick plot of the star formation history.

        Args:
            t_range (tuple, float):
                The age limits over which to calculate the SFH.
            dt (float):
                The interval between age bins.
            log (bool):
                If True, plot the SFH in log-log space.
        """
        t, sfr = self.calculate_sfh(t_range=t_range, dt=dt)
        plt.plot(t, sfr)

        plt.xlabel("age (yr)")
        plt.ylabel(r"SFR (normalised)")

        if log:
            plt.xscale("log")
            plt.yscale("log")

        plt.show()

    def calculate_median_age(self, t_range=(0, 10**10), dt=10**6):
        """Calculate the median age of a given star formation history.

        Args:
            t_range (tuple, float):
                The age limits over which to calculate the SFH.
            dt (float):
                The interval between age bins.

        Returns:
            unyt_array:
                The median age of the star formation history.
        """
        # Get the SFH first
        t, sfh = self.calculate_sfh(t_range=t_range, dt=dt)

        return weighted_median(t, sfh) * yr

    def calculate_mean_age(self, t_range=(0, 10**10), dt=10**6):
        """Calculate the median age of a given star formation history.

        Args:
            t_range (tuple, float):
                The age limits over which to calculate the SFH.
            dt (float):
                The interval between age bins.

        Returns:
            unyt_array:
                The mean age of the star formation history.
        """
        # Get the SFH first
        t, sfh = self.calculate_sfh(t_range=t_range, dt=dt)

        return weighted_mean(t, sfh) * yr

    def calculate_moment(self, n):
        """Calculate the n-th moment of the star formation history."""
        raise exceptions.UnimplementedFunctionality(
            "Not yet implemented! Feel free to implement and raise a "
            "pull request. Guidance for contributing can be found at "
            "https://github.com/synthesizer-project/synthesizer/blob/main/"
            "docs/CONTRIBUTING.md"
        )

    def plot(self, show=True, save=False, **kwargs):
        """Plot the star formation history, returned by `calculate_sfh`.

        Args:
            show (bool):
                display plot to screen directly
            save (bool, string):
                if False, don't save. If string, save to directory
            kwargs (dict):
                key word arguments describing sfh
        """
        t, sfh = self.calculate_sfh(**kwargs)

        plt.plot(t, sfh)
        plt.xlabel("age (yr)")
        plt.ylabel(r"SFR ($\mathrm{M_{\odot} \,/\, yr}$)")
        plt.xlim(
            0,
        )
        plt.ylim(
            0,
        )

        if show:
            plt.show()

        if save:
            plt.savefig(save, bbox_inches="tight")
            plt.close()

    def __str__(self):
        """Print basic summary of the parameterised star formation history."""
        pstr = ""
        pstr += "-" * 10 + "\n"
        pstr += "SUMMARY OF PARAMETERISED STAR FORMATION HISTORY" + "\n"
        pstr += str(self.__class__) + "\n"
        for parameter_name, parameter_value in self.parameters.items():
            pstr += f"{parameter_name}: {parameter_value}" + "\n"
        pstr += (
            f"median age: {self.calculate_median_age().to('Myr'):.2f}" + "\n"
        )
        pstr += f"mean age: {self.calculate_mean_age().to('Myr'):.2f}" + "\n"
        pstr += "-" * 10 + "\n"

        return pstr

    def __add__(self, other):
        """Combine two SFH models by summing their SFRs."""
        if not isinstance(other, Common):
            raise TypeError(
                f"Cannot add {type(other)} to {type(self)}. "
                "Both must be instances of Common or its subclasses."
            )

        # Delegate to CombinedSFH while preserving weights when possible
        if isinstance(other, CombinedSFH):
            return other + self
        if isinstance(self, CombinedSFH):
            return CombinedSFH(
                self.sfhs + [other],
                weights=np.concatenate([self.weights, [1.0]]),
            )

        # Summing two SFRs means a weight of 1 each (the default weights
        # would instead halve both, which later additions would not undo)
        return CombinedSFH([self, other], weights=np.ones(2))


class Constant(Common):
    """A constant star formation history.

    The SFR is defined such that:
        sfr = 1; min_age<t<=max_age
        sfr = 0; t>max_age, t<min_age

    Attributes:
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(self, max_age=100 * yr, min_age=0 * yr):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
                If min_age = 0 then this is the duration of star formation.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        # Initialise the parent
        Common.__init__(
            self, name="Constant", min_age=min_age, max_age=max_age
        )

        # Set the model parameters
        self.max_age = max_age.to("yr").value
        self.min_age = min_age.to("yr").value

    def _sfr(self, age):
        """Get the amount SFR weight in a single age bin.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.
        """
        # Set the SFR based on the duration.
        if (age <= self.max_age) & (age >= self.min_age):
            return 1.0
        return 0.0

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the SFR.
        """
        sfrs = np.zeros_like(ages, dtype=np.float64)
        mask = (ages <= self.max_age) & (ages >= self.min_age)
        sfrs[mask] = 1.0
        return sfrs

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        ages = np.asarray(ages, dtype=np.float64)

        # Clamp at zero so inverted bounds (min_age > max_age) form no mass
        return np.maximum(
            np.clip(ages, self.min_age, self.max_age) - self.min_age, 0.0
        )


class Gaussian(Common):
    """A Gaussian star formation history.

    Attributes:
        peak_age (unyt_quantity):
            The age at which the star formation peaks, i.e. the age at which
            the gaussian is centred.
        sigma (unyt_quantity):
            The width of the gaussian function, defined such that the SFR is
            exp(-((age - peak_age) / sigma)^2). NOTE: this makes the
            standard deviation sigma / sqrt(2).
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(self, peak_age, sigma, max_age=1e11 * yr, min_age=0 * yr):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            peak_age (unyt_quantity):
                The age at which the star formation peaks, i.e. the age at
                which the gaussian is centred.
            sigma (unyt_quantity):
                The width of the gaussian function, defined such that the SFR
                is exp(-((age - peak_age) / sigma)^2). NOTE: this makes the
                standard deviation sigma / sqrt(2).
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        # Initialise the parent
        Common.__init__(
            self,
            name="Gaussian",
            peak_age=peak_age,
            sigma=sigma,
            min_age=min_age,
            max_age=max_age,
        )

        # Set the model parameters
        self.peak_age = peak_age.to("yr").value
        self.sigma = sigma.to("yr").value
        self.max_age = max_age.to("yr").value
        self.min_age = min_age.to("yr").value

    def _sfr(self, age):
        """Get the amount SFR weight in a single age bin.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.
        """
        # Set the SFR based on the duration.
        if (age <= self.max_age) & (age >= self.min_age):
            return np.exp(-np.power((age - self.peak_age) / self.sigma, 2.0))
        return 0.0

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the SFR.
        """
        # Set the SFR based on the duration.
        sfrs = np.zeros_like(ages, dtype=np.float64)
        mask = (ages <= self.max_age) & (ages >= self.min_age)
        sfrs[mask] = np.exp(
            -np.power((ages[mask] - self.peak_age) / self.sigma, 2.0)
        )
        return sfrs

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        ages = np.clip(
            np.asarray(ages, dtype=np.float64), self.min_age, self.max_age
        )

        # exp(-((age - peak) / sigma)^2) is the generic normal with a
        # standard deviation of sigma / sqrt(2) and an area of sqrt(pi) sigma
        normal = _dist.Normal(self.peak_age, self.sigma / np.sqrt(2.0))
        return (
            np.sqrt(np.pi)
            * self.sigma
            * (normal.get_cdf(ages) - normal.get_cdf(self.min_age))
        )


class Exponential(Common):
    """A exponential star formation history that can be truncated.

    Note: synthesizer uses age (not t) as its parameter such that:
        t = max_age - age

    Attributes:
        tau (unyt_quantity):
            The "stretch" parameter of the exponential.
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(self, tau, max_age, min_age=0.0 * yr):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            tau (unyt_quantity):
                The "stretch" parameter of the exponential. Here a positive
                tau produces a declining exponential, i.e. the star formation
                rate decreases with time, but decreases with age. A negative
                tau indicates an increasing star formation history.
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        # Raise exception if tau is zero
        if tau == 0.0:
            raise exceptions.InconsistentArguments("tau must be non-zero!")

        # Initialise the parent
        Common.__init__(
            self,
            name="Exponential",
            tau=tau,
            max_age=max_age,
            min_age=min_age,
        )

        # Set the model parameters
        self.tau = tau.to("yr").value
        self.max_age = max_age.to("yr").value
        self.min_age = min_age.to("yr").value

    def _sfr(self, age):
        """Get the amount SFR weight in a single age bin.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.
        """
        # define time coordinate
        t = self.max_age - age

        if (age < self.max_age) and (age >= self.min_age):
            return np.exp(-t / self.tau)
            # equivalent to:
            # return np.exp(age / self.tau)

        return 0.0

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the SFR.
        """
        # define time coordinate
        t = self.max_age - ages

        # Set the SFR based on the duration.
        sfrs = np.zeros_like(ages, dtype=np.float64)
        mask = (ages < self.max_age) & (ages >= self.min_age)
        sfrs[mask] = np.exp(-t[mask] / self.tau)

        return sfrs

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        ages = np.clip(
            np.asarray(ages, dtype=np.float64), self.min_age, self.max_age
        )

        # The integral of exp(-t / tau) with t = max_age - age, from min_age.
        # This is written with expm1 so the difference of the two (nearly
        # equal) terms doesn't cancel when tau is much larger than the ages.
        return (
            -self.tau
            * np.exp(-(self.max_age - ages) / self.tau)
            * np.expm1(-(ages - self.min_age) / self.tau)
        )


class TruncatedExponential(Exponential):
    """A truncated exponential star formation history.

    Attributes:
        tau (unyt_quantity):
            The "stretch" parameter of the exponential.
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(self, tau, max_age, min_age):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            tau (unyt_quantity):
                The "stretch" parameter of the exponential. Here a positive
                tau produces a declining exponential, i.e. the star formation
                rate decreases with time, but decreases with age. A negative
                tau indicates an increasing star formation history.
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        Exponential.__init__(self, tau, max_age, min_age=min_age)


class DecliningExponential(Exponential):
    """A declining exponential star formation history.

    Attributes:
        tau (unyt_quantity):
            The "stretch" parameter of the exponential.
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.

    """

    def __init__(self, tau, max_age, min_age=0.0 * yr):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            tau (unyt_quantity):
                The "stretch" parameter of the exponential. Here a positive
                tau produces a declining exponential, i.e. the star formation
                rate decreases with time, but decreases with age. A negative
                tau indicates an increasing star formation history.
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        if tau <= 0.0:
            raise exceptions.InconsistentArguments(
                "For a declining exponential tau must be positive!"
            )
        Exponential.__init__(self, tau, max_age, min_age=min_age)


class DelayedExponential(Common):
    """A delayed exponential star formation history that can be truncated.

    The "delayed" element results in a more gradual increase at earlier
    times.

    Attributes:
        tau (unyt_quantity):
            The "stretch" parameter of the exponential.
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(self, tau, max_age, min_age=0.0 * yr):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            tau (unyt_quantity):
                The "stretch" parameter of the exponential. Here a positive
                tau produces a declining exponential, i.e. the star formation
                rate decreases with time, but decreases with age. A negative
                tau indicates an increasing star formation history.
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        # Raise exception if tau is zero
        if tau == 0.0:
            raise exceptions.InconsistentArguments("tau must be non-zero!")

        # Initialise the parent
        Common.__init__(
            self,
            name="DelayedExponential",
            tau=tau,
            max_age=max_age,
            min_age=min_age,
        )

        # Set the model parameters
        self.tau = tau.to("yr").value
        self.max_age = max_age.to("yr").value
        self.min_age = min_age.to("yr").value

    def _sfr(self, age):
        """Get the amount SFR weight in a single age bin.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.
        """
        # define time coordinate
        t = self.max_age - age

        if (age < self.max_age) and (age >= self.min_age):
            return t * np.exp(-t / self.tau)
        return 0.0

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the SFR.
        """
        # define time coordinate
        t = self.max_age - ages

        # Set the SFR based on the duration.
        sfrs = np.zeros_like(ages, dtype=np.float64)
        mask = (ages < self.max_age) & (ages >= self.min_age)
        sfrs[mask] = t[mask] * np.exp(-t[mask] / self.tau)

        return sfrs

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        # NOTE: The closed form below subtracts two terms of order tau**2,
        # which cancel catastrophically when tau is much larger than the
        # ages. The SFR is smooth so the numerical CDF is accurate there.
        if abs(self.tau) > self.max_age:
            return Common.get_cdf(self, ages)

        ages = np.clip(
            np.asarray(ages, dtype=np.float64), self.min_age, self.max_age
        )

        # The integral of t exp(-t / tau) with t = max_age - age
        def integral(age):
            t = self.max_age - age
            return self.tau * np.exp(-t / self.tau) * (t + self.tau)

        return integral(ages) - integral(self.min_age)


class LogNormal(Common):
    """A log-normal star formation history.

    Attributes:
        tau (float):
            The dimensionless "width" of the log normal distribution.
        peak_age (float):
            The peak of the log normal distribution.
        max_age (unyt_quantity):
            The maximum age of the log normal distribution. In addition to
            truncating the star formation history this is used to define
            the peak.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(self, tau, peak_age, max_age, min_age=0 * yr):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            tau (float):
               The dimensionless "width" of the log normal distribution.
            peak_age (unyt_quantity):
                The peak of the log normal distribution.
            max_age (unyt_quantity):
                The maximum age of the log normal distribution. In addition to
                truncating the star formation history this is used to define
                the peak.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        # Initialise the parent
        Common.__init__(
            self,
            name="LogNormal",
            tau=tau,
            peak_age=peak_age,
            max_age=max_age,
            min_age=min_age,
        )

        # Set the model parameters
        self.peak_age = peak_age.to("yr").value
        self.tau = tau
        self.max_age = max_age.to("yr").value
        self.min_age = min_age.to("yr").value

        # Calculate the relative ages and peak for the calculation
        self.tpeak = self.max_age - self.peak_age
        self.t_0 = np.log(self.tpeak) + self.tau**2

    def _sfr(self, age):
        """Get the amount SFR weight in a single age bin.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.
        """
        if (age < self.max_age) & (age >= self.min_age):
            norm = 1.0 / (self.max_age - age)
            exponent = (
                (np.log(self.max_age - age) - self.t_0) ** 2 / 2 / self.tau**2
            )
            return norm * np.exp(-exponent)

        return 0.0

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the SFR.
        """
        # Set the SFR based on the duration.
        sfrs = np.zeros_like(ages, dtype=np.float64)
        mask = (ages < self.max_age) & (ages >= self.min_age)
        norm = 1.0 / (self.max_age - ages[mask])
        exponent = (
            (np.log(self.max_age - ages[mask]) - self.t_0) ** 2
            / 2
            / self.tau**2
        )
        sfrs[mask] = norm * np.exp(-exponent)

        return sfrs

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        ages = np.clip(
            np.asarray(ages, dtype=np.float64), self.min_age, self.max_age
        )

        # The integral of exp(-(ln t - t_0)^2 / 2 tau^2) / t with
        # t = max_age - age
        def integral(age):
            t = self.max_age - age
            with np.errstate(divide="ignore"):
                return (
                    -self.tau
                    * np.sqrt(np.pi / 2)
                    * erf((np.log(t) - self.t_0) / (np.sqrt(2) * self.tau))
                )

        return integral(ages) - integral(self.min_age)


class DoublePowerLaw(Common):
    """A double power law star formation history.

    Attributes:
        peak_age (unyt_quantity):
            The age at which the star formation history peaks.
        alpha (float):
            The first power.
        beta (float):
            The second power.
        max_age (unyt_quantity):
            The age above which the star formation history is truncated.
        min_age (unyt_quantity):
            The age below which the star formation history is truncated.
    """

    def __init__(
        self, peak_age, alpha, beta, min_age=0 * yr, max_age=1e11 * yr
    ):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            peak_age (unyt_quantity):
                The age at which the star formation history peaks.
            alpha (float):
                The first power.
            beta (float):
                The second power.
            max_age (unyt_quantity):
                The age above which the star formation history is truncated.
            min_age (unyt_quantity):
                The age below which the star formation history is truncated.
        """
        # Initialise the parent
        Common.__init__(
            self,
            name="DoublePowerLaw",
            peak_age=peak_age,
            alpha=alpha,
            beta=beta,
            max_age=max_age,
            min_age=min_age,
        )

        # Set the model parameters
        self.peak_age = peak_age.to("yr").value
        self.alpha = alpha
        self.beta = beta
        self.max_age = max_age.to("yr").value
        self.min_age = min_age.to("yr").value

        # Below the peak the SFR goes as age^-min(alpha, beta), so the mass
        # formed diverges at an age of zero unless min(alpha, beta) < 1
        if min(self.alpha, self.beta) >= 1 and self.min_age <= 0:
            raise exceptions.InconsistentArguments(
                "The DoublePowerLaw SFR diverges at an age of zero when "
                "min(alpha, beta) >= 1, so the mass formed is infinite. "
                "Either use min(alpha, beta) < 1 or set min_age > 0."
            )

    def _sfr(self, age):
        """Get the amount SFR weight in a single age bin.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.
        """
        if (age < self.max_age) & (age >= self.min_age):
            term1 = (age / self.peak_age) ** self.alpha
            term2 = (age / self.peak_age) ** self.beta
            return (term1 + term2) ** -1

        return 0.0

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the SFR.
        """
        # Set the SFR based on the duration.
        sfrs = np.zeros_like(ages, dtype=np.float64)
        mask = (ages < self.max_age) & (ages >= self.min_age)
        term1 = (ages[mask] / self.peak_age) ** self.alpha
        term2 = (ages[mask] / self.peak_age) ** self.beta
        sfrs[mask] = (term1 + term2) ** -1

        return sfrs

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        a, b = sorted((self.alpha, self.beta))

        # NOTE: The closed form below needs a < 1, otherwise hyp2f1 can be
        # undefined (e.g. a = 2, b = 3). The SFR is then only finite with
        # min_age > 0 (see __init__), which the numerical CDF handles.
        if a >= 1:
            return Common.get_cdf(self, ages)

        # NOTE: hyp2f1 loses accuracy as b approaches (but doesn't equal) 1,
        # so snap b to 1 there. This changes the SFR by at most a fraction
        # ~|b - 1| ln(u), far below the accuracy lost otherwise.
        if abs(b - 1) < 1e-8:
            b = 1.0

        ages = np.clip(
            np.asarray(ages, dtype=np.float64), self.min_age, self.max_age
        )

        # The integral of 1 / (u^a + u^b) from 0 with u = age / peak_age
        def below_peak(u):
            if a == b:
                return self.peak_age * u ** (1 - a) / (2 * (1 - a))
            c = (1 - a) / (b - a)
            return (
                self.peak_age
                * u ** (1 - a)
                / (1 - a)
                * hyp2f1(1, c, 1 + c, -(u ** (b - a)))
            )

        # The integral of w^(b - 2) / (1 + w^(b - a)) from 0 with w = 1 / u,
        # i.e. the same integrand above the peak written in terms of 1 / u
        def above_peak(w):
            c = (b - 1) / (b - a)
            return (
                self.peak_age
                * w ** (b - 1)
                / (b - 1)
                * hyp2f1(1, c, 1 + c, -(w ** (b - a)))
            )

        def integral(age):
            u = np.asarray(age, dtype=np.float64) / self.peak_age

            # Above the peak u^(b - a) overflows for large b - a (making
            # hyp2f1 return 0), so integrate in 1 / u there instead. This is
            # only possible for b > 1, but b <= 1 can't overflow anyway.
            if b <= 1 or a == b:
                return below_peak(u)
            return np.where(
                u <= 1,
                below_peak(np.minimum(u, 1)),
                below_peak(1.0)
                + above_peak(1.0)
                - above_peak(1 / np.maximum(u, 1)),
            )

        return integral(ages) - integral(self.min_age)


class DenseBasis(Common):
    """Dense Basis representation of a SFH.

    See here for more details on the Dense Basis method.

    https://dense-basis.readthedocs.io/en/latest/

    Attributes:
        db_tuple (tuple):
            Dense basis parameters describing the SFH

            1) total mass formed
            2) SFR at the time of observation (see redshift)
            3) number of tx parameters
            4) times when the galaxy formed fractions of its mass,
               units of fraction of the age of the universe [0-1]
        redshift (float):
            redshift at which to scale the SFH
    """

    def __init__(self, db_tuple, redshift):
        """Initialise the parent and this parametrisation of the SFH.

        Args:
            db_tuple (tuple):
                Dense basis parameters describing the SFH
                1) total mass formed
                2) SFR at the time of observation (see redshift)
                3) number of tx parameters
                4) times when the galaxy formed fractions of its mass,
                    units of fraction of the age of the universe [0-1]
            redshift (float):
                redshift at which to scale the SFH
        """
        # Initialise the parent
        Common.__init__(
            self, name="DenseBasis", db_tuple=db_tuple, redshift=redshift
        )

        self.db_tuple = db_tuple
        self.redshift = redshift

        # convert dense basis parameters (1db_tuple`) into SFH
        self._convert_db_to_sfh()

    @classmethod
    def init_from_prior(cls, N_tx, log_mass, log_sfr, redshift, tx_alpha=1.0):
        """Initialise Dense Basis SFH from prior distributions.

        Args:
            N_tx (int):
                Number of time parameters to use in the Dense Basis SFH.
            log_mass (float | 2-component tuple):
                log_10 of the total mass formed in the SFH.
            log_sfr (float | 2-component tuple):
                log_10 of the SFR at the time of observation.
            redshift (float | 2-component tuple):
                redshift at which to scale the SFH.
            tx_alpha (float):
                Concentration parameter for the Dirichlet prior on the
                time parameters. Higher values produce more uniform time
        """
        if isinstance(log_mass, (list, tuple, np.ndarray)):
            if len(log_mass) != 2:
                raise exceptions.InconsistentArguments(
                    "log_mass prior must be a length 2 list/tuple "
                    "defining a uniform prior."
                )
            log_mass = np.random.uniform(log_mass[0], log_mass[1])
        if isinstance(log_sfr, (list, tuple, np.ndarray)):
            if len(log_sfr) != 2:
                raise exceptions.InconsistentArguments(
                    "log_sfr prior must be a length 2 list/tuple "
                    "defining a uniform prior."
                )
            log_sfr = np.random.uniform(log_sfr[0], log_sfr[1])
        if isinstance(redshift, (list, tuple, np.ndarray)):
            if len(redshift) != 2:
                raise exceptions.InconsistentArguments(
                    "redshift prior must be a length 2 list/tuple "
                    "defining a uniform prior."
                )
            redshift = np.random.uniform(redshift[0], redshift[1])

        txs = np.cumsum(
            np.random.dirichlet(np.ones((N_tx + 1,)) * tx_alpha, size=1),
            axis=1,
        )[0:, 0:-1][0]

        db_tuple = (log_mass, log_sfr, N_tx, *txs)
        return cls(db_tuple=db_tuple, redshift=redshift)

    def _convert_db_to_sfh(
        self, interpolator="gp_george", min_age=5, max_age=10.3
    ):
        """Convert dense basis representation to a binned SFH.

        Args:
            interpolator (str):
                Dense basis interpolator to use. Options:
                [gp_george, gp_sklearn, linear, and pchip].
                Note that gp_sklearn requires sklearn to be installed.
            min_age (float):
                minimum age of SFH grid
            max_age (float):
                maximum age of SFH grid
        """
        # Attempt to import dense_basis, if missing they need to
        # install from our fork (for now)
        try:
            import dense_basis as db
        except ImportError as e:
            raise exceptions.UnmetDependency(
                "dense_basis not found. Please install dense_basis from our "
                'fork via this command: pip install "git+https://github.'
                'com/WillJRoper/dense_basis.git"'
            ) from e

        # Convert the dense basis tuple arguments to sfh in mass fraction units
        tempsfh, temptime = db.tuple_to_sfh(
            self.db_tuple, self.redshift, interpolator=interpolator, vb=False
        )

        # Define a new finer grid, and time differences between steps
        self.log_finegrid = np.linspace(min_age, max_age, 1000)
        self.finegrid = 10**self.log_finegrid
        tbw = np.mean(np.diff(self.log_finegrid))

        # define these intervals in log space
        finewidths = 10 ** (self.log_finegrid + tbw / 2) - 10 ** (
            self.log_finegrid - tbw / 2
        )

        # Interpolate the SFH on to finer grid in units of SFR
        self.intsfh = self._interp_sfh(
            tempsfh, temptime, self.finegrid / 1e9
        ) / (finewidths / 1e9)

    def _interp_sfh(self, sfh, tax, newtax):
        """Interpolate a dense basis SFH.

        Args:
            sfh (np.ndarray):
                star formation history array
            tax (np.ndarray):
                time axis
            newtax (np.ndarray):
                new time axis

        Returns:
            sfh_interp (np.ndarray):
                array of interpolated sfh values
        """
        sfh_cdf = cumtrapz(sfh, x=tax, initial=0)
        cdf_interp = np.interp(newtax, tax, np.flip(sfh_cdf, 0))
        sfh_interp = np.zeros_like(cdf_interp)
        sfh_interp[0:-1] = -np.diff(cdf_interp)
        return sfh_interp

    def _sfr(self, age):
        """Return SFR at given `age`.

        Args:
            age (float):
                Age to query SFH, units of years

        Returns:
            sfr (float):
                Star formation rate at `age`
        """
        sfr = np.interp(age, self.finegrid, self.intsfh)
        return sfr

    def _sfrs(self, ages):
        return self._sfr(ages)

    def _get_breakpoints(self):
        """Get the ages where the SFR changes, i.e. the fine grid points.

        The SFR is linearly interpolated between the fine grid points, so
        integrating with these as breakpoints is exact.

        Returns:
            np.ndarray of float:
                The breakpoint ages (in years).
        """
        return np.asarray(self.finegrid, dtype=np.float64)


class PiecewiseConstantSFH:
    """A mixin for SFHs with a constant SFR within each of a set of age bins.

    Children must define bin_edges (in years), sfrs (one per bin), min_age
    and max_age (both in years).
    """

    def _get_breakpoints(self):
        """Get the ages where the SFR changes, i.e. the bin edges.

        Returns:
            np.ndarray of float:
                The breakpoint ages (in years).
        """
        return np.concatenate(
            (np.asarray(self.bin_edges, dtype=np.float64), [self.min_age])
        )

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        ages = np.asarray(ages, dtype=np.float64)
        lo = np.maximum(self.bin_edges[:-1], self.min_age)
        hi = np.minimum(self.bin_edges[1:], self.max_age)

        # The part of each bin formed by each age, times that bin's SFR
        formed = np.clip(
            np.minimum(ages[..., None], hi) - lo,
            0.0,
            None,
        )
        return np.sum(formed * self.sfrs, axis=-1)


class Continuity(PiecewiseConstantSFH, Common):
    """Non-parametric SFH model of mass in fixed bins with a smoothness prior.

    See Leja et al. 2019 for details on the model.
    This model uses log SFR ratios between adjacent bins with a Student-t prior
    to ensure smoothness in the star formation history.

    Attributes:
        logsfr_ratios (np.ndarray):
            Array of log_10(SFR_j / SFR_{j+1}) values for adjacent bins.
        agebins (unyt_array, optional):
            Array of shape (N, 2) with age bin edges in time units
            (e.g., years.) If None, uses default 3-bin setup:
            [[0,8], [8,9], [9,10]] (log10 yr).
        masses (np.ndarray):
            The stellar mass formed in each age bin (computed from parameters).
        min_age (unyt_quantity):
            The minimum age for truncation.
        max_age (unyt_quantity):
            The maximum age for truncation.
    """

    def __init__(
        self,
        logsfr_ratios=None,
        agebins=None,
        min_age=0 * yr,
        max_age=1e11 * yr,
    ):
        """Initialize the Continuity SFH model.

        Args:
            logsfr_ratios (array-like, optional):
                Array of log_10(SFR_j / SFR_{j+1}) values.
                If None, defaults to 0.
            agebins (unyt_array, optional):
                Array of shape (N, 2) with age bin edges in time units
                (e.g.years.) If None, uses default 3-bin setup:
                [[0,8],[8,9],[9,10]] (log10 yr).
            min_age (unyt_quantity):
                The minimum age for SFH truncation.
            max_age (unyt_quantity):
                The maximum age for SFH truncation.

        """
        if agebins is None:
            agebins = np.array([[0.0, 8.0], [8.0, 9.0], [9.0, 10.0]])

        else:
            assert isinstance(agebins, unyt_array), (
                "agebins must be a unyt_array or convertible to one"
            )

            assert agebins.ndim == 2 and agebins.shape[1] == 2, (
                "agebins must be a 2D array with shape (N, 2)"
            )

            agebins = np.log10(agebins.to("yr").value)

        nbins = agebins.shape[0]
        # Set default logsfr_ratios if not provided (nbins-1 ratios needed)
        if logsfr_ratios is None:
            logsfr_ratios = np.zeros(nbins - 1)
        else:
            logsfr_ratios = np.array(logsfr_ratios)

        if len(logsfr_ratios) != nbins - 1:
            raise ValueError(
                f"logsfr_ratios must have {nbins - 1} elements"
                f" for {nbins} age bins"
            )
        if np.any(np.abs(logsfr_ratios) > 10):
            raise exceptions.InconsistentArguments(
                "logsfr_ratios must be within [-10, 10] "
                f"(got {logsfr_ratios})."
            )

        # Initialize parent

        Common.__init__(
            self,
            name="Continuity",
            logsfr_ratios=logsfr_ratios,
            agebins=agebins,
            min_age=min_age,
            max_age=max_age,
        )

        # Store parameters

        self.logsfr_ratios = logsfr_ratios
        self.agebins = agebins
        self.min_age = min_age.to("yr").value
        self.max_age = max_age.to("yr").value
        # Calculate masses using transformation function
        self.masses = self._logsfr_ratios_to_masses()

        # Create interpolation arrays for SFR calculation
        self._setup_sfr_interpolation()

    @classmethod
    def init_from_prior(
        cls,
        agebins,
        df=2,
        scale=0.3,
        limits=(-10, 10),
        random_seed=None,
        **kwargs,
    ):
        """Initialize Continuity SFH from a student t prior distribution.

        Args:
            agebins (unyt_array):
                Array of shape (N, 2) with age bin edges in time units.
            df (int):
                Degrees of freedom for the student t prior.
            scale (float):
                Scale parameter for the student t prior.
            limits (tuple):
                Limits for the student t prior (log SFR ratio).
            random_seed (int, optional):
                Seed for the random number generator. If None, the draw is
                not reproducible.
            **kwargs:
                Additional keyword arguments for the class constructor.

        Returns:
            Continuity: An instance of the Continuity class.
        """
        from scipy.stats import t

        # generate uniform random variables between 0 and 1 of len(agebins)- 1
        rng = np.random.default_rng(random_seed)
        value = rng.uniform(size=agebins.shape[0] - 1)

        uniform_min = t.cdf(limits[0], df=df, scale=scale)
        uniform_max = t.cdf(limits[1], df=df, scale=scale)
        value = (uniform_max - uniform_min) * value + uniform_min
        value = t.ppf(value, df=df, scale=scale)
        log_sfr_ratios = value

        return cls(agebins=agebins, logsfr_ratios=log_sfr_ratios, **kwargs)

    def _logsfr_ratios_to_masses(self):
        """Convert log SFR ratios to masses in each bin."""
        # SFR_{j+1} = SFR_j / 10**ratio_j, so the mass in each bin is
        # proportional to dt_j * 10**(-sum of the preceding ratios)
        dt = 10 ** self.agebins[:, 1] - 10 ** self.agebins[:, 0]
        coeffs = dt * np.float_power(
            10, -np.concatenate(([0.0], np.cumsum(self.logsfr_ratios)))
        )
        return coeffs / coeffs.sum()

    def _setup_sfr_interpolation(self):
        """Setup arrays for SFR interpolation."""
        # Calculate SFR in each bin (mass / time_width)
        dt = 10 ** self.agebins[:, 1] - 10 ** self.agebins[:, 0]
        self.sfrs = self.masses / dt
        # Create age arrays for interpolation
        self.bin_centers = 10 ** (
            (self.agebins[:, 0] + self.agebins[:, 1]) / 2
        )
        self.bin_edges = np.concatenate(
            [10 ** self.agebins[:, 0], [10 ** self.agebins[-1, 1]]]
        )

    def _sfr(self, age):
        """Get the SFR at a given age.

        Args:
            age (float):
                The age (in years) at which to evaluate the SFR.

        Returns:
            float: The star formation rate at the given age.
        """
        if (age < self.min_age) or (age > self.max_age):
            return 0.0

        # Find which bin this age falls into
        bin_idx = np.searchsorted(self.bin_edges[1:], age)
        if bin_idx >= len(self.sfrs):
            return 0.0

        return self.sfrs[bin_idx]


class ContinuityFlex(PiecewiseConstantSFH, Common):
    """Continuity Flex SFH model.

    A non-parametric SFH model with fixed young and old bins, and flexible
    intermediate bins. Uses log SFR ratios between adjacent bins with a
    Student-t prior to ensure smoothness in the star formation history.
    See Leja et al. 2019 for details.

    Attributes:
        logsfr_ratio_young (float):
            Log SFR ratio for the youngest bin (default: 0.0).
        logsfr_ratio_old (float):
            Log SFR ratio for the oldest bin (default: 0.0).
        logsfr_ratios (array-like, optional):
            Array of log SFR ratios for flexible bins. If None,
            defaults to [0.0, 0.0].
        fixed_young_bin (list, optional):
            Fixed age bin for the youngest bin as [start, end]
            in log10 years.
            If None, defaults to [0.0, 7.5] (log10 years).
        fixed_old_bin (list, optional):
            Fixed age bin for the oldest bin as [start, end] in
            log10 years.
            If None, defaults to [9.7, 10.136] (log10 years).
        min_age (unyt_quantity):
            The minimum age for truncation (default: 0 yr).
        max_age (unyt_quantity):
            The maximum age for truncation (default: 1e11 yr).

    Raises:
        ValueError: If fixed_young_bin or fixed_old_bin
        are not lists of length 2.
        TypeError: If logsfr_ratios is not an array-like type
        or convertible to an array.
        AssertionError: If fixed_young_bin or fixed_old_bin
        are not lists of length 2.
        TypeError: If fixed_young_bin or fixed_old_bin
        are not unyt_arrays or convertible to unyt_arrays.

    """

    def __init__(
        self,
        logsfr_ratio_young=0.0,
        logsfr_ratio_old=0.0,
        logsfr_ratios=None,
        fixed_young_bin=None,
        fixed_old_bin=None,
        min_age=0 * yr,
        max_age=1e11 * yr,
    ):
        """Initialize the Continuity Flex SFH model.

        Args:
            logsfr_ratio_young (float):
                Log SFR ratio for the youngest bin (default: 0.0).
            logsfr_ratio_old (float):
                Log SFR ratio for the oldest bin (default: 0.0).
            logsfr_ratios (array-like, optional):
                Array of log SFR ratios for flexible bins. If None, defaults to
                [0.0].
                0].
            fixed_young_bin (list, optional):
                Fixed age bin for the youngest bin as [start, end]
                in log10 years.
                If None, defaults to [0.0, 7.5] (log10 years).
            fixed_old_bin (list, optional):
                Fixed age bin for the oldest bin as [start, end]
                in log10 years.
                If None, defaults to [9.7, 10.136] (log10 years).
            min_age (unyt_quantity):
                The minimum age for truncation (default: 0 yr).
            max_age (unyt_quantity):
                The maximum age for truncation (default: 1e11 yr).

        Raises:
            ValueError: If fixed_young_bin or fixed_old_bin are not lists
                        of length 2.
            TypeError: If logsfr_ratios is not an array-like type
            or convertible to an array.
            AssertionError: If fixed_young_bin or fixed_old_bin are not
            lists of length 2.
            TypeError: If fixed_young_bin or fixed_old_bin are not
              unyt_arrays or convertible to unyt_arrays.
        """
        # Set defaults

        if logsfr_ratios is None:
            logsfr_ratios = np.array([0.0])
        else:
            logsfr_ratios = np.array(logsfr_ratios)

        if fixed_young_bin is None:
            fixed_young_bin = [0.0, 7.5]
        else:
            assert len(fixed_young_bin) == 2, (
                "fixed_young_bin must be a list of [start, end] ages"
            )
            if isinstance(fixed_young_bin, unyt_array):
                fixed_young_bin = fixed_young_bin.to("yr").value
                fixed_young_bin = np.log10(fixed_young_bin)

        if fixed_old_bin is None:
            fixed_old_bin = [9.7, 10.136]

        else:
            assert len(fixed_old_bin) == 2, (
                "fixed_old_bin must be a list of [start, end] ages"
            )
            if isinstance(fixed_old_bin, unyt_array):
                fixed_old_bin = fixed_old_bin.to("yr").value
                fixed_old_bin = np.log10(fixed_old_bin)

        if np.any(
            np.abs(
                np.concatenate(
                    ([logsfr_ratio_young, logsfr_ratio_old], logsfr_ratios)
                )
            )
            > 10
        ):
            raise exceptions.InconsistentArguments(
                "logsfr_ratio_young, logsfr_ratio_old and logsfr_ratios must "
                "be within [-10, 10]."
            )

        # Initialize parent

        Common.__init__(
            self,
            name="ContinuityFlex",
            logsfr_ratio_young=logsfr_ratio_young,
            logsfr_ratio_old=logsfr_ratio_old,
            logsfr_ratios=logsfr_ratios,
            min_age=min_age,
            max_age=max_age,
        )

        # Store parameters

        self.logsfr_ratio_young = logsfr_ratio_young
        self.logsfr_ratio_old = logsfr_ratio_old
        self.logsfr_ratios = logsfr_ratios
        self.fixed_young_bin = np.array(fixed_young_bin)
        self.fixed_old_bin = np.array(fixed_old_bin)
        self.min_age = min_age.to("yr").value
        self.max_age = max_age.to("yr").value

        # Calculate age bins and masses
        self.agebins = self._logsfr_ratios_to_agebins()
        self.masses = self._logsfr_ratios_to_masses_flex()

        # Setup SFR interpolation
        self._setup_sfr_interpolation()

    @classmethod
    def init_from_prior(
        cls,
        N_flex_bins,
        fixed_young_bin,
        fixed_old_bin,
        df=2,
        scale=0.3,
        min_age=0 * yr,
        max_age=1e11 * yr,
        limits=(-10, 10),
        random_seed=None,
    ):
        """Initialize Continuity Flex SFH from a student t prior distribution.

        Args:
            N_flex_bins (int):
                Number of flexible bins between fixed young and old bins.
            fixed_young_bin (list):
                Fixed age bin for the youngest bin as [start, end] in log10
                years.
            fixed_old_bin (list):
                Fixed age bin for the oldest bin as [start, end] in log10
                years.
            df (int):
                Degrees of freedom for the student t prior.
            scale (float):
                Scale parameter for the student t prior.
            min_age (float):
                Minimum age for the SFH in years.
            max_age (float):
                Maximum age for the SFH in years.
            limits (tuple):
                Limits for the student t prior (SFR ratio).
            random_seed (int, optional):
                Seed for the random number generator. If None, the draw is
                not reproducible.

        Returns:
            ContinuityFlex: An instance of the ContinuityFlex class.
        """
        from scipy.stats import t

        # generate uniform random variables between 0 and 1 of
        # length N_flex_bins
        rng = np.random.default_rng(random_seed)
        value = rng.uniform(size=N_flex_bins + 2)
        uniform_min = t.cdf(limits[0], df=df, scale=scale)
        uniform_max = t.cdf(limits[1], df=df, scale=scale)
        value = (uniform_max - uniform_min) * value + uniform_min
        value = t.ppf(value, df=df, scale=scale)
        log_sfr_ratios = value[1:-1]

        return cls(
            logsfr_ratio_young=value[0],
            logsfr_ratio_old=value[-1],
            logsfr_ratios=log_sfr_ratios,
            fixed_young_bin=fixed_young_bin,
            fixed_old_bin=fixed_old_bin,
            min_age=min_age,
            max_age=max_age,
        )

    def _logsfr_ratios_to_agebins(self):
        """Transform SFR ratios to age bins assuming constant mass per bin."""
        logsfr_ratios = self.logsfr_ratios
        y0, y1 = 10 ** self.fixed_young_bin[0], 10 ** self.fixed_young_bin[1]
        o0, o1 = 10 ** self.fixed_old_bin[0], 10 ** self.fixed_old_bin[1]
        if y1 >= o0:
            raise ValueError("Young bin must end before start of old bin.")

        # Flexible region spans from end of young fixed bin to start of old
        # fixed bin
        tflex = o0 - y1
        n_ratio = len(logsfr_ratios)
        sfr_ratios = 10**logsfr_ratios
        denom = 1.0 + np.sum(
            [np.prod(sfr_ratios[: i + 1]) for i in range(n_ratio)]
        )
        dt1 = tflex / denom

        # Build absolute age edges: [y0, y1] (young), then flexible bins,
        # then [o0, o1] (old)
        edges = [y0, y1]
        last = y1 + dt1
        edges.append(last)
        for i in range(n_ratio):
            last = last + dt1 * np.prod(sfr_ratios[: i + 1])
            edges.append(last)
        # Ensure we end at the start of the old block,
        # then append the old block end
        edges[-1] = o0
        edges.append(o1)

        agebins = np.log10(np.array([edges[:-1], edges[1:]]).T)
        return agebins

    def _logsfr_ratios_to_masses_flex(self):
        """Convert SFR ratios to masses for flexible bin model."""
        logsfr_ratio_young = self.logsfr_ratio_young
        logsfr_ratio_old = self.logsfr_ratio_old

        abins = self.agebins
        nbins = abins.shape[0] - 2  # Number of flexible bins

        syoung, sold = 10**logsfr_ratio_young, 10**logsfr_ratio_old
        dtyoung, dt1 = 10 ** abins[:2, 1] - 10 ** abins[:2, 0]
        dtn, dtold = 10 ** abins[-2:, 1] - 10 ** abins[-2:, 0]

        mbin = 1 / (syoung * dtyoung / dt1 + sold * dtold / dtn + nbins)
        myoung = syoung * mbin * dtyoung / dt1
        mold = sold * mbin * dtold / dtn
        n_masses = np.full(nbins, mbin)
        return np.concatenate([[myoung], n_masses, [mold]])

    def _setup_sfr_interpolation(self):
        """Setup arrays for SFR interpolation."""
        dt = 10 ** self.agebins[:, 1] - 10 ** self.agebins[:, 0]
        self.sfrs = self.masses / dt
        self.bin_centers = 10 ** (
            (self.agebins[:, 0] + self.agebins[:, 1]) / 2
        )
        self.bin_edges = np.concatenate(
            [10 ** self.agebins[:, 0], [10 ** self.agebins[-1, 1]]]
        )

    def _sfr(self, age):
        """Get the SFR at a given age."""
        if (age < self.min_age) or (age > self.max_age):
            return 0.0

        bin_idx = np.searchsorted(self.bin_edges[1:], age)

        if bin_idx >= len(self.sfrs):
            return 0.0

        return self.sfrs[bin_idx]


class Dirichlet(PiecewiseConstantSFH, Common):
    """A non-parametric SFH with Dirichlet prior on SFR fractions.

    See Leja et al. 2017, 2019 for details on the model.

    This model uses independent Beta-distributed variables that are transformed

    to SFR fractions following a Dirichlet distribution.

    Attributes:
        z_fraction (array-like, optional):
            Array of latent variables from Beta(1,1) distributions.
            Length should be (nbins-1). If None, defaults to zeros.
        agebins (unyt_array, optional):
            Array of shape (N, 2) with age bin edges (with units, not logged).
            If None, uses default 3-bin setup.
        min_age (unyt_quantity):
            The minimum age for SFH truncation.
        max_age (unyt_quantity):
            The maximum age for SFH truncation.

    """

    def __init__(
        self, z_fraction=None, agebins=None, min_age=0 * yr, max_age=1e11 * yr
    ):
        """Initialize the Dirichlet SFH model.

        Args:
            z_fraction (array-like, optional):
                Array of latent variables from Beta(1,1) distributions.
                Length should be (nbins-1). If None, defaults to zeros.
            agebins (unyt_array, optional):
                Array of shape (N, 2) with age bin edges (with units, not
                logged).
                If None, uses default 3-bin setup.
            min_age (unyt_quantity):
                The minimum age for SFH truncation.
            max_age (unyt_quantity):
                The maximum age for SFH truncation.
        """
        # Set default age bins
        if agebins is None:
            agebins = np.array([[0.0, 8.0], [8.0, 9.0], [9.0, 10.0]])
        else:
            assert isinstance(agebins, unyt_array), (
                "agebins must be a unyt_array or convertible to one"
            )
            assert agebins.ndim == 2 and agebins.shape[1] == 2, (
                "agebins must be a 2D array with shape (N, 2)"
            )

            agebins = agebins.to("yr").value
            agebins = np.log10(agebins)

        nbins = agebins.shape[0]
        # Set default z_fraction

        if z_fraction is None:
            z_fraction = np.zeros(nbins - 1)
        else:
            z_fraction = np.array(z_fraction)

        if len(z_fraction) != nbins - 1:
            raise ValueError(
                f"z_fraction must have {nbins - 1} elements"
                f"for {nbins} age bins"
            )

        # Validate z_fraction values are in [0,1]
        if np.any((z_fraction < 0) | (z_fraction > 1)):
            raise ValueError("z_fraction values must be between 0 and 1")

        # Initialize parent

        Common.__init__(
            self,
            name="Dirichlet",
            z_fraction=z_fraction,
            agebins=agebins,
            min_age=min_age,
            max_age=max_age,
        )

        # Store parameters
        self.z_fraction = z_fraction
        self.agebins = agebins
        self.min_age = min_age.to("yr").value
        self.max_age = max_age.to("yr").value

        # Calculate masses
        self.masses = self._zfrac_to_masses()

        # Setup SFR interpolation
        self._setup_sfr_interpolation()

    @classmethod
    def init_from_prior(cls, agebins, loc=1.0, scale=1.0, **kwargs):
        """Initialize Dirichlet SFH from a prior distribution.

        Args:
            agebins (unyt_array):
                Array of shape (N, 2) with age bin edges (with units, not
                logged).
            loc (float):
                Location parameter for the Beta distribution (default: 1.0).
            scale (float):
                Scale parameter for the Beta distribution (default: 1.0).
            **kwargs:
                Additional keyword arguments for the class constructor.
        """
        from scipy.stats import beta

        # Generate uniform random variables between 0 and 1
        value = np.random.uniform(size=agebins.shape[0] - 1)

        # Transform to Beta(1,1) distribution
        z_fraction = beta.ppf(value, a=loc, b=scale)

        return cls(agebins=agebins, z_fraction=z_fraction, **kwargs)

    def _zfrac_to_masses(self):
        """Transform z_fraction variables to masses via Dirichlet prior."""
        # Convert to SFR fractions following Dirichlet transformation

        sfr_fraction = np.zeros(len(self.z_fraction) + 1)
        sfr_fraction[0] = 1.0 - self.z_fraction[0]

        for i in range(1, len(self.z_fraction)):
            sfr_fraction[i] = np.prod(self.z_fraction[:i]) * (
                1.0 - self.z_fraction[i]
            )

        sfr_fraction[-1] = 1 - np.sum(sfr_fraction[:-1])

        # Convert to mass fractions
        time_per_bin = np.diff(10**self.agebins, axis=-1)[:, 0]
        mass_fraction = sfr_fraction * np.array(time_per_bin)
        mass_fraction /= mass_fraction.sum()
        # Check for negative masses
        if (mass_fraction < 0).any():
            idx = mass_fraction < 0
        else:
            idx = np.zeros_like(mass_fraction, dtype=bool)

        if np.allclose(mass_fraction[idx], 0, rtol=1e-8):
            mass_fraction[idx] = 0.0
        else:
            raise ValueError(
                "The input z_fractions are returning negative masses!"
            )

        masses = 1.0 * mass_fraction

        return masses

    def _setup_sfr_interpolation(self):
        """Setup arrays for SFR interpolation."""
        dt = 10 ** self.agebins[:, 1] - 10 ** self.agebins[:, 0]
        self.sfrs = self.masses / dt
        self.bin_centers = 10 ** (
            (self.agebins[:, 0] + self.agebins[:, 1]) / 2
        )
        self.bin_edges = np.concatenate(
            [10 ** self.agebins[:, 0], [10 ** self.agebins[-1, 1]]]
        )

    def _sfr(self, age):
        """Get the SFR at a given age."""
        if (age < self.min_age) or (age > self.max_age):
            return 0.0

        bin_idx = np.searchsorted(self.bin_edges[1:], age)

        if bin_idx >= len(self.sfrs):
            return 0.0

        return self.sfrs[bin_idx]

    def get_sfr_fractions(self):
        """Get the SFR fractions in each bin.

        Returns:
        np.ndarray: The fraction of total SFR in each age bin.
        """
        time_per_bin = np.diff(10**self.agebins, axis=-1)[:, 0]
        sfr_per_bin = self.masses / time_per_bin
        return sfr_per_bin / sfr_per_bin.sum()

    def get_mass_fractions(self):
        """Get the mass fractions in each bin.

        Returns:
        np.ndarray: The fraction of total mass in each age bin.
        """
        return self.masses / self.masses.sum()


class ContinuityPSB(PiecewiseConstantSFH, Common):
    """A non-parametric SFH model for post-starburst galaxies.

    This model, based on Suess et al. (2021), uses a combination of fixed-width
    and flexible-boundary time bins to model the star formation history (SFH).
    A smoothness prior, based on a Student's t-distribution, is applied to the
    logarithmic ratios of SFRs in adjacent time bins.

    The time bins are structured from youngest to oldest as follows:
    1. A single "youngest" bin of variable width `tlast`.
    2. A set of `nflex` bins spanning the time from `tlast` to `tflex`.
    3. A set of `nfixed` bins spanning the time from `tflex` to `max_age`.

    Attributes:
        logsfr_ratio_young (float):
            The log10 ratio of SFR in the youngest bin to the subsequent bin.
        logsfr_ratio_old (np.ndarray):
            An array of log10 SFR ratios for the `nfixed` oldest bins.
        logsfr_ratios (np.ndarray):
            An array of log10 SFR ratios for the `nflex-1`
            intermediate flexible bins.
        tlast (unyt.unyt_quantity):
            The temporal width of the youngest age bin.
        tflex (unyt.unyt_quantity):
            The lookback time marking the transition
            from flexible to fixed bins.
        nflex (int):
            The number of flexible bins.
        nfixed (int):
            The number of fixed oldest bins.
        max_age (unyt.unyt_quantity):
            The age of the Universe at the time of observation,
            which truncates the SFH.
        min_age (unyt.unyt_quantity):
            The age below which the SFH is truncated (typically 0).
    """

    def __init__(
        self,
        logsfr_ratio_young: float = 0.0,
        logsfr_ratio_old: np.ndarray = None,
        logsfr_ratios: np.ndarray = None,
        tlast: unyt_array = 0.2e9 * yr,
        tflex: unyt_array = 2e9 * yr,
        nflex: int = 5,
        nfixed: int = 3,
        min_age: unyt_array = 0 * yr,
        max_age: unyt_array = 13.8e9 * yr,
    ):
        """Initialise the ContinuityPSB SFH model.

        Args:
            logsfr_ratio_young (float):
                Log10(SFR_young/SFR_flex_1). Defaults to 0.0.
            logsfr_ratio_old (np.ndarray, optional):
                Log10(SFR) ratios for the oldest bins.
                Defaults to zeros of size `nfixed`.
            logsfr_ratios (np.ndarray, optional):
                Log10(SFR) ratios for the flexible bins.
                Defaults to zeros of size `nflex-1`.
            tlast (unyt.unyt_quantity):
                Width of the youngest bin. Defaults to 0.2 Gyr.
            tflex (unyt.unyt_quantity):
                Transition time from flexible to fixed bins. Defaults to 2 Gyr.
            nflex (int):
                Number of flexible bins. Defaults to 5.
            nfixed (int):
                Number of fixed oldest bins. Defaults to 3.
            min_age (unyt.unyt_quantity):
                Minimum age for SFH truncation. Defaults to 0 yr.
            max_age (unyt.unyt_quantity):
                Maximum age for SFH truncation (i.e., age of the Universe).
                Defaults to 13.8 Gyr.
        """
        # Set default ratio arrays if not provided
        if logsfr_ratios is None:
            logsfr_ratios = np.zeros(nflex - 1)
        if logsfr_ratio_old is None:
            logsfr_ratio_old = np.zeros(nfixed)

        # Validate the size of input arrays
        if len(logsfr_ratios) != nflex - 1:
            raise ValueError(
                f"logsfr_ratios must have {nflex - 1} "
                f"elements for nflex={nflex}"
            )
        if len(logsfr_ratio_old) != nfixed:
            raise ValueError(
                f"logsfr_ratio_old must have {nfixed} "
                f"elements for nfixed={nfixed}"
            )

        # Initialise the parent class
        Common.__init__(
            self,
            name="ContinuityPSB",
            logsfr_ratio_young=logsfr_ratio_young,
            logsfr_ratio_old=logsfr_ratio_old,
            logsfr_ratios=logsfr_ratios,
            tlast=tlast,
            tflex=tflex,
            nflex=nflex,
            nfixed=nfixed,
            min_age=min_age,
            max_age=max_age,
        )

        # Store parameters, converting time quantities to years
        self.logsfr_ratio_young = logsfr_ratio_young
        self.logsfr_ratio_old = np.array(logsfr_ratio_old)
        self.logsfr_ratios = np.array(logsfr_ratios)
        self.tlast = tlast.to("yr").value
        self.tflex = tflex.to("yr").value
        self.nflex = nflex
        self.nfixed = nfixed
        self.min_age = min_age.to("yr").value
        self.max_age = max_age.to("yr").value

        # Calculate age bins and masses from parameters
        self.agebins = self._calculate_agebins()
        self.masses = self._calculate_masses()

        # Set up attributes for SFR interpolation
        self._setup_sfr_interpolation()

    @classmethod
    def init_from_prior(
        cls,
        nflex: int = 5,
        nfixed: int = 3,
        tflex: unyt_array = 2.0 * Gyr,
        max_age: unyt_array = 13.8 * Gyr,
        student_t_df: float = 2.0,
        student_t_scale: float = 0.3,
        tlast_limits_gyr: tuple = (0.01, 1.5),
        random_seed: int = None,
        **kwargs,
    ):
        """Initialize ContinuityPSB SFH by drawing parameters from priors.

        This method creates an example SFH based on the priors
        defined in the model.
        The `logsfr_ratio*` parameters are drawn from a Student's t-dist,
        and `tlast` is drawn from a uniform (top-hat) distribution.

        Args:
            nflex (int):
                Number of flexible bins. Defaults to 5.
            nfixed (int):
                Number of fixed oldest bins. Defaults to 3.
            tflex (unyt.unyt_quantity):
                Transition time from flexible to fixed bins. Defaults to 2 Gyr.
            max_age (unyt.unyt_quantity):
                Maximum age for SFH truncation. Defaults to 13.8 Gyr.
            student_t_df (float):
                Degrees of freedom for the Student's t-distribution prior.
                Defaults to 2.0.
            student_t_scale (float):
                Scale parameter for the Student's t-distribution prior.
                 Defaults to 0.3.
            tlast_limits_gyr (tuple):
                The (min, max) limits for the uniform prior on `tlast`, in Gyr.
                Defaults to (0.01, 1.5).
            random_seed (int, optional):
                Seed for the random number generator. If None, the draw is
                not reproducible.
            **kwargs:
                Additional keyword arguments to pass to the constructor
                (e.g., `min_age`).

        Returns:
            ContinuityPSB: An instance of the class with parameters
            drawn from priors.
        """
        from scipy.stats import t, uniform

        rng = np.random.default_rng(random_seed)

        # Draw SFR ratios from a Student's t-distribution
        logsfr_ratio_young = t.rvs(
            df=student_t_df, scale=student_t_scale, random_state=rng
        )

        n_flex_ratios = nflex - 1
        logsfr_ratios = (
            t.rvs(
                df=student_t_df,
                scale=student_t_scale,
                size=n_flex_ratios,
                random_state=rng,
            )
            if n_flex_ratios > 0
            else np.array([])
        )

        logsfr_ratio_old = t.rvs(
            df=student_t_df,
            scale=student_t_scale,
            size=nfixed,
            random_state=rng,
        )

        # Draw tlast from a uniform (top-hat) distribution in Gyr
        tlast_min, tlast_max = tlast_limits_gyr
        tlast_gyr = uniform.rvs(
            loc=tlast_min, scale=tlast_max - tlast_min, random_state=rng
        )
        tlast = tlast_gyr * 1e9 * yr  # Convert to unyt_array in years

        # Instantiate the class with the drawn parameters
        return cls(
            logsfr_ratio_young=logsfr_ratio_young,
            logsfr_ratios=logsfr_ratios,
            logsfr_ratio_old=logsfr_ratio_old,
            tlast=tlast,
            tflex=tflex,
            nflex=nflex,
            nfixed=nfixed,
            max_age=max_age,
            **kwargs,
        )

    def _calculate_agebins(self) -> np.ndarray:
        """Calculate the edges of the time bins in years."""
        if self.tlast >= self.tflex:
            raise ValueError("tlast must be less than tflex")
        if self.tflex >= self.max_age:
            raise ValueError("tflex must be less than max_age")

        # Create age bin edges, which are linearly spaced
        #  in the flex and fixed regions
        age_edges = [0.0, self.tlast]
        age_edges.extend(
            np.linspace(self.tlast, self.tflex, self.nflex + 1)[1:]
        )
        age_edges.extend(
            np.linspace(self.tflex, self.max_age, self.nfixed + 1)[1:]
        )
        age_edges = np.array(age_edges)

        return np.array([age_edges[:-1], age_edges[1:]]).T

    def _calculate_masses(self) -> np.ndarray:
        """Convert SFR ratios into the stellar mass formed in each bin."""
        all_logsfr_ratios = np.concatenate(
            [
                [self.logsfr_ratio_young],
                self.logsfr_ratios,
                self.logsfr_ratio_old,
            ]
        )
        sfr_ratios = 10**all_logsfr_ratios

        dt = np.diff(self.agebins, axis=-1).flatten()
        n_bins = len(dt)

        # Calculate SFR in each bin relative to the SFR of the oldest bin
        # We define SFR_i = C_i * SFR_oldest, where C_i are the coefficients
        sfr_coeffs = np.ones(n_bins)
        for i in range(n_bins - 2, -1, -1):
            sfr_coeffs[i] = sfr_coeffs[i + 1] * sfr_ratios[i]

        # Normalize to the total mass (1)
        sfr_oldest = 1 / np.sum(sfr_coeffs * dt)
        sfrs = sfr_coeffs * sfr_oldest
        masses = sfrs * dt

        return masses

    def _setup_sfr_interpolation(self):
        """Set up arrays for efficient SFR interpolation."""
        dt = np.diff(self.agebins, axis=1).flatten()
        # Prevent division by zero for bins with no width
        dt[dt == 0] = 1e-12

        self.sfrs = self.masses / dt
        self.bin_edges = np.concatenate(
            [self.agebins[:, 0], [self.agebins[-1, 1]]]
        )

    def _sfr(self, age: float) -> float:
        """Get the SFR for a given age in years.

        Args:
            age (float): The age at which to evaluate the SFR, in years.

        Returns:
            float: The star formation rate at the given age.
        """
        if not (self.min_age <= age < self.max_age):
            return 0.0

        # Find the appropriate bin for the given age
        bin_idx = np.searchsorted(self.bin_edges, age, side="right") - 1

        if bin_idx < 0:
            return 0.0

        return self.sfrs[bin_idx]


class CombinedSFH(Common):
    """A combined SFH model that uses multiple SFH models.

    This class allows for the combination of different SFH models
    (e.g., Continuity, Dirichlet) into a single SFH model.
    It provides methods to calculate the SFR and mass formed in each bin.

    Attributes:
        sfhs (list):
            List of SFH model instances to combine.
        name (str):
            Name of the combined SFH model.
    """

    def __init__(self, sfhs, weights=None):
        """Initialize the CombinedSFH model.

        Args:
            sfhs (list):
                List of SFH model instances to combine.
            weights (array-like, optional):
                Weights for each model in the combination. Each weight
                multiplies the SFR of its model as it stands (the models are
                not normalised first, so the weights are not mass fractions).
                If None, equal weights are assigned to each model.
        """
        if not isinstance(sfhs, list):
            raise TypeError("sfhs must be a list of SFH model instances")

        for model in sfhs:
            if not isinstance(model, Common):
                raise TypeError(
                    f"Model {model} is not a valid SFH model instance"
                )

        self.sfhs = sfhs
        name = "Combined"

        self.weights = (
            weights if weights is not None else np.ones(len(sfhs)) / len(sfhs)
        )

        if len(self.weights) != len(self.sfhs):
            raise ValueError("weights must have same length as sfhs")

        Common.__init__(self, name=name)

    def _sfr(self, age):
        """Calculate the SFR at a given age by summing models contributions.

        Args:
            age (float):
                Age in years to calculate the SFR.

        Returns:
            float: The total SFR at the given age.
        """
        total_sfr = 0.0
        for model, weight in zip(self.sfhs, self.weights):
            total_sfr += model._sfr(age) * weight
        return total_sfr

    def get_sfr(self, age):
        """Get the total SFR at a given age.

        Args:
            age (float):
                Age in years to calculate the SFR.

        Returns:
            float: The total SFR at the given age.
        """
        return np.sum(
            [
                model.get_sfr(age) * weight
                for model, weight in zip(self.sfhs, self.weights)
            ],
            axis=0,
        )

    def _get_breakpoints(self):
        """Get the breakpoints of every combined model.

        Returns:
            np.ndarray of float:
                The breakpoint ages (in years).
        """
        return np.concatenate(
            [model._get_breakpoints() for model in self.sfhs]
        )

    def get_cdf(self, ages):
        """Get the mass formed between an age of zero and each age.

        Args:
            ages (np.ndarray of float):
                The ages (in years) at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The mass formed up to each age.
        """
        # Without any components no mass is formed
        if len(self.sfhs) == 0:
            return np.zeros_like(np.asarray(ages, dtype=np.float64))

        return np.sum(
            [
                model.get_cdf(ages) * weight
                for model, weight in zip(self.sfhs, self.weights)
            ],
            axis=0,
        )

    def __add__(self, other):
        """Combine two CombinedSFH instances."""
        if isinstance(other, CombinedSFH):
            combined_models = self.sfhs + other.sfhs
            combined_weights = np.concatenate([self.weights, other.weights])
            return CombinedSFH(combined_models, weights=combined_weights)
        elif isinstance(other, Common):
            # Add a single model to the combined SFH
            return CombinedSFH(
                self.sfhs + [other],
                weights=np.concatenate([self.weights, [1.0]]),
            )
        else:
            raise TypeError(f"Cannot add {type(other)} to CombinedSFH")


class Stochastic(Common):
    """A stochastic star formation history drawn as a Gaussian Process.

    This implements the Gaussian Process + Power Spectral Density approach of
    Iyer et al. 2022 (arXiv:2208.05938): fluctuations in log10(SFR) about a
    mean (base) SFH are drawn from a Gaussian Process whose covariance is set
    by a kernel (see synthesizer.parametric.Kernels). A single realisation is
    drawn at initialisation and reconstructed onto a fine grid, after which it
    behaves like any other parametric SFH, i.e. it is integrated over the SFZH
    age bins when building a Stars object.

    The SFR is sampled in cosmic time (time since the Big Bang) and then mapped
    onto stellar age (lookback time) via ``age = t_univ - t_cosmic``, where
    ``t_univ`` is the age of the universe at the requested redshift.

    The variability model lives entirely in the kernel, so new models (e.g. a
    general power-spectral-density or composite multi-timescale kernel) require
    no changes to this class.

    Attributes:
        redshift (float):
            The redshift at which the SFH is observed.
        kernel (Kernels.Kernel):
            The covariance kernel defining the log10(SFR) fluctuations.
        cosmo (astropy.cosmology):
            The cosmology used to compute the age of the universe.
        t_univ (float):
            The age of the universe at the requested redshift (in years). This
            is the maximum stellar age the SFH spans.
        finegrid (np.ndarray of float):
            The stellar age grid (in years, ascending) on which the realisation
            is stored.
        intsfh (np.ndarray of float):
            The star formation rate evaluated on finegrid.
    """

    def __init__(
        self,
        redshift,
        kernel,
        base_sfh="constant",
        n_grid=1000,
        random_seed=None,
        cosmo=None,
    ):
        """Initialise the parent and draw a stochastic SFH realisation.

        Args:
            redshift (float):
                The redshift at which the SFH is observed. Sets the age of the
                universe and hence the time baseline of the SFH.
            kernel (Kernels.Kernel):
                The covariance kernel defining the log10(SFR) fluctuations,
                e.g. Kernels.DampedRandomWalk(sigma=0.3, tau=1 * Gyr).
            base_sfh (str/callable/np.ndarray):
                The mean SFH (in linear SFR) about which fluctuations are drawn
                in log10 space. One of:

                - "constant" (default): a flat mean SFH.
                - a callable f(t_cosmic_yr) -> SFR evaluated on the cosmic time
                  grid.
                - a 1D array of length n_grid giving the mean SFR on the cosmic
                  time grid.

                Only the shape matters; the overall normalisation is set later
                by the initial_mass of the Stars object.
            n_grid (int):
                The number of points in the internal cosmic time grid.
            random_seed (int):
                Seed for the random number generator used to draw the
                realisation. Use a fixed seed for reproducibility.
            cosmo (astropy.cosmology):
                The cosmology used to compute the age of the universe. Defaults
                to astropy.cosmology.Planck18.
        """
        # Validate n_grid early to fail fast on invalid input
        if not isinstance(n_grid, (int, np.integer)) or n_grid <= 0:
            raise ValueError(
                f"n_grid must be a positive integer, got {n_grid!r}."
            )

        # Initialise the parent
        Common.__init__(
            self,
            name="Stochastic",
            redshift=redshift,
            kernel=kernel,
            base_sfh=base_sfh,
            n_grid=n_grid,
            random_seed=random_seed,
        )

        self.redshift = redshift
        self.kernel = kernel

        # Default to Planck18 if no cosmology is provided
        if cosmo is None:
            from astropy.cosmology import Planck18

            cosmo = Planck18
        self.cosmo = cosmo

        # The age of the universe at this redshift, in years
        self.t_univ = cosmo.age(redshift).to("yr").value

        # Draw the realisation and store it on finegrid/intsfh
        self._draw_realisation(base_sfh, n_grid, random_seed)

    def _base_sfh_log10(self, t_cosmic, base_sfh):
        """Evaluate the mean log10(SFR) on the cosmic time grid.

        Args:
            t_cosmic (np.ndarray of float):
                The cosmic time grid (in years).
            base_sfh (str/callable/np.ndarray):
                The mean SFH specification (see __init__).

        Returns:
            np.ndarray of float:
                The mean log10(SFR) on the grid.

        Raises:
            InconsistentArguments: If base_sfh is invalid.
        """
        # A constant mean is flat in log space
        if isinstance(base_sfh, str) and base_sfh == "constant":
            return np.zeros_like(t_cosmic, dtype=np.float64)

        # A callable is evaluated on the grid
        if callable(base_sfh):
            sfr = np.asarray(base_sfh(t_cosmic), dtype=np.float64)
            if sfr.ndim != 1 or sfr.size != t_cosmic.size:
                raise exceptions.InconsistentArguments(
                    "base_sfh callable must return a 1D array of length "
                    f"n_grid ({t_cosmic.size}), got shape {sfr.shape}."
                )
            if np.any(sfr <= 0):
                raise exceptions.InconsistentArguments(
                    "base_sfh must be strictly positive to take log10."
                )
            return np.log10(sfr)

        # An array must match the grid
        if isinstance(base_sfh, (np.ndarray, list, tuple)):
            sfr = np.asarray(base_sfh, dtype=np.float64)
            if sfr.ndim != 1 or sfr.size != t_cosmic.size:
                raise exceptions.InconsistentArguments(
                    "base_sfh array must be 1D with length n_grid "
                    f"({t_cosmic.size}), got shape {sfr.shape}."
                )
            if np.any(sfr <= 0):
                raise exceptions.InconsistentArguments(
                    "base_sfh must be strictly positive to take log10."
                )
            return np.log10(sfr)

        raise exceptions.InconsistentArguments(
            "base_sfh must be 'constant', a callable, or a 1D array."
        )

    def _draw_realisation(self, base_sfh, n_grid, random_seed):
        """Draw a single stochastic SFH realisation and store it on finegrid.

        Args:
            base_sfh (str/callable/np.ndarray):
                The mean SFH specification (see __init__).
            n_grid (int):
                The number of points in the cosmic time grid.
            random_seed (int):
                Seed for the random number generator.
        """
        # The cosmic time grid (yr), from the Big Bang to the observation epoch
        t_cosmic = np.linspace(0.0, self.t_univ, n_grid, dtype=np.float64)

        # The mean log10(SFR) on the grid
        mean_log10_sfr = self._base_sfh_log10(t_cosmic, base_sfh)

        # Draw the log10(SFR) fluctuations from the kernel. A kernel may
        # provide its own (e.g. FFT based) sampler; otherwise fall back to
        # Cholesky on the covariance matrix.
        rng = np.random.default_rng(random_seed)
        if hasattr(self.kernel, "sample"):
            fluctuations = self.kernel.sample(t_cosmic, rng)
        else:
            cov = self.kernel.build_covariance_matrix(t_cosmic)
            fluctuations = _sample_multivariate_normal(cov, rng)

        # Combine the mean and fluctuations in log space, then exponentiate
        sfr_cosmic = 10.0 ** (mean_log10_sfr + fluctuations)

        # Map cosmic time -> stellar age (lookback): age = t_univ - t_cosmic.
        # Flip so the age grid is ascending (required by np.interp downstream).
        age = self.t_univ - t_cosmic
        self.finegrid = np.flip(age).astype(np.float64)
        self.intsfh = np.flip(sfr_cosmic).astype(np.float64)

    def _sfr(self, age):
        """Return the SFR at a given stellar age.

        Args:
            age (float):
                The stellar age (in years) at which to evaluate the SFR.

        Returns:
            float:
                The SFR at the passed age (zero outside the realisation grid).
        """
        return np.interp(age, self.finegrid, self.intsfh, left=0.0, right=0.0)

    def _sfrs(self, ages):
        """Vectorised version of _sfr for multiple ages.

        Args:
            ages (np.ndarray of float):
                The stellar ages (in years) at which to evaluate the SFR.

        Returns:
            np.ndarray of float:
                The SFR at each age.
        """
        return self._sfr(ages)

    def _get_breakpoints(self):
        """Get the ages where the SFR changes, i.e. the fine grid points.

        The SFR is linearly interpolated between the fine grid points, so
        integrating with these as breakpoints is exact.

        Returns:
            np.ndarray of float:
                The breakpoint ages (in years).
        """
        return np.asarray(self.finegrid, dtype=np.float64)
