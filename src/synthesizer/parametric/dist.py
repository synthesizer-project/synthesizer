"""A submodule for distributions along any axis of a parametric population.

NOTE: This module is imported as Dist in parametric.__init__ enabling the
      syntax shown below.

These describe how the mass of a parametric Stars is distributed along an
axis other than its ages (see SFH) and metallicities (see ZDist), e.g. the
ionisation parameter of a nebular grid. A distribution is given alongside
the axis it is defined on:

Example usage:

    from synthesizer.parametric import Dist

    stars = Stars(
        log10ages,
        metallicities,
        ionisation_parameter=np.logspace(-4, -1, 10),
        ionisation_parameter_dist=Dist.LogNormal(log10mean=-2.5, sigma=0.3),
        ...
    )

The parameters are plain numbers in the units of the axis. The points of the
axis should span the distribution, weight below the first point goes in a bin
from zero and weight above the last point is dropped.

Any parameter can instead be a function of the stars' age. It is called once
with the ages of every sample (a unyt_array in yr), so it must be vectorised
(e.g. use np.exp rather than math.exp).
"""

import numpy as np
from scipy.special import erf

from synthesizer import exceptions
from synthesizer.utils.util_funcs import get_attr_unit_conversion

# Define a list of the available parametrisations
parametrisations = (
    "Normal",
    "LogNormal",
)


class Common:
    """The parent class for all distributions.

    Attributes:
        parameters (dict):
            A dictionary containing the parameters of the distribution.
    """

    def __init__(self, **kwargs):
        """Initialise the parent.

        Args:
            **kwargs (dict):
                The parameters of the distribution.
        """
        # Store the parameters (defined as kwargs)
        self.parameters = kwargs

    @property
    def depends_on_age(self):
        """Whether any parameter is a function of the stars' age.

        Returns:
            bool:
                True if any parameter is callable.
        """
        return any(callable(value) for value in self.parameters.values())

    def at_age(self, age):
        """Get this distribution with its parameters evaluated at an age.

        Args:
            age (unyt_quantity/unyt_array):
                The age of the stars. An array of ages gives each evaluated
                parameter a trailing axis, so get_cdf and get_bin_weights of
                a closed form distribution broadcast to age.shape + (n,).

        Returns:
            Common:
                A distribution of the same type with fixed parameters.
        """
        # Evaluate every function of age once over all the ages, adding a
        # trailing axis for the values when given an array of ages
        trailing = (Ellipsis, None) if np.ndim(age) > 0 else Ellipsis
        return type(self)(
            **{
                name: (
                    _to_float(value(age))[trailing]
                    if callable(value)
                    else value
                )
                for name, value in self.parameters.items()
            }
        )

    def get_cdf(self, values):
        """Prototype for the child defined cumulative distributions.

        Args:
            values (np.ndarray of float):
                The values at which to evaluate the CDF.

        Raises:
            UnimplementedFunctionality:
                Always, a child must define its own CDF.
        """
        raise exceptions.UnimplementedFunctionality(
            "This should never be called from the parent."
            " How did you get here!?"
        )

    def get_bin_weights(self, edges):
        """Get the weight of each bin.

        Args:
            edges (np.ndarray of float):
                The bin edges.

        Returns:
            np.ndarray of float:
                The integrated weight in each bin.
        """
        return np.diff(self.get_cdf(edges))


class Normal(Common):
    """A normal distribution.

    Attributes:
        mean (float):
            The mean of the distribution.
        sigma (float):
            The standard deviation of the distribution.
    """

    def __init__(self, mean, sigma):
        """Initialise the distribution and parent.

        Args:
            mean (float):
                The mean of the distribution.
            sigma (float):
                The standard deviation of the distribution.
        """
        # Instantiate the parent and store the parameters
        Common.__init__(self, mean=mean, sigma=sigma)
        self.mean = mean
        self.sigma = sigma

    def get_cdf(self, values):
        """Get the weight below each value.

        Args:
            values (np.ndarray of float):
                The values at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The integrated weight up to each value.
        """
        # The CDF of a normal
        values = np.asarray(values, dtype=np.float64)
        scale = _check_sigma(self.sigma) * np.sqrt(2.0)
        return 0.5 * (1.0 + erf((values - _to_float(self.mean)) / scale))


class LogNormal(Common):
    """A log-normal distribution.

    Attributes:
        log10mean (float):
            The mean of log10(value), i.e. the log10 of the median value.
        sigma (float):
            The standard deviation of log10(value) in dex.
    """

    def __init__(self, log10mean, sigma):
        """Initialise the distribution and parent.

        Args:
            log10mean (float):
                The mean of log10(value), i.e. the log10 of the median value.
            sigma (float):
                The standard deviation of log10(value) in dex.
        """
        # Instantiate the parent and store the parameters
        Common.__init__(self, log10mean=log10mean, sigma=sigma)
        self.log10mean = log10mean
        self.sigma = sigma

    def get_cdf(self, values):
        """Get the weight between zero and each value.

        Args:
            values (np.ndarray of float):
                The (linear) values at which to evaluate the CDF.

        Returns:
            np.ndarray of float:
                The integrated weight up to each value.
        """
        # The CDF of a normal in log10 of the value (log10 of zero or less
        # is ignored, the CDF is zero there)
        values = np.asarray(values, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (np.log10(values) - _to_float(self.log10mean)) / (
                _check_sigma(self.sigma) * np.sqrt(2.0)
            )
        return np.where(values > 0, 0.5 * (1.0 + erf(x)), 0.0)


def _check_sigma(sigma):
    """Get the width of a distribution as floats, making sure it's positive.

    Args:
        sigma (float/np.ndarray/unyt_array):
            The width.

    Returns:
        np.ndarray of float:
            The width without units.

    Raises:
        InconsistentArguments:
            If the width isn't positive.
    """
    # Strip any units, then make sure we have a width to work with
    sigma = _to_float(sigma)
    if not np.all(sigma > 0):
        raise exceptions.InconsistentArguments(
            "The sigma of a distribution must be positive."
        )
    return sigma


def _to_float(value):
    """Convert a (possibly dimensionless unyt) value to floats.

    Args:
        value (float/np.ndarray/unyt_array):
            The value.

    Returns:
        np.ndarray of float:
            The value without units.
    """
    # Strip any (dimensionless) units without copying, scaling if needs be
    if hasattr(value, "units"):
        value = value.ndview * get_attr_unit_conversion(
            value.units, "dimensionless"
        )
    return np.asarray(value, dtype=np.float64)
