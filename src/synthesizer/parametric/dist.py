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
from zero (or is dropped if the first point is negative) and weight above the
last point is dropped. A warning is raised if more than 1% of the weight is
dropped.

A parameter can also be an array, which gives one distribution per element:
get_cdf and get_bin_weights then return an array of the parameters' shape
with a trailing axis for the values.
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
        name (str):
            The name of this distribution. This is set by the child and
            encodes the type of the distribution. Possible values are
            defined in parametrisations above.
        parameters (dict):
            A dictionary containing the parameters of the distribution.
    """

    def __init__(self, name, **kwargs):
        """Initialise the parent.

        Args:
            name (str):
                The name of this distribution. This is set by the child and
                encodes the type of the distribution. Possible values are
                defined in parametrisations above.
            **kwargs (dict):
                The parameters of the distribution.
        """
        # Set the name string
        self.name = name

        # Store the parameters (defined as kwargs)
        self.parameters = kwargs

    def __str__(self):
        """Print basic summary of the distribution.

        Returns:
            str:
                The summary.
        """
        pstr = ""
        pstr += "-" * 10 + "\n"
        pstr += "SUMMARY OF PARAMETERISED DISTRIBUTION" + "\n"
        pstr += str(self.__class__) + "\n"
        for parameter_name, parameter_value in self.parameters.items():
            pstr += f"{parameter_name}: {parameter_value}" + "\n"
        pstr += "-" * 10 + "\n"
        return pstr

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
        Common.__init__(self, name="Normal", mean=mean, sigma=sigma)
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
        return 0.5 * (1.0 + erf((values - _get_param(self.mean)) / scale))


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
        Common.__init__(
            self, name="LogNormal", log10mean=log10mean, sigma=sigma
        )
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
            x = (np.log10(values) - _get_param(self.log10mean)) / (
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
            The width without units (see _get_param).

    Raises:
        InconsistentArguments:
            If the width isn't positive or is a function.
    """
    # Strip any units, then make sure we have a width to work with
    sigma = _get_param(sigma)
    if not np.all(sigma > 0):
        raise exceptions.InconsistentArguments(
            "The sigma of a distribution must be positive."
        )
    return sigma


def _get_param(value):
    """Get a parameter as floats that broadcast against the values.

    Args:
        value (float/np.ndarray/unyt_array):
            The parameter.

    Returns:
        np.ndarray of float:
            The parameter without units. An array gets a trailing axis, so
            each element is its own distribution over the values.

    Raises:
        InconsistentArguments:
            If the parameter is a function.
    """
    # A distribution that varies is a function returning the distribution,
    # not a distribution of functions
    if callable(value):
        raise exceptions.InconsistentArguments(
            "The parameters of a distribution must be numbers, not "
            "functions. Pass a function returning the distribution instead."
        )

    # Strip any units, a single number broadcasts as it is
    value = _to_float(value)
    return value[..., None] if value.ndim > 0 else value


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
