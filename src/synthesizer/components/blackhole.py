"""A module for holding blackhole emission models.

The class defined here should never be instantiated directly, there are only
ever instantiated by the parametric/particle child classes.
BlackholesComponent is a child class of Component.
"""

import numpy as np
from unyt import G, K, Lsun, Msun, c, cm, deg, km, rad, s, yr
from unyt.physical_constants import stefan_boltzmann_constant

from synthesizer import exceptions
from synthesizer.components.component import Component
from synthesizer.synth_warnings import deprecated, deprecation
from synthesizer.units import (
    Quantity,
    accepts,
    deepcopy_with_shared_units,
    get_quantity_unit,
)
from synthesizer.utils import TableFormatter, scalar_to_array
from synthesizer.utils.precision import convert_array_dtype


def _derived_property(name, derive, doc):
    """Make a property which is derived from others unless set explicitly.

    Deriving the value whenever it's read means it always matches the
    properties it's derived from. An explicit value is used until one of those
    properties is set (see BlackholesComponent.__setattr__), or it's set to
    None.

    Args:
        name (str):
            The name of the property.
        derive (callable):
            A function which takes the black holes and returns the value.
        doc (str):
            The docstring of the property.

    Returns:
        property:
            The property.
    """
    key = f"_{name}_override"

    def getter(self):
        value = self.__dict__.get(key)
        return derive(self) if value is None else value

    def setter(self, value):
        self.__dict__[key] = value

    return property(getter, setter, doc=doc)


def _derive_torus_fraction(black_holes):
    """Get the torus angle as a fraction of 90 degrees."""
    return black_holes.theta_torus.to_value("deg") / 90


def _derive_cosine_inclination(black_holes):
    """Get the cosine of the inclination."""
    if black_holes.inclination is None:
        return None
    return np.cos(black_holes.inclination.to_value("radian"))


def _derive_covering_fraction(black_holes):
    """Get the total covering fraction of the line regions."""
    if black_holes.covering_fraction_blr is None:
        return None
    return black_holes.covering_fraction_blr + (
        black_holes.covering_fraction_nlr
    )


def _derive_escape_fraction(black_holes):
    """Get the fraction of the disc emission missing the line regions."""
    covering_fraction = black_holes.covering_fraction
    return None if covering_fraction is None else 1.0 - covering_fraction


def _derive_transmission_fraction(source):
    """Make a function to get a transmission fraction.

    Args:
        source (str):
            The property holding the fraction of the disc emission which takes
            this path.

    Returns:
        callable:
            A function which takes the black holes and returns the fraction,
            as a scalar if there is only one.
    """

    def derive(black_holes):
        fraction = getattr(black_holes, source)
        if black_holes.covering_fraction_blr is None:
            return None
        return np.ravel(fraction)[0] if np.size(fraction) == 1 else fraction

    return derive


def _derive_random_transmission_fraction(path):
    """Make a function to get a random transmission fraction.

    Args:
        path (str):
            The path of the disc emission: "blr", "nlr" or "escape".

    Returns:
        callable:
            A function which takes the black holes and returns 1 for those
            whose sightline takes this path and 0 for the rest.
    """

    def derive(black_holes):
        draw = black_holes._sightline_draw
        if draw is None or black_holes.covering_fraction_blr is None:
            return None

        # Each black hole's draw lands in the BLR's share of [0, 1), then the
        # NLR's, then the share which escapes
        in_blr = draw < black_holes.covering_fraction_blr
        in_either = draw < black_holes.covering_fraction
        taken = {
            "blr": in_blr,
            "nlr": in_either & ~in_blr,
            "escape": ~(in_either | in_blr),
        }[path].astype(np.float64)
        return taken[0] if taken.size == 1 else taken

    return derive


# The properties each settable property determines, whose explicit values are
# dropped when it's set
_DERIVED_FROM = {
    "inclination": ("cosine_inclination",),
    "theta_torus": ("torus_fraction",),
    **dict.fromkeys(
        ("covering_fraction_blr", "covering_fraction_nlr"),
        (
            "covering_fraction",
            "escape_fraction",
            "transmission_fraction_escape",
            "transmission_fraction_nlr",
            "transmission_fraction_blr",
            "random_transmission_fraction_escape",
            "random_transmission_fraction_nlr",
            "random_transmission_fraction_blr",
        ),
    ),
}

# The properties which can set how fast the black holes accrete. The others
# are calculated from whichever was set last.
_ACCRETION_INPUTS = (
    "accretion_rate",
    "accretion_rate_eddington",
    "bolometric_luminosity",
)


class BlackholesComponent(Component):
    """The parent class for black hole components of a galaxy.

    This class contains the attributes and spectra creation methods which are
    common to both parametric and particle stellar components.

    This should never be instantiated directly, instead it provides the common
    functionality and attributes used by the child parametric and particle
    BlackHole/s classes.

    Setting a property updates those derived from it. Setting the mass or
    epsilon keeps whichever of the accretion rate, Eddington accretion rate or
    bolometric luminosity was set last, and updates the other two. Changing
    the elements of an array in place doesn't update the accretion properties,
    so set the whole array instead.

    Attributes:
        spectra (dict, Sed)
            A dictionary containing black hole spectra.
        mass (np.ndarray of float):
            The mass of each blackhole.
        accretion_rate (np.ndarray of float):
            The accretion rate of each blackhole.
        epsilon (np.ndarray of float):
            The radiative efficiency of the blackhole.
        accretion_rate_eddington (np.ndarray of float):
            The accretion rate expressed as a fraction of the Eddington
            accretion rate.
        inclination (np.ndarray of float):
            The inclination of the blackhole disc.
        spin (np.ndarray of float):
            The dimensionless spin of the blackhole.
        bolometric_luminosity (np.ndarray of float):
            The bolometric luminosity of the blackhole.
        metallicity (np.ndarray of float):
            The metallicity of the blackhole which is assumed for the line
            emitting regions.

    Attributes (For EmissionModels):
        ionisation_parameter_blr (np.ndarray of float):
            The ionisation parameter of the broad line region.
        hydrogen_density_blr (np.ndarray of float):
            The hydrogen density of the broad line region.
        covering_fraction_blr (np.ndarray of float):
            The fraction of disc emission intercepted and reprocessed by the
            broad line region.
        velocity_dispersion_blr (np.ndarray of float):
            The velocity dispersion of the broad line region.
        column_density_blr (np.ndarray of float):
            The log10 of the hydrogen column density of the broad line region
            in cm^-2 (only used by grids with a column density axis).
        ionisation_parameter_nlr (np.ndarray of float):
            The ionisation parameter of the narrow line region.
        hydrogen_density_nlr (np.ndarray of float):
            The hydrogen density of the narrow line region.
        covering_fraction_nlr (np.ndarray of float):
            The fraction of disc emission intercepted and reprocessed by the
            narrow line region.
        velocity_dispersion_nlr (np.ndarray of float):
            The velocity dispersion of the narrow line region.
        blue_bump_temperature (np.ndarray of float):
            The temperature of the big blue bump, which sets where the bump
            turns over at high energies. Used by the cloudy_agn incident
            grids. Can be passed as a kwarg, otherwise it is calculated from
            the mass and accretion rate (see calculate_blue_bump_temperature).
        theta_torus (np.ndarray of float):
            The angle of the torus.
        torus_fraction (np.ndarray of float):
            The fraction of the torus angle to 90 degrees.
        transmission_fraction_escape (np.ndarray of float):
            The deterministic fraction of the disc emission that escapes,
            equal to ``1 - covering_fraction_blr - covering_fraction_nlr``.
        transmission_fraction_nlr (np.ndarray of float):
            The deterministic fraction of the disc emission transmitted
            through the NLR, equal to ``covering_fraction_nlr``.
        transmission_fraction_blr (np.ndarray of float):
            The deterministic fraction of the disc emission transmitted
            through the BLR, equal to ``covering_fraction_blr``.
        random_transmission_fraction_escape (np.ndarray of float):
            A one-hot random realization of the escaping disc fraction.
        random_transmission_fraction_nlr (np.ndarray of float):
            A one-hot random realization of the NLR-transmitted disc fraction.
        random_transmission_fraction_blr (np.ndarray of float):
            A one-hot random realization of the BLR-transmitted disc fraction.
    """

    # Define class level Quantity attributes
    accretion_rate = Quantity("mass_rate")
    inclination = Quantity("angle")
    bolometric_luminosity = Quantity("luminosity")
    eddington_luminosity = Quantity("luminosity_solar")
    shakura_sunyaev_temperature = Quantity("temperature")
    mass = Quantity("mass")

    # Define the properties derived from others
    cosine_inclination = _derived_property(
        "cosine_inclination",
        _derive_cosine_inclination,
        "The cosine of the inclination.",
    )
    torus_fraction = _derived_property(
        "torus_fraction",
        _derive_torus_fraction,
        "The torus angle as a fraction of 90 degrees.",
    )
    covering_fraction = _derived_property(
        "covering_fraction",
        _derive_covering_fraction,
        "The total covering fraction of the line regions.",
    )
    escape_fraction = _derived_property(
        "escape_fraction",
        _derive_escape_fraction,
        "The fraction of the disc emission missing the line regions.",
    )
    transmission_fraction_escape = _derived_property(
        "transmission_fraction_escape",
        _derive_transmission_fraction("escape_fraction"),
        "The fraction of the disc emission which escapes.",
    )
    transmission_fraction_nlr = _derived_property(
        "transmission_fraction_nlr",
        _derive_transmission_fraction("covering_fraction_nlr"),
        "The fraction of the disc emission transmitted through the NLR.",
    )
    transmission_fraction_blr = _derived_property(
        "transmission_fraction_blr",
        _derive_transmission_fraction("covering_fraction_blr"),
        "The fraction of the disc emission transmitted through the BLR.",
    )
    random_transmission_fraction_escape = _derived_property(
        "random_transmission_fraction_escape",
        _derive_random_transmission_fraction("escape"),
        "1 for black holes whose random sightline escapes, otherwise 0.",
    )
    random_transmission_fraction_nlr = _derived_property(
        "random_transmission_fraction_nlr",
        _derive_random_transmission_fraction("nlr"),
        "1 for black holes whose random sightline meets the NLR, otherwise 0.",
    )
    random_transmission_fraction_blr = _derived_property(
        "random_transmission_fraction_blr",
        _derive_random_transmission_fraction("blr"),
        "1 for black holes whose random sightline meets the BLR, otherwise 0.",
    )

    # There are few enough black holes that storing their grid weights isn't
    # worth the risk of using them after a property has changed
    _cache_grid_weights = False

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    @accepts(
        mass=Msun.in_base("galactic"),
        accretion_rate=Msun.in_base("galactic") / yr,
        inclination=deg,
        bolometric_luminosity=Lsun,
        hydrogen_density_blr=cm**-3,
        hydrogen_density_nlr=cm**-3,
        velocity_dispersion_blr=km / s,
        velocity_dispersion_nlr=km / s,
        theta_torus=deg,
    )
    def __init__(
        self,
        fesc,
        mass=None,
        accretion_rate=None,
        epsilon=0.1,
        accretion_rate_eddington=None,
        inclination=None,
        spin=None,
        bolometric_luminosity=None,
        metallicity=None,
        ionisation_parameter_blr=0.1,
        hydrogen_density_blr=None,
        covering_fraction_blr=0.1,
        velocity_dispersion_blr=None,
        ionisation_parameter_nlr=0.01,
        hydrogen_density_nlr=None,
        covering_fraction_nlr=0.1,
        velocity_dispersion_nlr=None,
        theta_torus=None,
        column_density_blr=23.0,
        **kwargs,
    ):
        """Initialise the BlackholeComponent.

        Where they're not provided missing quantities are automatically
        calculated. Not all parameters need to be set for every emission model.

        Args:
            fesc (float):
                The escape fraction of the blackhole.
            mass (np.ndarray of float):
                The mass of each blackhole.
            accretion_rate (np.ndarray of float):
                The accretion rate of each blackhole.
            epsilon (np.ndarray of float):
                The radiative efficiency of the blackhole.
            accretion_rate_eddington (np.ndarray of float):
                The accretion rate expressed as a fraction of the Eddington
                accretion rate.
            inclination (np.ndarray of float):
                The inclination of the blackhole disc.
            spin (np.ndarray of float):
                The dimensionless spin of the blackhole.
            bolometric_luminosity (np.ndarray of float):
                The bolometric luminosity of the blackhole.
            metallicity (np.ndarray of float):
                The metallicity of the blackhole which is assumed for the line
                emitting regions.
            ionisation_parameter_blr (np.ndarray of float):
                The ionisation parameter of the broad line region.
            hydrogen_density_blr (np.ndarray of float):
                The hydrogen density of the broad line region.
            covering_fraction_blr (np.ndarray of float):
                The fraction of disc emission intercepted and reprocessed by
                the broad line region.
            velocity_dispersion_blr (np.ndarray of float):
                The velocity dispersion of the broad line region.
            ionisation_parameter_nlr (np.ndarray of float):
                The ionisation parameter of the narrow line region.
            hydrogen_density_nlr (np.ndarray of float):
                The hydrogen density of the narrow line region.
            covering_fraction_nlr (np.ndarray of float):
                The fraction of disc emission intercepted and reprocessed by
                the narrow line region.
            velocity_dispersion_nlr (np.ndarray of float):
                The velocity dispersion of the narrow line region.
            theta_torus (np.ndarray of float):
                The angle of the torus.
            column_density_blr (np.ndarray of float):
                The log10 of the hydrogen column density of the broad line
                region in cm^-2. Only used by grids with a column density
                axis.
            **kwargs (dict):
                Any other parameter for the emission models can be provided as
                kwargs.
        """
        # Initialise the parent class (this also sets the kwargs)
        Component.__init__(self, "BlackHoles", fesc, **kwargs)

        # Save the black hole properties
        self.mass = mass
        self.accretion_rate = accretion_rate
        self.epsilon = epsilon
        self.accretion_rate_eddington = accretion_rate_eddington
        self.spin = spin
        self.bolometric_luminosity = bolometric_luminosity
        self.metallicity = metallicity

        # Below we attach all the possible attributes that could be needed by
        # the emission models. Defaults with units are made here, since one
        # made in the signature would be shared by every black hole.

        # Set BLR attributes
        self.ionisation_parameter_blr = ionisation_parameter_blr
        self.hydrogen_density_blr = (
            hydrogen_density_blr
            if hydrogen_density_blr is not None
            else 1e9 / cm**3
        )
        self.covering_fraction_blr = covering_fraction_blr
        self.velocity_dispersion_blr = (
            velocity_dispersion_blr
            if velocity_dispersion_blr is not None
            else 2000 * km / s
        )
        self.column_density_blr = column_density_blr

        # Set NLR attributes
        self.ionisation_parameter_nlr = ionisation_parameter_nlr
        self.hydrogen_density_nlr = (
            hydrogen_density_nlr
            if hydrogen_density_nlr is not None
            else 1e4 / cm**3
        )
        self.covering_fraction_nlr = covering_fraction_nlr
        self.velocity_dispersion_nlr = (
            velocity_dispersion_nlr
            if velocity_dispersion_nlr is not None
            else 500 * km / s
        )

        # Check the covering fractions, and draw the random number which
        # decides the path each black hole's disc emission takes when using
        # random sightlines.
        self._sightline_draw = None
        if covering_fraction_blr is not None:
            self._check_covering_fractions()
            self._sightline_draw = np.random.uniform(
                size=max(
                    np.size(mass),
                    np.size(covering_fraction_blr),
                    np.size(covering_fraction_nlr),
                )
            )

        # The inclination of the black hole disc, which can be given by its
        # cosine instead
        cosine_inclination = self.__dict__.get("_cosine_inclination_override")
        if inclination is None and cosine_inclination is not None:
            inclination = np.arccos(cosine_inclination) * rad
        elif cosine_inclination is not None:
            raise exceptions.InconsistentArguments(
                "Both inclination and cosine_inclination provided but that is "
                "confusing. Provide one or the other!"
            )
        self.inclination = (
            inclination if inclination is not None else 0.0 * deg
        )

        # The angle of the torus
        self.theta_torus = theta_torus if theta_torus is not None else 10 * deg

        # Check to make sure that both accretion rate and bolometric luminosity
        # haven't been provided because that could be confusing.
        if (self.accretion_rate is not None) and (
            self.bolometric_luminosity is not None
        ):
            raise exceptions.InconsistentArguments(
                """Both accretion rate and bolometric luminosity provided but
                that is confusing. Provide one or the other!"""
            )
        if (self.accretion_rate_eddington is not None) and (
            self.bolometric_luminosity is not None
        ):
            raise exceptions.InconsistentArguments(
                """Both accretion rate (in terms of Eddington) and bolometric
                luminosity provided but that is confusing. Provide one or
                the other!"""
            )

        # Ensure that both accretion_rate and accretion_rate_eddington are not
        # provided, this is also confusing.
        if (self.accretion_rate is not None) and (
            self.accretion_rate_eddington is not None
        ):
            raise exceptions.InconsistentArguments(
                """Both accretion rate and accretion rate in terms of
                Eddington provided but that is confusing. Provide one or the
                other!"""
            )

        # Calculate the rest of the accretion properties from the one given. A
        # blue_bump_temperature passed as a kwarg is kept as it is.
        self._accretion_input = next(
            (
                name
                for name in _ACCRETION_INPUTS
                if getattr(self, name) is not None
            ),
            None,
        )
        self._fixed_blue_bump = (
            getattr(self, "blue_bump_temperature", None) is not None
        )
        self._update_accretion()

        # From now on, setting a property updates those derived from it
        self._update_on_set = True

    def __setattr__(self, name, value):
        """Set an attribute, updating any properties derived from it.

        Args:
            name (str):
                The name of the attribute.
            value (Any):
                The value to set.
        """
        super().__setattr__(name, value)

        # Nothing to update until we've been initialised, or when it's a
        # derived value which is being set
        if not self.__dict__.get("_update_on_set", False):
            return

        # Drop any explicit values of the properties this one determines
        for derived in _DERIVED_FROM.get(name, ()):
            setattr(self, derived, None)

        # Update the accretion properties
        if name in _ACCRETION_INPUTS:
            self._accretion_input = name
            self._update_accretion()
        elif name in ("mass", "epsilon"):
            self._update_accretion()

    def _set_derived(self, name, value):
        """Set a calculated property without updating any others.

        Args:
            name (str):
                The name of the property.
            value (unyt_array/np.ndarray):
                The calculated value.
        """
        update_on_set = self.__dict__.get("_update_on_set", False)
        self._update_on_set = False
        try:
            setattr(self, name, value)
        finally:
            self._update_on_set = update_on_set

    def _check_covering_fractions(self):
        """Check the covering fractions are valid.

        Raises:
            InconsistentArguments:
                If only the BLR has a covering fraction, they have different
                lengths, or they (or their sum) aren't between 0 and 1.
        """
        if self.covering_fraction_nlr is None:
            raise exceptions.InconsistentArguments(
                "covering_fraction_nlr must be provided when "
                "covering_fraction_blr is set"
            )
        blr = scalar_to_array(self.covering_fraction_blr)
        nlr = scalar_to_array(self.covering_fraction_nlr)
        if len(blr) != len(nlr):
            raise exceptions.InconsistentArguments(
                f"covering_fraction_blr (length {len(blr)}) and "
                f"covering_fraction_nlr (length {len(nlr)}) must have the "
                "same length"
            )
        for name, fraction in (("blr", blr), ("nlr", nlr)):
            if np.any((fraction < 0.0) | (fraction > 1.0)):
                raise exceptions.InconsistentArguments(
                    f"covering_fraction_{name} must be between 0.0 and 1.0"
                )
        if np.any(blr + nlr > 1.0):
            raise exceptions.InconsistentArguments(
                "Sum of BLR and NLR covering fractions cannot exceed 1.0"
            )

    def _update_accretion(self):
        """Calculate the accretion properties from the one which was set."""
        if self.mass is None:
            return
        self.calculate_eddington_luminosity()
        if self.epsilon is None:
            return

        # Get the accretion rate if that isn't what we were given
        given = self._accretion_input
        if given is None or getattr(self, given) is None:
            return
        if given == "accretion_rate_eddington":
            self.calculate_accretion_rate()
        elif given == "bolometric_luminosity":
            self._set_derived(
                "accretion_rate",
                convert_array_dtype(
                    self.bolometric_luminosity / (self.epsilon * c**2),
                    self.mass.dtype,
                ),
            )

        # Then get everything else from the accretion rate
        if given != "bolometric_luminosity":
            self.calculate_bolometric_luminosity()
        self.calculate_shakura_sunyaev_temperature()
        if not self._fixed_blue_bump:
            self.calculate_blue_bump_temperature()
        self.calculate_eddington_ratio()
        self.calculate_accretion_rate_eddington()

    def calculate_accretion_rate(self):
        """Calculate the black hole accretion rate from the eddington ratio.

        This is used when accretion rate is provided in terms of the Eddington
        ratio and not the explicit accretion rate.


        Returns:
            unyt_array:
                The black hole accretion rate
        """
        self._set_derived(
            "accretion_rate",
            convert_array_dtype(
                self.accretion_rate_eddington
                * self.eddington_luminosity
                / (self.epsilon * c**2),
                self.mass.dtype,
            ),
        )

        return self.accretion_rate

    def calculate_bolometric_luminosity(self):
        """Calculate the black hole bolometric luminosity.

        Returns:
            unyt_array:
                The black hole bolometric luminosity
        """
        # Derived properties keep the precision of the masses
        self._set_derived(
            "bolometric_luminosity",
            convert_array_dtype(
                (self.epsilon * self.accretion_rate * c**2).to(
                    get_quantity_unit(self, "bolometric_luminosity"),
                ),
                self.mass.dtype,
            ),
        )

        return self.bolometric_luminosity

    def calculate_eddington_luminosity(self):
        """Calculate the eddington luminosity of the black hole.

        Returns:
            unyt_array
                The black hole eddington luminosity in solar luminosities
        """
        # The Eddington luminosity is given by:
        # L_Edd = 4*pi*G*mp*c*M/sigma_thompson = 1.257e38 * M/Msun erg/s
        # Converting to solar luminosities:
        # L_Edd = 1.257e38 / 3.828e33 = 3.284e4 Lsun/Msun
        self.eddington_luminosity = 3.284e4 * self._mass * Lsun

        return self.eddington_luminosity

    def calculate_eddington_ratio(self):
        """Calculate the eddington ratio of the black hole.

        Returns:
            unyt_array:
                The black hole eddington ratio
        """
        # Dividing the luminosities cancels their units. NOTE: to_value makes
        # a copy, which is fine for these small per-blackhole arrays.
        self.eddington_ratio = convert_array_dtype(
            (self.bolometric_luminosity / self.eddington_luminosity).to_value(
                "dimensionless",
            ),
            self.mass.dtype,
        )

        return self.eddington_ratio

    def calculate_shakura_sunyaev_temperature(self):
        """Calculate the black hole Shakura-Sunyaev temperature.

        This is the characteristic temperature of a Shakura and Sunyaev
        (1973) thin accretion disc with its inner edge at 6 GM/c^2,
        T* = [3 G M Mdot / (8 pi sigma r_in^3)]^(1/4).

        Returns:
            unyt_array:
                The black hole Shakura-Sunyaev temperature
        """
        # Calculate the Shakura-Sunyaev temperature
        self.shakura_sunyaev_temperature = (
            2.24e9 * self._accretion_rate ** (1 / 4) * self._mass**-0.5
        )

        return self.shakura_sunyaev_temperature

    @property
    def bb_temperature(self):
        """Get the Shakura-Sunyaev temperature.

        Deprecated alias for shakura_sunyaev_temperature.

        Returns:
            unyt_array:
                The black hole Shakura-Sunyaev temperature.
        """
        deprecation(
            "`bb_temperature` is deprecated and will be removed in version "
            "1.4.0. Use `shakura_sunyaev_temperature` instead."
        )
        return self.shakura_sunyaev_temperature

    @bb_temperature.setter
    def bb_temperature(self, value):
        """Set the Shakura-Sunyaev temperature.

        Deprecated alias for shakura_sunyaev_temperature.

        Args:
            value (unyt_array):
                The black hole Shakura-Sunyaev temperature.
        """
        deprecation(
            "`bb_temperature` is deprecated and will be removed in version "
            "1.4.0. Use `shakura_sunyaev_temperature` instead."
        )
        self.shakura_sunyaev_temperature = value

    @deprecated(
        "is deprecated and will be removed in version 1.4.0. "
        "Use calculate_shakura_sunyaev_temperature instead."
    )
    def calculate_bb_temperature(self):
        """Calculate the Shakura-Sunyaev temperature.

        Deprecated alias for calculate_shakura_sunyaev_temperature.

        Returns:
            unyt_array:
                The black hole Shakura-Sunyaev temperature.
        """
        return self.calculate_shakura_sunyaev_temperature()

    def calculate_blue_bump_temperature(self):
        """Calculate the black hole blue bump temperature.

        This is the temperature of the big blue bump in the AGN continuum,
        f_nu ~ nu^alpha_uv exp(-h nu / k T), so it sets where the bump turns
        over at high energies. It is the first parameter of cloudy's agn
        command, and an axis of the cloudy_agn incident grids in syncretize.

        The temperature is calculated following Inayoshi and Maiolino (2025)
        (https://ui.adsabs.harvard.edu/abs/arXiv:2409.07805/abstract).

        Returns:
            unyt_array:
                The black hole blue bump temperature.
        """
        # The radius and the inner edge of the disc
        radius = 20 * G * self.mass / c**2
        inner_radius = 6 * G * self.mass / c**2

        # Calculate the temperature of the disc at this radius
        temperature = (
            3
            * G
            * self.mass
            * self.accretion_rate
            / (8 * np.pi * stefan_boltzmann_constant * radius**3)
            * (1 - np.sqrt(inner_radius / radius))
        ) ** (1 / 4)

        # Derived properties keep the precision of the masses
        self.blue_bump_temperature = convert_array_dtype(
            temperature.to(K),
            self.mass.dtype,
        )

        return self.blue_bump_temperature

    def calculate_accretion_rate_eddington(self):
        """Calculate the black hole accretion in units of the Eddington rate.

        Returns:
            unyt_array
                The black hole accretion rate in units of the Eddington rate.
        """
        # Dividing the luminosities cancels their units. NOTE: to_value makes
        # a copy, which is fine for these small per-blackhole arrays.
        self._set_derived(
            "accretion_rate_eddington",
            convert_array_dtype(
                (
                    self.bolometric_luminosity / self.eddington_luminosity
                ).to_value(
                    "dimensionless",
                ),
                self.mass.dtype,
            ),
        )

        return self.accretion_rate_eddington

    def __str__(self):
        """Return a string representation of the particle object.

        Returns:
            table (str):
                A string representation of the particle object.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("Black Holes")

    def calculate_circular_velocity(self, radial_distance):
        r"""Calculate the circular velocity.

        v_c(r) = \\sqrt{\frac{G M(<r)}{r}}.

        Args:
            radial_distance (np.ndarray of float):
                The distance from the blackhole.

        Returns:
             unyt_array:
                The circular velocity at the radial distance.
        """
        return np.sqrt(G * self.mass / radial_distance)

    def calculate_schwarzschild_radius(self):
        r"""Calculate the Schwarzschild radius of the blackhole(s).

        R_{\rm s} = \frac{2GM}{c^2}

        Returns:
             unyt_array:
                The Schwarzschild radius.
        """
        return 2 * G * self.mass / c**2

    def calculate_integrated_ionising_luminosity(self):
        """Calculates the integrated ionising luminosity of the blackhole(s).

        This requires that the disc_incident spectra be available.

        Returns:
             unyt_array:
                The ionising photon production rate (s^-1).
        """
        if "disc_incident" in self.spectra.keys():
            return self.spectra[
                "disc_incident"
            ].calculate_ionising_photon_production_rate()
        else:
            raise exceptions.MissingSpectraType(
                "It is necessary to first calculate the disc_incident spectra "
                "before calculating the ionising luminosity"
            )

    def calculate_ionisation_parameter(
        self, radial_distance, hydrogen_density
    ):
        r"""Calculate the ionisation parameter.

        Calculates the ionising parameter (U) at radial_distance for the given
        hydrogen_density.

        U = \frac{Q_{\mathrm{H}}}{4\pi r^{2} n_{\mathrm{H}} c}

        Args:
            radial_distance (np.ndarray of float):
                The distance from the blackhole.
            hydrogen_density (np.ndarray of float):
                The hydrogen density at radial_distance.

        Returns:
             unyt_array:
                The ionisation parameter.
        """
        ionising_luminosity = self.calculate_ionising_luminosity()

        return ionising_luminosity / (
            4 * np.pi * radial_distance**2 * hydrogen_density * c
        )
