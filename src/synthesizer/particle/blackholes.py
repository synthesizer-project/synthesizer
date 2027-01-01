"""A module for working with arrays of black holes.

Contains the BlackHoles class for use with particle based systems. This houses
all the data detailing collections of black hole particles. Each property is
stored in (N_bh, ) shaped arrays for efficiency.

When instantiate a BlackHoles object a myriad of extra optional properties can
be set by providing them as keyword arguments.

Example usages:

    bhs = BlackHoles(masses, metallicities,
                     redshift=redshift, accretion_rate=accretion_rate, ...)
"""

import numpy as np
from unyt import (
    Mpc,
    Msun,
    cm,
    deg,
    km,
    rad,
    s,
    yr,
)

from synthesizer import exceptions
from synthesizer.components.blackhole import BlackholesComponent
from synthesizer.particle.particles import Particles
from synthesizer.units import Quantity, accepts
from synthesizer.utils import scalar_to_array


def _alias(name):
    """Make a property which is another name for an attribute.

    Args:
        name (str):
            The name of the attribute.

    Returns:
        property:
            The property, which reads and sets the attribute.
    """

    def getter(self):
        return getattr(self, name)

    def setter(self, value):
        setattr(self, name, value)

    return property(getter, setter, doc=f"Another name for {name}.")


class BlackHoles(Particles, BlackholesComponent):
    """The particle BlackHoles class.

    This contains all data a collection of black
    holes could contain. It inherits from the base Particles class holding
    attributes and methods common to all particle types.

    The BlackHoles class can be handed to methods elsewhere to pass information
    about the stars needed in other computations. For example a Galaxy object
    can be initialised with a BlackHoles object for use with any of the Galaxy
    helper methods.
    Note that due to the many possible operations, this class has a large
    number ofoptional attributes which are set to None if not provided.

    Attributes:
        nbh (int):
            The number of black hole particles in the object.
        smoothing_lengths (np.ndarray of float):
            The smoothing length describing the black holes neighbour kernel.
        particle_spectra (dict):
            A dictionary of Sed objects containing any of the generated
            particle spectra.
    """

    # Define quantities
    smoothing_lengths = Quantity("spatial")

    # The properties are stored under their singular names, shared with the
    # parametric BlackHole. These plural names read and set the same values.
    masses = _alias("mass")
    _masses = _alias("_mass")
    accretion_rates = _alias("accretion_rate")
    accretion_rates_eddington = _alias("accretion_rate_eddington")
    epsilons = _alias("epsilon")
    metallicities = _alias("metallicity")
    spins = _alias("spin")
    inclinations = _alias("inclination")
    bolometric_luminosities = _alias("bolometric_luminosity")
    blue_bump_temperatures = _alias("blue_bump_temperature")

    @accepts(
        masses=Msun.in_base("galactic"),
        accretion_rates=Msun.in_base("galactic") / yr,
        inclinations=deg,
        coordinates=Mpc,
        velocities=km / s,
        softening_length=Mpc,
        smoothing_lengths=Mpc,
        centre=Mpc,
        hydrogen_density_blr=1 / cm**3,
        hydrogen_density_nlr=1 / cm**3,
        velocity_dispersion_blr=km / s,
        velocity_dispersion_nlr=km / s,
        theta_torus=deg,
    )
    def __init__(
        self,
        masses,
        accretion_rates=None,
        accretion_rates_eddington=None,
        epsilons=0.1,
        inclinations=None,
        spins=None,
        metallicities=None,
        redshift=None,
        coordinates=None,
        velocities=None,
        softening_lengths=None,
        smoothing_lengths=None,
        centre=None,
        ionisation_parameter_blr=0.1,
        hydrogen_density_blr=None,
        covering_fraction_blr=0.1,
        velocity_dispersion_blr=None,
        ionisation_parameter_nlr=0.01,
        hydrogen_density_nlr=None,
        covering_fraction_nlr=0.1,
        velocity_dispersion_nlr=None,
        theta_torus=None,
        tau_v=None,
        fesc=None,
        kernel_gamma=1.0,
        column_density_blr=23.0,
        **kwargs,
    ):
        """Intialise the BlackHoles instance.

        Args:
            masses (np.ndarray of float):
                The mass of each particle in Msun.
            accretion_rates (np.ndarray of float):
                The accretion rate of the/each black hole in Msun/yr. No need
                to provide both this and accretion_rates_eddington.
            accretion_rates_eddington (np.ndarray of float):
                The accretion rate in terms of the Eddington accretion rate.
                No need to provide both this and accretion_rates.
            epsilons (np.ndarray of float):
                The radiative efficiency. By default set to 0.1.
            inclinations (np.ndarray of float):
                The inclination of the black hole. Necessary for many emission
                models.
            spins (np.ndarray of float):
                The spin of the black hole. Necessary for many emission
                models.
            metallicities (np.ndarray of float):
                The metallicity of the region surrounding the/each black hole.
            redshift (float):
                The redshift/s of the black hole particles.
            coordinates (np.ndarray of float):
                The 3D positions of the particles.
            velocities (np.ndarray of float):
                The 3D velocities of the particles.
            softening_lengths (float):
                The physical gravitational softening length.
            smoothing_lengths (np.ndarray of float):
                The smoothing length describing the black holes neighbour
                kernel.
            kernel_gamma (float):
                The kernel support radius over the smoothing length
                (H / h). The smoothing lengths are multiplied by this in
                place (so the array passed is modified). Default is 1
                (Gadget convention), SWIFT data needs the snapshot's
                "Kernel gamma".
            centre (np.ndarray of float):
                The centre of the black hole particles. This will be used for
                centered calculations (e.g. imaging or angular momentum).
            ionisation_parameter_blr (np.ndarray of float):
                The ionisation parameter of the broad line region.
            hydrogen_density_blr (np.ndarray of float):
                The hydrogen density of the broad line region. Defaults to
                1e9 cm^-3.
            covering_fraction_blr (np.ndarray of float):
                The covering fraction of the broad line region (effectively
                the escape fraction).
            velocity_dispersion_blr (np.ndarray of float):
                The velocity dispersion of the broad line region. Defaults
                to 2000 km/s.
            ionisation_parameter_nlr (np.ndarray of float):
                The ionisation parameter of the narrow line region.
            hydrogen_density_nlr (np.ndarray of float):
                The hydrogen density of the narrow line region. Defaults to
                1e4 cm^-3.
            covering_fraction_nlr (np.ndarray of float):
                The covering fraction of the narrow line region (effectively
                the escape fraction).
            velocity_dispersion_nlr (np.ndarray of float):
                The velocity dispersion of the narrow line region. Defaults
                to 500 km/s.
            theta_torus (np.ndarray of float):
                The angle of the torus. Defaults to 10 degrees.
            column_density_blr (np.ndarray of float):
                The log10 of the hydrogen column density of the broad line
                region in cm^-2. Only used by grids with a column density
                axis.
            tau_v (np.ndarray of float):
                The optical depth of the dust model.
            fesc (np.ndarray of float):
                The escape fraction of the black hole emission.
            **kwargs (dict):
                Any parameter for the emission models can be provided as kwargs
                here to override the defaults of the emission models.
        """
        # Handle singular values being passed (arrays are just returned)
        masses = scalar_to_array(masses)
        accretion_rates = scalar_to_array(accretion_rates)
        epsilons = scalar_to_array(epsilons)
        inclinations = scalar_to_array(inclinations)
        spins = scalar_to_array(spins)
        metallicities = scalar_to_array(metallicities)
        smoothing_lengths = scalar_to_array(smoothing_lengths)

        # The luminosities are given by a kwarg, which can have either name
        if "bolometric_luminosities" in kwargs:
            kwargs["bolometric_luminosity"] = kwargs.pop(
                "bolometric_luminosities"
            )

        # Instantiate parents
        Particles.__init__(
            self,
            coordinates=coordinates,
            velocities=velocities,
            masses=masses,
            redshift=redshift,
            softening_lengths=softening_lengths,
            nparticles=masses.size,
            centre=centre,
            tau_v=tau_v,
            name="Black Holes",
        )
        BlackholesComponent.__init__(
            self,
            fesc=fesc,
            mass=masses,
            accretion_rate=accretion_rates,
            accretion_rate_eddington=accretion_rates_eddington,
            epsilon=epsilons,
            inclination=inclinations,
            spin=spins,
            metallicity=metallicities,
            ionisation_parameter_blr=ionisation_parameter_blr,
            hydrogen_density_blr=hydrogen_density_blr,
            covering_fraction_blr=covering_fraction_blr,
            velocity_dispersion_blr=velocity_dispersion_blr,
            ionisation_parameter_nlr=ionisation_parameter_nlr,
            hydrogen_density_nlr=hydrogen_density_nlr,
            covering_fraction_nlr=covering_fraction_nlr,
            velocity_dispersion_nlr=velocity_dispersion_nlr,
            theta_torus=theta_torus,
            column_density_blr=column_density_blr,
            **kwargs,
        )

        # Set a front facing clone of the number of particles with clearer
        # naming
        self.nbh = self.nparticles

        # Set the smoothing lengths
        self.smoothing_lengths = smoothing_lengths

        # Convert the smoothing lengths to the kernel support radius
        if smoothing_lengths is not None and kernel_gamma != 1.0:
            smls = self.smoothing_lengths
            smls *= kernel_gamma

    def calculate_random_inclination(self):
        """Give each black hole a random inclination between 0 and 90 degrees.

        The discs are oriented isotropically, so it's the cosine of the
        inclination which is uniform and not the inclination itself.
        """
        self.inclination = (
            np.arccos(np.random.uniform(low=0.0, high=1.0, size=self.nbh))
            * rad
        )

    def _get_split_kwargs(self, kwargs, part_slice):
        """Get the constructor arguments for a child made by split.

        The properties are stored under both their singular and plural names,
        and some are calculated from others, so only pass on each one that was
        given and only by one name.

        Args:
            kwargs (dict):
                The arguments collected from the attributes of these black
                holes.
            part_slice (slice):
                The black holes in the child.

        Returns:
            dict:
                The arguments to make the child with.
        """
        # Drop the names and properties the constructor will set for itself
        dropped = {
            "epsilon",
            "metallicity",
            "spin",
            "accretion_rates",
            "accretion_rate_eddington",
            "accretion_rates_eddington",
            "eddington_ratio",
        }
        if not self._fixed_blue_bump:
            dropped.add("blue_bump_temperature")
        kwargs = {k: v for k, v in kwargs.items() if k not in dropped}

        # Pass on how fast the black holes accrete as it was given
        given = {
            "accretion_rate": "accretion_rates",
            "accretion_rate_eddington": "accretion_rates_eddington",
            "bolometric_luminosity": "bolometric_luminosities",
        }.get(self._accretion_input)
        if given is not None:
            kwargs[given] = self._slice_particles(
                getattr(self, self._accretion_input), part_slice
            )

        return kwargs

    def _set_split_state(self, child, part_slice):
        """Copy what isn't a constructor argument to a child made by split.

        Args:
            child (BlackHoles):
                The child.
            part_slice (slice):
                The black holes in the child.
        """
        # Keep the random sightlines and any explicit values of the derived
        # properties
        for key, value in self.__dict__.items():
            if key == "_sightline_draw" or key.endswith("_override"):
                child.__dict__[key] = self._slice_particles(value, part_slice)

    def calculate_ionising_luminosity(self):
        """Calculates the ionising luminosity of the blackhole(s).

        This requires that the disc_incident spectra be available.

        Returns:
             unyt_array:
                The ionising photon production rate (s^-1).
        """
        if "disc_incident" in self.particle_spectra.keys():
            return self.particle_spectra[
                "disc_incident"
            ].calculate_ionising_photon_production_rate()
        else:
            raise exceptions.MissingSpectraType(
                "It is necessary to first calculate the disc_incident "
                "particle_spectra before calculating the ionising luminosity"
            )

    def spatially_resample(self, *args, **kwargs):
        """Spatial resampling is not supported for black holes.

        Black holes are discrete objects and should not be spatially
        resampled.

        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError(
            "Spatial resampling of black holes is nonsensical. "
            "Black holes are discrete objects that should not be "
            "spatially resampled."
        )
