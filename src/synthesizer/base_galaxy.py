"""A module for common functionality in Parametric and Particle Galaxies.

The class described in this module should never be directly instantiated. It
only contains common attributes and methods to reduce boilerplate.
"""

import numpy as np
from unyt import (
    Gyr,
    Mpc,
    Msun,
    Myr,
    arcsecond,
    degree,
    km,
    kpc,
    pc,
    s,
    unyt_quantity,
)

from synthesizer import exceptions
from synthesizer.cosmology import (
    get_angular_diameter_distance,
    get_luminosity_distance,
)
from synthesizer.emission_models.attenuation import (
    Inoue14,
    SommovigoBartlett2026,
)
from synthesizer.emission_models.utils import check_removed_overrides
from synthesizer.emissions import Sed, plot_observed_spectra, plot_spectra
from synthesizer.grid import Grid
from synthesizer.imaging.data_cube_generators import (
    _combine_spectral_cubes,
    _prepare_galaxy_data_cube_labels,
)
from synthesizer.imaging.image_generators import (
    _combine_image_collections,
    _prepare_galaxy_image_labels,
)
from synthesizer.imaging.postprocess import (
    _postprocess_existing_data_cubes,
    _postprocess_existing_images,
    _postprocess_existing_line_maps,
)
from synthesizer.synth_warnings import deprecated, warn
from synthesizer.units import accepts, unit_is_compatible
from synthesizer.utils import TableFormatter
from synthesizer.utils.operation_timers import timed


class BaseGalaxy:
    """The base galaxy class.

    This should never be directly instantiated. It instead contains the common
    functionality and attributes needed for parametric and particle galaxies.

    Attributes:
        spectra (dict, Sed):
            The dictionary containing a Galaxy's spectra. Each entry is an
            Sed object. This dictionary only contains combined spectra from
            All components that make up the Galaxy (Stars, Gas, BlackHoles).
        stars (particle.Stars/parametric.Stars):
            The Stars object holding information about the stellar population.
        gas (particle.Gas/parametric.Gas):
            The Gas object holding information about the gas distribution.
        black_holes (particle.BlackHoles/parametric.BlackHole):
            The BlackHole/s object holding information about the black hole/s.
        redshift (float):
            The redshift of the galaxy.
        photo_lnu (dict):
            The dictionary containing the photometry luminosities in
            spectral luminosity density units for each spectrum in
            Galaxy.spectra.
        photo_fnu (dict):
            The dictionary containing the photometry fluxes in spectral
            flux density units for each spectrum in Galaxy.spectra.
        images_lnu (dict):
            The dictionary containing the images in spectral luminosity
            density units.
        images_fnu (dict):
            The dictionary containing the images in spectral flux density
            units.
        images_psf_lnu (dict):
            The dictionary containing the images in spectral luminosity
            density units with a PSF applied.
        model_param_cache (dict):
            A cache for parameters calculated by emission models.
    """

    @accepts(centre=Mpc)
    @timed("BaseGalaxy.__init__")
    def __init__(self, stars, gas, black_holes, redshift, centre, **kwargs):
        """Instantiate the base Galaxy class.

        This is the parent class of both parametric.Galaxy and particle.Galaxy.

        Note: The stars, gas, and black_holes component objects differ for
        parametric and particle galaxies but are attached at this parent level
        regardless to unify the Galaxy syntax for both cases.

        Args:
            stars (particle.Stars/parametric.Stars):
                The Stars object holding information about the stellar
                population.
            gas (particle.Gas/parametric.Gas):
                The Gas object holding information about the gas distribution.
            black_holes (particle.BlackHoles/parametric.BlackHole):
                The BlackHole/s object holding information about the
                black hole/s.
            redshift (float):
                The redshift of the galaxy.
            centre (unyt_array of float):
                The centre of the galaxy.
            **kwargs (dict):
                Any additional attributes to attach to the galaxy object.
        """
        # Container for the spectra and lines
        self.spectra = {}
        self.lines = {}

        # Initialise the photometry dictionaries
        self.photo_lnu = {}
        self.photo_fnu = {}

        # Define the dictionaries to hold the images (we carry 3 different
        # dictionaries for both lnu and fnu images to draw a distinction
        # between images with and without a PSF and/or noise)
        self.images_lnu = {}
        self.images_fnu = {}
        self.images_psf_lnu = {}
        self.images_psf_fnu = {}
        self.images_noise_lnu = {}
        self.images_noise_fnu = {}

        # Define the dictionaries to hold the emission line maps (same
        # structure as the photometric images above, but keyed by line id
        # rather than filter code)
        self.line_maps_lnu = {}
        self.line_maps_fnu = {}
        self.line_maps_psf_lnu = {}
        self.line_maps_psf_fnu = {}
        self.line_maps_noise_lnu = {}
        self.line_maps_noise_fnu = {}

        # Initialise the dictionaries to hold instrument specific spectroscopy
        # (rest frame in the lnu dictionary, observer frame in the fnu, and
        # separate dictionaries for spectroscopy with an LSF applied, as for
        # the images with a PSF above)
        self.spectroscopy_lnu = {}
        self.spectroscopy_fnu = {}
        self.spectroscopy_lsf_lnu = {}
        self.spectroscopy_lsf_fnu = {}
        self.data_cubes_lnu = {}
        self.data_cubes_fnu = {}

        # Attach the components
        self.stars = stars
        self.gas = gas
        self.black_holes = black_holes

        # The redshift of the galaxy
        self.redshift = redshift
        self.centre = centre

        if getattr(self, "galaxy_type") is None:
            raise Warning(
                "Instantiating a BaseGalaxy object is not "
                "supported behaviour. Instead, you should "
                "use one of the derived Galaxy classes:\n"
                "`particle.galaxy.Galaxy`\n"
                "`parametric.galaxy.Galaxy`"
            )

        # Attach any additional attributes
        for key, value in kwargs.items():
            setattr(self, key, value)

        # If the centre has been provided then we need to make sure all our
        # components agree
        if self.centre is not None:
            if self.stars is not None:
                self.stars.centre = self.centre
            if self.gas is not None:
                self.gas.centre = self.centre
            if self.black_holes is not None:
                self.black_holes.centre = self.centre

        # if not set already, assign redshift to each component
        if self.stars is not None:
            if getattr(self.stars, "redshift", None) is None:
                self.stars.redshift = redshift
        if self.gas is not None:
            if getattr(self.gas, "redshift", None) is None:
                self.gas.redshift = redshift
        if self.black_holes is not None:
            if getattr(self.black_holes, "redshift", None) is None:
                self.black_holes.redshift = redshift

        # A container for caching parameters calculated by emission models
        self.model_param_cache = {}

    def __str__(self):
        """Return a string representation of the galaxy object.

        Returns:
            table (str):
                A string representation of the galaxy object.
        """
        # Intialise the table formatter
        formatter = TableFormatter(self)

        return formatter.get_table("Galaxy")

    def get_luminosity_distance(self, cosmo):
        """Get the luminosity distance of the galaxy.

        This requires the redshift to be set on the galaxy.

        This will use the astropy cosmology module to calculate the
        luminosity distance. If the redshift is 0, the distance will be set
        to 10 pc to avoid any issues with 0s.

        Args:
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation.

        Returns:
            unyt_quantity:
                The luminosity distance of the galaxy in kpc.
        """
        # If we don't have a redshift then we can't calculate the
        # luminosity distance
        if self.redshift is None:
            raise exceptions.InconsistentArguments(
                "The galaxy does not have a redshift set."
            )

        # At redshift > 0 we can calculate the luminosity distance explicitly
        if self.redshift > 0:
            return get_luminosity_distance(cosmo, self.redshift).to("kpc")

        # At redshift 0 just place the galaxy at 10 pc to
        # avoid any issues with 0s
        return (10 * pc).to(kpc)

    def get_angular_diameter_distance(self, cosmo):
        """Get the angular diameter distance of the galaxy.

        This requires the redshift to be set on the galaxy.

        This will use the astropy cosmology module to calculate the
        angular diameter distance. If the redshift is 0, the distance will
        be set to 10 pc to avoid any issues with 0s.

        Args:
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation.

        Returns:
            unyt_quantity:
                The angular diameter distance of the galaxy in kpc.
        """
        # If we don't have a redshift then we can't calculate the
        # angular diameter distance
        if self.redshift is None:
            raise exceptions.InconsistentArguments(
                "The galaxy does not have a redshift set."
            )

        # At redshift > 0 we can calculate the angular diameter distance
        # explicitly
        if self.redshift > 0:
            return get_angular_diameter_distance(
                cosmo,
                self.redshift,
            ).to("kpc")

        # At redshift 0 just place the galaxy at 10 pc to
        # avoid any issues with 0s
        return (10 * pc).to(kpc)

    def get_equivalent_width(self, feature, blue, red, spectra_type):
        """Get all equivalent widths associated with a sed object.

        Args:
            feature (str):
                The feature to measure the equivalent width of.
                e.g. "Halpha", "Hbeta", "MgII", etc.
            blue (float):
                The blue side of the feature to measure.
            red (float):
                The red side of the feature to measure.
            spectra_type (str/list):
                The spectra type to measure the equivalent width of. Either
                a single type (str): or a list of types.

        Returns:
            equivalent_width (float/dict of float):
                The equivalent width of the feature in the spectra.
        """
        # If we only have one spectra type then just return the result
        if isinstance(spectra_type, str):
            return self.spectra[spectra_type].measure_index(feature, blue, red)

        # If we have a list of spectra types then loop over them and store
        # the results in a dictionary
        equivalent_widths = {}
        for sed_name in spectra_type:
            sed = self.spectra[sed_name]

            # Compute equivalent width
            equivalent_widths[sed_name] = sed.measure_index(feature, blue, red)

        return equivalent_widths

    @accepts(peculiar_velocity=km / s)
    def get_observed_spectra(
        self,
        cosmo,
        igm=Inoue14,
        nthreads=1,
        out_dtype=None,
        peculiar_velocity=None,
    ):
        """Calculate the observed spectra for all Seds within this galaxy.

        This will run Sed.get_fnu(...) and populate Sed.fnu (and sed.obslam
        and sed.obsnu) for all spectra in:
        - Galaxy.spectra
        - Galaxy.stars.spectra
        - Galaxy.gas.spectra (WIP)
        - Galaxy.black_holes.spectra

        And in the case of particle galaxies
        - Galaxy.stars.particle_spectra
        - Galaxy.gas.particle_spectra (WIP)
        - Galaxy.black_holes.particle_spectra

        Args:
            cosmo (astropy.cosmology.Cosmology):
                The cosmology object containing the cosmological model used
                to calculate the luminosity distance.
            igm (igm):
                The object describing the intergalactic medium (defaults to
                Inoue14). Any IGM parameters set on the galaxy take
                precedence over those the IGM was initialised with. The galaxy
                is the emitter for all contained component and particle
                spectra, so their IGM parameters are read from the galaxy,
                not from the stars or black holes.
            nthreads (int):
                The number of threads to use for observer-frame flux
                conversion.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the flux arrays. If None
                the fluxes inherit the source spectra dtype.
            peculiar_velocity (unyt_quantity):
                Line-of-sight peculiar velocity passed to Sed.get_fnu. If
                None, a `peculiar_velocity` attribute on the galaxy is used if
                set. Defaults to None.

        Raises:
            MissingAttribute
                If a galaxy has no redshift we can't get the observed spectra.

        """
        # Ensure we have a redshift
        if self.redshift is None:
            raise exceptions.MissingAttribute(
                "This Galaxy has no redshift! Fluxes can't be"
                " calculated without one."
            )

        # An explicit argument overrides a peculiar_velocity set on the galaxy.
        if peculiar_velocity is None:
            peculiar_velocity = getattr(self, "peculiar_velocity", None)

        # Loop over all combined spectra
        for sed in self.spectra.values():
            # Calculate the observed spectra
            sed.get_fnu(
                cosmo=cosmo,
                z=self.redshift,
                igm=igm,
                nthreads=nthreads,
                out_dtype=out_dtype,
                peculiar_velocity=peculiar_velocity,
                emitter=self,
            )

        # Do we have stars?
        if self.stars is not None:
            # Loop over all stellar spectra
            for sed in self.stars.spectra.values():
                # Calculate the observed spectra
                sed.get_fnu(
                    cosmo=cosmo,
                    z=self.redshift,
                    igm=igm,
                    nthreads=nthreads,
                    out_dtype=out_dtype,
                    peculiar_velocity=peculiar_velocity,
                    emitter=self,
                )

            # Loop over all stellar particle spectra
            if getattr(self.stars, "particle_spectra", None) is not None:
                for sed in self.stars.particle_spectra.values():
                    # Calculate the observed spectra
                    sed.get_fnu(
                        cosmo=cosmo,
                        z=self.redshift,
                        igm=igm,
                        nthreads=nthreads,
                        out_dtype=out_dtype,
                        peculiar_velocity=peculiar_velocity,
                        emitter=self,
                    )

        # Do we have gas?
        if self.gas is not None:
            # Loop over all gas spectra
            for sed in self.gas.spectra.values():
                # Calculate the observed spectra
                sed.get_fnu(
                    cosmo=cosmo,
                    z=self.redshift,
                    igm=igm,
                    nthreads=nthreads,
                    out_dtype=out_dtype,
                    peculiar_velocity=peculiar_velocity,
                    emitter=self,
                )

            # Loop over all gas particle spectra
            if getattr(self.gas, "particle_spectra", None) is not None:
                for sed in self.gas.particle_spectra.values():
                    # Calculate the observed spectra
                    sed.get_fnu(
                        cosmo=cosmo,
                        z=self.redshift,
                        igm=igm,
                        nthreads=nthreads,
                        out_dtype=out_dtype,
                        peculiar_velocity=peculiar_velocity,
                        emitter=self,
                    )

        # Do we have black holes?
        if self.black_holes is not None:
            # Loop over all black hole spectra
            for sed in self.black_holes.spectra.values():
                # Calculate the observed spectra
                sed.get_fnu(
                    cosmo=cosmo,
                    z=self.redshift,
                    igm=igm,
                    nthreads=nthreads,
                    out_dtype=out_dtype,
                    peculiar_velocity=peculiar_velocity,
                    emitter=self,
                )

            # Loop over all black hole particle spectra
            if getattr(self.black_holes, "particle_spectra", None) is not None:
                for sed in self.black_holes.particle_spectra.values():
                    # Calculate the observed spectra
                    sed.get_fnu(
                        cosmo=cosmo,
                        z=self.redshift,
                        igm=igm,
                        nthreads=nthreads,
                        out_dtype=out_dtype,
                        peculiar_velocity=peculiar_velocity,
                        emitter=self,
                    )

    def get_observed_lines(
        self,
        cosmo,
        igm=Inoue14,
        nthreads=1,
        out_dtype=None,
    ):
        """Calculate the observed lines for all Line objects.

        This will run Line.get_fnu(...) and populate Line.fnu (and Line.obslam
        and Line.obsnu) for all lines in:
        - Galaxy.lines
        - Galaxy.stars.lines
        - Galaxy.gas.lines (WIP)
        - Galaxy.black_holes.lines

        And in the case of particle galaxies
        - Galaxy.stars.particle_lines
        - Galaxy.gas.particle_lines (WIP)
        - Galaxy.black_holes.particle_lines

        Args:
            cosmo (astropy.cosmology.Cosmology):
                The cosmology object containing the cosmological model used
                to calculate the luminosity distance.
            igm (igm):
                The object describing the intergalactic medium (defaults to
                Inoue14). Any IGM parameters set on the galaxy take
                precedence over those the IGM was initialised with. The galaxy
                is the emitter for all contained component and particle
                lines, so their IGM parameters are read from the galaxy,
                not from the stars or black holes.
            nthreads (int):
                The number of threads to use when scaling the fluxes.
                nthreads=-1 will use all available threads.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the flux arrays. If None
                the fluxes inherit the line luminosity dtype.

        Raises:
            MissingAttribute
                If a galaxy has no redshift we can't get the observed lines.
        """
        # Ensure we have a redshift
        if self.redshift is None:
            raise exceptions.MissingAttribute(
                "This Galaxy has no redshift! Fluxes can't be"
                " calculated without one."
            )

        # Loop over all combined lines
        for line in self.lines.values():
            # Calculate the observed lines
            line.get_flux(
                cosmo=cosmo,
                z=self.redshift,
                igm=igm,
                nthreads=nthreads,
                out_dtype=out_dtype,
                emitter=self,
            )

        # Do we have stars?
        if self.stars is not None:
            # Loop over all stellar lines
            for line in self.stars.lines.values():
                # Calculate the observed lines
                line.get_flux(
                    cosmo=cosmo,
                    z=self.redshift,
                    igm=igm,
                    nthreads=nthreads,
                    out_dtype=out_dtype,
                    emitter=self,
                )

            # Loop over all stellar particle lines
            if getattr(self.stars, "particle_lines", None) is not None:
                # Loop over all stellar particle lines
                for line in self.stars.particle_lines.values():
                    # Calculate the observed lines
                    line.get_flux(
                        cosmo=cosmo,
                        z=self.redshift,
                        igm=igm,
                        nthreads=nthreads,
                        out_dtype=out_dtype,
                        emitter=self,
                    )

        # Do we have gas?
        if self.gas is not None:
            # Loop over all gas lines
            for line in self.gas.lines.values():
                # Calculate the observed lines
                line.get_flux(
                    cosmo=cosmo,
                    z=self.redshift,
                    igm=igm,
                    nthreads=nthreads,
                    out_dtype=out_dtype,
                    emitter=self,
                )

            # Loop over all gas particle lines
            if getattr(self.gas, "particle_lines", None) is not None:
                for line in self.gas.particle_lines.values():
                    # Calculate the observed lines
                    line.get_flux(
                        cosmo=cosmo,
                        z=self.redshift,
                        igm=igm,
                        nthreads=nthreads,
                        out_dtype=out_dtype,
                        emitter=self,
                    )

        # Do we have black holes?
        if self.black_holes is not None:
            # Loop over all black hole lines
            for line in self.black_holes.lines.values():
                # Calculate the observed lines
                line.get_flux(
                    cosmo=cosmo,
                    z=self.redshift,
                    igm=igm,
                    nthreads=nthreads,
                    out_dtype=out_dtype,
                    emitter=self,
                )

            # Loop over all black hole particle lines
            if getattr(self.black_holes, "particle_lines", None) is not None:
                for line in self.black_holes.particle_lines.values():
                    # Calculate the observed lines
                    line.get_flux(
                        cosmo=cosmo,
                        z=self.redshift,
                        igm=igm,
                        nthreads=nthreads,
                        out_dtype=out_dtype,
                        emitter=self,
                    )

    def get_spectra_combined(self):
        """Combine all common spectra from components onto the galaxy.

        e.g.:
            intrinsc = stellar_intrinsic + black_hole_intrinsic.

        For any combined spectra all components with a valid spectra will be
        combined and stored in Galaxy.spectra under the same key, but only if
        there are instances of a spectra containing that name to combine.

        Possible combined spectra are:
            - "total"
            - "intrinsic"
            - "emergent"

        Note that this process is only applicable to integrated spectra.
        """
        # Get the spectra we have on the components to combine
        spectra = {"total": [], "intrinsic": [], "emergent": []}
        for key in spectra:
            if self.stars is not None:
                for component_key in self.stars.spectra:
                    if key in component_key:
                        spectra[key].append(self.stars.spectra[component_key])
            if self.black_holes is not None:
                for component_key in self.black_holes.spectra:
                    if key in component_key:
                        spectra[key].append(
                            self.black_holes.spectra[component_key]
                        )
            if self.gas is not None:
                for component_key in self.gas.spectra:
                    if key in component_key:
                        spectra[key].append(self.gas.spectra[component_key])

        # Now combine all spectra that have more than one contributing
        # component.
        # Note that sum when applied to a list of spectra
        # with overloaded __add__ methods will produce an Sed object
        # containing the combined spectra.
        for key, lst in spectra.items():
            if len(lst) > 1:
                self.spectra[key] = sum(lst)

    def get_photo_lnu(
        self,
        filters,
        verbose=True,
        nthreads=1,
        limit_to=None,
        out_dtype=None,
    ):
        """Calculate luminosity photometry using a FilterCollection object.

        Photometry is calculated in spectral luminosity density units.

        Args:
            filters (FilterCollection):
                A FilterCollection object.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use for the integration. If -1, all
                threads will be used.
            limit_to (str/list, optional):
                If None, then photometry is calculated for all spectra in the
                galaxy. If a string or list of strings is provided, then
                photometry is only calculated for the specified spectra.
            out_dtype (np.dtype):
                Requested floating-point dtype for the returned photometry.

        Returns:
            PhotometryCollection:
                A PhotometryCollection object containing the luminosity
                photometry in each filter in filters.
        """
        # Split labels for each component or the whole galaxy if we have
        # a limit to list
        if limit_to is not None:
            gal_labels = [lab for lab in limit_to if lab in self.spectra]
            star_labels = [
                lab
                for lab in limit_to
                if self.stars is not None and lab in self.stars.spectra
            ]
            part_star_labels = [
                lab
                for lab in limit_to
                if lab in getattr(self.stars, "particle_spectra", {})
            ]
            bh_labels = [
                lab
                for lab in limit_to
                if self.black_holes is not None
                and lab in self.black_holes.spectra
            ]
            part_bh_labels = [
                lab
                for lab in limit_to
                if lab in getattr(self.black_holes, "particle_spectra", {})
            ]
            gas_labels = [
                lab
                for lab in limit_to
                if self.gas is not None and lab in self.gas.spectra
            ]
            part_gas_labels = [
                lab
                for lab in limit_to
                if lab in getattr(self.gas, "particle_spectra", {})
            ]
        else:
            # Otherwise we can use all labels (or pass None to components)
            gal_labels = self.spectra.keys()
            star_labels = None
            part_star_labels = None
            bh_labels = None
            part_bh_labels = None
            gas_labels = None
            part_gas_labels = None

        # Get stellar photometry
        if self.stars is not None:
            self.stars.get_photo_lnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=star_labels,
                out_dtype=out_dtype,
            )

            # If we have particle spectra do that too (not applicable to
            # parametric Galaxy)
            if hasattr(self.stars, "particle_spectra"):
                self.stars.get_particle_photo_lnu(
                    filters,
                    verbose,
                    nthreads=nthreads,
                    limit_to=part_star_labels,
                    out_dtype=out_dtype,
                )

        # Get gas photometry
        if self.gas is not None:
            self.gas.get_photo_lnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=gas_labels,
                out_dtype=out_dtype,
            )
            self.gas.get_particle_photo_lnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=part_gas_labels,
                out_dtype=out_dtype,
            )

        # Get black hole photometry
        if self.black_holes is not None:
            self.black_holes.get_photo_lnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=bh_labels,
                out_dtype=out_dtype,
            )

            # If we have particle spectra do that too (not applicable to
            # parametric Galaxy)
            if hasattr(self.black_holes, "particle_spectra"):
                self.black_holes.get_particle_photo_lnu(
                    filters,
                    verbose,
                    nthreads=nthreads,
                    limit_to=part_bh_labels,
                    out_dtype=out_dtype,
                )

        # Get the combined photometry
        for label in gal_labels:
            # Create the photometry collection and store it in the object
            self.photo_lnu[label] = self.spectra[label].get_photo_lnu(
                filters,
                verbose,
                nthreads=nthreads,
                out_dtype=out_dtype,
            )

    def get_photo_fnu(
        self,
        filters,
        verbose=True,
        nthreads=1,
        limit_to=None,
        out_dtype=None,
    ):
        """Calculate flux photometry using a FilterCollection object.

        Photometry is calculated in spectral flux density units.

        Args:
            filters (FilterCollection):
                A FilterCollection object.
            verbose (bool):
                Are we talking?
            nthreads (int):
                The number of threads to use for the integration. If -1, all
                threads will be used.
            limit_to (str/list, optional):
                If None, then photometry is calculated for all spectra in the
                galaxy. If a string or list of strings is provided, then
                photometry is only calculated for the specified spectra.
            out_dtype (np.dtype):
                Requested floating-point dtype for the returned photometry.

        Returns:
            PhotometryCollection:
                A PhotometryCollection object containing the flux photometry
                in each filter in filters.
        """
        # Split labels for each component or the whole galaxy if we have
        # a limit to list
        if limit_to is not None:
            gal_labels = [lab for lab in limit_to if lab in self.spectra]
            star_labels = [
                lab
                for lab in limit_to
                if self.stars is not None and lab in self.stars.spectra
            ]
            part_star_labels = [
                lab
                for lab in limit_to
                if lab in getattr(self.stars, "particle_spectra", {})
            ]
            bh_labels = [
                lab
                for lab in limit_to
                if self.black_holes is not None
                and lab in self.black_holes.spectra
            ]
            part_bh_labels = [
                lab
                for lab in limit_to
                if lab in getattr(self.black_holes, "particle_spectra", {})
            ]
            gas_labels = [
                lab
                for lab in limit_to
                if self.gas is not None and lab in self.gas.spectra
            ]
            part_gas_labels = [
                lab
                for lab in limit_to
                if lab in getattr(self.gas, "particle_spectra", {})
            ]
        else:
            # Otherwise we can use all labels (or pass None to components)
            gal_labels = self.spectra.keys()
            star_labels = None
            part_star_labels = None
            bh_labels = None
            part_bh_labels = None
            gas_labels = None
            part_gas_labels = None

        # Get stellar photometry
        if self.stars is not None:
            self.stars.get_photo_fnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=star_labels,
                out_dtype=out_dtype,
            )

            # If we have particle spectra do that too (not applicable to
            # parametric Galaxy)
            if hasattr(self.stars, "particle_spectra"):
                self.stars.get_particle_photo_fnu(
                    filters,
                    verbose,
                    nthreads=nthreads,
                    limit_to=part_star_labels,
                    out_dtype=out_dtype,
                )

        # Get gas photometry
        if self.gas is not None:
            self.gas.get_photo_fnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=gas_labels,
                out_dtype=out_dtype,
            )
            self.gas.get_particle_photo_fnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=part_gas_labels,
                out_dtype=out_dtype,
            )

        # Get black hole photometry
        if self.black_holes is not None:
            self.black_holes.get_photo_fnu(
                filters,
                verbose,
                nthreads=nthreads,
                limit_to=bh_labels,
                out_dtype=out_dtype,
            )

            # If we have particle spectra do that too (not applicable to
            # parametric Galaxy)
            if hasattr(self.black_holes, "particle_spectra"):
                self.black_holes.get_particle_photo_fnu(
                    filters,
                    verbose,
                    nthreads=nthreads,
                    limit_to=part_bh_labels,
                    out_dtype=out_dtype,
                )

        # Get the combined photometry
        for label in gal_labels:
            # Create the photometry collection and store it in the object
            self.photo_fnu[label] = self.spectra[label].get_photo_fnu(
                filters,
                verbose,
                nthreads=nthreads,
                out_dtype=out_dtype,
            )

    def get_surviving_mass(self, grid: Grid, **kwargs):
        """Calculate the surviving mass of the stellar population.

        This is the total mass of stars that have survived to the present day
        given the star formation and metal enrichment history.

        Args:
            grid (Grid):
                The grid to use for calculating the surviving mass.
                This is used to get the stellar fraction at each SFZH bin.
            **kwargs (dict):
                Additional keyword arguments to pass to the stars
                calculate_surviving_mass method.
                Only keyword used is 'grid_assignment_method',
                which is only used for particle galaxies.

        Returns:
            unyt_quantity: The total surviving mass of the stellar
            population in Msun.
        """
        return self.stars.calculate_surviving_mass(grid, **kwargs)

    def plot_spectra(
        self,
        combined_spectra=True,
        stellar_spectra=False,
        gas_spectra=False,
        black_hole_spectra=False,
        show=False,
        ylimits=(),
        xlimits=(),
        figsize=(3.5, 5),
        quantity_to_plot="lnu",
    ):
        """Plot spectra on this galaxy.

        Plots either specific observed spectra (specified via combined_spectra,
        stellar_spectra, gas_spectra, and/or black_hole_spectra) or all spectra
        for any of the spectra arguments that are True. If any are false that
        component is ignored.

        Args:
            combined_spectra (bool/list, string/string):
                The specific combined galaxy spectra to plot. (e.g "total")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            stellar_spectra (bool/list, string/string):
                The specific stellar spectra to plot. (e.g. "incident")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            gas_spectra (bool/list, string/string):
                The specific gas spectra to plot. (e.g. "total")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            black_hole_spectra (bool/list, string/string):
                The specific black hole spectra to plot. (e.g "blr")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            show (bool):
                Flag for whether to show the plot or just return the
                figure and axes.
            ylimits (tuple):
                The limits to apply to the y axis. If not provided the limits
                will be calculated with the lower limit set to 1000 (100)
                times less than the peak of the spectrum for rest_frame
                (observed) spectra.
            xlimits (tuple):
                The limits to apply to the x axis. If not provided the optimal
                limits are found based on the ylimits.
            figsize (tuple):
                Tuple with size 2 defining the figure size.
            quantity_to_plot (string):
                The sed property to plot. Can be "lnu", "luminosity" or "llam"
                for rest frame spectra or "fnu", "flam" or "flux" for observed
                spectra. Defaults to "lnu".

        Returns:
            fig (matplotlib.pyplot.figure)
                The matplotlib figure object for the plot.
            ax (matplotlib.axes)
                The matplotlib axes object containing the plotted data.
        """
        # We need to construct the dictionary of all spectra to plot for each
        # component based on what we've been passed
        spectra = {}

        # Get the combined spectra
        if combined_spectra:
            if isinstance(combined_spectra, list):
                spectra.update(
                    {key: self.spectra[key] for key in combined_spectra}
                )
            elif isinstance(combined_spectra, Sed):
                spectra.update(
                    {
                        "combined_spectra": combined_spectra,
                    }
                )
            else:
                spectra.update(self.spectra)

        # Get the stellar spectra
        if stellar_spectra:
            if isinstance(stellar_spectra, list):
                spectra.update(
                    {
                        "Stellar " + key: self.stars.spectra[key]
                        for key in stellar_spectra
                    }
                )
            elif isinstance(stellar_spectra, Sed):
                spectra.update(
                    {
                        "stellar_spectra": stellar_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Stellar " + key: self.stars.spectra[key]
                        for key in self.stars.spectra
                    }
                )

        # Get the gas spectra
        if gas_spectra:
            if isinstance(gas_spectra, list):
                spectra.update(
                    {
                        "Gas " + key: self.gas.spectra[key]
                        for key in gas_spectra
                    }
                )
            elif isinstance(gas_spectra, Sed):
                spectra.update(
                    {
                        "gas_spectra": gas_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Gas " + key: self.gas.spectra[key]
                        for key in self.gas.spectra
                    }
                )

        # Get the black hole spectra
        if black_hole_spectra:
            if isinstance(black_hole_spectra, list):
                spectra.update(
                    {
                        "Black Hole " + key: self.black_holes.spectra[key]
                        for key in black_hole_spectra
                    }
                )
            elif isinstance(black_hole_spectra, Sed):
                spectra.update(
                    {
                        "black_hole_spectra": black_hole_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Black Hole " + key: self.black_holes.spectra[key]
                        for key in self.black_holes.spectra
                    }
                )

        return plot_spectra(
            spectra,
            show=show,
            ylimits=ylimits,
            xlimits=xlimits,
            figsize=figsize,
            draw_legend=isinstance(spectra, dict),
            quantity_to_plot=quantity_to_plot,
        )

    def plot_observed_spectra(
        self,
        combined_spectra=True,
        stellar_spectra=False,
        gas_spectra=False,
        black_hole_spectra=False,
        show=False,
        ylimits=(),
        xlimits=(),
        figsize=(3.5, 5),
        filters=None,
        quantity_to_plot="fnu",
    ):
        """Plot observed spectra on this galaxy.

        Plots either specific observed spectra (specified via combined_spectra,
        stellar_spectra, gas_spectra, and/or black_hole_spectra) or all spectra
        for any of the spectra arguments that are True. If any are false that
        component is ignored.

        Args:
            combined_spectra (bool/list, string/string):
                The specific combined galaxy spectra to plot. (e.g "total")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            stellar_spectra (bool/list, string/string):
                The specific stellar spectra to plot. (e.g. "incident")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            gas_spectra (bool/list, string/string):
                The specific gas spectra to plot. (e.g. "total")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            black_hole_spectra (bool/list, string/string):
                The specific black hole spectra to plot. (e.g "blr")
                    - If True all spectra are plotted.
                    - If a list of strings each specific spectra is plotted.
                    - If a single string then only that spectra is plotted.
            show (bool):
                Flag for whether to show the plot or just return the
                figure and axes.
            ylimits (tuple):
                The limits to apply to the y axis. If not provided the limits
                will be calculated with the lower limit set to 1000 (100)
                times less than the peak of the spectrum for rest_frame
                (observed) spectra.
            xlimits (tuple):
                The limits to apply to the x axis. If not provided the optimal
                limits are found based on the ylimits.
            figsize (tuple):
                Tuple with size 2 defining the figure size.
            filters (FilterCollection):
                If given then the photometry is computed and both the
                photometry and filter curves are plotted
            quantity_to_plot (string):
                The sed property to plot. Can be "lnu", "luminosity" or "llam"
                for rest frame spectra or "fnu", "flam" or "flux" for observed
                spectra. Defaults to "lnu".

        Returns:
            fig (matplotlib.pyplot.figure)
                The matplotlib figure object for the plot.
            ax (matplotlib.axes)
                The matplotlib axes object containing the plotted data.
        """
        # We need to construct the dictionary of all spectra to plot for each
        # component based on what we've been passed
        spectra = {}

        # Get the combined spectra
        if combined_spectra:
            if isinstance(combined_spectra, list):
                spectra.update(
                    {key: self.spectra[key] for key in combined_spectra}
                )
            elif isinstance(combined_spectra, Sed):
                spectra.update(
                    {
                        "combined_spectra": combined_spectra,
                    }
                )
            else:
                spectra.update(self.spectra)

        # Get the stellar spectra
        if stellar_spectra:
            if isinstance(stellar_spectra, list):
                spectra.update(
                    {
                        "Stellar " + key: self.stars.spectra[key]
                        for key in stellar_spectra
                    }
                )
            elif isinstance(stellar_spectra, Sed):
                spectra.update(
                    {
                        "stellar_spectra": stellar_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Stellar " + key: self.stars.spectra[key]
                        for key in self.stars.spectra
                    }
                )

        # Get the gas spectra
        if gas_spectra:
            if isinstance(gas_spectra, list):
                spectra.update(
                    {
                        "Gas " + key: self.gas.spectra[key]
                        for key in gas_spectra
                    }
                )
            elif isinstance(gas_spectra, Sed):
                spectra.update(
                    {
                        "gas_spectra": gas_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Gas " + key: self.gas.spectra[key]
                        for key in self.gas.spectra
                    }
                )

        # Get the black hole spectra
        if black_hole_spectra:
            if isinstance(black_hole_spectra, list):
                spectra.update(
                    {
                        "Black Hole " + key: self.black_holes.spectra[key]
                        for key in black_hole_spectra
                    }
                )
            elif isinstance(black_hole_spectra, Sed):
                spectra.update(
                    {
                        "black_hole_spectra": black_hole_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Black Hole " + key: self.black_holes.spectra[key]
                        for key in self.black_holes.spectra
                    }
                )

        return plot_observed_spectra(
            spectra,
            self.redshift,
            show=show,
            ylimits=ylimits,
            xlimits=xlimits,
            figsize=figsize,
            draw_legend=isinstance(spectra, dict),
            filters=filters,
            quantity_to_plot=quantity_to_plot,
        )

    def get_fraction_outside_grid(self, grid, model=None):
        """Get the fraction of each component outside a grid's axes.

        See Component.get_fraction_outside_grid. Only components with values
        along every axis of the grid (e.g. stars for a stellar grid) are
        included.

        Args:
            grid (Grid):
                The grid to compare to.
            model (EmissionModel):
                The emission model, for attributes given as its fixed
                parameters, or None.

        Returns:
            dict:
                The fraction of each component outside the grid's axes,
                keyed by the component's attribute name (e.g. "stars").

        Raises:
            MissingAttribute:
                If no component has values along every axis of the grid
                (the error says what the last component was missing).
        """
        # Get the fraction of each component with values along every axis,
        # remembering why any others were skipped
        fractions = {}
        error = None
        for name in ("stars", "gas", "black_holes"):
            component = getattr(self, name, None)
            if component is None:
                continue
            try:
                fractions[name] = component.get_fraction_outside_grid(
                    grid, model
                )
            except exceptions.MissingAttribute as err:
                error = err

        # If no component fits the grid, say why rather than return nothing
        if not fractions and error is not None:
            raise error
        return fractions

    def get_spectra(
        self,
        emission_model,
        dust_curves=None,
        tau_v=None,
        fesc=None,
        covering_fraction=None,
        mask=None,
        vel_shift=None,
        verbose=True,
        out_dtype=None,
        nr_model_threads=1,
        **kwargs,
    ):
        """Generate spectra as described by the emission model.

        Args:
            emission_model (EmissionModel):
                The emission model to use.
            dust_curves (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            tau_v (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            fesc (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            covering_fraction (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            mask (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            vel_shift (bool):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            verbose (bool):
                Are we talking?
            out_dtype (np.dtype):
                Requested floating-point dtype for extracted spectra arrays.
            nr_model_threads (int):
                The number of threads to execute independent emission models
                with concurrently. This requires a free-threaded (no-GIL)
                build of Python; with the GIL enabled a warning is issued and
                the models are executed serially.
            kwargs (dict):
                Any additional keyword arguments to pass to
                EmissionModel._get_spectra, which raises an error for any it
                doesn't accept.

        Returns:
            dict
                The combined spectra for the galaxy.
        """
        # Passing overrides here is no longer supported, the model itself
        # should be modified instead
        check_removed_overrides(
            dust_curves=dust_curves,
            tau_v=tau_v,
            fesc=fesc,
            covering_fraction=covering_fraction,
            mask=mask,
            vel_shift=vel_shift,
        )

        # Get the spectra
        spectra, particle_spectra = emission_model._get_spectra(
            emitters={
                "stellar": self.stars,
                "blackhole": self.black_holes,
                "gas": self.gas,
                "galaxy": self,
            },
            verbose=verbose,
            nr_model_threads=nr_model_threads,
            out_dtype=out_dtype,
            **kwargs,
        )

        # Unpack the spectra to the right component
        for model in emission_model._models.values():
            # Skip models we aren't saving
            if not model.save:
                continue
            if model.emitter == "galaxy":
                self.spectra[model.label] = spectra[model.label]
            elif model.emitter == "stellar":
                self.stars.spectra[model.label] = spectra[model.label]
            elif model.emitter == "blackhole":
                self.black_holes.spectra[model.label] = spectra[model.label]
            elif model.emitter == "gas":
                self.gas.spectra[model.label] = spectra[model.label]
            else:
                raise KeyError(
                    f"Unknown emitter in emission model. ({model.emitter})"
                )

            # If the model is particle based then we need to save the particle
            # spectra
            if model.per_particle:
                if model.emitter == "stellar":
                    self.stars.particle_spectra[model.label] = (
                        particle_spectra[model.label]
                    )
                elif model.emitter == "blackhole":
                    self.black_holes.particle_spectra[model.label] = (
                        particle_spectra[model.label]
                    )
                elif model.emitter == "gas":
                    self.gas.particle_spectra[model.label] = particle_spectra[
                        model.label
                    ]
                else:
                    raise KeyError(
                        "Unknown emitter in per particle "
                        f"emission model. ({model.emitter})"
                    )

        # Return the spectra at the root from the right place
        if emission_model.emitter == "galaxy":
            return self.spectra[emission_model.label]
        elif emission_model.emitter == "stellar":
            return self.stars.spectra[emission_model.label]
        elif emission_model.emitter == "blackhole":
            return self.black_holes.spectra[emission_model.label]
        elif emission_model.emitter == "gas":
            return self.gas.spectra[emission_model.label]
        else:
            raise KeyError(
                "Unknown emitter in emission model. "
                f"({emission_model.emitter})"
            )

    def get_lines(
        self,
        line_ids,
        emission_model,
        dust_curves=None,
        tau_v=None,
        fesc=None,
        covering_fraction=None,
        mask=None,
        verbose=True,
        out_dtype=None,
        nr_model_threads=1,
        **kwargs,
    ):
        """Generate lines as described by the emission model.

        Args:
            line_ids (list):
                A list of line ids to include in the spectra.
            emission_model (EmissionModel):
                The emission model to use.
            dust_curves (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            tau_v (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            fesc (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            covering_fraction (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            mask (dict):
                No longer supported, passing it raises an error.
                Modify the EmissionModel (or the emitter) instead.
            verbose (bool):
                Are we talking?
            out_dtype (np.dtype):
                Requested floating-point dtype for extracted line arrays.
            nr_model_threads (int):
                The number of threads to execute independent emission models
                with concurrently. This requires a free-threaded (no-GIL)
                build of Python; with the GIL enabled a warning is issued and
                the models are executed serially.
            kwargs (dict):
                Any additional keyword arguments to pass to
                EmissionModel._get_lines, which raises an error for any it
                doesn't accept.

        Returns:
            dict
                The combined lines for the galaxy.
        """
        # Passing overrides here is no longer supported, the model itself
        # should be modified instead
        check_removed_overrides(
            dust_curves=dust_curves,
            tau_v=tau_v,
            fesc=fesc,
            covering_fraction=covering_fraction,
            mask=mask,
        )

        # Get the lines
        lines, particle_lines = emission_model._get_lines(
            line_ids=line_ids,
            emitters={
                "stellar": self.stars,
                "blackhole": self.black_holes,
                "gas": self.gas,
                "galaxy": self,
            },
            verbose=verbose,
            nr_model_threads=nr_model_threads,
            out_dtype=out_dtype,
            **kwargs,
        )

        # Unpack the lines to the right component
        for model in emission_model._models.values():
            # Skip models we aren't saving
            if not model.save:
                continue
            if model.emitter == "galaxy":
                self.lines[model.label] = lines[model.label]
            elif model.emitter == "stellar":
                self.stars.lines[model.label] = lines[model.label]
            elif model.emitter == "blackhole":
                self.black_holes.lines[model.label] = lines[model.label]
            elif model.emitter == "gas":
                self.gas.lines[model.label] = lines[model.label]
            else:
                raise KeyError(
                    f"Unknown emitter in emission model. ({model.emitter})"
                )

            # If the model is particle based then we need to save the particle
            # lines
            if model.per_particle:
                if model.emitter == "stellar":
                    self.stars.particle_lines[model.label] = particle_lines[
                        model.label
                    ]
                elif model.emitter == "blackhole":
                    self.black_holes.particle_lines[model.label] = (
                        particle_lines[model.label]
                    )
                elif model.emitter == "gas":
                    self.gas.particle_lines[model.label] = particle_lines[
                        model.label
                    ]
                else:
                    raise KeyError(
                        "Unknown emitter in per particle "
                        f"emission model. ({model.emitter})"
                    )

        # Return the lines at the root from the right place
        if emission_model.emitter == "galaxy":
            return self.lines[emission_model.label]
        elif emission_model.emitter == "stellar":
            return self.stars.lines[emission_model.label]
        elif emission_model.emitter == "blackhole":
            return self.black_holes.lines[emission_model.label]
        elif emission_model.emitter == "gas":
            return self.gas.lines[emission_model.label]
        else:
            raise KeyError(
                "Unknown emitter in emission model. "
                f"({emission_model.emitter})"
            )

    def _generate_images(
        self,
        *labels,
        fov,
        instrument,
        img_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        nthreads=1,
        cosmo=None,
        phot_type="lnu",
        rng_seed=None,
    ):
        """Make an ImageCollection for a galaxy and attached components.

        For Parametric Galaxy objects, images can only be smoothed. An
        exception will be raised if a histogram is requested.

        For Particle Galaxy objects, images can either be a simple
        histogram ("hist") or an image with particles smoothed over
        their SPH kernel.

        Which images are produced is defined by the labels passed. If any
        of the necessary photometry is missing for generating a particular
        image, an exception will be raised.

        Note that black holes will never be smoothed and only produce a
        histogram due to the point source nature of black holes.

        All images that are created will be stored on the emitter (Stars,
        BlackHole/s, or galaxy) under the images_lnu/images_fnu attribute.

        Args:
            *labels (str):
                The labels of the emission models to make images for. These
                must be present in the photometry dicts of the components or
                the galaxy. For particle components, these labels must be
                present in the particle photometry dicts.
            fov (unyt_quantity of float):
                The width of the image in image coordinates.
            instrument (Instrument):
                The instrument to use for the image.
            img_type (str):
                The type of image to be made, either "hist" -> a histogram, or
                "smoothed" -> particles smoothed over a kernel for a particle
                galaxy. Otherwise, only smoothed is applicable.
            kernel (np.ndarray of float):
                The values from one of the kernels from the kernel_functions
                module. Only used for smoothed images.
            kernel_threshold (float):
                The kernel's impact parameter threshold (by default 1).
            nthreads (int):
                The number of threads to use in the tree search. Default is 1.
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation of the luminosity
                distance. Only needed for internal conversions from cartesian
                to angular coordinates when an angular resolution is used.
            phot_type (str):
                The type of photometry to use for the images. Either "lnu"
                for luminosity per unit frequency images, or "fnu" for flux.
            rng_seed (int):
                The base seed for any noise the instrument applies, or None
                for unseeded noise.

        Returns:
            ImageCollection/dict
                Either a single ImageCollection if only one label is passed,
                otherwise a dict of ImageCollections keyed by label.

        """
        # Convert labels tuple to a list and validate they are strings
        labels = list(labels)

        for label in labels:
            if not isinstance(label, str):
                raise exceptions.InconsistentArguments(
                    f"All labels must be strings, got {type(label).__name__}. "
                    "If passing an EmissionModel, use model.label instead."
                )

        _labels = []
        while len(labels) > 0:
            label = labels.pop(0)
            _labels.append(label)
        labels = _labels

        # Ensure we aren't trying to make a histogram for a parametric galaxy
        if self.galaxy_type == "Parametric" and img_type == "hist":
            raise exceptions.InconsistentArguments(
                "Parametric Galaxies can only produce smoothed images."
            )

        # Ensure we have a cosmology if we need it
        if unit_is_compatible(instrument.resolution, arcsecond):
            if cosmo is None:
                raise exceptions.InconsistentArguments(
                    "Cosmology must be provided when using an angular "
                    "resolution and FOV."
                )

            # Also ensure we have a redshift
            if self.redshift is None:
                raise exceptions.MissingAttribute(
                    "Redshift must be set on a Galaxy when using an angular "
                    "resolution and FOV."
                )

        # Build a combined model_param_cache that includes the galaxy's cache
        # and all component caches. This ensures we can find labels that were
        # generated on components.
        combined_cache = dict(self.model_param_cache)
        if self.stars is not None and hasattr(self.stars, "model_param_cache"):
            combined_cache.update(self.stars.model_param_cache)
        if self.black_holes is not None and hasattr(
            self.black_holes, "model_param_cache"
        ):
            combined_cache.update(self.black_holes.model_param_cache)
        if self.gas is not None and hasattr(self.gas, "model_param_cache"):
            combined_cache.update(self.gas.model_param_cache)

        # Prepare galaxy-level image generation, routing to components
        galaxy_combine_labels, component_labels_by_emitter = (
            _prepare_galaxy_image_labels(
                labels,
                combined_cache,
            )
        )

        # Validate all requested labels were routed to an emitter or a
        # combine step
        routed_labels = set(galaxy_combine_labels)
        for emitter_labels in component_labels_by_emitter.values():
            routed_labels.update(emitter_labels)
        missing = set(labels) - routed_labels
        if missing:
            raise exceptions.InconsistentArguments(
                f"The following labels were not found in any emitter: "
                f"{missing}. Available labels are: "
                f"{list(combined_cache.keys())}"
            )

        # Container for images we will make
        out_images = {}

        # Generate images for each component based on the routing
        for emitter, emitter_labels in component_labels_by_emitter.items():
            # Get the appropriate component
            component = None
            if emitter == "stellar" and self.stars is not None:
                component = self.stars
            elif emitter == "blackhole" and self.black_holes is not None:
                component = self.black_holes
            elif emitter == "gas" and self.gas is not None:
                component = self.gas

            # Skip if component doesn't exist
            if component is None:
                continue

            # Generate images for this component
            component_imgs = component._generate_images(
                *emitter_labels,
                img_type=img_type,
                instrument=instrument,
                kernel=kernel,
                kernel_threshold=kernel_threshold,
                nthreads=nthreads,
                fov=fov,
                cosmo=cosmo,
                phot_type=phot_type,
                postprocess=False,
            )

            # Component returns a dict if multiple labels, or bare
            # ImageCollection if single label
            if isinstance(component_imgs, dict):
                out_images.update(component_imgs)
            else:
                # Single label case - wrap in dict
                out_images[emitter_labels[0]] = component_imgs

        # Collect all expected component labels
        expected_labels = []
        for emitter_labels in component_labels_by_emitter.values():
            expected_labels.extend(emitter_labels)

        # Ensure we have all the necessary images to combine
        missing_labels = set(expected_labels) - set(out_images.keys())
        if len(missing_labels) > 0:
            raise exceptions.MissingImage(
                "Cannot generate galaxy images for the following labels as "
                "the necessary component images are missing: "
                f"{', '.join(missing_labels)}"
            )

        # OK, loop over the galaxy combination labels and make those images
        for label in galaxy_combine_labels:
            out_images.update(
                {
                    label: _combine_image_collections(
                        images=out_images,
                        label=label,
                        model_cache=combined_cache,
                    )
                }
            )

        # Get the instrument name
        instrument_name = instrument.label

        # Attach the images to the right attribute
        if instrument_name is not None:
            if phot_type == "lnu":
                for label in out_images:
                    # Check if this label is already in component images
                    in_stars = (
                        self.stars is not None
                        and label
                        in self.stars.images_lnu.get(instrument_name, {})
                    )
                    in_bhs = (
                        self.black_holes is not None
                        and label
                        in self.black_holes.images_lnu.get(instrument_name, {})
                    )
                    in_gas = (
                        self.gas is not None
                        and label
                        in self.gas.images_lnu.get(instrument_name, {})
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.images_lnu.setdefault(instrument_name, {})
                        self.images_lnu[instrument_name][label] = out_images[
                            label
                        ]
            else:
                for label in out_images:
                    # Check if this label is already in component images
                    in_stars = (
                        self.stars is not None
                        and label
                        in self.stars.images_fnu.get(instrument_name, {})
                    )
                    in_bhs = (
                        self.black_holes is not None
                        and label
                        in self.black_holes.images_fnu.get(instrument_name, {})
                    )
                    in_gas = (
                        self.gas is not None
                        and label
                        in self.gas.images_fnu.get(instrument_name, {})
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.images_fnu.setdefault(instrument_name, {})
                        self.images_fnu[instrument_name][label] = out_images[
                            label
                        ]

        else:
            if phot_type == "lnu":
                for label in out_images:
                    # Check if this label is already in component images
                    in_stars = (
                        self.stars is not None
                        and label in self.stars.images_lnu
                    )
                    in_bhs = (
                        self.black_holes is not None
                        and label in self.black_holes.images_lnu
                    )
                    in_gas = (
                        self.gas is not None and label in self.gas.images_lnu
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.images_lnu[label] = out_images[label]
            else:
                for label in out_images:
                    # Check if this label is already in component images
                    in_stars = (
                        self.stars is not None
                        and label in self.stars.images_fnu
                    )
                    in_bhs = (
                        self.black_holes is not None
                        and label in self.black_holes.images_fnu
                    )
                    in_gas = (
                        self.gas is not None and label in self.gas.images_fnu
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.images_fnu[label] = out_images[label]

        # Probably, very unlikely but if we generated no images just return
        # an empty dict (in this eventuality we almost certainly would
        # have raised an exception earlier but just in case...)
        if len(out_images) == 0:
            warn(
                "No images were generated for the requested labels. "
                "An empty dict will be returned. (Note that this is very "
                "unlikely to happen and should have raised an exception "
                "earlier.)"
            )
            return {}

        # Apply the instrument-defined observation recipe to component-owned
        # images after all raw combinations are complete.
        final_images = dict(out_images)

        # Post-process each component's raw images in place on the component so
        # the stored caches reflect the same observable returned here.
        for emitter, emitter_labels in component_labels_by_emitter.items():
            component = None
            if emitter == "stellar" and self.stars is not None:
                component = self.stars
            elif emitter == "blackhole" and self.black_holes is not None:
                component = self.black_holes
            elif emitter == "gas" and self.gas is not None:
                component = self.gas

            if component is None:
                continue

            final_images.update(
                _postprocess_existing_images(
                    component,
                    instrument=instrument,
                    phot_type=phot_type,
                    limit_to=emitter_labels,
                    rng_seed=rng_seed,
                )
            )

        # Post-process any galaxy-owned combined images after the combination
        # step so the observation recipe is applied once to the full galaxy.
        if len(galaxy_combine_labels) > 0:
            final_images.update(
                _postprocess_existing_images(
                    self,
                    instrument=instrument,
                    phot_type=phot_type,
                    limit_to=galaxy_combine_labels,
                    rng_seed=rng_seed,
                )
            )

        # Return either the single image or the dict of images
        if len(labels) == 1:
            return final_images[labels[0]]
        return final_images

    def get_images_luminosity(
        self,
        *labels,
        fov,
        instrument,
        img_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        nthreads=1,
        cosmo=None,
        rng_seed=None,
    ):
        """Make an ImageCollection from luminosities.

        For Parametric Galaxy objects, images can only be smoothed. An
        exception will be raised if a histogram is requested.

        For Particle Galaxy objects, images can either be a simple
        histogram ("hist") or an image with particles smoothed over
        their SPH kernel.

        Which images are produced is defined by the labels passed. If any
        of the necessary photometry is missing for generating a particular
        image, an exception will be raised.

        Note that black holes will never be smoothed and only produce a
        histogram due to the point source nature of black holes.

        All images that are created will be stored on the emitter (Stars,
        BlackHole/s, or galaxy) under the images_lnu attribute.

        Args:
            *labels (str):
                The labels of the emission models to make images for. These
                must be present in the photometry dicts of the components or
                the galaxy. For particle components, these labels must be
                present in the particle photometry dicts.
            fov (unyt_quantity of float):
                The width of the image in image coordinates.
            instrument (Instrument):
                The instrument to use for the image.
            img_type (str):
                The type of image to be made, either "hist" -> a histogram, or
                "smoothed" -> particles smoothed over a kernel for a particle
                galaxy. Otherwise, only smoothed is applicable.
            kernel (np.ndarray of float):
                The values from one of the kernels from the kernel_functions
                module. Only used for smoothed images.
            kernel_threshold (float):
                The kernel's impact parameter threshold (by default 1).
            nthreads (int):
                The number of threads to use in the tree search. Default is 1.
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation of the luminosity
                distance. Only needed for internal conversions from cartesian
                to angular coordinates when an angular resolution is used.
            rng_seed (int):
                The seed for any noise the instrument applies, so the noisy
                observables are reproducible. Each label, owner (galaxy or
                component) and filter or line gets its own realisation
                derived from it. Default is None (unseeded noise).

        Returns:
            ImageCollection/dict
                Either a single ImageCollection if only one label is passed,
                otherwise a dict of ImageCollections keyed by label.

        """
        return self._generate_images(
            *labels,
            fov=fov,
            instrument=instrument,
            img_type=img_type,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            cosmo=cosmo,
            phot_type="lnu",
            rng_seed=rng_seed,
        )

    def get_images_flux(
        self,
        *labels,
        fov,
        instrument,
        img_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        nthreads=1,
        cosmo=None,
        rng_seed=None,
    ):
        """Make an ImageCollection from fluxes.

        For Parametric Galaxy objects, images can only be smoothed. An
        exception will be raised if a histogram is requested.

        For Particle Galaxy objects, images can either be a simple
        histogram ("hist") or an image with particles smoothed over
        their SPH kernel.

        Which images are produced is defined by the labels passed. If any
        of the necessary photometry is missing for generating a particular
        image, an exception will be raised.

        Note that black holes will never be smoothed and only produce a
        histogram due to the point source nature of black holes.

        All images that are created will be stored on the emitter (Stars,
        BlackHole/s, or galaxy) under the images_fnu attribute.

        Args:
            *labels (str):
                The labels of the emission models to make images for. These
                must be present in the photometry dicts of the components or
                the galaxy. For particle components, these labels must be
                present in the particle photometry dicts.
            fov (unyt_quantity of float):
                The width of the image in image coordinates.
            instrument (Instrument):
                The instrument to use for the image.
            img_type (str):
                The type of image to be made, either "hist" -> a histogram, or
                "smoothed" -> particles smoothed over a kernel for a particle
                galaxy. Otherwise, only smoothed is applicable.
            kernel (np.ndarray of float):
                The values from one of the kernels from the kernel_functions
                module. Only used for smoothed images.
            kernel_threshold (float):
                The kernel's impact parameter threshold (by default 1).
            nthreads (int):
                The number of threads to use in the tree search. Default is 1.
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation of the luminosity
                distance. Only needed for internal conversions from cartesian
                to angular coordinates when an angular resolution is used.
            rng_seed (int):
                The seed for any noise the instrument applies, so the noisy
                observables are reproducible. Each label, owner (galaxy or
                component) and filter or line gets its own realisation
                derived from it. Default is None (unseeded noise).

        Returns:
            ImageCollection/dict
                Either a single ImageCollection if only one label is passed,
                otherwise a dict of ImageCollections keyed by label.

        """
        return self._generate_images(
            *labels,
            fov=fov,
            instrument=instrument,
            img_type=img_type,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            cosmo=cosmo,
            phot_type="fnu",
            rng_seed=rng_seed,
        )

    def _generate_line_maps(
        self,
        *labels,
        line_ids,
        fov,
        instrument,
        img_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        nthreads=1,
        cosmo=None,
        phot_type="lnu",
        rng_seed=None,
    ):
        """Make emission line map ImageCollections for a galaxy/components.

        For Parametric Galaxy objects, maps can only be smoothed. An
        exception will be raised if a histogram is requested.

        For Particle Galaxy objects, maps can either be a simple
        histogram ("hist") or an image with particles smoothed over
        their SPH kernel.

        Which maps are produced is defined by the labels passed. If any
        of the necessary lines are missing for generating a particular
        map, an exception will be raised.

        All maps that are created will be stored on the emitter (Stars,
        BlackHole/s, or galaxy) under the line_maps_lnu/line_maps_fnu
        attribute.

        Args:
            *labels (str):
                The labels of the emission models to make line maps for.
                These must be present in the lines dicts of the components or
                the galaxy.
            line_ids (list):
                The line ids to make maps for. Each requested label must
                have all of these lines available.
                Blended lines (e.g. doublets) can be given as a comma separated
                string (e.g. "O 3 4958.91A, O 3 5006.84A") or a nested list of
                line ids; these produce a single map of the summed lines keyed
                by the ", " joined id.
            fov (unyt_quantity of float):
                The width of the map in image coordinates.
            instrument (Instrument):
                The instrument to use for the map (typically a
                LineImager).
            img_type (str):
                The type of map to be made, either "hist" -> a histogram, or
                "smoothed" -> particles smoothed over a kernel for a particle
                galaxy. Otherwise, only smoothed is applicable.
            kernel (np.ndarray of float):
                The values from one of the kernels from the kernel_functions
                module. Only used for smoothed maps.
            kernel_threshold (float):
                The kernel's impact parameter threshold (by default 1).
            nthreads (int):
                The number of threads to use in the tree search. Default is 1.
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation of the luminosity
                distance. Only needed for internal conversions from cartesian
                to angular coordinates when an angular resolution is used.
            phot_type (str):
                The type of line quantity to use for the maps, either
                'lnu' for luminosity maps, or 'fnu' for flux.
            rng_seed (int):
                The base seed for any noise the instrument applies, or None
                for unseeded noise.

        Returns:
            ImageCollection/dict
                Either a single ImageCollection if only one label is passed,
                otherwise a dict of ImageCollections keyed by label. Each
                ImageCollection contains one line map (Image) per requested
                line id.
        """
        labels = list(labels)
        for label in labels:
            if not isinstance(label, str):
                raise exceptions.InconsistentArguments(
                    f"All labels must be strings, got {type(label).__name__}. "
                    "If passing an EmissionModel, use model.label instead."
                )

        if isinstance(line_ids, str):
            line_ids = [line_ids]

        if self.galaxy_type == "Parametric" and img_type == "hist":
            raise exceptions.InconsistentArguments(
                "Parametric Galaxies can only produce smoothed maps."
            )

        if unit_is_compatible(instrument.resolution, arcsecond):
            if cosmo is None:
                raise exceptions.InconsistentArguments(
                    "Cosmology must be provided when using an angular "
                    "resolution and FOV."
                )
            if self.redshift is None:
                raise exceptions.MissingAttribute(
                    "Redshift must be set on a Galaxy when using an angular "
                    "resolution and FOV."
                )

        # Build a combined model_param_cache that includes the galaxy's cache
        # and all component caches. This ensures we can find labels that were
        # generated on components.
        combined_cache = dict(self.model_param_cache)
        if self.stars is not None and hasattr(self.stars, "model_param_cache"):
            combined_cache.update(self.stars.model_param_cache)
        if self.black_holes is not None and hasattr(
            self.black_holes, "model_param_cache"
        ):
            combined_cache.update(self.black_holes.model_param_cache)
        if self.gas is not None and hasattr(self.gas, "model_param_cache"):
            combined_cache.update(self.gas.model_param_cache)

        galaxy_combine_labels, component_labels_by_emitter = (
            _prepare_galaxy_image_labels(
                labels,
                combined_cache,
            )
        )

        routed_labels = set(galaxy_combine_labels)
        for emitter_labels in component_labels_by_emitter.values():
            routed_labels.update(emitter_labels)
        missing = set(labels) - routed_labels
        if missing:
            raise exceptions.InconsistentArguments(
                f"The following labels were not found in any emitter: "
                f"{missing}. Available labels are: "
                f"{list(combined_cache.keys())}"
            )

        out_maps = {}

        # Generate line maps for each component based on the routing
        for emitter, emitter_labels in component_labels_by_emitter.items():
            component = None
            if emitter == "stellar" and self.stars is not None:
                component = self.stars
            elif emitter == "blackhole" and self.black_holes is not None:
                component = self.black_holes
            elif emitter == "gas" and self.gas is not None:
                component = self.gas

            if component is None:
                continue

            component_maps = component._generate_line_maps(
                *emitter_labels,
                line_ids=line_ids,
                img_type=img_type,
                instrument=instrument,
                kernel=kernel,
                kernel_threshold=kernel_threshold,
                nthreads=nthreads,
                fov=fov,
                cosmo=cosmo,
                phot_type=phot_type,
                postprocess=False,
            )

            if isinstance(component_maps, dict):
                out_maps.update(component_maps)
            else:
                out_maps[emitter_labels[0]] = component_maps

        expected_labels = []
        for emitter_labels in component_labels_by_emitter.values():
            expected_labels.extend(emitter_labels)

        missing_labels = set(expected_labels) - set(out_maps.keys())
        if len(missing_labels) > 0:
            raise exceptions.MissingImage(
                "Cannot generate galaxy line maps for the following "
                "labels as the necessary component line maps are "
                f"missing: {', '.join(missing_labels)}"
            )

        for label in galaxy_combine_labels:
            out_maps.update(
                {
                    label: _combine_image_collections(
                        images=out_maps,
                        label=label,
                        model_cache=combined_cache,
                    )
                }
            )

        instrument_name = instrument.label

        if instrument_name is not None:
            if phot_type == "lnu":
                for label in out_maps:
                    in_stars = self.stars is not None and label in (
                        self.stars.line_maps_lnu.get(instrument_name, {})
                    )
                    in_bhs = self.black_holes is not None and label in (
                        self.black_holes.line_maps_lnu.get(instrument_name, {})
                    )
                    in_gas = self.gas is not None and label in (
                        self.gas.line_maps_lnu.get(instrument_name, {})
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.line_maps_lnu.setdefault(instrument_name, {})
                        self.line_maps_lnu[instrument_name][label] = out_maps[
                            label
                        ]
            else:
                for label in out_maps:
                    in_stars = self.stars is not None and label in (
                        self.stars.line_maps_fnu.get(instrument_name, {})
                    )
                    in_bhs = self.black_holes is not None and label in (
                        self.black_holes.line_maps_fnu.get(instrument_name, {})
                    )
                    in_gas = self.gas is not None and label in (
                        self.gas.line_maps_fnu.get(instrument_name, {})
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.line_maps_fnu.setdefault(instrument_name, {})
                        self.line_maps_fnu[instrument_name][label] = out_maps[
                            label
                        ]
        else:
            if phot_type == "lnu":
                for label in out_maps:
                    in_stars = (
                        self.stars is not None
                        and label in self.stars.line_maps_lnu
                    )
                    in_bhs = (
                        self.black_holes is not None
                        and label in self.black_holes.line_maps_lnu
                    )
                    in_gas = (
                        self.gas is not None
                        and label in self.gas.line_maps_lnu
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.line_maps_lnu[label] = out_maps[label]
            else:
                for label in out_maps:
                    in_stars = (
                        self.stars is not None
                        and label in self.stars.line_maps_fnu
                    )
                    in_bhs = (
                        self.black_holes is not None
                        and label in self.black_holes.line_maps_fnu
                    )
                    in_gas = (
                        self.gas is not None
                        and label in self.gas.line_maps_fnu
                    )
                    if not in_stars and not in_bhs and not in_gas:
                        self.line_maps_fnu[label] = out_maps[label]

        if len(out_maps) == 0:
            warn(
                "No line maps were generated for the requested labels. "
                "An empty dict will be returned. (Note that this is very "
                "unlikely to happen and should have raised an exception "
                "earlier.)"
            )
            return {}

        final_maps = dict(out_maps)

        for emitter, emitter_labels in component_labels_by_emitter.items():
            component = None
            if emitter == "stellar" and self.stars is not None:
                component = self.stars
            elif emitter == "blackhole" and self.black_holes is not None:
                component = self.black_holes
            elif emitter == "gas" and self.gas is not None:
                component = self.gas

            if component is None:
                continue

            final_maps.update(
                _postprocess_existing_line_maps(
                    component,
                    instrument=instrument,
                    phot_type=phot_type,
                    limit_to=emitter_labels,
                    rng_seed=rng_seed,
                )
            )

        if len(galaxy_combine_labels) > 0:
            final_maps.update(
                _postprocess_existing_line_maps(
                    self,
                    instrument=instrument,
                    phot_type=phot_type,
                    limit_to=galaxy_combine_labels,
                    rng_seed=rng_seed,
                )
            )

        if len(labels) == 1:
            return final_maps[labels[0]]
        return final_maps

    def get_line_maps_luminosity(
        self,
        *labels,
        line_ids,
        fov,
        instrument,
        img_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        nthreads=1,
        cosmo=None,
        rng_seed=None,
    ):
        """Make emission line maps (ImageCollections) from luminosities.

        For Parametric Galaxy objects, maps can only be smoothed. An
        exception will be raised if a histogram is requested.

        For Particle Galaxy objects, maps can either be a simple
        histogram ("hist") or an image with particles smoothed over
        their SPH kernel.

        All maps that are created will be stored on the emitter (Stars,
        BlackHole/s, or galaxy) under the line_maps_lnu attribute.

        Args:
            *labels (str):
                The labels of the emission models to make line maps for.
                These must be present in the lines dicts of the components or
                the galaxy.
            line_ids (list):
                The line ids to make maps for.
                Blended lines (e.g. doublets) can be given as a comma separated
                string (e.g. "O 3 4958.91A, O 3 5006.84A") or a nested list of
                line ids; these produce a single map of the summed lines keyed
                by the ", " joined id.
            fov (unyt_quantity of float):
                The width of the map in image coordinates.
            instrument (Instrument):
                The instrument to use for the map (typically a
                LineImager).
            img_type (str):
                The type of map to be made, either "hist" -> a histogram, or
                "smoothed" -> particles smoothed over a kernel for a particle
                galaxy. Otherwise, only smoothed is applicable.
            kernel (np.ndarray of float):
                The values from one of the kernels from the kernel_functions
                module. Only used for smoothed maps.
            kernel_threshold (float):
                The kernel's impact parameter threshold (by default 1).
            nthreads (int):
                The number of threads to use in the tree search. Default is 1.
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation of the luminosity
                distance. Only needed for internal conversions from cartesian
                to angular coordinates when an angular resolution is used.
            rng_seed (int):
                The seed for any noise the instrument applies, so the noisy
                observables are reproducible. Each label, owner (galaxy or
                component) and filter or line gets its own realisation
                derived from it. Default is None (unseeded noise).

        Returns:
            ImageCollection/dict
                Either a single ImageCollection if only one label is passed,
                otherwise a dict of ImageCollections keyed by label.
        """
        return self._generate_line_maps(
            *labels,
            line_ids=line_ids,
            fov=fov,
            instrument=instrument,
            img_type=img_type,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            cosmo=cosmo,
            phot_type="lnu",
            rng_seed=rng_seed,
        )

    def get_line_maps_flux(
        self,
        *labels,
        line_ids,
        fov,
        instrument,
        img_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        nthreads=1,
        cosmo=None,
        rng_seed=None,
    ):
        """Make emission line maps (ImageCollections) from fluxes.

        For Parametric Galaxy objects, maps can only be smoothed. An
        exception will be raised if a histogram is requested.

        For Particle Galaxy objects, maps can either be a simple
        histogram ("hist") or an image with particles smoothed over
        their SPH kernel.

        All maps that are created will be stored on the emitter (Stars,
        BlackHole/s, or galaxy) under the line_maps_fnu attribute.

        Args:
            *labels (str):
                The labels of the emission models to make line maps for.
                These must be present in the lines dicts of the components or
                the galaxy.
            line_ids (list):
                The line ids to make maps for.
                Blended lines (e.g. doublets) can be given as a comma separated
                string (e.g. "O 3 4958.91A, O 3 5006.84A") or a nested list of
                line ids; these produce a single map of the summed lines keyed
                by the ", " joined id.
            fov (unyt_quantity of float):
                The width of the map in image coordinates.
            instrument (Instrument):
                The instrument to use for the map (typically a
                LineImager).
            img_type (str):
                The type of map to be made, either "hist" -> a histogram, or
                "smoothed" -> particles smoothed over a kernel for a particle
                galaxy. Otherwise, only smoothed is applicable.
            kernel (np.ndarray of float):
                The values from one of the kernels from the kernel_functions
                module. Only used for smoothed maps.
            kernel_threshold (float):
                The kernel's impact parameter threshold (by default 1).
            nthreads (int):
                The number of threads to use in the tree search. Default is 1.
            cosmo (astropy.cosmology):
                The cosmology to use for the calculation of the luminosity
                distance. Only needed for internal conversions from cartesian
                to angular coordinates when an angular resolution is used.
            rng_seed (int):
                The seed for any noise the instrument applies, so the noisy
                observables are reproducible. Each label, owner (galaxy or
                component) and filter or line gets its own realisation
                derived from it. Default is None (unseeded noise).

        Returns:
            ImageCollection/dict
                Either a single ImageCollection if only one label is passed,
                otherwise a dict of ImageCollections keyed by label.
        """
        return self._generate_line_maps(
            *labels,
            line_ids=line_ids,
            fov=fov,
            instrument=instrument,
            img_type=img_type,
            kernel=kernel,
            kernel_threshold=kernel_threshold,
            nthreads=nthreads,
            cosmo=cosmo,
            phot_type="fnu",
            rng_seed=rng_seed,
        )

    def _generate_data_cubes(
        self,
        *labels,
        fov,
        instrument,
        cube_type="smoothed",
        kernel=None,
        kernel_threshold=1,
        quantity="lnu",
        nthreads=1,
        cosmo=None,
    ):
        """Make SpectralCube objects for a galaxy and attached components.

        Args:
            *labels (str):
                The labels of the emission models to make data cubes for.
            fov (unyt_quantity):
                Width of the requested data cube.
            instrument (IntegratedFieldUnit):
                Instrument defining the wavelength sampling and spatial
                resolution.
            cube_type (str):
                Either ``"smoothed"`` or ``"hist"``.
            kernel (array-like, optional):
                Kernel used for smoothed particle cubes.
            kernel_threshold (float):
                Kernel impact-parameter threshold.
            quantity (str):
                Spectral quantity to store in the cube.
            nthreads (int):
                Number of threads to use for particle cube generation.
            cosmo (astropy.cosmology, optional):
                Cosmology used for mixed-unit conversions.

        Returns:
            SpectralCube/dict:
                Either a single SpectralCube if only one label is passed,
                otherwise a dict of SpectralCubes keyed by label.
        """
        # This follows the same pattern as ``_generate_images``: normalise the
        # requested labels, route them to the owning component or galaxy-level
        # combination step, then apply IFU post-processing only after the raw
        # ownership/combination work is complete.

        # Convert labels tuple to a list and validate they are strings.
        labels = list(labels)
        for label in labels:
            if not isinstance(label, str):
                raise exceptions.InconsistentArguments(
                    f"All labels must be strings, got {type(label).__name__}. "
                    "If passing an EmissionModel, use model.label instead."
                )

        if self.galaxy_type == "Parametric" and cube_type == "hist":
            raise exceptions.InconsistentArguments(
                "Parametric Galaxies can only produce smoothed data cubes."
            )

        if unit_is_compatible(instrument.resolution, arcsecond):
            if cosmo is None:
                raise exceptions.InconsistentArguments(
                    "Cosmology must be provided when using an angular "
                    "resolution and FOV."
                )

            if self.redshift is None:
                raise exceptions.MissingAttribute(
                    "Redshift must be set on a Galaxy when using an angular "
                    "resolution and FOV."
                )

        # Merge the parameter caches from the galaxy and any attached
        # components so label routing can see the full combination graph,
        # including labels defined on child components but combined at the
        # galaxy level.
        combined_cache = dict(self.model_param_cache)
        if self.stars is not None and hasattr(self.stars, "model_param_cache"):
            combined_cache.update(self.stars.model_param_cache)
        if self.black_holes is not None and hasattr(
            self.black_holes, "model_param_cache"
        ):
            combined_cache.update(self.black_holes.model_param_cache)
        if self.gas is not None and hasattr(self.gas, "model_param_cache"):
            combined_cache.update(self.gas.model_param_cache)

        # Work out which cubes are galaxy-level combinations and which must be
        # generated by attached components.
        galaxy_combine_labels, component_labels_by_emitter = (
            _prepare_galaxy_data_cube_labels(labels, combined_cache)
        )

        # Preserve direct component-label routing when the label exists on an
        # attached component but is not represented in the combined cache. This
        # keeps older direct-spectrum labels working without forcing them into
        # the galaxy combination graph.
        for label in labels:
            if label in combined_cache:
                continue
            if label in getattr(self.stars, "spectra", {}) or label in getattr(
                self.stars, "particle_spectra", {}
            ):
                component_labels_by_emitter.setdefault("stellar", [])
                if label not in component_labels_by_emitter["stellar"]:
                    component_labels_by_emitter["stellar"].append(label)
            if label in getattr(
                self.black_holes, "spectra", {}
            ) or label in getattr(self.black_holes, "particle_spectra", {}):
                component_labels_by_emitter.setdefault("blackhole", [])
                if label not in component_labels_by_emitter["blackhole"]:
                    component_labels_by_emitter["blackhole"].append(label)
            if label in getattr(self.gas, "spectra", {}) or label in getattr(
                self.gas, "particle_spectra", {}
            ):
                component_labels_by_emitter.setdefault("gas", [])
                if label not in component_labels_by_emitter["gas"]:
                    component_labels_by_emitter["gas"].append(label)

        routed_labels = set(galaxy_combine_labels)
        for emitter_labels in component_labels_by_emitter.values():
            routed_labels.update(emitter_labels)
        unresolved_labels = set(labels) - routed_labels
        if len(unresolved_labels) > 0:
            raise exceptions.InconsistentArguments(
                "Cannot generate galaxy data cubes for unresolved labels: "
                f"{', '.join(sorted(unresolved_labels))}"
            )

        # Container for all raw cubes generated during this call.
        out_cubes = {}

        # Ask each relevant component for raw cubes only. This is the cube-side
        # analogue of the image orchestration path: combine first at the galaxy
        # level, then apply the observation recipe once to the owning result.
        for emitter, emitter_labels in component_labels_by_emitter.items():
            component = None
            if emitter == "stellar" and self.stars is not None:
                component = self.stars
            elif emitter == "blackhole" and self.black_holes is not None:
                component = self.black_holes
            elif emitter == "gas" and self.gas is not None:
                component = self.gas

            if component is None:
                continue

            component_cubes = component._generate_data_cubes(
                *emitter_labels,
                fov=fov,
                instrument=instrument,
                cube_type=cube_type,
                kernel=kernel,
                kernel_threshold=kernel_threshold,
                quantity=quantity,
                nthreads=nthreads,
                cosmo=cosmo,
                postprocess=False,
            )

            # Component generation mirrors the image API and may return either
            # a bare cube or a label->cube mapping depending on request size.
            if isinstance(component_cubes, dict):
                out_cubes.update(component_cubes)
            else:
                out_cubes[emitter_labels[0]] = component_cubes

        # Ensure every routed component label produced a raw cube before moving
        # on to galaxy-level combinations.
        expected_labels = []
        for emitter_labels in component_labels_by_emitter.values():
            expected_labels.extend(emitter_labels)

        missing_labels = set(expected_labels) - set(out_cubes.keys())
        if len(missing_labels) > 0:
            raise exceptions.MissingIFU(
                "Cannot generate galaxy data cubes for the following labels "
                "as the necessary component cubes are missing: "
                f"{', '.join(missing_labels)}"
            )

        # Build any galaxy-owned combination cubes from the raw component cube
        # set assembled above. At this point ``out_cubes`` contains the same
        # raw inputs the image path would hold before galaxy-level combination.
        for label in galaxy_combine_labels:
            out_cubes[label] = _combine_spectral_cubes(
                cubes=out_cubes,
                label=label,
                model_cache=combined_cache,
            )

        # Attach only galaxy-owned raw cubes to galaxy caches, leaving cubes
        # that already live on components in their existing component caches.
        instrument_name = instrument.label
        if quantity in {"lnu", "llam", "luminosity"}:
            galaxy_cubes = self.data_cubes_lnu
            stellar_cubes = (
                self.stars.data_cubes_lnu.get(instrument_name, {})
                if self.stars is not None
                else {}
            )
            blackhole_cubes = (
                self.black_holes.data_cubes_lnu.get(instrument_name, {})
                if self.black_holes is not None
                else {}
            )
        elif quantity in {"fnu", "flam", "flux"}:
            galaxy_cubes = self.data_cubes_fnu
            stellar_cubes = (
                self.stars.data_cubes_fnu.get(instrument_name, {})
                if self.stars is not None
                else {}
            )
            blackhole_cubes = (
                self.black_holes.data_cubes_fnu.get(instrument_name, {})
                if self.black_holes is not None
                else {}
            )
            gas_cubes = (
                self.gas.data_cubes_fnu.get(instrument_name, {})
                if self.gas is not None
                else {}
            )
        else:
            return out_cubes[labels[0]] if len(labels) == 1 else out_cubes

        if quantity in {"lnu", "llam", "luminosity"}:
            gas_cubes = (
                self.gas.data_cubes_lnu.get(instrument_name, {})
                if self.gas is not None
                else {}
            )

        galaxy_cubes.setdefault(instrument_name, {})
        for label in out_cubes:
            in_stars = label in stellar_cubes
            in_bhs = label in blackhole_cubes
            in_gas = label in gas_cubes
            if not in_stars and not in_bhs and not in_gas:
                galaxy_cubes[instrument_name][label] = out_cubes[label]

        # Start from the raw cube set, then replace entries with their observed
        # versions as each owner applies the instrument-defined IFU recipe.
        final_cubes = dict(out_cubes)

        for emitter, emitter_labels in component_labels_by_emitter.items():
            component = None
            if emitter == "stellar" and self.stars is not None:
                component = self.stars
            elif emitter == "blackhole" and self.black_holes is not None:
                component = self.black_holes
            elif emitter == "gas" and self.gas is not None:
                component = self.gas

            if component is None:
                continue

            final_cubes.update(
                _postprocess_existing_data_cubes(
                    component,
                    instrument=instrument,
                    quantity=quantity,
                    limit_to=emitter_labels,
                )
            )

        # Post-process any galaxy-owned combined cubes after the combination
        # step so the observation recipe is applied once to the full galaxy,
        # just as in the shared image-postprocessing flow.
        if len(galaxy_combine_labels) > 0:
            final_cubes.update(
                _postprocess_existing_data_cubes(
                    self,
                    instrument=instrument,
                    quantity=quantity,
                    limit_to=galaxy_combine_labels,
                )
            )

        # Preserve the image-generation return convention for empty, single,
        # and multi-label requests.
        if len(out_cubes) == 0:
            return out_cubes

        if len(labels) == 1:
            return final_cubes[labels[0]]
        return final_cubes

    @deprecated(
        "is deprecated and will be removed in version 1.3.0. "
        "Use galaxy.get_images_luminosity(...) instead."
    )
    def apply_psf_to_images_lnu(
        self,
        instrument,
        limit_to=None,
    ):
        """Apply instrument PSFs to this galaxy's luminosity images.

        This method now acts as an orchestration wrapper around the
        instrument-owned PSF application path. It fetches the relevant image
        collections, passes them into the instrument, stores the returned
        PSF-processed images, and then repeats the same orchestration for any
        attached components.

        Args:
            instrument (Instrument):
                The instrument with the PSF to apply.
            limit_to (str/list):
                If not None, defines a specific model (or list of models) to
                limit the image generation to. Otherwise, all models with saved
                spectra will have images generated.

        Returns:
            dict The images with the PSF applied.
        """
        # Ensure limit_to is a list
        limit_to = [limit_to] if isinstance(limit_to, str) else limit_to

        # Sanity check that we have a PSF
        if instrument.psfs is None:
            raise exceptions.InconsistentArguments(
                f"Instrument ({instrument.label}) does not have PSFs."
            )

        # Get the images we are applying the PSF to
        if instrument.label in self.images_lnu:
            images = self.images_lnu[instrument.label]
        else:
            # If it's not either dict we just don't have any images on the
            # galaxy but we might on the component, so no error!
            images = {}

        # Make an entry for this instrument in the images_psf_lnu dict
        # if it doesn't exist
        if instrument.label not in self.images_psf_lnu:
            self.images_psf_lnu[instrument.label] = {}

        # Do the galaxy level images
        for key in images:
            # Are we limiting to a specific model?
            if limit_to is not None and key not in limit_to:
                continue

            # Unpack the image collection to be post-processed
            imgs = images[key]

            # Delegate the actual PSF application to the instrument so the
            # galaxy layer only handles routing and output storage
            self.images_psf_lnu[instrument.label][key] = instrument.apply_psfs(
                imgs,
            )

        # If we have stars, do those
        if (
            self.stars is not None
            and instrument.label in self.stars.images_lnu
        ):
            self.stars.apply_psf_to_images_lnu(
                instrument,
                limit_to=limit_to,
            )

        # If we have black holes, do those
        if (
            self.black_holes is not None
            and instrument.label in self.black_holes.images_lnu
        ):
            self.black_holes.apply_psf_to_images_lnu(
                instrument,
                limit_to=limit_to,
            )

        # Keep the deprecated galaxy-level wrapper symmetric with the stars and
        # black-hole branches so gas-owned image collections receive the same
        # PSF orchestration when callers still use this compatibility entry
        # point.
        gas = getattr(self, "gas", None)
        if gas is not None and instrument.label in gas.images_lnu:
            gas.apply_psf_to_images_lnu(
                instrument,
                limit_to=limit_to,
            )

        return self.images_psf_lnu[instrument.label]

    @deprecated(
        "is deprecated and will be removed in version 1.3.0. "
        "Use galaxy.get_images_flux(...) instead."
    )
    def apply_psf_to_images_fnu(
        self,
        instrument,
        limit_to=None,
    ):
        """Apply instrument PSFs to this galaxy's flux images.

        This method now acts as an orchestration wrapper around the
        instrument-owned PSF application path. It fetches the relevant image
        collections, passes them into the instrument, stores the returned
        PSF-processed images, and then repeats the same orchestration for any
        attached components.

        Args:
            instrument (Instrument):
                The instrument with the PSF to apply.
            limit_to (str/list):
                If not None, defines a specific model (or list of models) to
                limit the image generation to. Otherwise, all models with saved
                spectra will have images generated.

        Returns:
            dict The images with the PSF applied.
        """
        # Ensure limit_to is a list
        limit_to = [limit_to] if isinstance(limit_to, str) else limit_to

        # Sanity check that we have a PSF
        if instrument.psfs is None:
            raise exceptions.InconsistentArguments(
                f"Instrument ({instrument.label}) does not have PSFs."
            )

        # Get the images we are applying the PSF to
        if instrument.label in self.images_fnu:
            images = self.images_fnu[instrument.label]
        else:
            # If it's not either dict we just don't have any images on the
            # galaxy but we might on the component, so no error!
            images = {}

        # Make an entry for this instrument in the images_psf_fnu dict
        # if it doesn't exist
        if instrument.label not in self.images_psf_fnu:
            self.images_psf_fnu[instrument.label] = {}

        # Do the galaxy level images
        for key in images:
            # Are we limiting to a specific model?
            if limit_to is not None and key not in limit_to:
                continue

            # Unpack the image collection to be post-processed
            imgs = images[key]

            # Delegate the actual PSF application to the instrument so the
            # galaxy layer only handles routing and output storage
            self.images_psf_fnu[instrument.label][key] = instrument.apply_psfs(
                imgs,
            )

        # If we have stars, do those
        if (
            self.stars is not None
            and instrument.label in self.stars.images_fnu
        ):
            self.stars.apply_psf_to_images_fnu(
                instrument,
                limit_to=limit_to,
            )

        # If we have black holes, do those
        if (
            self.black_holes is not None
            and instrument.label in self.black_holes.images_fnu
        ):
            self.black_holes.apply_psf_to_images_fnu(
                instrument,
                limit_to=limit_to,
            )

        # Mirror the luminosity-path compatibility handling for gas-owned flux
        # images so the deprecated wrapper still routes every attached emitter
        # through instrument-side PSF processing.
        gas = getattr(self, "gas", None)
        if gas is not None and instrument.label in gas.images_fnu:
            gas.apply_psf_to_images_fnu(
                instrument,
                limit_to=limit_to,
            )

        return self.images_psf_fnu[instrument.label]

    @deprecated(
        "is deprecated and will be removed in version 1.3.0. "
        "Use galaxy.get_images_luminosity(...) instead."
    )
    def apply_noise_to_images_lnu(
        self,
        instrument,
        limit_to=None,
        apply_to_psf=True,
    ):
        """Apply instrument noise to this galaxy's and its component's images.

        This method now acts as an orchestration wrapper around the
        instrument-owned imaging-noise path. It fetches the relevant image
        collections, passes them into the instrument, stores the returned
        noisy images, and then repeats the same orchestration for any attached
        components.

        Args:
            instrument (Instrument):
                The instrument with the noise to apply.
            limit_to (str/list):
                If not None, defines a specific model (or list of models) to
                limit the image generation to. Otherwise, all models with saved
                spectra will have images generated.
            apply_to_psf (bool):
                If True, apply the noise to the PSF images. Otherwise, apply
                it to the normal images.

        Returns:
            dict The images with the noise applied.
        """
        # Ensure limit_to is a list
        limit_to = [limit_to] if isinstance(limit_to, str) else limit_to

        # Get the images we are applying the noise to
        if apply_to_psf and instrument.label in self.images_psf_lnu:
            images = self.images_psf_lnu[instrument.label]
        elif instrument.label in self.images_lnu:
            images = self.images_lnu[instrument.label]
        else:
            # If it's not either dict we just don't have any images on the
            # galaxy but we might on the component, so no error!
            images = {}

        # Make an entry for this instrument in the images_noise_lnu dict
        # if it doesn't exist
        if instrument.label not in self.images_noise_lnu:
            self.images_noise_lnu[instrument.label] = {}

        # Do the galaxy level images
        for key in images:
            # Are we limiting to a specific model?
            if limit_to is not None and key not in limit_to:
                continue

            # Unpack the image collection to be post-processed
            imgs = images[key]

            # Delegate the actual noise application to the instrument so the
            # galaxy layer only handles routing and output storage
            self.images_noise_lnu[instrument.label][key] = (
                instrument.apply_noises(
                    imgs,
                    aperture_radius=instrument.depth_app_radius,
                )
            )

        # If we have stars, do those
        if self.stars is not None and (
            instrument.label in self.stars.images_lnu
            or (apply_to_psf and instrument.label in self.stars.images_psf_lnu)
        ):
            self.stars.apply_noise_to_images_lnu(
                instrument,
                limit_to=limit_to,
                apply_to_psf=apply_to_psf,
            )

        # If we have black holes, do those
        if self.black_holes is not None and (
            instrument.label in self.black_holes.images_lnu
            or (
                apply_to_psf
                and instrument.label in self.black_holes.images_psf_lnu
            )
        ):
            self.black_holes.apply_noise_to_images_lnu(
                instrument,
                limit_to=limit_to,
                apply_to_psf=apply_to_psf,
            )

        return self.images_noise_lnu[instrument.label]

    @deprecated(
        "is deprecated and will be removed in version 1.3.0. "
        "Use galaxy.get_images_flux(...) instead."
    )
    def apply_noise_to_images_fnu(
        self,
        instrument,
        limit_to=None,
        apply_to_psf=True,
    ):
        """Apply instrument noise to this galaxy's and its component's images.

        This method now acts as an orchestration wrapper around the
        instrument-owned imaging-noise path. It fetches the relevant image
        collections, passes them into the instrument, stores the returned
        noisy images, and then repeats the same orchestration for any attached
        components.

        Args:
            instrument (Instrument):
                The instrument with the noise to apply.
            limit_to (str/list):
                If not None, defines a specific model (or list of models) to
                limit the image generation to. Otherwise, all models with saved
                spectra will have images generated.
            apply_to_psf (bool):
                If True, apply the noise to the PSF images. Otherwise, apply
                it to the normal images.

        Returns:
            dict The images with the noise applied.
        """
        # Ensure limit_to is a list
        limit_to = [limit_to] if isinstance(limit_to, str) else limit_to

        # Get the images we are applying the noise to
        if apply_to_psf and instrument.label in self.images_psf_fnu:
            images = self.images_psf_fnu[instrument.label]
        elif instrument.label in self.images_fnu:
            images = self.images_fnu[instrument.label]
        else:
            # If it's not either dict we just don't have any images on the
            # galaxy but we might on the component, so no error!
            images = {}

        # Make an entry for this instrument in the images_noise_fnu dict
        # if it doesn't exist
        if instrument.label not in self.images_noise_fnu:
            self.images_noise_fnu[instrument.label] = {}

        # Do the galaxy level images
        for key in images:
            # Are we limiting to a specific model?
            if limit_to is not None and key not in limit_to:
                continue

            # Unpack the image collection to be post-processed
            imgs = images[key]

            # Delegate the actual noise application to the instrument so the
            # galaxy layer only handles routing and output storage
            self.images_noise_fnu[instrument.label][key] = (
                instrument.apply_noises(
                    imgs,
                    aperture_radius=instrument.depth_app_radius,
                )
            )

        # If we have stars, do those
        if self.stars is not None and (
            instrument.label in self.stars.images_fnu
            or (apply_to_psf and instrument.label in self.stars.images_psf_fnu)
        ):
            self.stars.apply_noise_to_images_fnu(
                instrument,
                limit_to=limit_to,
                apply_to_psf=apply_to_psf,
            )

        # If we have black holes, do those
        if self.black_holes is not None and (
            instrument.label in self.black_holes.images_fnu
            or (
                apply_to_psf
                and instrument.label in self.black_holes.images_psf_fnu
            )
        ):
            self.black_holes.apply_noise_to_images_fnu(
                instrument,
                limit_to=limit_to,
                apply_to_psf=apply_to_psf,
            )

        return self.images_noise_fnu[instrument.label]

    @property
    @deprecated(
        "is deprecated and will be removed in version 1.4.0. "
        "It is an alias for spectroscopy_fnu (observer frame); use that, or "
        "spectroscopy_lnu for the rest frame, instead."
    )
    def spectroscopy(self):
        """Return the observer frame spectroscopy (deprecated alias).

        Returns:
            dict
                The spectroscopy_fnu dictionary.
        """
        return self.spectroscopy_fnu

    def get_spectroscopy_lnu(
        self,
        instrument,
        limit_to=None,
        out_dtype=None,
    ):
        """Get rest frame spectroscopy for the galaxy from an instrument.

        The instrument wavelengths are interpreted as rest frame wavelengths
        (see SpectroscopicInstrument.apply_lam_array_lnu). The results are
        stored in spectroscopy_lnu on the galaxy and its components.

        If the instrument has a line spread function (LSF), the spectroscopy
        with it applied is also stored (in spectroscopy_lsf_lnu) and is the
        one returned.

        Args:
            instrument (Instrument):
                The instrument to use for the spectroscopy.
            limit_to (str/list, optional):
                If None, then spectroscopy is calculated for all spectra in
                the galaxy. If a string or list of strings is provided, then
                spectroscopy is only calculated for the specified spectra.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the resulting spectra.
                If None the spectroscopy inherits the source spectra dtype.

        Returns:
            dict
                The rest frame spectroscopy for the galaxy.
        """
        return self._get_spectroscopy(
            instrument,
            "lnu",
            limit_to=limit_to,
            out_dtype=out_dtype,
        )

    def get_spectroscopy_fnu(
        self,
        instrument,
        limit_to=None,
        out_dtype=None,
    ):
        """Get observer frame spectroscopy for the galaxy from an instrument.

        The instrument wavelengths are interpreted as observer frame
        wavelengths (see SpectroscopicInstrument.apply_lam_array_fnu), so the
        spectra must already have their fluxes computed. The results are
        stored in spectroscopy_fnu on the galaxy and its components.

        If the instrument has a line spread function (LSF), the spectroscopy
        with it applied is also stored (in spectroscopy_lsf_fnu) and is the
        one returned.

        Args:
            instrument (Instrument):
                The instrument to use for the spectroscopy.
            limit_to (str/list, optional):
                If None, then spectroscopy is calculated for all spectra in
                the galaxy. If a string or list of strings is provided, then
                spectroscopy is only calculated for the specified spectra.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the resulting spectra.
                If None the spectroscopy inherits the source spectra dtype.

        Returns:
            dict
                The observer frame spectroscopy for the galaxy.
        """
        return self._get_spectroscopy(
            instrument,
            "fnu",
            limit_to=limit_to,
            out_dtype=out_dtype,
        )

    @deprecated(
        "is deprecated and will be removed in version 1.4.0. "
        "It is an alias for get_spectroscopy_fnu(...) (observer frame); use "
        "that, or get_spectroscopy_lnu(...) for the rest frame, instead."
    )
    def get_spectroscopy(
        self,
        instrument,
        limit_to=None,
        out_dtype=None,
    ):
        """Get spectroscopy for the galaxy based on a specific instrument.

        Deprecated alias for get_spectroscopy_fnu, which treats the
        instrument wavelengths as observer frame wavelengths.

        Args:
            instrument (Instrument):
                The instrument to use for the spectroscopy.
            limit_to (str/list, optional):
                If None, then spectroscopy is calculated for all spectra in
                the galaxy. If a string or list of strings is provided, then
                spectroscopy is only calculated for the specified spectra.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the resulting spectra.
                If None the spectroscopy inherits the source spectra dtype.

        Returns:
            dict
                The observer frame spectroscopy for the galaxy.
        """
        return self.get_spectroscopy_fnu(
            instrument,
            limit_to=limit_to,
            out_dtype=out_dtype,
        )

    def _get_spectroscopy(
        self,
        instrument,
        quantity,
        limit_to=None,
        out_dtype=None,
    ):
        """Get spectroscopy for the galaxy based on a specific instrument.

        This method now acts as an orchestration wrapper around the
        instrument-owned spectroscopy path. It fetches the relevant SEDs,
        passes them into the instrument, stores the returned spectroscopy, and
        then repeats the same orchestration for any attached components.

        Args:
            instrument (Instrument):
                The instrument to use for the spectroscopy.
            quantity (str):
                Either "lnu" (the instrument wavelengths are rest frame) or
                "fnu" (the instrument wavelengths are observer frame). This
                picks the instrument method and the dictionaries the results
                are stored in.
            limit_to (str/list, optional):
                If None, then spectroscopy is calculated for all spectra in
                the galaxy. If a string or list of strings is provided, then
                spectroscopy is only calculated for the specified spectra.
            out_dtype (np.dtype, optional):
                Requested floating-point dtype for the resulting spectra.
                If None the spectroscopy inherits the source spectra dtype.

        Returns:
            dict
                The spectroscopy for the galaxy.
        """
        # Check we have some spectra
        nspec = len(self.spectra)
        if self.stars is not None:
            nspec += len(self.stars.spectra)
            if hasattr(self.stars, "particle_spectra"):
                nspec += len(self.stars.particle_spectra)
        if self.black_holes is not None:
            nspec += len(self.black_holes.spectra)
            if hasattr(self.black_holes, "particle_spectra"):
                nspec += len(self.black_holes.particle_spectra)
        if nspec == 0:
            raise exceptions.InconsistentArguments(
                "No spectra found in galaxy or components."
            )

        # Get the instrument method and output dictionary for this frame
        apply_lam_array = getattr(instrument, f"apply_lam_array_{quantity}")
        spectroscopy = getattr(self, f"spectroscopy_{quantity}")

        # Create an entry for this instrument in the spectroscopy dictionary
        # if it doesn't exist
        if instrument.label not in spectroscopy:
            spectroscopy[instrument.label] = {}

        # If the instrument has an LSF we also store the spectroscopy with
        # it applied, in its own dictionary
        if instrument.can_do_lsf_spectroscopy:
            frame = "rest" if quantity == "lnu" else "observer"
            spectroscopy_lsf = getattr(self, f"spectroscopy_lsf_{quantity}")
            if instrument.label not in spectroscopy_lsf:
                spectroscopy_lsf[instrument.label] = {}
        else:
            # Without an LSF, discard any spectroscopy stored for this
            # instrument when it had one
            getattr(self, f"spectroscopy_lsf_{quantity}", {}).pop(
                instrument.label, None
            )

        # Get the labels
        labels = self.spectra.keys() if limit_to is None else limit_to

        # Do the galaxy level spectra
        for label in labels:
            # Skip labels that don't exist on the galaxy
            if label not in self.spectra:
                continue
            # Delegate the spectroscopy observation to the instrument so the
            # galaxy layer only handles routing and output storage
            spectrum = apply_lam_array(self.spectra[label])
            if instrument.can_do_noisy_spectroscopy:
                spectrum = instrument.apply_noise(spectrum)
            if out_dtype is not None:
                spectrum.cast(out_dtype)
            spectroscopy[instrument.label][label] = spectrum

            # Apply the LSF to the original spectrum, so that it acts on the
            # light before it is resampled onto the instrument wavelengths
            if instrument.can_do_lsf_spectroscopy:
                spectrum = instrument.apply_lsf(self.spectra[label], frame)
                if out_dtype is not None:
                    spectrum.cast(out_dtype)
                spectroscopy_lsf[instrument.label][label] = spectrum

        # Do the stars level spectra
        if self.stars is not None:
            self.stars._get_spectroscopy(
                instrument, quantity, limit_to=limit_to, out_dtype=out_dtype
            )

        # Do the black holes level spectra
        if self.black_holes is not None:
            self.black_holes._get_spectroscopy(
                instrument, quantity, limit_to=limit_to, out_dtype=out_dtype
            )

        # Return the spectroscopy for the galaxy, with the LSF applied if the
        # instrument has one
        if instrument.can_do_lsf_spectroscopy:
            return spectroscopy_lsf[instrument.label]
        return spectroscopy[instrument.label]

    def clear_all_spectra(self):
        """Clear all spectra.

        This method is a quick helper to clear all spectra from the
        galaxy object and its components. This will cover both integrated and
        per particle spectra if present.
        """
        # Clear spectra
        self.spectra = {}
        if self.stars is not None:
            self.stars.clear_all_spectra()
        if self.black_holes is not None:
            self.black_holes.clear_all_spectra()

    def clear_all_spectroscopy(self):
        """Clear all spectroscopy.

        This method is a quick helper to clear all spectroscopy from the
        galaxy object and its components. This will cover both integrated and
        per particle spectroscopy if present.
        """
        # Clear spectroscopy
        self.spectroscopy_lnu = {}
        self.spectroscopy_fnu = {}
        self.spectroscopy_lsf_lnu = {}
        self.spectroscopy_lsf_fnu = {}
        if self.stars is not None:
            self.stars.clear_all_spectroscopy()
        if self.black_holes is not None:
            self.black_holes.clear_all_spectroscopy()

    def clear_all_lines(self):
        """Clear all lines.

        This method is a quick helper to clear all lines from the galaxy object
        and its components. This will cover both integrated and per particle
        lines if present.
        """
        # Clear lines
        self.lines = {}
        if self.stars is not None:
            self.stars.clear_all_lines()
        if self.black_holes is not None:
            self.black_holes.clear_all_lines()

    def clear_all_photometry(self):
        """Clear all photometry.

        This method is a quick helper to clear all photometry from the galaxy
        object and its components. This will cover both integrated and per
        particle photometry if present.
        """
        # Clear photometry
        self.photo_lnu = {}
        self.photo_fnu = {}
        if self.stars is not None:
            self.stars.clear_all_photometry()
        if self.black_holes is not None:
            self.black_holes.clear_all_photometry()

    def clear_all_emissions(self):
        """Clear all spectra, lines and photometry.

        This method is a quick helper to clear all spectra, lines, and
        photometry from the galaxy object and its components. This will cover
        both integrated and per particle emission.
        """
        # Clear spectra
        self.clear_all_spectra()

        # Clear lines
        self.clear_all_lines()

        # Clear photometry
        self.clear_all_photometry()

        # Clear spectroscopy
        self.clear_all_spectroscopy()

    def clear_weights(self):
        """Clear all cached grid weights.

        This clears all grid weights calculated using different
        methods from this base galaxy, and resets the
        `_grid_weights` dictionary.
        """
        if self.stars is not None:
            if hasattr(self.stars, "_grid_weights"):
                self._grid_weights = {"cic": {}, "ngp": {}}
        if self.black_holes is not None:
            if hasattr(self.black_holes, "_grid_weights"):
                self._grid_weights = {"cic": {}, "ngp": {}}

    def plot_spectroscopy(
        self,
        instrument_label,
        combined_spectra=True,
        stellar_spectra=False,
        gas_spectra=False,
        black_hole_spectra=False,
        show=False,
        ylimits=(),
        xlimits=(),
        figsize=(3.5, 5),
        quantity_to_plot="lnu",
        fig=None,
        ax=None,
    ):
        """Plot an instrument's rest frame spectroscopy.

        This will plot the rest frame spectroscopy (spectroscopy_lnu) for the
        galaxy and its components using the instrument's wavelength array.
        The spectra are plotted in the order they are stored in the
        spectroscopy dictionary.

        If the instrument has a line spread function (LSF), the spectroscopy
        with it applied (spectroscopy_lsf_lnu) is plotted instead.

        Args:
            instrument_label (str):
                The label of the instrument whose spectroscopy to plot.
            combined_spectra (bool/list, string/string):
                The specific combined galaxy spectra to plot. (e.g "total")
                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            stellar_spectra (bool/list, string/string):
                The specific stellar spectra to plot. (e.g. "incident")
                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            gas_spectra (bool/list, string/string):
                The specific gas spectra to plot. (e.g. "total")
                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            black_hole_spectra (bool/list, string/string):
                The specific black hole spectra to plot. (e.g "blr")
                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            show (bool):
                Flag for whether to show the plot or just return the
                figure and axes.
            ylimits (tuple):
                The limits to apply to the y axis. If not provided the limits
                will be calculated with the lower limit set to 1000 (100)
                times less than the peak of the spectrum for rest_frame
                (observed) spectra.
            xlimits (tuple):
                The limits to apply to the x axis. If not provided the optimal
                limits are found based on the ylimits.
            figsize (tuple):
                Tuple with size 2 defining the figure size.
            quantity_to_plot (string):
                The sed property to plot. Can be "lnu", "luminosity" or "llam"
                for rest frame spectra or "fnu", "flam" or "flux" for observed
                spectra. Defaults to "lnu".
            fig (matplotlib.pyplot.figure):
                The matplotlib figure object to plot on. If None a new
                figure is created.
            ax (matplotlib.axes):
                The matplotlib axes object to plot on. If None a new
                axes is created.

        Returns:
            fig (matplotlib.pyplot.figure)
                The matplotlib figure object for the plot.
            ax (matplotlib.axes)
                The matplotlib axes object containing the plotted data.
        """

        def pick_spectroscopy(emitter):
            """Get the spectroscopy to plot for the galaxy or a component."""
            # Use the spectroscopy with the instrument's LSF applied if it
            # has one
            if instrument_label in emitter.spectroscopy_lsf_lnu:
                return emitter.spectroscopy_lsf_lnu[instrument_label]
            return emitter.spectroscopy_lnu[instrument_label]

        # We need to construct the dictionary of all spectra to plot for each
        # component based on what we've been passed
        spectra = {}

        # Get the combined spectra
        if combined_spectra:
            if isinstance(combined_spectra, list):
                spectra.update(
                    {
                        key: pick_spectroscopy(self)[key]
                        for key in combined_spectra
                    }
                )
            elif isinstance(combined_spectra, Sed):
                spectra.update(
                    {
                        "combined_spectra": combined_spectra,
                    }
                )
            else:
                spectra.update(pick_spectroscopy(self))

        # Get the stellar spectra
        if stellar_spectra:
            if isinstance(stellar_spectra, list):
                spectra.update(
                    {
                        "Stellar " + key: pick_spectroscopy(self.stars)[key]
                        for key in stellar_spectra
                    }
                )
            elif isinstance(stellar_spectra, Sed):
                spectra.update(
                    {
                        "stellar_spectra": stellar_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Stellar " + key: pick_spectroscopy(self.stars)[key]
                        for key in pick_spectroscopy(self.stars)
                    }
                )

        # Get the gas spectra
        if gas_spectra:
            if isinstance(gas_spectra, list):
                spectra.update(
                    {
                        "Gas " + key: pick_spectroscopy(self.gas)[key]
                        for key in gas_spectra
                    }
                )
            elif isinstance(gas_spectra, Sed):
                spectra.update(
                    {
                        "gas_spectra": gas_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Gas " + key: pick_spectroscopy(self.gas)[key]
                        for key in pick_spectroscopy(self.gas)
                    }
                )

        # Get the black hole spectra
        if black_hole_spectra:
            if isinstance(black_hole_spectra, list):
                spectra.update(
                    {
                        "Black Hole " + key: pick_spectroscopy(
                            self.black_holes
                        )[key]
                        for key in black_hole_spectra
                    }
                )
            elif isinstance(black_hole_spectra, Sed):
                spectra.update(
                    {
                        "black_hole_spectra": black_hole_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Black Hole " + key: pick_spectroscopy(
                            self.black_holes
                        )[key]
                        for key in pick_spectroscopy(self.black_holes)
                    }
                )

        # Add the instrument to the key (label) of each spectra
        old_keys = list(spectra.keys())
        for key in old_keys:
            spectra[f"{instrument_label}: {key}"] = spectra[key]
            del spectra[key]

        return plot_spectra(
            spectra,
            show=show,
            ylimits=ylimits,
            xlimits=xlimits,
            figsize=figsize,
            draw_legend=isinstance(spectra, dict),
            quantity_to_plot=quantity_to_plot,
            fig=fig,
            ax=ax,
        )

    def plot_observed_spectroscopy(
        self,
        instrument_label,
        combined_spectra=True,
        stellar_spectra=False,
        gas_spectra=False,
        black_hole_spectra=False,
        show=False,
        ylimits=(),
        xlimits=(),
        figsize=(3.5, 5),
        quantity_to_plot="fnu",
        fig=None,
        ax=None,
    ):
        """Plot an instrument's observer frame spectroscopy.

        This will plot the observer frame spectroscopy (spectroscopy_fnu) for
        the galaxy and its components using the instrument's wavelength
        array. The spectra are plotted in the order they are stored in the
        spectroscopy dictionary.

        If the instrument has a line spread function (LSF), the spectroscopy
        with it applied (spectroscopy_lsf_fnu) is plotted instead.

        Args:
            instrument_label (str):
                The label of the instrument whose spectroscopy to plot.
            combined_spectra (bool/list, string/string):
                The specific combined galaxy spectroscopy to plot.
                (e.g "total")

                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            stellar_spectra (bool/list, string/string):
                The specific stellar spectroscopy to plot. (e.g. "incident")

                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            gas_spectra (bool/list, string/string):
                The specific gas spectroscopy to plot. (e.g. "total")

                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            black_hole_spectra (bool/list, string/string):
                The specific black hole spectroscopy to plot. (e.g "blr")

                    - If True all spectra are plotted.
                    - If a list of strings each specifc spectra is plotted.
                    - If a single string then only that spectra is plotted.
            show (bool):
                Flag for whether to show the plot or just return the
                figure and axes.
            ylimits (tuple):
                The limits to apply to the y axis. If not provided the limits
                will be calculated with the lower limit set to 1000 (100)
                times less than the peak of the spectrum for rest_frame
                (observed) spectra.
            xlimits (tuple):
                The limits to apply to the x axis. If not provided the optimal
                limits are found based on the ylimits.
            figsize (tuple):
                Tuple with size 2 defining the figure size.
            quantity_to_plot (string):
                The sed property to plot. Can be "lnu", "luminosity" or "llam"
                for rest frame spectra or "fnu", "flam" or "flux" for observed
                spectra. Defaults to "lnu".
            fig (matplotlib.pyplot.figure):
                The matplotlib figure object to plot on. If None a new
                figure is created.
            ax (matplotlib.axes):
                The matplotlib axes object to plot on. If None a new
                axes is created.

        Returns:
            fig (matplotlib.pyplot.figure)
                The matplotlib figure object for the plot.
            ax (matplotlib.axes)
                The matplotlib axes object containing the plotted data.
        """

        def pick_spectroscopy(emitter):
            """Get the spectroscopy to plot for the galaxy or a component."""
            # Use the spectroscopy with the instrument's LSF applied if it
            # has one
            if instrument_label in emitter.spectroscopy_lsf_fnu:
                return emitter.spectroscopy_lsf_fnu[instrument_label]
            return emitter.spectroscopy_fnu[instrument_label]

        # We need to construct the dictionary of all spectra to plot for each
        # component based on what we've been passed
        spectra = {}

        # Get the combined spectra
        if combined_spectra:
            if isinstance(combined_spectra, list):
                spectra.update(
                    {
                        key: pick_spectroscopy(self)[key]
                        for key in combined_spectra
                    }
                )
            elif isinstance(combined_spectra, Sed):
                spectra.update(
                    {
                        "combined_spectra": combined_spectra,
                    }
                )
            else:
                spectra.update(pick_spectroscopy(self))

        # Get the stellar spectra
        if stellar_spectra:
            if isinstance(stellar_spectra, list):
                spectra.update(
                    {
                        "Stellar " + key: pick_spectroscopy(self.stars)[key]
                        for key in stellar_spectra
                    }
                )
            elif isinstance(stellar_spectra, Sed):
                spectra.update(
                    {
                        "stellar_spectra": stellar_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Stellar " + key: pick_spectroscopy(self.stars)[key]
                        for key in pick_spectroscopy(self.stars)
                    }
                )

        # Get the gas spectra
        if gas_spectra:
            if isinstance(gas_spectra, list):
                spectra.update(
                    {
                        "Gas " + key: pick_spectroscopy(self.gas)[key]
                        for key in gas_spectra
                    }
                )
            elif isinstance(gas_spectra, Sed):
                spectra.update(
                    {
                        "gas_spectra": gas_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Gas " + key: pick_spectroscopy(self.gas)[key]
                        for key in pick_spectroscopy(self.gas)
                    }
                )

        # Get the black hole spectra
        if black_hole_spectra:
            if isinstance(black_hole_spectra, list):
                spectra.update(
                    {
                        "Black Hole " + key: pick_spectroscopy(
                            self.black_holes
                        )[key]
                        for key in black_hole_spectra
                    }
                )
            elif isinstance(black_hole_spectra, Sed):
                spectra.update(
                    {
                        "black_hole_spectra": black_hole_spectra,
                    }
                )
            else:
                spectra.update(
                    {
                        "Black Hole " + key: pick_spectroscopy(
                            self.black_holes
                        )[key]
                        for key in pick_spectroscopy(self.black_holes)
                    }
                )

        # Add the instrument to the key (label) of each spectra
        old_keys = list(spectra.keys())
        for key in old_keys:
            spectra[f"{instrument_label}: {key}"] = spectra[key]
            del spectra[key]

        return plot_observed_spectra(
            spectra,
            self.redshift,
            show=show,
            ylimits=ylimits,
            xlimits=xlimits,
            figsize=figsize,
            draw_legend=isinstance(spectra, dict),
            quantity_to_plot=quantity_to_plot,
            fig=fig,
            ax=ax,
        )

    def print_used_parameters(self, *models):
        """Print the parameters used by emission models in a formatted table.

        This method displays all parameters that have been cached during
        emission model calculations, organized by model label. Each model's
        parameters are shown with their computed values.

        The output is formatted using TableFormatter to match the style
        of other print methods in synthesizer.

        Args:
            *models (str):
                Optional model labels to print. If provided, only the
                specified models will be printed. If not provided, all
                cached models will be printed from all components
                (stars, black holes, and galaxy).
        """
        from synthesizer.utils.ascii_table import TableFormatter

        # Print stars used parameters if available
        if self.stars is not None:
            self.stars.print_used_parameters(*models)

        # Print black holes used parameters if available
        if self.black_holes is not None:
            self.black_holes.print_used_parameters(*models)

        # Print galaxy model parameters
        print("Galaxy Model Parameters:")

        # Check if cache is empty
        if len(self.model_param_cache) == 0:
            print("No cached model parameters on Galaxy.")
            return

        # Determine which models to print
        if len(models) > 0:
            # Filter to only the requested models
            models_to_print = {
                label: params
                for label, params in self.model_param_cache.items()
                if label in models
            }
            # Warn about any requested models that don't exist
            missing = set(models) - set(self.model_param_cache.keys())
            if len(missing) > 0:
                print(
                    f"The following models were not found in "
                    f"the cache: {', '.join(missing)}"
                )
        else:
            # Print all models
            models_to_print = self.model_param_cache

        # Check if we have any models to print after filtering
        if not models_to_print:
            print("No matching models found in Galaxy cache.")
            return

        # Loop over each model in the cache
        for model_label, params in models_to_print.items():
            # Create a simple object to hold the parameters for this model
            class ModelParams:
                def __init__(self, params_dict):
                    for key, value in params_dict.items():
                        setattr(self, key, value)

            # Create the object and format it
            param_obj = ModelParams(params)
            formatter = TableFormatter(param_obj)

            # Print the table for this model
            print(formatter.get_table(f"Model: {model_label}"))

    def get_dust_curve_params_sommovigobartlett2026(
        self,
        sigma_sfr=None,
        inclination=None,
        z_gas=None,
        log10_mstar=None,
        ssfr=None,
        sfr_timescale=100 * Myr,
        dust_model="MW",
        add_noise=False,
    ):
        """Get the dust curve parameters for Sommovigo & Bartlett 2026.

        This method is a perquisite for using the SommovigoBartlett2026 dust
        curve model without fixing all the dust curve parameters to fixed
        values.

        Running this function will compute the dust curve parameters based on
        this galaxies properties and attach them to the stars component ready
        for using the dust curve transformer in calls to get_spectra. This
        function will attach:

            - self.stars.tau_v (V-band optical depth)
            - self.stars.B_0 (uv bump amplitude)
            - self.stars.B_1s (linear slope term, scaled by 1e-3)
            - self.stars.B_2s (slope modulation)
            - self.stars.B_3 (Exponential/curvature parameter)

        Based on (also computed in this function where necessary):

            - Star formation rate surface density (sigma_SFR)
            - inclination
            - Gas phase metallicity (Z_gas, averaged over the galaxy)
            - Log 10 of the stellar mass (log10(M_star))
            - Specific star formation rate (sSFR)

        Each galaxy property can be provided directly, named by a string
        referring to an attribute on this galaxy, or left as None to calculate
        it from the attached particle data.

        Args:
            sigma_sfr (unyt_quantity/float/str):
                Star formation rate surface density. Unitless values are
                interpreted as Msun / yr / kpc**2.
            inclination (unyt_quantity/float/str):
                Inclination angle. Unitless values are interpreted as degrees.
                If None, an isotropically distributed inclination is drawn.
            z_gas (float/str):
                Gas mass-weighted metallicity as an absolute mass fraction.
            log10_mstar (float/str):
                Log10 of the stellar mass in Msun.
            ssfr (unyt_quantity/float/str):
                Specific star formation rate. Unitless values are interpreted
                as Gyr**-1.
            sfr_timescale (unyt_quantity):
                Timescale over which the star formation rate is averaged.
                Defaults to 100 Myr, matching the model calibration.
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
                Predicted attenuation parameters, including A_V and tau_v.
        """
        # Ensure we have both stars and gas components to calculate the
        # parameters from
        if self.stars is None:
            raise exceptions.MissingAttribute(
                "SommovigoBartlett2026 parameter prediction requires a "
                "stellar component."
            )

        def resolve(value):
            """Unpack a parameter value.

            A local version of get_params to resolve the value of a parameter,
            whether it's a string referring to an attribute or a direct value.
            """
            if not isinstance(value, str):
                return value
            if not hasattr(self, value):
                raise exceptions.MissingAttribute(
                    f"Galaxy has no attribute '{value}'."
                )
            return getattr(self, value)

        # Resolve all the parameters, whether they are direct values or strings
        sigma_sfr = resolve(sigma_sfr)
        inclination = resolve(inclination)
        z_gas = resolve(z_gas)
        log10_mstar = resolve(log10_mstar)
        ssfr = resolve(ssfr)

        # Calculate the star formation rate if we don't have sigma_sfr or ssfr
        sfr = (
            self.stars.get_sfr(sfr_timescale)
            if sigma_sfr is None or ssfr is None
            else None
        )

        # Calculate the stellar mass if we don't have log10_mstar or ssfr
        if log10_mstar is None or ssfr is None:
            if self.stars.current_masses is None:
                raise exceptions.MissingAttribute(
                    "Stellar current masses are required to predict the "
                    "SommovigoBartlett2026 parameters."
                )
            mstar = np.sum(self.stars.current_masses)
            if mstar <= 0 * Msun:
                raise exceptions.InconsistentArguments(
                    "Total stellar mass must be positive."
                )

        # Calculate the star formation rate surface density if we don't have it
        if sigma_sfr is None:
            radius = self.stars.get_half_mass_radius()
            if radius <= 0 * kpc:
                raise exceptions.InconsistentArguments(
                    "Stellar half-mass radius must be positive."
                )
            sigma_sfr = sfr / (np.pi * radius**2)
        elif not hasattr(sigma_sfr, "units"):
            sigma_sfr = unyt_quantity(sigma_sfr, units="Msun/yr/kpc**2")

        # Sample an inclination if a specific one was not provided
        if inclination is None:
            inclination = (
                np.degrees(np.arccos(np.random.uniform(0.0, 1.0))) * degree
            )
        elif not hasattr(inclination, "units"):
            inclination = inclination * degree

        # Calculate the mass weighted gas phase metallicity if we don't have it
        if z_gas is None:
            if self.gas is None:
                raise exceptions.MissingAttribute(
                    "A gas component is required to calculate z_gas. Pass "
                    "z_gas directly or as a galaxy attribute instead."
                )
            gas_mass = np.sum(self.gas.masses)
            if gas_mass <= 0 * Msun:
                raise exceptions.InconsistentArguments(
                    "Total gas mass must be positive."
                )
            z_gas = np.sum(self.gas.masses * self.gas.metallicities) / gas_mass

        # Calculate the log10 of the stellar mass if we don't have it
        if log10_mstar is None:
            log10_mstar = np.log10(mstar.to("Msun").value)

        # Calculate the specific star formation rate if we don't have it
        if ssfr is None:
            ssfr = (sfr / mstar).to(Gyr**-1)
        elif not hasattr(ssfr, "units"):
            ssfr = ssfr / Gyr

        # Now we have all the parameters we need, we can call the predict
        # class method to get the dust curve parameters
        params = SommovigoBartlett2026.predict(
            sigma_sfr=sigma_sfr,
            inclination=inclination,
            z_gas=z_gas,
            log10_mstar=log10_mstar,
            ssfr=ssfr,
            dust_model=dust_model,
            add_noise=add_noise,
        )

        # Attach the parameters to the stars component for later use by the
        # dust curve transformer
        for param in ("tau_v", "B_0", "B_1s", "B_2s", "B_3"):
            setattr(self.stars, param, params[param])

        return params
