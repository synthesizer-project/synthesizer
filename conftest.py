"""A collection of fixtures for testing the synthesizer package."""

import gc
import sysconfig

import numpy as np
import pytest
from scipy import signal
from unyt import (
    Hz,
    K,
    Mpc,
    Msun,
    Myr,
    angstrom,
    cm,
    dimensionless,
    erg,
    km,
    kpc,
    s,
    unyt_array,
    yr,
)

from synthesizer.emission_models import (
    BimodalPacmanEmission,
    IncidentEmission,
    IntrinsicEmission,
    NebularContinuumEmission,
    NebularEmission,
    NebularLineEmission,
    PacmanEmission,
    ReprocessedEmission,
    TemplateEmission,
    TransmittedEmission,
)
from synthesizer.emission_models.attenuation import Asada25, Inoue14, Madau96
from synthesizer.emission_models.transformers.dust_attenuation import PowerLaw
from synthesizer.emissions import LineCollection, Sed
from synthesizer.grid import Grid, Template
from synthesizer.instruments import FilterCollection, Instrument
from synthesizer.instruments.filters import UVJ
from synthesizer.kernel_functions import Kernel
from synthesizer.parametric.stars import Stars as ParametricStars
from synthesizer.particle import BlackHoles, Galaxy, Gas, Stars
from synthesizer.photometry import PhotometryCollection
from synthesizer.pipeline import Pipeline


def pytest_configure(config):
    """Use collision-free IPC sockets for parallel notebook kernels."""
    if config.getoption("nbmake", default=False) and hasattr(
        config, "workerinput"
    ):
        import os

        from jupyter_client.manager import AsyncKernelManager, KernelManager

        def _worker_ipc_path(_):
            return f"/tmp/synthesizer-{os.getpid()}-kernel-ipc"

        for manager in (KernelManager, AsyncKernelManager):
            manager.transport.default_value = "ipc"
            manager._ip_default = _worker_ipc_path


# ================================ MEMORY =====================================


@pytest.fixture(autouse=sysconfig.get_config_var("Py_GIL_DISABLED") == 1)
def collect_cyclic_garbage():
    """Free any reference cycles left by a test on free-threaded Python.

    Some tests leave reference cycles behind (e.g. via exception tracebacks
    or mocks) which keep large objects such as grids alive until the cyclic
    garbage collector runs. On free-threaded builds it runs too rarely to
    keep up, so a test session runs out of memory. This is only autouse on
    free-threaded builds.
    """
    yield
    gc.collect()


# ============================= DUST GENERATORS ===============================


@pytest.fixture
def dust_wavelengths():
    """Return a standard wavelength grid for dust emission testing."""
    return np.logspace(3, 6, 100) * angstrom


@pytest.fixture
def dust_temperatures():
    """Return a range of dust temperatures for testing."""
    return np.array([10, 20, 50, 100]) * unyt_array([1, 1, 1, 1], "K")


@pytest.fixture
def mock_dust_grid():
    """Return a mock dust grid for testing DraineLi07."""

    class MockDustGrid:
        def __init__(self):
            # Grid parameters that DL07 expects
            self.qpah = np.array([0.01, 0.025, 0.05, 0.1])
            self.umin = np.array([0.5, 1.0, 2.0, 5.0])
            self.alpha = np.array([1.5, 2.0, 2.5])

            # Mock spectra data - create realistic dimensionality
            n_lam = 100
            n_qpah = len(self.qpah)
            n_umin = len(self.umin)
            n_alpha = len(self.alpha)

            # Mock diffuse component (indexed by qpah, umin)
            diffuse_data = {}
            for i in range(n_qpah):
                for j in range(n_umin):
                    qpah_mask = np.zeros(n_qpah, dtype=bool)
                    umin_mask = np.zeros(n_umin, dtype=bool)
                    qpah_mask[i] = True
                    umin_mask[j] = True
                    key = (tuple(qpah_mask), tuple(umin_mask))
                    # Create mock spectrum with some temperature dependence
                    spec = np.exp(-np.linspace(0, 5, n_lam)) * 1e30
                    diffuse_data[key] = [spec]

            # Mock PDR component (indexed by qpah, umin, alpha)
            pdr_data = {}
            for i in range(n_qpah):
                for j in range(n_umin):
                    for k in range(n_alpha):
                        qpah_mask = np.zeros(n_qpah, dtype=bool)
                        umin_mask = np.zeros(n_umin, dtype=bool)
                        alpha_mask = np.zeros(n_alpha, dtype=bool)
                        qpah_mask[i] = True
                        umin_mask[j] = True
                        alpha_mask[k] = True
                        key = (
                            tuple(qpah_mask),
                            tuple(umin_mask),
                            tuple(alpha_mask),
                        )
                        # Create mock spectrum
                        spec = np.exp(-np.linspace(1, 3, n_lam)) * 5e29
                        pdr_data[key] = [spec]

            self.spectra = {"diffuse": diffuse_data, "pdr": pdr_data}

        def interp_spectra(self, new_lam):
            """Mock interpolation - just ensure method exists."""
            pass

    return MockDustGrid()


@pytest.fixture
def mock_emitter():
    """Return a mock emitter for testing dust generators."""

    class MockEmitter:
        def __init__(self):
            self.redshift = 0.0
            self.dust_mass = 1e6 * Msun
            self.dust_to_gas = 0.01
            self.hydrogen_mass = 0.74 * self.dust_mass / self.dust_to_gas

    return MockEmitter()


@pytest.fixture
def mock_emission_model():
    """Return a mock emission model for testing dust generators."""

    class MockEmissionModel:
        def __init__(self):
            self.per_particle = False
            self.fixed_parameters = {}

    return MockEmissionModel()


@pytest.fixture
def mock_intrinsic_sed():
    """Return a mock intrinsic SED for energy balance testing."""
    lam = np.logspace(3, 6, 100) * angstrom
    # Simple power law spectrum
    lnu = 1e30 * (lam / (1000 * angstrom)) ** (-1.5) * erg / s / Hz
    sed = Sed(lam=lam, lnu=lnu)
    return sed


@pytest.fixture
def mock_attenuated_sed():
    """Return a mock attenuated SED for energy balance testing."""
    lam = np.logspace(3, 6, 100) * angstrom
    # Attenuated version - reduced by factor of 2
    lnu = 5e29 * (lam / (1000 * angstrom)) ** (-1.5) * erg / s / Hz
    sed = Sed(lam=lam, lnu=lnu)
    return sed


# ================================== GRID =====================================


@pytest.fixture
def test_grid():
    """Return a Grid object."""
    return Grid("test_grid.hdf5")


@pytest.fixture
def test_template():
    """Return a Template object."""
    lam = unyt_array(np.linspace(1000, 10000, 100), "angstrom")
    lnu = unyt_array(np.ones_like(lam.value), "erg/s/Hz")
    return Template(lam, lnu)


@pytest.fixture
def lam():
    """Return a wavelength array.

    This function generates a logarithmically spaced array of wavelengths
    ranging from 10^2 to 10^6 angstroms, with 1000 points in total.

    Returns:
        np.ndarray:
            A numpy array containing the generated wavelengths with
            angstrom units.
    """
    return np.logspace(2, 6, 1000) * angstrom


# ================================= MODELS ====================================


@pytest.fixture
def nebular_emission_model(test_grid):
    """Return a NebularEmission object."""
    # First need a grid to pass to the NebularEmission object
    nebular_line = NebularLineEmission(
        grid=test_grid,
    )
    nebular_continuum = NebularContinuumEmission(
        grid=test_grid,
    )
    return NebularEmission(
        grid=test_grid,
        nebular_line=nebular_line,
        nebular_continuum=nebular_continuum,
    )


@pytest.fixture
def incident_emission_model(test_grid):
    """Return a IncidentEmission object."""
    # First need a grid to pass to the IncidentEmission object
    return IncidentEmission(grid=test_grid)


@pytest.fixture
def transmitted_emission_model(test_grid, incident_emission_model):
    """Return a TransmittedEmission object."""
    # First need a grid to pass to the IncidentEmission object
    return TransmittedEmission(
        grid=test_grid,
        incident=incident_emission_model,
    )


@pytest.fixture
def reprocessed_emission_model(
    test_grid,
    nebular_emission_model,
    transmitted_emission_model,
):
    """Return a ReprocessedEmission object."""
    # First need a grid to pass to the IncidentEmission object
    return ReprocessedEmission(
        grid=test_grid,
        nebular=nebular_emission_model,
        transmitted=transmitted_emission_model,
    )


@pytest.fixture
def intrinsic_emission_model(test_grid):
    """Return an IntrinsicEmission object."""
    return IntrinsicEmission(grid=test_grid)


@pytest.fixture
def pacman_emission_model(test_grid):
    """Return a PacmanEmission object."""
    return PacmanEmission(grid=test_grid)


@pytest.fixture
def bimodal_pacman_emission_model(test_grid):
    """Return a BimodalPacmanEmission object."""
    return BimodalPacmanEmission(
        grid=test_grid,
        dust_curve_ism=PowerLaw(slope=-0.7),
        dust_curve_birth=PowerLaw(slope=-1.3),
        age_pivot=6.7 * dimensionless,
    )


@pytest.fixture
def template_emission_model_bh(test_template):
    """Return a TemplateEmission object."""
    return TemplateEmission(
        test_template, emitter="blackhole", per_particle=True
    )


# ================================= IGMS ======================================


@pytest.fixture
def i14():
    """Return an Inoue14 IGM object."""
    return Inoue14()


@pytest.fixture
def m96():
    """Return a Madau96 IGM object."""
    return Madau96()


@pytest.fixture
def a24():
    """Return an Asada25 IGM object."""
    return Asada25()


# ================================= STARS =====================================


@pytest.fixture
def particle_stars_A():
    """Return a particle Stars object."""
    return Stars(
        initial_masses=np.array([1.0, 2.0, 3.0]) * 1e6 * Msun,
        ages=np.array([1.0, 2.0, 3.0]) * Myr,
        metallicities=np.array([0.01, 0.02, 0.03]),
        redshift=1.0,
        tau_v=np.array([0.1, 0.2, 0.3]),
        coordinates=np.random.rand(3, 3) * kpc,
        dummy_attr=1.0,
    )


@pytest.fixture
def particle_stars_B():
    """Return a particle Stars object."""
    return Stars(
        initial_masses=np.array([4.0, 5.0, 6.0, 7.0]) * 1e6 * Msun,
        ages=np.array([4.0, 5.0, 6.0, 7.0]) * Myr,
        metallicities=np.array([0.04, 0.05, 0.06, 0.07]),
        redshift=1.0,
        tau_v=np.array([0.4, 0.5, 0.6, 0.7]),
        coordinates=np.random.rand(4, 3) * Mpc,
        dummy_attr=1.2,
    )


@pytest.fixture
def unit_mass_stars():
    """Return a particle Stars object with unit masses for weighting tests."""
    return Stars(
        initial_masses=np.ones(3) * Msun,
        ages=np.array([1.0, 2.0, 3.0]) * Myr,
        metallicities=np.array([0.01, 0.02, 0.03]),
        redshift=1.0,
        tau_v=np.array([0.1, 0.2, 0.3]),
        coordinates=np.array(
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]
        )
        * kpc,
        current_masses=np.ones(3) * Msun,
    )


@pytest.fixture
def unit_emission_stars():
    """Return a particle Stars object with unit masses for weighting tests."""
    stars = Stars(
        initial_masses=np.ones(3) * Msun,
        ages=np.array([1.0, 2.0, 3.0]) * Myr,
        metallicities=np.array([0.01, 0.02, 0.03]),
        redshift=1.0,
        tau_v=np.array([0.1, 0.2, 0.3]),
        coordinates=np.array(
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]
        )
        * kpc,
        current_masses=np.ones(3) * Msun,
    )
    fake_filters = FilterCollection(
        tophat_dict={
            "fake": {"lam_eff": 1500 * angstrom, "lam_fwhm": 200 * angstrom}
        },
        new_lam=np.linspace(1000, 2000, 200) * angstrom,
    )
    stars.particle_photo_lnu["FAKE"] = PhotometryCollection(
        filters=fake_filters,
        photometry=np.ones((1, 3)) * erg / s / Hz,
    )
    stars.particle_photo_fnu["FAKE"] = PhotometryCollection(
        filters=fake_filters,
        photometry=np.ones((1, 3)) * erg / s / cm**2 / Hz,
    )
    return stars


@pytest.fixture
def random_part_stars():
    """Return a particle Stars object with velocities."""
    # Randomly generate the attribute we'll need for the stars
    nstars = np.random.randint(10, 100)
    initial_masses = np.random.uniform(0.1, 10, nstars) * 1e6 * Msun
    ages = np.random.uniform(4, 7, nstars) * Myr
    metallicities = np.random.uniform(0.01, 0.1, nstars)
    redshift = np.random.randint(0, 10)
    tau_v = np.random.uniform(0.1, 0.9, nstars)
    coordinates = (
        np.random.normal(
            0.0,
            np.random.rand(1) * 0.01,
            (nstars, 3),
        )
        * Mpc
    )
    velocities = (
        np.random.normal(
            np.random.uniform(-100, 100),
            np.random.rand(1) * 200,
            (nstars, 3),
        )
        * km
        / s
    )
    smls = np.random.uniform(0.005, 0.001, nstars) * Mpc

    return Stars(
        initial_masses=initial_masses,
        ages=ages,
        metallicities=metallicities,
        redshift=redshift,
        tau_v=tau_v,
        coordinates=coordinates,
        velocities=velocities,
        smoothing_lengths=smls,
    )


@pytest.fixture
def single_star_particle():
    """Return a particle Stars object with a single star."""
    return Stars(
        initial_masses=np.array([1.0]) * Msun,
        ages=np.array([1e7]) * yr,
        metallicities=np.array([0.01]),
        redshift=1.0,
        tau_v=np.array([0.1]),
        coordinates=np.random.rand(1, 3) * kpc,
    )


@pytest.fixture
def single_star_parametric(test_grid):
    """Return a parametric Stars object with a single star."""
    return ParametricStars(
        test_grid.log10ages,
        test_grid.metallicities,
        sf_hist=1e7 * yr,
        metal_dist=0.01,
        initial_mass=1 * Msun,
    )


# ================================= GAS =======================================


@pytest.fixture
def particle_gas_A():
    """Return a particle Gas object."""
    return Gas(
        masses=np.array([1.0, 2.0, 3.0]) * 1e6 * Msun,
        metallicities=np.array([0.01, 0.02, 0.03]),
        redshift=1.0,
        coordinates=np.random.rand(3, 3) * Mpc,
        dust_to_metal_ratio=0.3,
    )


@pytest.fixture
def particle_gas_B():
    """Return a particle Gas object."""
    return Gas(
        masses=np.array([4.0, 5.0, 6.0, 7.0]) * 1e6 * Msun,
        metallicities=np.array([0.04, 0.05, 0.06, 0.07]),
        redshift=1.0,
        coordinates=np.random.rand(4, 3) * Mpc,
        dust_to_metal_ratio=0.3,
    )


@pytest.fixture
def random_particle_gas():
    """Return a particle Gas object with velocities."""
    # Randomly generate the attribute we'll need for the gas
    ngas = np.random.randint(2, 10)
    masses = np.random.uniform(0.1, 10, ngas) * 1e6 * Msun
    metallicities = np.random.uniform(0.01, 0.1, ngas)
    redshift = np.random.randint(0, 10)
    coordinates = (
        np.random.normal(
            0.1,
            np.random.rand(1) * 100,
            (ngas, 3),
        )
        * Mpc
    )
    velocities = (
        np.random.normal(
            np.random.uniform(-100, 100),
            np.random.rand(1) * 200,
            (ngas, 3),
        )
        * km
        / s
    )
    smls = np.random.uniform(0.1, 1, ngas) * Mpc

    return Gas(
        masses=masses,
        metallicities=metallicities,
        redshift=redshift,
        coordinates=coordinates,
        velocities=velocities,
        dust_to_metal_ratio=0.3,
        smoothing_lengths=smls,
    )


# ================================== AGN ======================================


@pytest.fixture
def particle_black_hole():
    """Return a particle BlackHole object."""
    return BlackHoles(
        masses=np.array([1.0, 2.0, 3.0]) * 1e6 * Msun,
        accretion_rates=np.array([1.0, 2.0, 3.0]) * Msun / yr,
        redshift=1.0,
        coordinates=np.random.rand(3, 3) * Mpc,
    )


@pytest.fixture
def single_particle_black_hole():
    """Return a particle BlackHole object with a single black hole."""
    return BlackHoles(
        masses=np.array([1.0]) * 1e6 * Msun,
        accretion_rates=np.array([1.0]) * Msun / yr,
        redshift=1.0,
        coordinates=np.random.rand(1, 3) * Mpc,
    )


@pytest.fixture
def single_particle_black_hole_scalars():
    """Return a particle BlackHole object with a single black hole."""
    return BlackHoles(
        masses=1.0 * 1e6 * Msun,
        accretion_rates=1.0 * Msun / yr,
        redshift=1.0,
        coordinates=np.random.rand(1, 3) * Mpc,
    )


@pytest.fixture
def random_particle_black_hole():
    """Return a particle BlackHole object with velocities."""
    # Randomly generate the attribute we'll need for the black holes
    nblackholes = np.random.randint(2, 5)
    masses = np.random.uniform(0.1, 10, nblackholes) * 1e6 * Msun
    accretion_rates = np.random.uniform(0.1, 10, nblackholes) * Msun / yr
    redshift = np.random.randint(0, 10)
    coordinates = (
        np.random.normal(
            0.1,
            np.random.rand(1) * 100,
            (nblackholes, 3),
        )
        * Mpc
    )
    velocities = (
        np.random.normal(
            np.random.uniform(-100, 100),
            np.random.rand(1) * 200,
            (nblackholes, 3),
        )
        * km
        / s
    )
    smls = np.random.uniform(0.1, 1, nblackholes) * Mpc

    return BlackHoles(
        masses=masses,
        accretion_rates=accretion_rates,
        redshift=redshift,
        coordinates=coordinates,
        velocities=velocities,
        smoothing_lengths=smls,
    )


# ================================= GALAXIES ==================================


@pytest.fixture
def random_particle_galaxy(
    random_particle_gas,
    random_part_stars,
    random_particle_black_hole,
):
    """Return a particle Galaxy object with random particles."""
    # Unify the redshifts of the component
    redshift = random_part_stars.redshift
    random_particle_gas.redshift = redshift
    random_particle_black_hole.redshift = redshift
    centre = random_part_stars.coordinates.mean(axis=0)
    return Galaxy(
        stars=random_part_stars,
        gas=random_particle_gas,
        black_holes=random_particle_black_hole,
        redshift=redshift,
        centre=centre,
    )


@pytest.fixture
def list_of_random_particle_galaxies(random_particle_galaxy):
    """Return a list of particle Galaxy objects with random particles."""
    # Unify the redshifts of the component
    return [random_particle_galaxy for _ in range(3)]


# ================================ FILTERS ====================================


@pytest.fixture
def filters_UVJ(lam):
    """Return a dictionary of UVJ filters."""
    return UVJ(new_lam=lam)


@pytest.fixture
def nircam_filters(lam):
    """Return a dictionary of NIRCam filters."""
    return FilterCollection(
        filter_codes=[
            f"JWST/NIRCam.{f}"
            for f in ["F090W", "F150W", "F200W", "F277W", "F356W", "F444W"]
        ],
        new_lam=lam,
    )


# =============================== INSTRUMENTS =================================


@pytest.fixture
def uvj_instrument(filters_UVJ):
    """Return a UVJ instrument object."""
    return Instrument("UVJ", filters=filters_UVJ)


@pytest.fixture
def nircam_instrument(nircam_filters):
    """Return a NIRCAM instrument object."""
    # Create a fake PSF for each filter
    psf = np.outer(
        signal.windows.gaussian(100, 3),
        signal.windows.gaussian(100, 3),
    )
    return Instrument(
        "JWST",
        filters=nircam_filters,
        resolution=1 * Mpc,
        psfs={f: psf for f in nircam_filters.filter_codes},
    )


@pytest.fixture
def nircam_instrument_no_psf(nircam_filters):
    """Return a NIRCAM instrument object without PSF."""
    return Instrument(
        "JWST",
        filters=nircam_filters,
        resolution=1 * Mpc,
    )


@pytest.fixture
def spectroscopy_instrument(test_grid):
    """Return a generic spectroscopy instrument object."""
    return Instrument("GenericSpec", lam=test_grid.lam)


@pytest.fixture
def spatial_spec_instrument(test_grid):
    """Return a generic spatial spectroscopy instrument object."""
    return Instrument("GenericIFU", lam=test_grid.lam, resolution=1 * Mpc)


@pytest.fixture
def spectroscopy_instruments(spectroscopy_instrument, spatial_spec_instrument):
    """Return a dictionary of spectroscopy instruments."""
    return spectroscopy_instrument + spatial_spec_instrument


@pytest.fixture
def uvj_nircam_insts(uvj_instrument, nircam_instrument):
    """Return a dictionary of UVJ and NIRCAM instruments."""
    return uvj_instrument + nircam_instrument


# ================================ PIPELINE ===================================


@pytest.fixture
def base_pipeline(nebular_emission_model):
    """Return an empty pipeline."""
    return Pipeline(
        emission_model=nebular_emission_model,
        nthreads=1,
        verbose=0,
    )


@pytest.fixture
def pipeline_with_galaxies(
    nebular_emission_model,
    list_of_random_particle_galaxies,
):
    """Return an empty pipeline."""
    p = Pipeline(
        emission_model=nebular_emission_model,
        nthreads=1,
        verbose=0,
    )
    p.add_galaxies(list_of_random_particle_galaxies)
    return p


@pytest.fixture
def pipeline_with_galaxies_per_particle(
    nebular_emission_model,
    list_of_random_particle_galaxies,
):
    """Return an empty pipeline."""
    # Make the emisison model per particle
    nebular_emission_model.set_per_particle(True)
    p = Pipeline(
        emission_model=nebular_emission_model,
        nthreads=1,
        verbose=0,
    )
    p.add_galaxies(list_of_random_particle_galaxies)
    return p


# ================================ SPECTRA ====================================


@pytest.fixture
def unit_sed(test_grid):
    """Return a unit Sed object."""
    return Sed(
        lam=test_grid.lam,
        lnu=np.ones_like(test_grid._lam) * erg / s / Hz,
    )


@pytest.fixture
def empty_sed(lam):
    """Return an Sed instance."""
    return Sed(lam=lam)


# ================================= LINES =====================================


@pytest.fixture
def simple_line_collection():
    """Return a simple LineCollection with two emission lines."""
    return LineCollection(
        line_ids=["O III 5007 A", "H 1 6563 A"],
        lam=np.array([5007, 6563]) * angstrom,
        lum=np.array([1e40, 1e39]) * erg / s,
        cont=np.array([1e38, 1e37]) * erg / s / Hz,
    )


@pytest.fixture
def multi_dimension_line_collection():
    """Return a LineCollection with multidimensional arrays of lines."""
    return LineCollection(
        line_ids=["O III 5007 A", "H 1 6563 A", "H 1 4861 A"],
        lam=np.array([5007, 6563, 4861]) * angstrom,
        lum=np.array([[1e40, 1e39, 1e38], [2e40, 2e39, 2e38]]) * erg / s,
        cont=np.array([[1e38, 1e37, 1e36], [2e38, 2e37, 2e36]]) * erg / s / Hz,
    )


@pytest.fixture
def line_ratio_collection(test_grid):
    """Return a LineCollection with lines needed for common ratios."""
    return test_grid.get_lines((1, 1))


# ================================== KERNEL ===================================


@pytest.fixture
def kernel():
    """Return a Kernel object."""
    sph_kernel = Kernel()
    return sph_kernel.get_kernel()


# ==================== STARS WITH EXISTING SPECTRA ===========================


@pytest.fixture
def stars_with_fake_spectra(test_grid):
    """Create a mock Stars object with fake spectra for string label tests."""
    # Create minimal Stars object
    initial_masses = np.array([1e6]) * Msun
    ages = np.array([10]) * Myr
    metallicities = np.array([0.01])

    stars = Stars(
        initial_masses=initial_masses,
        ages=ages,
        metallicities=metallicities,
    )

    # Create fake spectra using the test grid wavelengths
    fake_lnu = np.ones(len(test_grid.lam)) * erg / s / Hz

    # Add fake spectra to the Stars object
    stars.spectra = {
        "intrinsic": Sed(test_grid.lam, lnu=fake_lnu * 2.0),
        "attenuated": Sed(test_grid.lam, lnu=fake_lnu * 1.5),
        "transmitted": Sed(test_grid.lam, lnu=fake_lnu * 0.8),
        "nebular": Sed(test_grid.lam, lnu=fake_lnu * 0.3),
    }

    # Add fake particle spectra for per-particle tests
    fake_particle_lnu = (
        np.ones((stars.nstars, len(test_grid.lam))) * erg / s / Hz
    )

    stars.particle_spectra = {
        "intrinsic": Sed(test_grid.lam, lnu=fake_particle_lnu * 2.0),
        "attenuated": Sed(test_grid.lam, lnu=fake_particle_lnu * 1.5),
        "transmitted": Sed(test_grid.lam, lnu=fake_particle_lnu * 0.8),
        "nebular": Sed(test_grid.lam, lnu=fake_particle_lnu * 0.3),
    }
    return stars


@pytest.fixture
def energy_balance_model(test_grid):
    """Return a tree whose generator depends on two other models."""
    from synthesizer.emission_models import DustEmission, StellarEmissionModel
    from synthesizer.emission_models.generators.dust.blackbody import (
        Blackbody,
    )
    from synthesizer.emission_models.transformers import EscapingFraction

    intrinsic = StellarEmissionModel(
        label="intrinsic",
        grid=test_grid,
        extract="incident",
    )
    attenuated = StellarEmissionModel(
        label="attenuated",
        apply_to=intrinsic,
        transformer=EscapingFraction(("fesc",)),
        fesc=0.1,
    )
    return DustEmission(
        dust_emission_model=Blackbody(temperature=50 * K),
        emitter="stellar",
        label="dust_emission",
        dust_lum_intrinsic=intrinsic,
        dust_lum_attenuated=attenuated,
    )


@pytest.fixture
def dusty_stellar_model(test_grid):
    """Return a stellar only model which also generates dust emission."""
    from synthesizer.emission_models import Greybody, PacmanEmission
    from synthesizer.emission_models.attenuation import PowerLaw

    return PacmanEmission(
        grid=test_grid,
        tau_v=0.3,
        fesc=0.1,
        dust_curve=PowerLaw(slope=-1),
        dust_emission=Greybody(temperature=30 * K, emissivity=2.0),
    )
