"""Tests of black holes in galaxies, Pipelines, images and data cubes."""

import h5py
import numpy as np
import pytest
from astropy.cosmology import Planck18
from unyt import K, Msun, angstrom, cm, deg, kpc, unyt_array, yr

from synthesizer.emission_models import (
    BimodalPacmanEmission,
    BlackHoleEmissionModel,
    EmissionModel,
    IncidentEmission,
    NebularEmission,
    UnifiedAGN,
)
from synthesizer.emission_models.attenuation import PowerLaw
from synthesizer.emission_models.generators.dust import Greybody
from synthesizer.exceptions import InconsistentArguments
from synthesizer.grid import Grid
from synthesizer.instruments import FilterCollection, Instrument
from synthesizer.kernel_functions import Kernel
from synthesizer.particle import BlackHoles, Galaxy, Gas, Stars
from synthesizer.pipeline import Pipeline
from synthesizer.utils.util_funcs import hdf5_attr_value

LINES = ["H 1 6562.80A", "H 1 4861.32A"]
LAM = np.logspace(3, 4.5, 60) * angstrom
FOV = 60 * kpc


@pytest.fixture(scope="module")
def agn_grids():
    """Get the narrow and broad line region grids."""
    return Grid("test_grid_agn-nlr.hdf5"), Grid("test_grid_agn-blr.hdf5")


def unified(agn_grids, per_particle=False, **kwargs):
    """Make a UnifiedAGN model."""
    return UnifiedAGN(
        *agn_grids,
        torus_emission_model=Greybody(1000 * K, 1.5),
        per_particle=per_particle,
        **kwargs,
    )


def combined(test_grid, agn_grids, per_particle=False):
    """Make a model of stars plus black holes."""
    return EmissionModel(
        label="both",
        emitter="galaxy",
        combine=(
            IncidentEmission(
                test_grid, label="starlight", per_particle=per_particle
            ),
            unified(agn_grids, per_particle),
        ),
    )


def make_black_holes(nbh=1, offset=0.0, smoothed=True):
    """Make identical black holes at the centre (plus any offset)."""
    smoothing = {"smoothing_lengths": unyt_array(np.ones(nbh), kpc)}
    return BlackHoles(
        masses=unyt_array(np.full(nbh, 1e8), Msun),
        accretion_rates=unyt_array(np.full(nbh, 0.1), Msun / yr),
        inclinations=unyt_array(np.full(nbh, 20.0), deg),
        metallicities=np.full(nbh, 0.01),
        coordinates=unyt_array(np.full((nbh, 3), offset), kpc),
        centre=unyt_array(np.zeros(3), kpc),
        redshift=1.0,
        **(smoothing if smoothed else {}),
    )


def make_stars(nstars=20, seed=0):
    """Make random stars."""
    rng = np.random.default_rng(seed)
    return Stars(
        initial_masses=unyt_array(np.full(nstars, 1e6), Msun),
        current_masses=unyt_array(np.full(nstars, 1e6), Msun),
        ages=unyt_array(10 ** rng.uniform(6, 9, nstars), yr),
        metallicities=np.full(nstars, 0.01),
        coordinates=unyt_array(rng.normal(0, 3, (nstars, 3)), kpc),
        centre=unyt_array(np.zeros(3), kpc),
        smoothing_lengths=unyt_array(np.ones(nstars), kpc),
        redshift=1.0,
    )


def make_galaxy(nbh, seed=0, **kwargs):
    """Make a galaxy, without a black hole component if nbh is None."""
    return Galaxy(
        stars=make_stars(seed=seed),
        black_holes=None if nbh is None else make_black_holes(nbh),
        redshift=1.0,
        centre=unyt_array(np.zeros(3), kpc),
        **kwargs,
    )


def ifu(npix=60):
    """Make an integral field unit."""
    return Instrument("ifu", resolution=FOV / npix, lam=LAM)


def imager(grid, npix=60):
    """Make an imager."""
    filters = FilterCollection(
        tophat_dict={
            "a": {"lam_eff": 5000 * angstrom, "lam_fwhm": 1000 * angstrom}
        },
        new_lam=grid.lam,
    )
    return Instrument("imager", resolution=FOV / npix, filters=filters)


def get_cube(component, label, npix=60, cube_type="hist"):
    """Get a data cube of a component."""
    return component.get_data_cube(
        label=label,
        fov=FOV,
        instrument=ifu(npix),
        cube_type=cube_type,
        kernel=Kernel(),
    )


class TestMissingBlackHoles:
    """Tests of galaxies without any black holes."""

    @pytest.mark.parametrize("nbh", [None, 0])
    @pytest.mark.parametrize("per_particle", [False, True])
    def test_emission(self, test_grid, agn_grids, nbh, per_particle):
        """Only the stars emit anything."""
        galaxy = make_galaxy(nbh)
        model = combined(test_grid, agn_grids, per_particle)
        galaxy.get_spectra(model)
        galaxy.get_lines(LINES, model)
        np.testing.assert_allclose(
            galaxy.spectra["both"].lnu, galaxy.stars.spectra["starlight"].lnu
        )
        for attr in ("luminosity", "continuum"):
            np.testing.assert_allclose(
                getattr(galaxy.lines["both"], attr),
                getattr(galaxy.stars.lines["starlight"], attr),
            )

    def test_nothing_to_emit(self, agn_grids):
        """There is still an error if nothing in the model can emit."""
        model = EmissionModel(
            label="all", emitter="galaxy", combine=(unified(agn_grids),)
        )
        for bad_model in (model, unified(agn_grids)):
            with pytest.raises(InconsistentArguments, match="blackhole"):
                make_galaxy(None).get_spectra(bad_model)

    def test_component_only(self, test_grid, agn_grids):
        """A component can't use a model of the whole galaxy."""
        with pytest.raises(InconsistentArguments, match="Missing emitter"):
            make_stars().get_spectra(combined(test_grid, agn_grids))


class TestPipeline:
    """Tests of black holes in a Pipeline."""

    def run(self, test_grid, agn_grids, nbhs, max_npart=None):
        """Run a Pipeline with dusty black holes and write the results."""
        agn = BlackHoleEmissionModel(
            label="dusty_agn",
            apply_to=unified(agn_grids, True),
            dust_curve=PowerLaw(slope=-1),
            tau_v="tau_v",
            per_particle=True,
        )
        model = EmissionModel(
            label="both",
            emitter="galaxy",
            combine=(
                IncidentEmission(
                    test_grid, label="starlight", per_particle=True
                ),
                agn,
            ),
        )
        rng = np.random.default_rng(1)
        gas = Gas(
            masses=unyt_array(np.full(10, 1e7), Msun),
            metallicities=np.full(10, 0.01),
            coordinates=unyt_array(rng.normal(0, 3, (10, 3)), kpc),
            centre=unyt_array(np.zeros(3), kpc),
            smoothing_lengths=unyt_array(np.full(10, 2.0), kpc),
            dust_to_metal_ratio=0.3,
            redshift=1.0,
        )
        pipeline = Pipeline(model, nthreads=1, verbose=0, max_npart=max_npart)
        pipeline.add_galaxies(
            [make_galaxy(nbh, seed, gas=gas) for seed, nbh in enumerate(nbhs)]
        )
        kernel = Kernel()
        pipeline.get_los_optical_depths(kernel=kernel, kappa=0.0795)
        pipeline.get_spectra()
        pipeline.get_lines(LINES)
        pipeline.get_images_luminosity(
            imager(test_grid), fov=FOV, kernel=kernel, img_type="hist"
        )
        pipeline.get_data_cubes_lnu(
            ifu(), fov=FOV, kernel=kernel, cube_type="hist"
        )
        pipeline.run()
        return pipeline

    def read(self, pipeline, path):
        """Write out a Pipeline and read the galaxies back."""
        pipeline.write(str(path), verbose=0)
        results = {}

        def store(name, item):
            """Keep every dataset."""
            if isinstance(item, h5py.Dataset):
                results[name] = item[...]

        with h5py.File(path) as hdf:
            hdf["Galaxies"].visititems(store)
        return results

    def test_with_and_without(self, test_grid, agn_grids, tmp_path):
        """Galaxies with and without black holes can be mixed."""
        results = self.read(
            self.run(test_grid, agn_grids, [2, None, 0, 1]),
            tmp_path / "mixed.hdf5",
        )
        spectra = results["Spectra/SpectralLuminosityDensities/both"]
        stars = results["Stars/Spectra/SpectralLuminosityDensities/starlight"]
        agn = results[
            "BlackHoles/Spectra/SpectralLuminosityDensities/dusty_agn"
        ]
        assert spectra.shape[0] == 4
        np.testing.assert_allclose(spectra, stars + agn)
        np.testing.assert_array_equal(
            agn.sum(axis=1) > 0, [True, False, False, True]
        )

    def test_split_galaxies(self, test_grid, agn_grids, tmp_path):
        """Splitting the galaxies doesn't change the results."""
        whole, split = (
            self.read(
                self.run(test_grid, agn_grids, [2, None], max_npart),
                tmp_path / f"{max_npart}.hdf5",
            )
            for max_npart in (None, 7)
        )
        assert set(whole) == set(split)
        found = 0
        for name in whole:
            if "both" in name or "dusty_agn" in name:
                found += 1
                np.testing.assert_allclose(
                    split[name], whole[name], rtol=1e-4, err_msg=name
                )
        assert found > 6


class TestWritingModels:
    """Tests of writing emission models to HDF5."""

    def test_unified_agn(self, agn_grids):
        """Every part of a UnifiedAGN can be written with its parameters."""
        model = unified(
            agn_grids,
            diffuse_dust_curve=PowerLaw(slope=-1),
            diffuse_dust_emission_model=Greybody(30 * K, 1.5),
            tau_v=1.0,
            hydrogen_density_blr=1e10 / cm**3,
        )
        with h5py.File(
            "models", "w", driver="core", backing_store=False
        ) as hdf:
            for label, this_model in model._models.items():
                this_model.to_hdf5(hdf.create_group(label))

            name = "hydrogen_density_blr"
            densities = [
                (params[name], params[f"{name}_units"])
                for params in (
                    group["FixedParameters"].attrs
                    for group in hdf.values()
                    if "FixedParameters" in group
                )
                if f"{name}_units" in params
            ]
            functions = [
                value
                for group in hdf.values()
                if "FixedParameters" in group
                for value in group["FixedParameters"].attrs.values()
                if "ParameterFunction" in str(value)
            ]
        assert len(densities) > 0
        assert (1e10, "cm**(-3)") in densities
        assert any("torus_edgeon" in function for function in functions)

    @pytest.mark.parametrize("mode", ["weighted_combination", "random"])
    def test_transmitted_models(self, agn_grids, mode):
        """The documented parts of the transmitted disc are attached."""
        model = unified(agn_grids, disc_transmission=mode)
        suffix = "_selected" if mode == "random" else ""
        for region in ("nlr", "blr"):
            part = getattr(model, f"disc_transmitted_{region}")
            assert part.label == f"disc_transmitted_{region}{suffix}"
            assert part.label in model._models

    def test_arrays(self):
        """Arrays are written with their units."""
        stored, units = hdf5_attr_value(unyt_array([1.0, 2.0], deg))
        np.testing.assert_array_equal(stored, [1, 2])
        assert units == "degree"
        assert hdf5_attr_value(None) == ("None", None)
        assert hdf5_attr_value(["a", "b"]) == (["a", "b"], None)
        assert isinstance(hdf5_attr_value([1, "a", None])[0], str)


class TestDataCubes:
    """Tests of data cubes containing black holes."""

    @pytest.mark.parametrize("npix", [60, 61])
    def test_conserves_luminosity(self, agn_grids, npix):
        """A particle is in one pixel even if it's on the edge of several."""
        black_holes = make_black_holes(3)
        black_holes.get_spectra(unified(agn_grids, True))
        cube = get_cube(black_holes, "intrinsic", npix)
        np.testing.assert_allclose(
            cube.arr.sum(axis=(0, 1)), cube.sed.lnu.sum(axis=0), rtol=1e-6
        )

    def test_same_pixels_as_image(self, test_grid):
        """Cubes and images put each star in the same pixel."""
        # Put some on the edges of pixels and some outside the image
        stars = make_stars(200)
        coords = np.random.default_rng(2).uniform(-33, 33, (200, 3))
        coords[::2] = np.round(coords[::2])
        stars.coordinates = unyt_array(coords, kpc)
        stars.get_spectra(IncidentEmission(test_grid, per_particle=True))
        instrument = imager(test_grid)
        stars.get_particle_photo_lnu(instrument.filters)
        image = stars.get_images_luminosity(
            "incident", fov=FOV, instrument=instrument, img_type="hist"
        )
        cube = get_cube(stars, "incident")
        np.testing.assert_array_equal(
            cube.arr.sum(axis=-1) > 0, image["a"].arr > 0
        )

    @pytest.mark.parametrize("cube_type", ["hist", "smoothed"])
    @pytest.mark.parametrize("nbh", [3, 20])
    def test_with_stars(self, test_grid, agn_grids, cube_type, nbh):
        """The numbers of stars and black holes don't have to match."""
        galaxy = make_galaxy(nbh)
        galaxy.get_spectra(combined(test_grid, agn_grids, True))
        cube = get_cube(galaxy, "both", cube_type=cube_type)
        expected = galaxy.spectra["both"].get_resampled_sed(new_lam=LAM).lnu
        np.testing.assert_allclose(
            cube.arr.sum(axis=(0, 1)), expected, rtol=1e-3
        )
        np.testing.assert_allclose(cube.sed.lnu, expected, rtol=1e-5)
        assert cube.units == expected.units

    @pytest.mark.parametrize("smoothed", [False, True])
    def test_point_like(self, test_grid, agn_grids, smoothed):
        """Black holes are never smoothed, even if they're off centre."""
        black_holes = make_black_holes(1, offset=5.5, smoothed=smoothed)
        black_holes.get_spectra(unified(agn_grids, True))
        instrument = imager(test_grid)
        black_holes.get_particle_photo_lnu(instrument.filters)
        image = black_holes.get_images_luminosity(
            "intrinsic",
            fov=FOV,
            instrument=instrument,
            img_type="smoothed",
            kernel=Kernel(),
        )
        cube = get_cube(black_holes, "intrinsic", cube_type="smoothed")
        lit = cube.arr.sum(axis=-1) > 0
        assert np.sum(lit) == 1
        np.testing.assert_array_equal(lit, image["a"].arr > 0)


class TestGalaxyEmission:
    """Tests of the spectra, photometry and lines of a galaxy."""

    def test_combined_spectra(self, test_grid, agn_grids):
        """Parts of a component's emission aren't counted again."""
        galaxy = make_galaxy(1)
        galaxy.stars.get_spectra(
            BimodalPacmanEmission(test_grid, tau_v_ism=0.5, tau_v_birth=0.7)
        )
        galaxy.black_holes.get_spectra(unified(agn_grids))
        galaxy.get_spectra_combined()
        assert list(galaxy.spectra) == ["intrinsic"]
        np.testing.assert_allclose(
            galaxy.spectra["intrinsic"].lnu,
            galaxy.stars.spectra["intrinsic"].lnu
            + galaxy.black_holes.spectra["intrinsic"].lnu,
        )

    def test_combined_prefixes(self, test_grid, agn_grids):
        """Labels can be prefixed with the component."""
        galaxy = make_galaxy(1)
        galaxy.stars.get_spectra(
            IncidentEmission(test_grid, label="stellar_total")
        )
        galaxy.black_holes.get_spectra(unified(agn_grids))
        galaxy.black_holes.spectra["agn_total"] = galaxy.black_holes.spectra[
            "intrinsic"
        ]
        galaxy.get_spectra_combined()
        np.testing.assert_allclose(
            galaxy.spectra["total"].lnu,
            galaxy.stars.spectra["stellar_total"].lnu
            + galaxy.black_holes.spectra["intrinsic"].lnu,
        )

    @pytest.mark.parametrize("kind", ["lnu", "fnu"])
    def test_photometry_limit(self, test_grid, agn_grids, kind):
        """A single label can be passed as a string."""
        galaxy = make_galaxy(1)
        galaxy.get_spectra(combined(test_grid, agn_grids))
        galaxy.get_observed_spectra(Planck18)
        getattr(galaxy, f"get_photo_{kind}")(
            imager(test_grid).filters, limit_to="both"
        )
        assert list(getattr(galaxy, f"photo_{kind}")) == ["both"]
        assert len(getattr(galaxy.stars, f"photo_{kind}")) == 0

    def test_every_line_and_a_composite(self, test_grid):
        """The lines are those requested, in the order requested."""
        available = [str(line) for line in test_grid.available_lines]
        composite = ",".join(LINES)
        model = NebularEmission(test_grid)
        for request in ([*available, composite], available[::-1]):
            stars = make_stars()
            lines = stars.get_lines(request, model)
            assert [str(line) for line in lines.line_ids] == request
        stars = make_stars()
        lines = stars.get_lines([*available, composite], model)
        np.testing.assert_allclose(
            lines.luminosity[-1],
            sum(lines[line].luminosity[0] for line in LINES),
        )
