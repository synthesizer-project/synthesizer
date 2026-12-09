"""Tests for processing galaxies concurrently in the Pipeline.

Galaxy threads are only used on free-threaded builds of Python with the GIL
disabled. These tests patch the GIL check so the threaded path is exercised
on every build: the outputs must not depend on whether the threads actually
run in parallel.
"""

import threading

import h5py
import numpy as np
import pytest
from astropy.cosmology import Planck18
from unyt import Msun, Myr

from synthesizer.emission_models.attenuation import Inoue14
from synthesizer.parametric import SFH, Stars, ZDist
from synthesizer.parametric.galaxy import Galaxy
from synthesizer.pipeline import Pipeline
from synthesizer.utils import free_threading


@pytest.fixture
def no_gil(monkeypatch):
    """Pretend the GIL is disabled so galaxy threads are used."""
    monkeypatch.setattr(free_threading, "gil_enabled", lambda: False)


def _make_galaxies(grid, ngal=7):
    """Return distinct parametric galaxies at a range of redshifts.

    Every galaxy differs (SFH, metallicity, mass and redshift), so any
    galaxy's outputs ending up in the wrong place would be caught.
    """
    galaxies = []
    for i in range(ngal):
        # Give each galaxy its own star formation history, metallicity and
        # mass
        stars = Stars(
            grid.log10ages,
            grid.metallicities,
            sf_hist=SFH.Constant(max_age=(50 + 20 * i) * Myr),
            metal_dist=ZDist.DeltaConstant(metallicity=0.005 + 0.002 * i),
            initial_mass=(1 + i) * 1e9 * Msun,
        )

        # And its own redshift (so each has a different IGM transmission)
        galaxies.append(Galaxy(stars=stars, redshift=1.0 + 0.5 * i))

    return galaxies


def _stellar_mass(gal):
    """Return a per-galaxy quantity for the analysis function test."""
    return gal.stars.initial_mass


def _run(grid, model, nr_galaxy_threads, **kwargs):
    """Run a pipeline over fresh galaxies and return it.

    Args:
        grid (Grid): The grid the galaxies are made with.
        model (EmissionModel): The emission model to use.
        nr_galaxy_threads (int): The number of galaxy threads to use.
        **kwargs: Any other arguments to pass to the Pipeline.

    Returns:
        Pipeline: The pipeline after running.
    """
    # Set up the pipeline with an analysis function and fresh galaxies (the
    # pipeline consumes its galaxies, so each run needs its own)
    pipeline = Pipeline(
        model, verbose=0, nr_galaxy_threads=nr_galaxy_threads, **kwargs
    )
    pipeline.add_analysis_func(_stellar_mass, "StellarMass")
    pipeline.add_galaxies(_make_galaxies(grid))

    # Signal operations covering per-galaxy outputs, IGM transmission, lines
    # and the cosmic SED (which is accumulated across galaxies)
    pipeline.get_spectra()
    pipeline.get_observed_spectra(Planck18, igm=Inoue14())
    pipeline.get_lines(line_ids=["H 1 6562.80A"])
    pipeline.get_cosmic_sed()

    # Run it
    pipeline.run()

    return pipeline


def _assert_same(serial, threaded, path="outputs"):
    """Assert two nested output containers are identical."""
    # Recurse into dictionaries, checking they have the same keys
    if isinstance(serial, dict):
        assert serial.keys() == threaded.keys(), path
        for key in serial:
            _assert_same(serial[key], threaded[key], f"{path}/{key}")

    # Recurse into lists and tuples, checking they have the same length
    elif isinstance(serial, (list, tuple)):
        assert len(serial) == len(threaded), path
        for i, (s, t) in enumerate(zip(serial, threaded)):
            _assert_same(s, t, f"{path}[{i}]")

    # Anything else is an array (or scalar) which must match exactly
    else:
        np.testing.assert_array_equal(
            np.asarray(serial), np.asarray(threaded), err_msg=path
        )


def test_gil_falls_back_to_serial(monkeypatch, nebular_emission_model):
    """Test galaxy threads are disabled with a warning under the GIL."""
    # Pretend the GIL is enabled, whatever build we are on
    monkeypatch.setattr(free_threading, "gil_enabled", lambda: True)

    # Requesting threads should warn and fall back to serial
    with pytest.warns(RuntimeWarning, match="nr_galaxy_threads=4"):
        pipeline = Pipeline(
            nebular_emission_model, verbose=0, nr_galaxy_threads=4
        )
    assert pipeline.nr_galaxy_threads == 1


def test_oversubscription_counts_model_threads(
    no_gil, monkeypatch, nebular_emission_model
):
    """Test the galaxy thread warning counts each thread's model threads."""
    # Pretend we have 8 cores
    monkeypatch.setattr(
        free_threading.os, "process_cpu_count", lambda: 8, raising=False
    )

    # 4 model threads fit on 8 cores alone, but 4 galaxy threads each
    # running 4 model threads (16 threads) do not
    with pytest.warns(
        RuntimeWarning,
        match="nr_galaxy_threads=4 with nthreads=1 and nr_model_threads=4 "
        "uses 16 threads",
    ):
        Pipeline(
            nebular_emission_model,
            verbose=0,
            nr_galaxy_threads=4,
            nr_model_threads=4,
        )


@pytest.mark.parametrize(
    "nr_galaxy_threads, nr_model_threads", [(2, 1), (4, 1), (2, 2)]
)
def test_threaded_matches_serial(
    no_gil,
    test_grid,
    nebular_emission_model,
    nr_galaxy_threads,
    nr_model_threads,
):
    """Test threaded outputs, counts and ordering match a serial run."""
    # Run the same galaxies serially and on threads (including with the
    # emission models also executed on threads within each galaxy thread)
    serial = _run(test_grid, nebular_emission_model, 1)
    threaded = _run(
        test_grid,
        nebular_emission_model,
        nr_galaxy_threads,
        nr_model_threads=nr_model_threads,
    )

    # Every output must be identical, including its galaxy ordering
    for attr in (
        "lnu_spectra",
        "fnu_spectra",
        "line_lums",
        "line_cont_lums",
        "cosmic_lnus",
        "analysis_results",
    ):
        _assert_same(
            getattr(serial.io_buffers, attr),
            getattr(threaded.io_buffers, attr),
            attr,
        )

    # The worker threads' counts must sum to the serial counts
    assert serial._op_counts == threaded._op_counts

    # And their timings must have been summed into the main ones
    assert serial._op_timing.keys() == threaded._op_timing.keys()
    assert threaded._op_timing["Lnu Spectra"] > 0


def test_worker_error_propagates(no_gil, test_grid, nebular_emission_model):
    """Test an error on a worker thread is raised by run."""

    # An analysis function which always fails (analysis functions run on
    # the worker threads)
    def fail(gal):
        raise ValueError("boom")

    # Set up a threaded pipeline using it
    pipeline = Pipeline(nebular_emission_model, verbose=0, nr_galaxy_threads=2)
    pipeline.add_analysis_func(fail, "Fail")
    pipeline.add_galaxies(_make_galaxies(test_grid))
    pipeline.get_spectra()

    # The worker's error should be raised by run on the main thread
    with pytest.raises(ValueError, match="boom"):
        pipeline.run()

    # No galaxy finished, so none should have been counted or timed
    assert pipeline._op_counts["Lnu Spectra"] == 0
    assert pipeline._op_timing["Lnu Spectra"] == 0


def _read_datasets(path):
    """Return every dataset in an HDF5 file keyed by its path."""
    datasets = {}
    with h5py.File(path) as hdf:
        hdf.visititems(
            lambda key, obj: (
                datasets.__setitem__(key, obj[...])
                if isinstance(obj, h5py.Dataset)
                else None
            )
        )
    return datasets


def _select_outputs(datasets):
    """Return the paths of the datasets which must match between runs.

    Args:
        datasets (dict): Every dataset in a file keyed by its path.

    Returns:
        list: The paths of the galaxy, cosmic SED and line datasets.
    """
    return sorted(
        key
        for key in datasets
        if key.startswith(("Galaxies", "CosmicSED", "Lines"))
    )


def test_threaded_flushing_matches_serial(
    no_gil, test_grid, nebular_emission_model, tmp_path
):
    """Test flushing while processing on threads writes the serial file."""
    # Write a serial run without flushing
    serial = _run(test_grid, nebular_emission_model, 1)
    serial.write(tmp_path / "serial.hdf5")

    # And a threaded run which flushes every couple of galaxies
    threaded = _run(
        test_grid,
        nebular_emission_model,
        2,
        outpath=tmp_path / "threaded.hdf5",
        flush_ngalaxies=2,
    )

    # Only the last of the 7 galaxies should be left unflushed
    assert threaded.io_buffers.ngalaxies == 1
    threaded.write()

    # Every output should match, including its galaxy ordering
    expected = _read_datasets(tmp_path / "serial.hdf5")
    found = _read_datasets(tmp_path / "threaded.hdf5")
    outputs = _select_outputs(expected)
    assert len(outputs) > 0
    assert outputs == _select_outputs(found)
    for key in outputs:
        np.testing.assert_array_equal(expected[key], found[key], err_msg=key)


def test_threaded_checkpoint_resume_matches_serial(
    no_gil, monkeypatch, test_grid, nebular_emission_model, tmp_path
):
    """Test a threaded run killed and resumed writes the serial file.

    Args:
        no_gil (None): Pretends the GIL is disabled.
        monkeypatch (MonkeyPatch): Used to kill the run.
        test_grid (Grid): The grid the galaxies are made with.
        nebular_emission_model (EmissionModel): The model to run with.
        tmp_path (Path): The directory to write the files to.
    """
    # Write a serial run without checkpointing
    serial = _run(test_grid, nebular_emission_model, 1)
    serial.write(tmp_path / "serial.hdf5")

    # Kill a threaded run (checkpointing after every galaxy) while it
    # finishes its fourth galaxy. By then the workers have already
    # processed galaxies the checkpoint doesn't hold.
    original = Pipeline._unpack_results
    calls = []

    def _crashing_unpack(pipeline, gal):
        """Unpack a galaxy, failing once 3 have been done.

        Args:
            pipeline (Pipeline): The pipeline unpacking the galaxy.
            gal (Galaxy): The galaxy to unpack.

        Raises:
            RuntimeError: If 3 galaxies have already been unpacked.
        """
        calls.append(gal)
        if len(calls) > 3:
            raise RuntimeError("killed")
        original(pipeline, gal)

    monkeypatch.setattr(Pipeline, "_unpack_results", _crashing_unpack)
    with pytest.raises(RuntimeError, match="killed"):
        _run(
            test_grid,
            nebular_emission_model,
            2,
            outpath=tmp_path / "threaded.hdf5",
            checkpoint_interval=0,
        )
    monkeypatch.setattr(Pipeline, "_unpack_results", original)
    assert len(calls) == 4

    # Resume it on threads from the checkpoint left after 3 galaxies
    resumed = _run(
        test_grid,
        nebular_emission_model,
        2,
        outpath=tmp_path / "threaded.hdf5",
        checkpoint_interval=0,
        resume=True,
    )
    resumed.write()

    # Each operation should be counted once per galaxy, despite the first
    # run having processed galaxies it never finished
    assert resumed._op_counts == serial._op_counts

    # Every output should match, including its galaxy ordering
    expected = _read_datasets(tmp_path / "serial.hdf5")
    found = _read_datasets(tmp_path / "threaded.hdf5")
    outputs = _select_outputs(expected)
    assert len(outputs) > 0
    assert outputs == _select_outputs(found)
    for key in outputs:
        np.testing.assert_array_equal(expected[key], found[key], err_msg=key)


def test_cosmic_sed_includes_analysis_changes(
    no_gil, test_grid, nebular_emission_model
):
    """Test the cosmic SED uses the galaxy as the analysis left it.

    Args:
        no_gil (None): Pretends the GIL is disabled.
        test_grid (Grid): The grid the galaxies are made with.
        nebular_emission_model (EmissionModel): The model to run with.
    """

    def _move(gal):
        """Move a galaxy out of the cosmic SED's redshift range.

        Args:
            gal (Galaxy): The galaxy to move.

        Returns:
            float: The galaxy's new redshift.
        """
        gal.redshift = 100.0
        return gal.redshift

    # Run a cosmic SED filtered on redshift with and without an analysis
    # function which changes the redshift
    cosmic_lnus = []
    for analysis in (False, True):
        pipeline = Pipeline(
            nebular_emission_model, verbose=0, nr_galaxy_threads=2
        )
        if analysis:
            pipeline.add_analysis_func(_move, "Move")
        pipeline.add_galaxies(_make_galaxies(test_grid))
        pipeline.get_spectra()
        pipeline.get_cosmic_sed(gal_attr="redshift", upper_bound=2.5)
        pipeline.run()
        cosmic_lnus.append(pipeline.io_buffers.cosmic_lnus)

    # The analysis function should have moved every galaxy out of range
    assert len(cosmic_lnus[0]["Stars"]) > 0
    assert len(cosmic_lnus[1]["Stars"]) == 0


def test_repeated_galaxy_matches_serial(
    no_gil, test_grid, nebular_emission_model
):
    """Test a galaxy added more than once is never on two threads at once.

    Args:
        no_gil (None): Pretends the GIL is disabled.
        test_grid (Grid): The grid the galaxies are made with.
        nebular_emission_model (EmissionModel): The model to run with.
    """
    # Run the same galaxy objects twice over, serially and on threads
    lnu_spectra = []
    for nr_galaxy_threads in (1, 4):
        pipeline = Pipeline(
            nebular_emission_model,
            verbose=0,
            nr_galaxy_threads=nr_galaxy_threads,
        )
        pipeline.add_galaxies(_make_galaxies(test_grid, ngal=3) * 2)
        pipeline.get_spectra()
        pipeline.get_cosmic_sed()

        # Record how many threads are processing each galaxy at once
        original = pipeline._process_galaxy
        active = []
        lock = threading.Lock()

        def _tracked(gal, igal, original=original, active=active, lock=lock):
            """Process a galaxy, checking no other thread is processing it.

            Args:
                gal (Galaxy): The galaxy to process.
                igal (int): The index of the galaxy.
                original (callable): The method doing the processing.
                active (list): The galaxies being processed.
                lock (Lock): Guards the list of galaxies being processed.

            Returns:
                float: The time taken to process the galaxy.
            """
            with lock:
                assert not any(g is gal for g in active)
                active.append(gal)
            try:
                return original(gal, igal)
            finally:
                with lock:
                    active.remove(gal)

        pipeline._process_galaxy = _tracked
        pipeline.run()
        lnu_spectra.append(pipeline.io_buffers.lnu_spectra)

    # The outputs must be identical
    _assert_same(*lnu_spectra, "lnu_spectra")


def test_gil_enabled_after_init_runs_serially(
    monkeypatch, test_grid, nebular_emission_model
):
    """Test a run falls back to serial if the GIL comes back after init.

    Args:
        monkeypatch (MonkeyPatch): Used to turn the GIL off and on.
        test_grid (Grid): The grid the galaxies are made with.
        nebular_emission_model (EmissionModel): The model to run with.
    """
    # Set up a threaded pipeline with the GIL disabled
    monkeypatch.setattr(free_threading, "gil_enabled", lambda: False)
    pipeline = Pipeline(nebular_emission_model, verbose=0, nr_galaxy_threads=2)
    pipeline.add_galaxies(_make_galaxies(test_grid))
    pipeline.get_spectra()

    # Re-enable the GIL (as importing an unsafe extension module would) and
    # make sure the threaded queue can't be used
    monkeypatch.setattr(free_threading, "gil_enabled", lambda: True)
    monkeypatch.setattr(Pipeline, "_run_per_thread_gal_queue", None)

    # The run should warn and process the galaxies serially
    with pytest.warns(RuntimeWarning, match="GIL has been re-enabled"):
        pipeline.run()
    assert pipeline._op_counts["Lnu Spectra"] > 0


def test_galaxies_sharing_a_component_overlap(test_grid):
    """Test galaxies sharing a component are never processed together.

    Args:
        test_grid (Grid): The grid the galaxies are made with.
    """
    # Two galaxies sharing their stars, and one with its own
    first, other = _make_galaxies(test_grid, ngal=2)
    shared = Galaxy(stars=first.stars, redshift=3.0)

    # Only the galaxies sharing stars (or the same galaxy) overlap
    assert Pipeline._galaxies_overlap(first, first)
    assert Pipeline._galaxies_overlap(first, shared)
    assert not Pipeline._galaxies_overlap(first, other)
