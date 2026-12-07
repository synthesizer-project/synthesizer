Photometry grids
----------------

A ``PhotometryGrid`` is the photometric counterpart of a ``Grid``. Where a ``Grid`` tabulates spectra, a ``PhotometryGrid`` tabulates the photometry an emission model produces in a set of filters. Photometry can then be found for any number of stars by interpolating the grid, without ever generating a spectrum. This is useful when the same model and filters are applied to very large numbers of particles, or wherever generating per particle spectra is too expensive.

Because both filter integration and grid interpolation are linear, a ``PhotometryGrid`` reproduces the photometry Synthesizer computes from spectra exactly along the axes of the original ``Grid``. Any further axes (e.g. an optical depth) are sampled, with an accuracy set by the number of nodes used.

Creating a photometry grid
^^^^^^^^^^^^^^^^^^^^^^^^^^

A ``PhotometryGrid`` is created once, from an emission model and a ``FilterCollection``. The model is evaluated with the standard Synthesizer machinery on particle ``Stars`` of unit initial mass placed at every grid point, and the result is written to a file in the grid format.

.. code-block:: python

    import numpy as np

    from synthesizer import Grid, PhotometryGrid
    from synthesizer.emission_models import LOSStellarEmission
    from synthesizer.instruments import FilterCollection

    # Set up the emission model and filters
    grid = Grid("test_grid")
    model = LOSStellarEmission(grid)
    filters = FilterCollection(
        filter_codes=["JWST/NIRCam.F150W", "JWST/NIRCam.F444W"],
        new_lam=grid.lam,
    )

    # Create the photometry grid
    pgrid = PhotometryGrid.create(
        "my_photometry_grid",
        model,
        filters,
        sampled_axes={
            "tau_v": np.concatenate(([0.0], np.geomspace(0.01, 100, 129)))
        },
        fixed={"young_tau_v": 0.0, "fesc": 0.0, "fesc_ly_alpha": 1.0},
        log_blend_axes=["tau_v"],
    )

The axes of the photometry grid are:

- The axes of the ``Grid`` the model extracts from (here ``ages`` and ``metallicities``). Where the model contains a mask on one of these (e.g. the 10 Myr split between young and old stars), the node on the threshold is replaced by a node just either side of it, so the step in the model's output is not smeared out by interpolation.
- Any ``sampled_axes``, keyed by the name of the stellar attribute the model reads.

Every other attribute the model reads must be given a single value in ``fixed``.

Attenuation is close to exponential in optical depth, so linear interpolation along an optical depth axis is poor for obscured stars. Axes listed in ``log_blend_axes`` are instead interpolated geometrically, which is far more accurate for the same number of nodes.

By default the file is written to the Synthesizer grids directory (``grid_dir`` can be used to write it elsewhere), and an existing file is only replaced if ``overwrite=True`` is passed.

Using a photometry grid
^^^^^^^^^^^^^^^^^^^^^^^

Once created, a ``PhotometryGrid`` is loaded by name exactly like a ``Grid``, and carries its axes in the same way.

.. code-block:: python

    pgrid = PhotometryGrid("my_photometry_grid")

    print(pgrid.axes)
    print(pgrid.log10ages)
    print(pgrid.filter_codes)
    print(pgrid.available_photometry)

The photometry of each emission model label is stored in ``pgrid.photo_lnu``, a dictionary of arrays whose final dimension is the filter.

To get the photometry of a set of stars, pass their coordinates along every axis to ``get_photo_lnu``. The result is per unit initial mass, so it must be multiplied by the initial mass of each star.

.. code-block:: python

    # Photometry per Msun, with shape (nstars, nfilters)
    photo = pgrid.get_photo_lnu(
        "stellar_total",
        ages=stars.ages,
        metallicities=stars.metallicities,
        tau_v=stars.tau_v,
    )

    # Scale by the initial masses
    photo_lnu = photo * stars.initial_masses.value[:, None]

Coordinates without units are assumed to be in the units of the axis, and logged axes can be given in log space instead (e.g. ``log10ages=...``). Coordinates off the end of an axis are clamped to it.
