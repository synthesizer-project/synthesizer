"""
Draine-Li attenuation validation
================================

Compare Draine-Li grain attenuation for a CAMELS-IllustrisTNG galaxy. This
example generates a reprocessed spectrum for a single galaxy, assigns a
synthetic set of line-of-sight dust mass columns split between small and
large lognormal silicate and graphite grains, and then applies the
corresponding attenuation curves by hand.
"""

import sys

import cmasher as cmr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib import colors as mpl_colors
from matplotlib.lines import Line2D
from unyt import Msun, angstrom, pc, um

from synthesizer import GRID_DIR, TEST_DATA_DIR
from synthesizer.emission_models import (
    IncidentEmission,
    NebularContinuumEmission,
    NebularEmission,
    NebularLineEmission,
    ReprocessedEmission,
    TransmittedEmission,
)
from synthesizer.emission_models.attenuation import DraineLiGrainCurves
from synthesizer.grid import Grid
from synthesizer.load_data.load_camels import load_CAMELS_IllustrisTNG

plt.rcParams["font.family"] = "DeJavu Serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

DEFAULT_N_EXAMPLES = 6
DUST_COLUMN_LIMITS = (1.0e-3, 1.0)  # Msun / pc^2, tau_V ~ 0.007 - 7
PLOT_X_LIMITS = (900 * angstrom, 1.0e4 * angstrom)
PLOT_Y_MIN = 1.0e18
# Small and large lognormal populations of each material (mass-median
# radius grain_size and width grain_size_sigma), the same for every line of
# sight
DUST_POPULATIONS = {
    "graphite": {
        "names": ["small", "large"],
        "grain_size": [0.01, 0.1] * um,
        "grain_size_sigma": 0.75,
    },
    "silicate": {
        "names": ["small", "large"],
        "grain_size": [0.01, 0.1] * um,
        "grain_size_sigma": 0.75,
    },
}
DUST_COMPONENT_FRACTIONS = {
    "sigmalos_graphite_a0p01um": 0.18,
    "sigmalos_graphite_a0p1um": 0.32,
    "sigmalos_silicate_a0p01um": 0.12,
    "sigmalos_silicate_a0p1um": 0.38,
}


def build_reprocessed_sed(galaxy, grid):
    """Build a deterministic reprocessed spectrum for the chosen galaxy."""
    # Build the emission-model components explicitly so the example avoids the
    # helper warnings produced when ReprocessedEmission auto-constructs them.
    incident = IncidentEmission(grid)
    transmitted = TransmittedEmission(grid, fesc=0.0, incident=incident)
    nebular_line = NebularLineEmission(grid, fesc_ly_alpha=0.0)
    nebular_continuum = NebularContinuumEmission(grid)
    nebular = NebularEmission(
        grid,
        nebular_line=nebular_line,
        nebular_continuum=nebular_continuum,
    )
    reprocessed = ReprocessedEmission(
        grid,
        fesc=0.0,
        transmitted=transmitted,
        nebular=nebular,
    )

    # Generate the integrated reprocessed spectrum.
    return galaxy.stars.get_spectra(reprocessed)


def make_column_density_setup(n_examples):
    """Construct the total dust columns for the examples."""
    # The optical depth only depends on the dust mass columns, so sample a
    # simple monotonic sequence of total dust columns.
    return (
        np.geomspace(
            DUST_COLUMN_LIMITS[0],
            DUST_COLUMN_LIMITS[1],
            n_examples,
        )
        * Msun
        / pc**2
    )


def build_dust_component_columns(dust_columns, populations):
    """Split the total dust column into the Draine-Li grain populations."""
    return {
        population_name: dust_columns * fraction
        for population_name, fraction in populations.items()
    }


def parse_command_line():
    """Parse optional command line arguments for the example."""
    n_examples = DEFAULT_N_EXAMPLES
    if len(sys.argv) > 1:
        n_examples = int(sys.argv[1])

    return max(1, n_examples)


def main():
    """Run the Draine-Li attenuation validation example."""
    # Allow the number of sampled galaxies to be overridden from the command
    # line while keeping the default example light enough for documentation.
    n_examples = parse_command_line()

    # Load the CAMELS galaxy used throughout the cosmological examples.
    galaxies = load_CAMELS_IllustrisTNG(
        TEST_DATA_DIR,
        snap_name="camels_snap.hdf5",
        group_name="camels_subhalo.hdf5",
    )
    galaxy = galaxies[1]

    # Create the test grid for wavelengths
    grid = Grid("test_grid")

    # Load the silicate/graphite mass-opacity grid and fix the populations
    # on the curve, so only their dust columns are needed per line of sight
    dust_grid = Grid(
        "dust_extcurve_draine_li_graphite_silicate_lognormal",
        GRID_DIR,
        ignore_lines=True,
    )
    draine_li = DraineLiGrainCurves(dust_grid, DUST_POPULATIONS, lam=grid.lam)

    # Build the intrinsic reprocessed spectrum that we will attenuate by hand.
    reprocessed_sed = build_reprocessed_sed(galaxy, grid)

    # Build the synthetic line-of-sight dust setups we want to compare.
    dust_columns = make_column_density_setup(n_examples)
    dust_component_columns = build_dust_component_columns(
        dust_columns,
        DUST_COMPONENT_FRACTIONS,
    )

    # Prepare the figure and the colour map used for the dust columns.
    fig, spec_ax = plt.subplots(1, 1, figsize=(9, 6))
    cmap = cmr.get_sub_cmap("cmr.ember", 0.2, 0.9)
    norm = mpl_colors.LogNorm(
        vmin=dust_columns.value.min(),
        vmax=dust_columns.value.max(),
    )
    scalar_mappable = cm.ScalarMappable(norm=norm, cmap=cmap)

    # Apply the Draine-Li attenuation to the shared reprocessed spectrum for
    # each sampled line-of-sight column-density setup.
    attenuated_spectra = []
    for index, dust_column in enumerate(dust_columns):
        dust_component_kwargs = {
            component_name: dust_component_columns[component_name][index]
            for component_name in dust_component_columns
        }
        attenuated_sed = reprocessed_sed.apply_attenuation(
            dust_curve=draine_li,
            **dust_component_kwargs,
        )
        attenuated_spectra.append(attenuated_sed)

        color = cmap(norm(dust_column.value))

        # Plot the Draine-Li attenuated spectrum for this dust column.
        spec_ax.loglog(
            attenuated_sed.lam,
            attenuated_sed.lnu,
            color=color,
            lw=1.2,
            ls="-",
            alpha=0.45,
            zorder=10,
        )

    # Add the unattenuated reprocessed spectrum on top so it remains easy
    # to compare against the attenuated family.
    spec_ax.loglog(
        reprocessed_sed.lam,
        reprocessed_sed.lnu,
        color="black",
        lw=3.4,
        ls=":",
        zorder=30,
    )

    # Format the spectra panel.
    x_min = PLOT_X_LIMITS[0].value
    x_max = PLOT_X_LIMITS[1].value
    spec_ax.set_xlim(x_min, x_max)
    visible_mask = (reprocessed_sed.lam.value >= x_min) & (
        reprocessed_sed.lam.value <= x_max
    )
    visible_unattenuated = reprocessed_sed.lnu.value[visible_mask]
    spec_ax.set_ylim(PLOT_Y_MIN, visible_unattenuated.max() * 1.2)
    spec_ax.set_xlabel(r"$\lambda\,/\,\AA$")
    spec_ax.set_ylabel(r"$L_{\nu}\,/\,\mathrm{erg\ s^{-1}\ Hz^{-1}}$")
    spec_ax.grid(True, which="major", alpha=0.2)

    colorbar = fig.colorbar(
        scalar_mappable,
        ax=spec_ax,
        pad=0.02,
    )
    colorbar.set_label(r"$\Sigma_\mathrm{dust}\,/\,\mathrm{M_\odot\ pc^{-2}}$")

    spec_ax.legend(
        handles=[
            Line2D([0], [0], color="black", lw=3.4, ls=":"),
            Line2D([0], [0], color="black", lw=2.0, ls="-"),
        ],
        labels=[
            "Unattenuated reprocessed",
            "Draine-Li",
        ],
        loc="best",
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.11,
        right=0.9,
        bottom=0.12,
        top=0.95,
    )
    plt.show()


if __name__ == "__main__":
    main()
