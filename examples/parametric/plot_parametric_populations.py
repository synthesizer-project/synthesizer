"""
Combine parametric populations and get their emission
=====================================================

A single parametric ``Stars`` object can hold several stellar populations,
e.g. a bulge and a disk. Every population shares the same bin edges and only
the masses differ, so they are stored along a leading population axis of the
bin masses. This is the parametric analogue of the particles of a particle
``Stars``: the integrated emission of every population is extracted in a
single call, and the emission of each population can be extracted exactly as
per particle emission is.

This example combines populations with their own parameters, gets their
emission (integrated and per population), looks populations up, masks them,
and builds populations directly from binned masses.
"""

import matplotlib.pyplot as plt
import numpy as np
from unyt import Gyr, Msun, Myr, angstrom, dimensionless

from synthesizer import exceptions
from synthesizer.emission_models import IncidentEmission, PacmanEmission
from synthesizer.emission_models.attenuation import Calzetti2000
from synthesizer.grid import Grid
from synthesizer.instruments import FilterCollection
from synthesizer.parametric import SFH, Stars, ZDist

# Define the grid
grid = Grid("test_grid")

# %%
# Combining populations
# ---------------------
#
# Each population starts as an ordinary ``Stars`` object. Here an old bulge
# and a younger, dustier disk, each with its own ``tau_v``.

bulge = Stars(
    grid.log10ages,
    grid.metallicities,
    sf_hist=SFH.DelayedExponential(tau=0.5 * Gyr, max_age=8 * Gyr),
    metal_dist=ZDist.Normal(mean=0.02, sigma=0.005),
    initial_mass=5e10 * Msun,
    tau_v=0.1,
)
disk = Stars(
    grid.log10ages,
    grid.metallicities,
    sf_hist=SFH.Constant(max_age=3 * Gyr),
    metal_dist=ZDist.Normal(mean=0.01, sigma=0.003),
    initial_mass=2e10 * Msun,
    tau_v=0.6,
)

# %%
# ``Stars.from_populations`` combines them into one ``Stars``, naming each
# population by its keyword. The populations are rebinned onto the union of
# their edges, so nothing is interpolated. Parameters that differ between the
# populations (here ``tau_v``) become one value per population, exactly as a
# particle ``Stars`` has one value per particle. Populations can instead be
# passed positionally (or as a list), keeping any names they already have,
# and adding two ``Stars`` (``bulge + disk``) keeps both populations too.

stars = Stars.from_populations(bulge=bulge, disk=disk)

print(f"Populations: {stars.npop} {stars.population_names}")
print(f"tau_v: {stars.tau_v}")
print(f"Total mass: {stars.initial_mass:.2e}")

# %%
# Emission
# --------
#
# An integrated model can't apply a different ``tau_v`` to each population,
# since it extracts the emission of every population at once, so it raises
# an error.

model = PacmanEmission(grid, dust_curve=Calzetti2000())
try:
    stars.get_spectra(model)
except exceptions.InconsistentArguments as error:
    print(error)

# %%
# Instead we use a model with ``per_population=True`` (an alias of
# ``per_particle``). This gives the emission of each population (one row per
# population, in ``population_spectra``) alongside the integrated emission
# (their sum, in ``spectra``), with each population attenuated by its own
# ``tau_v``.

per_pop_model = PacmanEmission(
    grid, dust_curve=Calzetti2000(), per_population=True
)
stars.get_spectra(per_pop_model)
per_pop = stars.population_spectra["emergent"]
print(f"Per population spectra: {per_pop.lnu.shape}")

# The integrated emission is the same as getting each population separately
separate = bulge.get_spectra(model).lnu + disk.get_spectra(model).lnu
print(
    "Matches the separate populations:",
    np.allclose(stars.spectra["emergent"].lnu, separate),
)

# Plot each population's spectrum and their total
fig, ax = plt.subplots()
for name, lnu in zip(stars.population_names, per_pop.lnu):
    ax.loglog(per_pop.lam, lnu, label=name)
ax.loglog(per_pop.lam, stars.spectra["emergent"].lnu, "k--", label="Total")
ax.set_xlim(1e3, 1e5)
ax.set_ylim(1e26, 1e31)
ax.set_xlabel(r"$\lambda / \AA$")
ax.set_ylabel(r"$L_\nu / \mathrm{erg\,s^{-1}\,Hz^{-1}}$")
ax.legend()
plt.show()

# %%
# Accessing populations
# ---------------------
#
# A population can be looked up by name or index, giving it back as its own
# ``Stars`` with its parameters and its row of the per population emission.
# Iterating over a ``Stars`` gives each population in turn.

disk_only = stars["disk"]
print(f"Disk tau_v: {disk_only.tau_v}, mass: {disk_only.initial_mass:.2e}")
print(
    "Disk spectra match its row:",
    np.allclose(disk_only.spectra["emergent"].lnu, per_pop.lnu[1]),
)
for pop in stars:
    print(f"{pop.population_names[0]}: {pop.initial_mass:.2e}")

# %%
# The photometry of each population is computed from the per population
# spectra with ``get_population_photo_lnu`` (or ``get_population_photo_fnu``),
# giving one value per population in each filter.

filters = FilterCollection(
    tophat_dict={
        "UV": {"lam_eff": 1500 * angstrom, "lam_fwhm": 300 * angstrom},
        "R": {"lam_eff": 6500 * angstrom, "lam_fwhm": 1000 * angstrom},
    },
    new_lam=grid.lam,
)
phot = stars.get_population_photo_lnu(filters)["emergent"]
for band in ("UV", "R"):
    for name, lum in zip(stars.population_names, phot[band]):
        print(f"{band} {name}: {lum:.2e}")

# %%
# Masks
# -----
#
# A mask on a binned axis (e.g. age) acts within the bins of every
# population, here selecting the stars younger than 100 Myr in both. A mask
# on a parameter with one value per population (e.g. ``tau_v``) instead
# selects whole populations, here only the dusty disk. Comparing their UV
# luminosities with the unmasked incident emission shows what each mask kept.

young = IncidentEmission(
    grid,
    per_population=True,
    label="young",
    mask_attr="ages",
    mask_thresh=100 * Myr,
    mask_op="<",
)
dusty = IncidentEmission(
    grid,
    per_population=True,
    label="dusty",
    mask_attr="tau_v",
    mask_thresh=0.3 * dimensionless,
    mask_op=">",
)
stars.get_spectra(young)
stars.get_spectra(dusty)

phot = stars.get_population_photo_lnu(filters)
for label in ("incident", "young", "dusty"):
    for name, lum in zip(stars.population_names, phot[label]["UV"]):
        print(f"{label} {name}: {lum:.2e}")

# %%
# Binned populations
# ------------------
#
# Populations can also be built directly from binned masses, e.g. the output
# of a semi-analytic model, with ``Stars.from_binned``. The masses gain a
# leading population axis, the populations are named with ``names``, and any
# per population parameters are given as one value per population. A
# repeated edge is a zero width bin, here giving each population's mass a
# single metallicity. The axes the bins are viewed on (e.g. by the ``sfzh``
# property) default to the distinct bin edges, or can be passed as
# ``log10ages`` and ``metallicities``.

age_edges = np.array([0, 1e7, 1e8, 1e9, 1e10])
metal_edges = np.array([0.001, 0.001, 0.01, 0.01, 0.03, 0.03])

# The mass in each (age, metallicity) bin of each population, the zero width
# metallicity bins are the even columns
masses = np.zeros((2, 4, 5))
masses[0, :, 0] = [1e8, 1e9, 1e9, 1e9]
masses[1, :, 4] = [0, 0, 1e9, 5e9]

binned = Stars.from_binned(
    age_edges,
    metal_edges,
    masses * Msun,
    names=["star_forming", "quiescent"],
    tau_v=np.array([0.5, 0.1]),
)
print(f"Populations: {binned.population_names}")
print(f"Quiescent tau_v: {binned['quiescent'].tau_v}")

# Get and plot the emission of each binned population
binned.get_spectra(per_pop_model)
binned_spectra = binned.population_spectra["emergent"]
fig, ax = plt.subplots()
for name, lnu in zip(binned.population_names, binned_spectra.lnu):
    ax.loglog(binned_spectra.lam, lnu, label=name)
ax.set_xlim(1e3, 1e5)
ax.set_ylim(1e25, 1e31)
ax.set_xlabel(r"$\lambda / \AA$")
ax.set_ylabel(r"$L_\nu / \mathrm{erg\,s^{-1}\,Hz^{-1}}$")
ax.legend()
plt.show()
