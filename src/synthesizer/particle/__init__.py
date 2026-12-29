"""A package containing the particle based galaxy and its components."""

from synthesizer.particle.blackholes import BlackHoles
from synthesizer.particle.galaxy import Galaxy
from synthesizer.particle.gas import Gas
from synthesizer.particle.particles import CoordinateGenerator, Particles
from synthesizer.particle.particles import Particles as DarkMatter
from synthesizer.particle.stars import Stars

__all__ = [
    "BlackHoles",
    "Galaxy",
    "CoordinateGenerator",
    "Particles",
    "DarkMatter",
    "Stars",
    "Gas",
]
