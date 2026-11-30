"""A module defining general functionality for gas components.

This should never be directly instantiated. Instead it is the parent class
for particle.Gas and contains the attributes and methods common to all gas
components. GasComponent is a child class of Component.

Gas emission grids can have entirely arbitrary axes depending on the type of
gas emission being modelled (e.g. temperature, hydrogen density, ionisation
parameter). Nothing here assumes a particular set, any property a grid needs
can be passed as a keyword argument and is attached under that name.
"""

import numpy as np

from synthesizer.components.component import Component
from synthesizer.units import deepcopy_with_shared_units


class GasComponent(Component):
    """The parent class for gas components of a galaxy.

    This class contains the attributes and methods common to all gas
    components. It deliberately defines no emission specific attributes:
    whatever a gas emission grid is parametrised by should be attached as an
    extra keyword argument named after the grid axis (and weight variable).

    This should never be instantiated directly.

    Attributes:
        metallicities (np.ndarray of float):
            The gas phase metallicity.
        log10metallicities (np.ndarray of float):
            Convenience attribute containing log10(metallicity).
    """

    # Share units rather than deep copying unyt's whole unit registry
    __deepcopy__ = deepcopy_with_shared_units

    def __init__(self, fesc=0.0, metallicities=None, **kwargs):
        """Initialise the GasComponent.

        Args:
            fesc (float):
                The escape fraction of the gas.
            metallicities (np.ndarray of float):
                The gas phase metallicity.
            **kwargs (dict):
                Any other properties, e.g. those needed by a gas emission
                grid. These will be set as attributes of the class.
        """
        # Initialise the parent class
        Component.__init__(self, "Gas", fesc, **kwargs)

        # Set the metallicites and log10 equivalent
        self.metallicities = metallicities
        self.log10metallicities = (
            np.log10(metallicities) if metallicities is not None else None
        )
