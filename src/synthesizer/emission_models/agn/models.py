"""A submodule containing the definitions of common agn emission models.

This module contains the definitions of simple emission models that can be
used "out of the box" to generate spectra from components or as a foundation
to work from when creating more complex models.

Example usage:
    # Create a simple emission model
    model = NLREmission(
        grid=nlr_grid,
        ionisation_parameter=0.01,
        hydrogen_density=1e4 * cm**-3,
    )

    # Generate the spectra
    spectra = blackholes.get_spectra(model)

"""

from synthesizer.emission_models.base_model import BlackHoleEmissionModel
from synthesizer.emission_models.transformers import (
    CoveringFraction,
    EscapingFraction,
)
from synthesizer.emission_models.utils import bind_generator


def _get_child_kwargs(kwargs):
    """Get the keyword arguments to pass on to a model's child models.

    Args:
        kwargs (dict):
            The keyword arguments passed to the parent model.

    Returns:
        dict:
            The arguments without scale_by, which only applies to the parent.
            The children would otherwise be scaled too, and the parent is made
            from them.
    """
    return {key: val for key, val in kwargs.items() if key != "scale_by"}


def _get_region_kwargs(kwargs, region):
    """Point the grid's gas parameters at those given for a line region.

    Args:
        kwargs (dict):
            The keyword arguments passed to the model.
        region (str):
            The line region, "nlr" or "blr".

    Returns:
        dict:
            The arguments, where the ionisation parameter and hydrogen density
            use the region's value (e.g. ionisation_parameter_nlr) if only
            that was passed. The BLR's column density is always used unless
            another is passed.
    """
    region_kwargs = dict(kwargs)
    for param in ("ionisation_parameter", "hydrogen_density"):
        if f"{param}_{region}" in kwargs:
            region_kwargs.setdefault(param, f"{param}_{region}")

    # Only BLR grids have a column density, which black holes always define
    if region == "blr":
        region_kwargs.setdefault("column_density", "column_density_blr")
    return region_kwargs


def _get_covering_kwargs(**covering_fractions):
    """Get the covering fractions to fix on a model.

    Args:
        **covering_fractions (float/str):
            The covering fraction of each line region.

    Returns:
        dict:
            The covering fractions which were given. Any others are read from
            the black hole.
    """
    return {
        f"covering_fraction_{region}": value
        for region, value in covering_fractions.items()
        if value is not None
    }


class NLRIncidentEmission(BlackHoleEmissionModel):
    """An emission model that extracts the NLR incident emission.

    This defines the extraction of key "incident" from a NLR grid.

    This is a child of the EmisisonModel class, for a full description of the
    parameters see the BlackHoleEmissionModel class.
    """

    def __init__(self, grid, label="nlr_incident", **kwargs):
        """Initialise the NLRIncidentEmission model.

        Args:
            grid (Grid):
                The grid object containing the NLR incident emission.
            label (str):
                The label for the model.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        BlackHoleEmissionModel.__init__(
            self,
            grid=grid,
            label=label,
            extract="incident",
            **_get_region_kwargs(kwargs, "nlr"),
        )


class BLRIncidentEmission(BlackHoleEmissionModel):
    """An emission model that extracts the BLR incident emission.

    This defines the extraction of key "incident" from a BLR grid.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(self, grid, label="blr_incident", **kwargs):
        """Initialise the BLRIncidentEmission model.

        Args:
            grid (Grid):
                The grid object containing the BLR incident emission.
            label (str):
                The label for the model.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        BlackHoleEmissionModel.__init__(
            self,
            grid=grid,
            label=label,
            extract="incident",
            **_get_region_kwargs(kwargs, "blr"),
        )


class NLRTransmittedEmission(BlackHoleEmissionModel):
    """An emission model that extracts the NLR transmitted emission.

    This defines the extraction of key "transmitted" from a NLR grid.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        grid,
        label="nlr_transmitted",
        covering_fraction=None,
        **kwargs,
    ):
        """Initialise the NLRTransmittedEmission model.

        Args:
            grid (Grid):
                The grid object containing the NLR transmitted emission.
            label (str):
                The label for the model.
            covering_fraction (float):
                The fraction of the disc emission covered by the NLR. If None
                (default), covering_fraction_nlr is read from the black hole.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        # First get the full NLR trasmitted emission
        full_nlr_transmitted = BlackHoleEmissionModel(
            grid=grid,
            label=f"full_{label}",
            extract="transmitted",
            **_get_child_kwargs(_get_region_kwargs(kwargs, "nlr")),
        )

        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            apply_to=full_nlr_transmitted,
            transformer=CoveringFraction(
                covering_attrs=("covering_fraction_nlr",)
            ),
            **_get_covering_kwargs(nlr=covering_fraction),
            **kwargs,
        )


class BLRTransmittedEmission(BlackHoleEmissionModel):
    """An emission model that extracts the BLR transmitted emission.

    This defines the extraction of key "transmitted" from a BLR grid.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        grid,
        label="blr_transmitted",
        covering_fraction=None,
        **kwargs,
    ):
        """Initialise the BLRTransmittedEmission model.

        Args:
            grid (Grid):
                The grid object containing the BLR transmitted emission.
            label (str):
                The label for the model.
            covering_fraction (float):
                The fraction of the disc emission covered by the BLR. If None
                (default), covering_fraction_blr is read from the black hole.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.
        """
        # First get the full BLR trasmitted emission
        full_blr_transmitted = BlackHoleEmissionModel(
            grid=grid,
            label=f"full_{label}",
            extract="transmitted",
            **_get_child_kwargs(_get_region_kwargs(kwargs, "blr")),
        )

        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            apply_to=full_blr_transmitted,
            transformer=CoveringFraction(
                covering_attrs=("covering_fraction_blr",)
            ),
            **_get_covering_kwargs(blr=covering_fraction),
            **kwargs,
        )


class NLREmission(BlackHoleEmissionModel):
    """An emission model that computes the NLR emission.

    This defines the extraction of key "nebular" emission from the NLR grid.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(self, grid, label="nlr", **kwargs):
        """Initialise the NLREmission model.

        Args:
            grid (Grid):
                The grid object containing the NLR emission.
            label (str):
                The label for the model.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            extract="nebular",
            grid=grid,
            **_get_region_kwargs(kwargs, "nlr"),
        )


class BLREmission(BlackHoleEmissionModel):
    """An emission model that computes the BLR emission.

    This defines the extraction of key "nebular" emission from the BLR grid.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(self, grid, label="blr", **kwargs):
        """Initialise the BLREmission model.

        Args:
            grid (Grid):
                The grid object containing the BLR emission.
            label (str):
                The label for the model.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            extract="nebular",
            grid=grid,
            **_get_region_kwargs(kwargs, "blr"),
        )


class DiscIncidentEmission(BlackHoleEmissionModel):
    """An emission model that extracts the incident disc emission.

    By definition this is just an alias to the incident NLR emission, i.e.
    the emission directly from the NLR with no reprocessing.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(self, grid, label="disc_incident", **kwargs):
        """Initialise the DiscIncidentEmission model.

        Args:
            grid (Grid):
                The grid object containing the incident disc emission.
            label (str):
                The label for the model.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        BlackHoleEmissionModel.__init__(
            self,
            grid=grid,
            label=label,
            extract="incident",
            **_get_region_kwargs(kwargs, "nlr"),
        )


class DiscTransmittedEmission(BlackHoleEmissionModel):
    """An emission model that combines the transmitted disc emission.

    This will combine the transmitted NLR and BLR emission to give the
    transmitted disc emission.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        nlr_grid,
        blr_grid,
        label="disc_transmitted",
        covering_fraction_blr=None,
        covering_fraction_nlr=None,
        **kwargs,
    ):
        """Initialise the DiscTransmittedEmission model.

        Args:
            nlr_grid (Grid):
                The grid object containing the NLR transmitted emission.
            blr_grid (Grid):
                The grid object containing the BLR transmitted emission.
            label (str):
                The label for the model.
            covering_fraction_blr (float):
                The fraction of the disc emission covered by the BLR. If None
                (default), it's read from the black hole.
            covering_fraction_nlr (float):
                The fraction of the disc emission covered by the NLR. If None
                (default), it's read from the black hole.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        # Create the child models
        child_kwargs = _get_child_kwargs(kwargs)
        nlr = NLRTransmittedEmission(
            grid=nlr_grid,
            label="nlr_transmitted",
            covering_fraction=covering_fraction_nlr,
            **child_kwargs,
        )
        blr = BLRTransmittedEmission(
            grid=blr_grid,
            label="blr_transmitted",
            covering_fraction=covering_fraction_blr,
            **child_kwargs,
        )

        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            combine=(nlr, blr),
            **kwargs,
        )


class DiscEscapedEmission(BlackHoleEmissionModel):
    """An emission model that computes the escaped disc emission.

    This will extract the incident disc emission but apply
    fesc=1 - covering_fraction, since the escaped is the mirror of the
    transmitted emission.

    This is a child of the EmisisonModel class, for a full description of the
    parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        grid,
        label="disc_escaped",
        covering_fraction_nlr=None,
        covering_fraction_blr=None,
        **kwargs,
    ):
        """Initialise the DiscEscapedEmission model.

        Args:
            grid (Grid):
                The NLR grid object.
            label (str):
                The label for the model.
            covering_fraction_nlr (float):
                The fraction of the disc emission covered by the NLR. If None
                (default), it's read from the black hole.
            covering_fraction_blr (float):
                The fraction of the disc emission covered by the BLR. If None
                (default), it's read from the black hole.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.
        """
        dic_incident = DiscIncidentEmission(
            grid=grid,
            label="disc_incident",
            **_get_child_kwargs(kwargs),
        )

        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            apply_to=dic_incident,
            transformer=EscapingFraction(
                covering_attrs=(
                    "covering_fraction_nlr",
                    "covering_fraction_blr",
                )
            ),
            **_get_covering_kwargs(
                nlr=covering_fraction_nlr, blr=covering_fraction_blr
            ),
            **kwargs,
        )


class DiscEmission(BlackHoleEmissionModel):
    """An emission model that computes the total disc emission.

    This will combine the tranmitted and escaped disc emission.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        nlr_grid,
        blr_grid,
        covering_fraction_nlr=None,
        covering_fraction_blr=None,
        label="disc",
        **kwargs,
    ):
        """Initialise the DiscEmission model.

        Args:
            nlr_grid (Grid):
                The grid object containing the NLR emission.
            blr_grid (Grid):
                The grid object containing the BLR emission.
            label (str):
                The label for the model.
            covering_fraction_nlr (float):
                The fraction of the disc emission covered by the NLR. If None
                (default), it's read from the black hole.
            covering_fraction_blr (float):
                The fraction of the disc emission covered by the BLR. If None
                (default), it's read from the black hole.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        # Create the child models
        child_kwargs = _get_child_kwargs(kwargs)
        transmitted = DiscTransmittedEmission(
            nlr_grid=nlr_grid,
            blr_grid=blr_grid,
            label="disc_transmitted",
            covering_fraction_blr=covering_fraction_blr,
            covering_fraction_nlr=covering_fraction_nlr,
            **child_kwargs,
        )
        escaped = DiscEscapedEmission(
            grid=nlr_grid,
            label="disc_escaped",
            covering_fraction_blr=covering_fraction_blr,
            covering_fraction_nlr=covering_fraction_nlr,
            **child_kwargs,
        )

        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            combine=(transmitted, escaped),
            **kwargs,
        )


class TorusEmission(BlackHoleEmissionModel):
    """An emission model that computes the torus emission.

    This will generate the torus emission from the model.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        torus_emission_model,
        grid=None,
        label="torus",
        disc_incident=None,
        **kwargs,
    ):
        """Initialise the TorusEmission model.

        Args:
            torus_emission_model (dust.emission):
                The dust emission model to use for the torus.
            grid (Grid):
                The grid object to extract the disc incident emission from.
                Only required if disc_incident is None.
            label (str):
                The label for the model.
            disc_incident (BlackHoleEmissionModel):
                The disc incident emission model to use. If not provided
                this will be generated from the grid.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        # Make the disc incident model if not provided
        if disc_incident is None:
            disc_incident = DiscIncidentEmission(
                grid=grid,
                label="disc_incident",
                **_get_child_kwargs(kwargs),
            )
        torus_emission_model = bind_generator(
            torus_emission_model,
            scaler=disc_incident,
        )
        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            generator=torus_emission_model,
            scale_by="torus_fraction",
            **kwargs,
        )


class AGNIntrinsicEmission(BlackHoleEmissionModel):
    """An emission model that computes the intrinsic AGN emission.

    This will generate the intrinsic AGN emission from the model by combining
    all child models.

    This is a child of the EmisisonModel class, for a full
    description of the parameters see the BlackHoleEmissionModel class.
    """

    def __init__(
        self,
        nlr_grid,
        blr_grid,
        torus_emission_model,
        label="intrinsic",
        covering_fraction_nlr=None,
        covering_fraction_blr=None,
        **kwargs,
    ):
        """Initialise the AGNIntrinsicEmission model.

        Args:
            nlr_grid (Grid):
                The grid object containing the NLR emission.
            blr_grid (Grid):
                The grid object containing the BLR emission.
            torus_emission_model (dust.emission):
                The dust emission model to use for the torus.
            label (str):
                The label for the model.
            covering_fraction_nlr (float):
                The fraction of the disc emission covered by the NLR. If None
                (default), it's read from the black hole.
            covering_fraction_blr (float):
                The fraction of the disc emission covered by the BLR. If None
                (default), it's read from the black hole.
            **kwargs (dict):
                Additional keyword arguments to pass to the parent class.

        """
        # Create the child models
        child_kwargs = _get_child_kwargs(kwargs)
        disc = DiscEmission(
            nlr_grid=nlr_grid,
            blr_grid=blr_grid,
            label="disc",
            covering_fraction_nlr=covering_fraction_nlr,
            covering_fraction_blr=covering_fraction_blr,
            **child_kwargs,
        )
        torus = TorusEmission(
            torus_emission_model=torus_emission_model,
            grid=nlr_grid,
            label="torus",
            disc_incident=disc["disc_incident"],
            **child_kwargs,
        )

        # The line regions reprocess the fraction of the disc emission they
        # cover. They're lit by the whole disc rather than our sightline, so
        # use the isotropic disc emission as UnifiedAGN does.
        region_kwargs = {"cosine_inclination": 0.5, **child_kwargs}
        nlr = BlackHoleEmissionModel(
            label="nlr",
            apply_to=NLREmission(
                grid=nlr_grid, label="full_nlr", **region_kwargs
            ),
            transformer=CoveringFraction(
                covering_attrs=("covering_fraction_nlr",)
            ),
            **_get_covering_kwargs(nlr=covering_fraction_nlr),
            **child_kwargs,
        )
        blr = BlackHoleEmissionModel(
            label="blr",
            apply_to=BLREmission(
                grid=blr_grid, label="full_blr", **region_kwargs
            ),
            transformer=CoveringFraction(
                covering_attrs=("covering_fraction_blr",)
            ),
            **_get_covering_kwargs(blr=covering_fraction_blr),
            **child_kwargs,
        )

        BlackHoleEmissionModel.__init__(
            self,
            label=label,
            combine=(
                disc,
                nlr,
                blr,
                torus,
            ),
            **kwargs,
        )
