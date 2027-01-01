"""A submodule containing utility functions for the emission models."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
from unyt import km, s, unyt_array, unyt_quantity

from synthesizer import exceptions

# ParameterFunction now lives in the parameters submodule. It is imported here
# both for the isinstance checks in get_param and to preserve the historic
# import location.
from synthesizer.emission_models.parameters import (  # noqa: F401
    VARIATION_TYPES,
    ParameterFunction,
    ParameterList,
)
from synthesizer.units import accepts
from synthesizer.utils import (
    depluralize,
    pluralize,
)
from synthesizer.utils.util_funcs import get_attr_unit_conversion

if TYPE_CHECKING:
    from synthesizer.components.component import Component
    from synthesizer.emission_models.base_model import EmissionModel


# A sentinel object for detecting if a default value was provided
_NO_DEFAULT = object()


@accepts(velocity_dispersion=km / s)
def _apply_broadening_to_model(model, label, velocity_dispersion, kwargs):
    """Wrap an existing model in a scalar Doppler broadening transformation.

    Args:
        model (EmissionModel):
            The model whose output spectrum will be broadened.
        label (str):
            The label for the broadened output model.
        velocity_dispersion (unyt.unyt_quantity):
            Scalar velocity dispersion. ``None`` disables broadening.
        kwargs (dict):
            Additional keyword arguments for the broadened model.

    Returns:
        EmissionModel:
            The original model when broadening is disabled, otherwise a model
            applying ``DopplerBroadening`` to the original model.

    """
    # Local imports avoid a cycle because base_model imports this module.
    from synthesizer.emission_models.base_model import (
        EmissionModel,
        StellarEmissionModel,
    )
    from synthesizer.emission_models.transformers import DopplerBroadening

    # If broadening is disabled, return the original model unchanged.
    if velocity_dispersion is None:
        return model

    # Keep the requested label on the public output. The unbroadened spectrum
    # remains in the graph for evaluation but is not saved separately.
    predispersion_label = f"{label}_predispersion"
    model._relabel_models({model.label: predispersion_label})
    model.set_save(False)

    # Preserve galaxy-level models when broadening a total containing dust
    # emission; component-only models retain their stellar emitter type.
    model_class = (
        StellarEmissionModel if model.emitter == "stellar" else EmissionModel
    )
    broadened = model_class(
        label=label,
        apply_to=model,
        emitter=model.emitter,
        transformer=DopplerBroadening(
            sigma_v_attr="velocity_dispersion",
        ),
        velocity_dispersion=velocity_dispersion,
        **kwargs,
    )

    return broadened


def bind_generator(generator, scaler=None, intrinsic=None, attenuated=None):
    """Get a copy of a generator which is scaled by the given models.

    A generator holds the models it's scaled by, so binding the one passed by
    the user would change any other model it's used in. The copy is shallow,
    so any parameter arrays are still shared.

    Args:
        generator (Generator/ParameterList):
            The generator, or a declaration that the model should be varied
            over several (in which case each of them is copied).
        scaler (EmissionModel):
            The model to scale the emission by.
        intrinsic (EmissionModel):
            The model of the emission before it's absorbed, for energy balance.
            Must be given with attenuated, in place of a scaler.
        attenuated (EmissionModel):
            The model of the emission after it's absorbed, for energy balance.

    Returns:
        Generator/ParameterList:
            The copy.
    """
    bound = copy.copy(generator)
    if isinstance(generator, ParameterList):
        bound.values = [
            bind_generator(value, scaler, intrinsic, attenuated)
            for value in generator.values
        ]
    elif scaler is not None:
        bound.set_scaler(scaler)
    else:
        bound.set_energy_balance(intrinsic, attenuated)
    return bound


def check_removed_overrides(**overrides):
    """Raise an error if any removed get_spectra/get_lines override is set.

    Overriding the dust curves, optical depths, escape fractions, covering
    fractions, masks or velocity shift of an emission model at the point
    get_spectra or get_lines is called is no longer supported. These
    arguments only remain so passing them raises a clear error rather than
    being silently ignored.

    Args:
        **overrides (dict):
            The removed override arguments, keyed by name, with their passed
            values (None if they weren't passed).

    Raises:
        exceptions.InconsistentArguments:
            If any of the overrides was passed.
    """
    # Find any overrides which were actually passed
    passed = [name for name, value in overrides.items() if value is not None]
    if len(passed) == 0:
        return

    raise exceptions.InconsistentArguments(
        f"Passing {', '.join(passed)} to get_spectra or get_lines is no "
        "longer supported. Modify the EmissionModel itself instead (e.g. "
        "pass the parameter when creating the model, or use "
        "set_vel_shift or add_mask), or set the parameter on the emitter."
    )


def cache_param(
    param: str,
    emitter: Component,
    model_label: str,
    value: Any,
) -> None:
    """Cache a parameter value on an emitter for a given model.

    This function stores a computed parameter value in the emitter's
    model_param_cache under the specified model label.

    NOTE: This does not duplicate the value, it simply stores a reference to
    it. Under the hood this just increases the reference count by one.

    Args:
        param (str):
            The name of the parameter to cache.
        emitter (Stars/Gas/BlackHoles/Galaxy):
            The emitter object where the parameter will be cached.
        model_label (str):
            The label of the model associated with the parameter.
        value:
            The value to cache for the parameter.
    """
    # Cache the parameter value on the emitter
    emitter.model_param_cache.setdefault(model_label, {})[param] = value


def get_absent_models(models, emitters):
    """Get the models a galaxy can't emit because it lacks a component.

    These are the models of any component the galaxy doesn't have, and any
    galaxy models which only depend on those.

    Args:
        models (iterable of EmissionModel):
            The models to check.
        emitters (dict):
            The emitters, keyed by name. Components the galaxy doesn't have
            are None.

    Returns:
        set of str:
            The labels of the absent models.
    """
    missing = {name for name, emitter in emitters.items() if emitter is None}
    if len(missing) == 0:
        return set()
    absent = {model.label for model in models if model.emitter in missing}

    # Keep looking until we stop finding galaxy models which only depend on
    # absent models (strings are existing emissions, which aren't absent)
    found = True
    while found:
        found = False
        for model in models:
            if model.label in absent or model.emitter != "galaxy":
                continue
            reuses = isinstance(model.apply_to, str) or any(
                isinstance(other, str) for other in (model.combine or ())
            )
            if (
                not reuses
                and len(model._children) > 0
                and all(child.label in absent for child in model._children)
            ):
                absent.add(model.label)
                found = True
    return absent


def remove_absent_from_cache(absent, emitters):
    """Remove absent models from the combinations cached on a galaxy.

    Images and data cubes are combined following the cached combinations, and
    there are none of the absent models.

    Args:
        absent (set of str):
            The labels of the absent models (see get_absent_models).
        emitters (dict):
            The emitters, keyed by name.
    """
    galaxy = emitters.get("galaxy", None)
    if len(absent) == 0 or galaxy is None:
        return
    for params in galaxy.model_param_cache.values():
        if "combine" in params:
            params["combine"] = [
                label for label in params["combine"] if label not in absent
            ]


def cache_model_params(
    model: EmissionModel,
    emitter: Component,
) -> None:
    """Cache all model specific parameters on to the emitter.

    This function stores all predefined parameters from the model including:
        - emitter: The emitter type for this model (stellar/blackhole/galaxy).
        - extract: The key that will extracted from the Grid.
        - combine: The models that will be combined to create the emission.
        - apply_to: The label of the model the transformation applies to.
        - transformer: The transformer's repr.
        - generator: The generator's repr.
        - mask parameters: Any parameters used in masking.

    Note that all fixed parameters that are used will automatically be
    associated at the point of use via calls to get_param.

    Args:
        model (EmissionModel):
            The model object containing the parameters to cache.
        emitter (Stars/Gas/BlackHoles/Galaxy):
            The emitter object where the parameters will be cached.
    """
    # Cache the predefined parameters on the emitter based on the type of model
    if model._is_extracting:
        cache_param(
            param="extract",
            emitter=emitter,
            model_label=model.label,
            value=model.extract,
        )
    elif model._is_combining:
        cache_param(
            param="combine",
            emitter=emitter,
            model_label=model.label,
            value=[
                m if isinstance(m, str) else m.label for m in model.combine
            ],
        )
    elif model._is_transforming:
        cache_param(
            param="apply_to",
            emitter=emitter,
            model_label=model.label,
            value=model.apply_to
            if isinstance(model.apply_to, str)
            else model.apply_to.label,
        )
        cache_param(
            param="transformer",
            emitter=emitter,
            model_label=model.label,
            value=repr(model.transformer),
        )
    elif model._is_generating:
        cache_param(
            param="generator",
            emitter=emitter,
            model_label=model.label,
            value=repr(model.generator),
        )

    # Cache the emitter for this model
    cache_param(
        param="emitter",
        emitter=emitter,
        model_label=model.label,
        value=model.emitter,
    )

    # Cache any mask parameters in the form of <attr> <op> <thresh> strings
    masks = []
    for mask in model.masks:
        masks.append(f"{mask['attr']} {mask['op']} {mask['thresh']}")
    if len(masks) > 0:
        cache_param(
            param="masks",
            emitter=emitter,
            model_label=model.label,
            value="\n".join(masks),
        )


def _finalize_param_value(
    value,
    param,
    model,
    emission,
    emitter,
    obj,
    preserve_units,
):
    """Call parameter functions, cache values, and optionally strip units."""
    if isinstance(value, ParameterFunction):
        value = value(
            model,
            emission,
            emitter,
            obj,
            preserve_units=preserve_units,
        )
    elif model is not None and emitter is not None:
        cache_param(
            param=param,
            emitter=emitter,
            model_label=model.label,
            value=value,
        )

    if not preserve_units and isinstance(value, (unyt_array, unyt_quantity)):
        value = value.value

    return value


def get_per_particle_params(params):
    """Find the parameters holding one value per particle.

    Transformer and generator parameters are single values, so an array of
    several values holds one value per particle (or per population of a
    parametric emitter).

    Args:
        params (dict):
            The parameters.

    Returns:
        dict:
            The parameters holding one value per particle (empty if none).

    Raises:
        InconsistentArguments:
            If the parameters hold different numbers of values.
    """
    per_particle = {
        key: value
        for key, value in params.items()
        if not isinstance(value, str) and np.size(value) > 1
    }
    sizes = {key: np.size(value) for key, value in per_particle.items()}
    if len(set(sizes.values())) > 1:
        raise exceptions.InconsistentArguments(
            "Parameters with one value per particle must all hold the same "
            f"number of values, got {sizes}."
        )
    return per_particle


def check_per_particle_params(params, nparticles, target):
    """Check parameters with one value per particle fit what they apply to.

    Args:
        params (dict):
            The parameters.
        nparticles (int):
            The number of particles of the emission (or emitter) the
            parameters are applied to, or None if it isn't per particle.
        target (str):
            What the parameters are applied to, for the error message (e.g.
            "the Sed").

    Returns:
        dict:
            The parameters holding one value per particle (empty if none).

    Raises:
        InconsistentArguments:
            If any parameter holds one value per particle and the target
            isn't per particle or has another number of particles.
    """
    per_particle = get_per_particle_params(params)
    if len(per_particle) == 0:
        return per_particle
    names = ", ".join(f"'{name}'" for name in per_particle)
    nvalues = np.size(next(iter(per_particle.values())))
    if nparticles is None:
        raise exceptions.InconsistentArguments(
            f"Parameters {names} hold {nvalues} values (one per particle), "
            f"but {target} isn't per particle."
        )
    if nvalues != nparticles:
        raise exceptions.InconsistentArguments(
            f"Parameters {names} hold {nvalues} values (one per particle), "
            f"but {target} has {nparticles} particles."
        )
    return per_particle


def get_emitter_scaling(scaler, model, emitter, emission, per_particle):
    """Get the parameter to scale an emission by.

    Args:
        scaler (str):
            The name of the attribute of the emitter. A value fixed on the
            model takes precedence, as for any other parameter.
        model (EmissionModel):
            The model being scaled.
        emitter (Stars/BlackHoles/Galaxy):
            The emitter holding the attribute.
        emission (Sed/LineCollection):
            The emission to be scaled.
        per_particle (bool):
            Whether the emission has a row per particle.

    Returns:
        float/np.ndarray:
            The scaling, a single value or an array which fits the emission.

    Raises:
        InconsistentArguments:
            If the attribute has several values which don't fit the emission.
    """
    # A Quantity is scaled by its value without units
    if get_fixed_param_name(scaler, model) is not None:
        scaling = get_param(scaler, model, None, emitter)
    else:
        scaling = getattr(emitter, f"_{scaler}", None)
        if scaling is None:
            scaling = getattr(emitter, scaler)

    # A single value can scale anything
    if np.size(scaling) == 1:
        return scaling if np.ndim(scaling) == 0 else np.ravel(scaling)[0]

    # Otherwise we need one value per particle, or per element. The values of
    # an integrated LineCollection are never the latter: they'd be one per
    # particle which happens to match the number of lines requested.
    shape = np.shape(scaling)
    if per_particle:
        fits = shape in (emission.shape, emission.shape[:1])
    else:
        fits = shape == emission.shape and not hasattr(emission, "line_ids")
    if not fits:
        raise exceptions.InconsistentArguments(
            f"Can't scale a {emission.__class__.__name__} with shape "
            f"{emission.shape} by {scaler} with shape {shape}. Did you mean "
            "to make the emission model per particle?"
        )
    return scaling


def get_emission_label(emission):
    """Return the emission dictionary key for an emission.

    Emissions can be referred to either by their label or by the
    EmissionModel itself. This resolves either into the label used to key
    the dictionaries of generated emissions. The label is resolved lazily
    (rather than stored) so that relabelling a model is picked up.

    Args:
        emission (EmissionModel/str):
            The emission, either an EmissionModel or a label.

    Returns:
        str:
            The label of the emission.
    """
    return getattr(emission, "label", emission)


def get_fixed_param_name(param, model):
    """Find the name a model fixes a parameter under.

    A model can fix a parameter under its singular or plural name, and a
    log10 parameter under its linear name (e.g. "metallicity" for
    "log10metallicities"), which get_param then logs. A linear parameter
    isn't matched by a log10 name since the units of the linear value
    would be unknown.

    Args:
        param (str):
            The parameter to look for.
        model (EmissionModel):
            The model whose fixed parameters to search, or None.

    Returns:
        str:
            The name the parameter is fixed under, or None if the model
            doesn't fix it.
    """
    # Without a model nothing can be fixed
    fixed = getattr(model, "fixed_parameters", {})

    # The exact name takes precedence over any alias
    if param in fixed:
        return param

    # Otherwise try the singular and plural forms, and the linear forms of a
    # log10 parameter
    logged = "log10" in param
    base = param.replace("log10", "")
    for name in (base, depluralize(base), pluralize(base)):
        for alias in (f"log10{name}", name) if logged else (name,):
            if alias in fixed:
                return alias
    return None


def _get_alias_model(alias, model, visited):
    """Get the model to resolve an alias on, if it fixes the alias itself.

    A fixed parameter can name another parameter (e.g. "hydrogen_density"
    fixed to "hydrogen_density_blr") which the model may fix too. A name
    we're already resolving is only looked up on the emitter, so a parameter
    fixed to its own name (e.g. tau_v="tau_v") reads the emitter's value.

    Args:
        alias (str):
            The parameter the alias points at.
        model (EmissionModel):
            The model holding the alias, or None.
        visited (set):
            The names already being resolved.

    Returns:
        EmissionModel:
            The model if it fixes the alias, or None to only use the emitter.
    """
    fixed_name = get_fixed_param_name(alias, model)
    return None if fixed_name is None or fixed_name in visited else model


def check_mask_units(attr_name, attr, thresh):
    """Check a masking attribute and its threshold can be compared.

    Args:
        attr_name (str):
            The name of the attribute, for the error message.
        attr (float/np.ndarray/unyt_array):
            The value of the attribute.
        thresh (float/np.ndarray/unyt_array):
            The threshold.

    Returns:
        tuple:
            The attribute and the threshold, without any dimensionless units.

    Raises:
        InconsistentArguments:
            If only one of them has units.
    """
    # Strip dimensionless units since they are inconsequential
    if hasattr(attr, "units") and attr.units.is_dimensionless:
        attr = attr.ndview
    if hasattr(thresh, "units") and thresh.units.is_dimensionless:
        thresh = thresh.ndview

    # If only one value has units throw an error
    if hasattr(attr, "units") and not hasattr(thresh, "units"):
        raise exceptions.InconsistentArguments(
            f"Masking attribute ({attr_name}) has units "
            f"but threshold does not ({thresh})."
        )
    elif not hasattr(attr, "units") and hasattr(thresh, "units"):
        raise exceptions.InconsistentArguments(
            f"Masking attribute ({attr_name}) does not have units "
            f"but threshold has ({thresh})."
        )

    return attr, thresh


def get_linear_axis_name(axis_name):
    """Get the name of a grid axis without any log10 prefix.

    Args:
        axis_name (str):
            The name of the grid axis (with or without a log10 prefix).

    Returns:
        str:
            The name of the linear quantity along the axis.
    """
    return axis_name[5:] if axis_name.startswith("log10") else axis_name


def get_linear_axis_value(axis_name, units, model, emitter):
    """Get the linear value of an emitter along a grid axis.

    The value is looked up as any parameter is (on the model's fixed
    parameters, then the emitter). For a log10 axis the linear value is
    preferred and converted to the axis' units before anything is logged, so
    a value given with units (e.g. a density in m**-3 on a cm**-3 axis) is
    placed correctly, and a log10 attribute of the emitter can't shadow a
    later change to the linear value.

    Args:
        axis_name (str):
            The name of the grid axis (with any log10 prefix).
        units (str/unyt.Unit):
            The units of the grid axis.
        model (EmissionModel):
            The emission model, or None.
        emitter (object):
            The emitter to look the value up on.

    Returns:
        np.ndarray of float:
            The linear value(s) in the axis' units.

    Raises:
        MissingAttribute:
            If neither the model nor the emitter has a value for the axis.
    """
    # Get the axis name without any log10 prefix
    log = axis_name.startswith("log10")
    axis = get_linear_axis_name(axis_name)

    # A log10 value fixed on the model is used as given
    fixed_name = get_fixed_param_name(axis_name, model)
    if log and fixed_name is not None and "log10" in fixed_name:
        value = get_param(fixed_name, model, None, emitter)
        return 10.0 ** np.atleast_1d(value)

    # Otherwise prefer the linear value (fixed on the model or the
    # emitter's), only falling back to a log10 attribute on the emitter
    try:
        value = get_param(
            fixed_name or axis, model, None, emitter, preserve_units=True
        )
    except exceptions.MissingAttribute:
        if not log:
            raise
        value = get_param(axis_name, model, None, emitter)
        return 10.0 ** np.atleast_1d(value)

    # Convert the linear value into the axis' units. This scales a new array
    # rather than converting in place, there's at most a value per population
    # and the caller's quantity must keep its units
    if isinstance(value, (unyt_array, unyt_quantity)):
        value = value.ndview * get_attr_unit_conversion(value.units, units)
    return np.atleast_1d(value)


def get_param(
    param,
    model,
    emission,
    emitter,
    obj=None,
    default=_NO_DEFAULT,
    preserve_units=False,
    _singular_attempted=False,
    _plural_attempted=False,
    _visited=None,
):
    """Extract a parameter from a model, emission, emitter, or object.

    The priority of extraction is:
        1. Model (EmissionModel)
        2. Emission (Sed/LineCollection)
        3. Emitter (Stars/Gas/Galaxy)
        4. Object (any object)

    If we find a string value this should mean the parameter points to another
    parameter, so we will recursively look for that parameter on the model and
    then the emitter.

    Args:
        param (str):
            The parameter to extract.
        model (EmissionModel):
            The model object.
        emission (Sed/LineCollection):
            The emission object.
        emitter (Stars/Gas/Galaxy):
            The emitter object.
        obj (object, optional):
            An optional additional object to look for the parameter on last.
        default (object, optional):
            The default value to return if the parameter is not found.
        preserve_units (bool, optional):
            If True, return raw parameter values with any attached units
            preserved. If False, array-like values are normalised for C-backed
            calculations where appropriate. Defaults to False.
        _singular_attempted (bool, optional):
            Internal flag to track if singular version has been attempted.
        _plural_attempted (bool, optional):
            Internal flag to track if plural version has been attempted.
        _visited (set, optional):
            Internal set to track visited parameters and detect cycles.

    Returns:
        value
            The value of the parameter extracted from the appropriate object.

    Raises:
        MissingAttribute
            If the parameter is not found in the model, emission, or emitter.
            This is only raised if no default is passed.
    """
    # Initialize the visited set to detect cycles in alias resolution
    if _visited is None:
        _visited = set()

    # Initialize the value to None
    value = None

    # Are we looking for a logged parameter?
    logged = "log10" in param

    # Check the model's fixed parameters first (under any alias of the
    # parameter)
    fixed_name = get_fixed_param_name(param, model)
    if fixed_name is not None:
        # A variation marker is a declaration, not a value. If one is still
        # here then the model tree was never expanded.
        value = model.fixed_parameters[fixed_name]
        if isinstance(value, VARIATION_TYPES):
            marker_type = type(value).__name__
            raise exceptions.InconsistentArguments(
                f"Found an unexpanded {marker_type} "
                f"for '{fixed_name}' on model '{model.label}'. Call "
                "expand_models() on the root model to generate the variant "
                "models before generating an emission."
            )

        # A log10 parameter fixed under its linear name needs logging, which
        # we can only do for plain numbers
        if logged and "log10" not in fixed_name:
            # An alias points at the attribute holding the linear value, so
            # follow it to that value first
            if isinstance(value, str):
                visited = _visited | {param, fixed_name}
                value = get_param(
                    value,
                    _get_alias_model(value, model, visited),
                    None,
                    emitter,
                    default=default,
                    preserve_units=preserve_units,
                    _visited=_visited | {param},
                )
            if isinstance(
                value, (unyt_array, unyt_quantity, ParameterFunction)
            ):
                raise exceptions.InconsistentArguments(
                    f"Model '{model.label}' fixes '{fixed_name}' but "
                    f"'{param}' is needed. Fix '{param}' itself instead."
                )
            if value is not None:
                value = np.log10(value)

    # Check the emission next
    elif emission is not None and hasattr(emission, param):
        value = getattr(emission, param)

    # Check the emitter
    elif emitter is not None and hasattr(emitter, param):
        value = getattr(emitter, param)

    # Finally, if we have an additional object, check that
    elif obj is not None and hasattr(obj, param):
        value = getattr(obj, param)

    # Do we need to recursively look for the parameter? (The name can point at
    # another parameter fixed on the model, or an attribute of the emitter)
    if value is not None and isinstance(value, str):
        # Check for cycles before following this alias
        if value in _visited:
            # We've seen this alias before - there's a cycle
            if default is not _NO_DEFAULT:
                return default
            raise exceptions.MissingAttribute(
                f"Cyclic alias detected while resolving parameter '{param}'. "
                f"Alias chain: {' -> '.join(_visited)} -> {value}"
            )
        # Add current alias to visited set and follow it
        new_visited = _visited | {param}
        value = get_param(
            value,
            _get_alias_model(value, model, new_visited | {fixed_name}),
            None,
            emitter,
            default=default,
            preserve_units=preserve_units,
            _visited=new_visited,
        )

    # If we found a value (or a ParameterFunction to produce one), finalise it
    elif value is not None:
        return _finalize_param_value(
            value, param, model, emission, emitter, obj, preserve_units
        )

    # If we were finding a logged parameter but failed, try the non-logged
    # version and log it
    if logged and value is None:
        logless_param = param.replace("log10", "")
        value = get_param(
            logless_param,
            model,
            emission,
            emitter,
            obj,
            default=default,
            preserve_units=preserve_units,
            _visited=_visited,
        )
        if value is not None:
            # This isn't stored on the emitter, where it would outlive a
            # change to the value it came from
            value = np.log10(value)

    # Lets just check we don't have the singular/plural version of the
    # parameter if we still have nothing
    if value is None and not _singular_attempted:
        singular_param = depluralize(param)
        if singular_param != param:
            value = get_param(
                singular_param,
                model,
                emission,
                emitter,
                obj,
                default=None,
                preserve_units=preserve_units,
                _singular_attempted=True,
                _plural_attempted=_plural_attempted,
                _visited=_visited,
            )
    if value is None and not _plural_attempted:
        plural_param = pluralize(param)
        if plural_param != param:
            value = get_param(
                plural_param,
                model,
                emission,
                emitter,
                obj,
                default=None,
                preserve_units=preserve_units,
                _singular_attempted=_singular_attempted,
                _plural_attempted=True,
                _visited=_visited,
            )

    # OK, if we found nothing an have a default, now is the time to use it
    # NOTE: we can't use None as a default value because None could be a valid
    # parameter value, so we use a sentinel object instead.
    if value is None and default is not _NO_DEFAULT:
        value = default

    # If we found a value (or a ParameterFunction to produce one), finalise it
    if value is not None:
        return _finalize_param_value(
            value, param, model, emission, emitter, obj, preserve_units
        )

    # Otherwise raise an exception
    else:
        # Report everywhere we looked, including the fallback object if one
        # was given
        searched = (
            f"the model "
            f"({model.label if model is not None else None}),"
            " emission ("
            f"{emission.__class__.__name__ if emission is not None else None}"
            "), or emitter ("
            f"{emitter.__class__.__name__ if emitter is not None else None})"
        )
        if obj is not None:
            searched = searched.replace(", or emitter (", ", emitter (")
            searched += f", or {obj.__class__.__name__} itself"
        raise exceptions.MissingAttribute(
            f"{param} can't be found on {searched}."
        )


def get_params(
    params,
    model,
    emission,
    emitter,
    obj=None,
    preserve_units=False,
):
    """Extract a list of parameters from a model, emission, emitter, or object.

    The priority of extraction is:
        1. Model (EmissionModel)
        2. Emission (Sed/LineCollection)
        3. Emitter (Stars/Gas/Galaxy)
        4. Object (any object)

    Args:
        params (list):
            The parameters to extract.
        model (EmissionModel):
            The model object.
        emission (Sed/LineCollection):
            The emission object.
        emitter (Stars/BlackHoles/Gas/Galaxy):
            The emitter object.
        obj (object, optional):
            An optional additional object to look for parameters on last.
        preserve_units (bool, optional):
            If True, return raw parameter values with any attached units
            preserved. If False, array-like values are normalised for C-backed
            calculations where appropriate. Defaults to False.

    Returns:
        values (dict):
            A dictionary of the values of the parameters extracted from the
            appropriate object.
    """
    values = {}
    for param in params:
        values[param] = get_param(
            param,
            model,
            emission,
            emitter,
            obj,
            preserve_units=preserve_units,
        )

    return values
