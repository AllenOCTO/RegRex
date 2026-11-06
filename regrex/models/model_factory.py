"""Build a model from a ``conf/model/`` configuration group.

Model configs name a factory function in ``_target_`` (``create_dilated_cnn``,
``create_enformer``, ...) and carry nested ``_target_`` sub-module configs such
as normalization, activation, pooling and dropout. Those sub-modules cannot be
built before the factory runs: the factory supplies the arguments only it knows,
for example ``BatchNorm1d(num_features=...)`` from the resolved channel count.

:func:`build_model_from_config` is the single place that states how Hydra must
instantiate such a config. Every caller that turns a model config into a module
uses it, so the convention cannot drift between the training runner, the public
model declaration and the generation entry point.
"""

from typing import TYPE_CHECKING, Any, cast

import hydra

if TYPE_CHECKING:  # pragma: no cover - typing only
    from omegaconf import DictConfig

__all__ = ["build_model_from_config"]


def build_model_from_config(model_config: "DictConfig | dict[str, Any]", **overrides: Any) -> Any:
    """Instantiate *model_config* into a model, injecting *overrides* as factory arguments.

    Args:
        model_config: A ``conf/model/`` configuration whose ``_target_`` is a model
            factory. Nested ``_target_`` sub-configs are passed through to that
            factory untouched.
        **overrides: Extra keyword arguments for the factory, typically
            ``target_names`` and ``species_list``, which are injected at runtime
            rather than stored in the config.

    Returns:
        Whatever the configured factory returns. Callers validate the type, since
        the useful error message depends on how the config was selected.

    Notes:
        ``_recursive_=False`` keeps nested sub-module configs as configs instead of
        eagerly building them, and ``_convert_="all"`` hands the factory plain
        dicts and lists rather than OmegaConf nodes.
    """
    return hydra.utils.instantiate(model_config, **overrides, _convert_="all", _recursive_=False)


def load_oracle_from_checkpoint(
    reference: str,
    *,
    checkpoint_source: str = "auto",
    expected_weights: str | None = None,
    expected_structure: str | None = None,
) -> Any:
    """Load the live module a generation oracle was declared from.

    One target for every model class: the architecture comes from the checkpoint, so
    a config that names it does not also have to name the architecture. This is what
    ``Generation.to_yaml`` writes, so the CLI loads the same weights the Python run
    designed against rather than a freshly initialized model of the same shape.
    """
    from regrex.api.model import Model
    from regrex.generating._record import structure_fingerprint
    from regrex.models._model_state import state_fingerprint
    from regrex.utils.global_state import preserved_global_state
    from regrex.utils.logger import setup_logger

    with preserved_global_state():
        module = Model.from_checkpoint(reference, checkpoint_source=cast(Any, checkpoint_source)).module
    if (expected_weights is not None and state_fingerprint(module) != expected_weights) or (
        expected_structure is not None and structure_fingerprint(module) != expected_structure
    ):
        message = "Checkpoint contents differ from the exported oracle. Restore the checkpoint or export a new job."
        setup_logger(__name__).error(message)
        raise ValueError(message)
    return module
