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

from typing import TYPE_CHECKING, Any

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
