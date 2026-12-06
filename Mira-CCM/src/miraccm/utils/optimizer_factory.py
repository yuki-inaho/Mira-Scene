"""Generic optimizer hook for the Mira Lightning systems.

The hook receives the named trainable parameters and returns
``(optimizer, scheduler_or_none)``.  It contains no parent experiment names,
settings, or framework dependencies; the parent supplies those through the
callable.  The default Mira optimizer/scheduler path is untouched when no
factory is attached.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any


def activate_optimizer(optimizer: Any) -> Any:
    """Switch mode-aware optimizers to training mode.

    Mode-aware optimizers expose ``train()``/``eval()``; ordinary
    ``torch.optim`` optimizers do not, so this is a no-op for them.
    """

    train = getattr(optimizer, "train", None)
    if callable(train):
        train()
    return optimizer


def build_optimizer_with_factory(
    named_parameters: Iterable[tuple[str, Any]],
    optimizer_factory: Callable[[Iterable[tuple[str, Any]]], tuple[Any, Any | None]],
) -> tuple[Any, Any | None]:
    optimizer, scheduler = optimizer_factory(named_parameters)
    return activate_optimizer(optimizer), scheduler


def optimizer_config(optimizer: Any, scheduler: Any | None) -> dict[str, Any]:
    """Build the Lightning ``configure_optimizers`` return value."""

    config: dict[str, Any] = {"optimizer": optimizer}
    if scheduler is not None:
        config["lr_scheduler"] = scheduler
    return config
