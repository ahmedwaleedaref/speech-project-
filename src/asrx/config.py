"""YAML config loading with attribute access and command-line overrides.

A config file is a nested YAML mapping. ``load_config`` returns a :class:`Config`,
a ``dict`` subclass whose keys can also be read as attributes
(``cfg.train.learning_rate``). Overrides use dotted keys and YAML-typed values,
e.g. ``["train.learning_rate=3e-5", "vad.backend=silero"]``.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


# PyYAML implements YAML 1.1, which reads "3e-5" (no dot) as a string; accept it as a float.
_SCI_FLOAT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$")


def parse_value(raw: str) -> Any:
    """Parse a command-line value as YAML, also accepting ``3e-5``-style floats."""
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _SCI_FLOAT.match(value.strip()):
        return float(value)
    return value


class Config(dict):
    """A nested ``dict`` whose keys are also readable as attributes."""

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = _wrap(value)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"config has no key '{name}'") from exc

    def to_dict(self) -> dict[str, Any]:
        """Return a plain (deep-copied) ``dict`` suitable for JSON/YAML dumping."""
        return _unwrap(self)


def _wrap(value: Any) -> Any:
    if isinstance(value, Mapping) and not isinstance(value, Config):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return copy.deepcopy(value)


def apply_override(data: dict[str, Any], override: str) -> None:
    """Apply one ``dotted.key=value`` override in place.

    The value is parsed as YAML (plus ``3e-5``-style floats), so ``3e-5`` becomes a float, ``true`` a bool and
    ``[1, 16]`` a list. Intermediate mappings are created if missing.
    """
    if "=" not in override:
        raise ValueError(f"override must look like key=value, got '{override}'")
    dotted, raw = override.split("=", 1)
    keys = dotted.strip().split(".")
    node = data
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot override '{dotted}': '{key}' is not a mapping")
    node[keys[-1]] = parse_value(raw)


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Load a YAML config file and apply ``key=value`` overrides.

    Args:
        path: Path to the YAML file.
        overrides: Dotted-key overrides, applied in order.

    Returns:
        The merged configuration. ``cfg.config_path`` records the source file.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    for override in overrides:
        apply_override(data, override)
    data["config_path"] = str(path)
    return Config(data)
