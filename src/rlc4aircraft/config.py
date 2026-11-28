"""YAML config loader and strict dataclass builders (DESIGN_PLAN.md Section 3.3)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from rlc4aircraft.contracts import (
    AircraftConfig,
    CommandConfig,
    DDPGConfig,
    EnvConfig,
    InitialConditionConfig,
    NetworkConfig,
    NoiseConfig,
    ObservationConfig,
    RewardChannelConfig,
    RewardConfig,
    TerminationConfig,
)

T = TypeVar("T")


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML config file, resolving optional `inherit:` parent chain and overrides."""
    cfg_path = Path(path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise TypeError(f"Config root at {cfg_path} must be a mapping, got {type(raw).__name__}")

    merged: dict[str, Any] = {}
    if "inherit" in raw:
        parent_ref = raw.pop("inherit")
        if not isinstance(parent_ref, str):
            raise TypeError(f"inherit must be a string path, got {type(parent_ref).__name__}")
        parent_path = (cfg_path.parent / parent_ref).resolve()
        merged = load_config(parent_path)

    merged = _deep_merge(merged, raw)
    if overrides:
        merged = _deep_merge(merged, overrides)
    return merged


def _coerce_value(value: Any, expected_type: Any, path: str) -> Any:
    origin = get_origin(expected_type)
    args = get_args(expected_type)

    if origin is Union or (hasattr(expected_type, "__class__") and expected_type.__class__.__name__ == "UnionType"):
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        last_err: Exception | None = None
        for candidate in non_none:
            try:
                return _coerce_value(value, candidate, path)
            except (TypeError, ValueError) as exc:
                last_err = exc
        raise TypeError(
            f"Config field '{path}' has invalid value {value!r} for type {expected_type}: {last_err}"
        )

    if origin is Literal:
        if value not in args:
            raise TypeError(f"Config field '{path}' must be one of {args}, got {value!r}")
        return value

    if is_dataclass(expected_type):
        if not isinstance(value, Mapping):
            raise TypeError(f"Config field '{path}' must be a mapping, got {type(value).__name__}")
        return _from_dict(expected_type, value, prefix=path)

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"Config field '{path}' must be a sequence, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            elem_type = args[0]
            return tuple(_coerce_value(v, elem_type, f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise TypeError(f"Config field '{path}' expected {len(args)} elements, got {len(value)}")
        return tuple(_coerce_value(v, t, f"{path}[{i}]") for i, (v, t) in enumerate(zip(value, args)))

    if origin in (dict, Mapping):
        if not isinstance(value, Mapping):
            raise TypeError(f"Config field '{path}' must be a mapping, got {type(value).__name__}")
        key_type, val_type = args
        return {
            _coerce_value(k, key_type, f"{path}.{k}"): _coerce_value(v, val_type, f"{path}.{k}")
            for k, v in value.items()
        }

    if expected_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Config field '{path}' must be float, got {type(value).__name__}")
        return float(value)

    if expected_type is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Config field '{path}' must be int, got {type(value).__name__}")
        return int(value)

    if expected_type is bool:
        if not isinstance(value, bool):
            raise TypeError(f"Config field '{path}' must be bool, got {type(value).__name__}")
        return value

    if expected_type is str:
        if not isinstance(value, str):
            raise TypeError(f"Config field '{path}' must be str, got {type(value).__name__}")
        return value

    return value


def _from_dict(cls: type[T], data: Mapping[str, Any], prefix: str = "") -> T:
    if not isinstance(data, Mapping):
        raise TypeError(f"Config section '{prefix or cls.__name__}' must be a mapping")
    dc_fields = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data.keys()) - set(dc_fields.keys())
    if unknown:
        joined = ", ".join(sorted(f"{prefix}.{k}" if prefix else k for k in unknown))
        raise ValueError(f"Unknown config key(s): {joined}")

    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, f in dc_fields.items():
        if name in data:
            full_path = f"{prefix}.{name}" if prefix else name
            kwargs[name] = _coerce_value(data[name], hints[name], full_path)
        elif f.default is MISSING and f.default_factory is MISSING:
            full_path = f"{prefix}.{name}" if prefix else name
            raise ValueError(f"Missing required config field: '{full_path}'")
    return cls(**kwargs)


def build_env_config(cfg: Mapping[str, Any]) -> EnvConfig:
    """Build a strictly typed EnvConfig from a loaded YAML dict."""
    env_keys = ("aircraft", "ic", "observation", "reward", "termination", "noise", "command", "seed")
    subset = {k: cfg[k] for k in env_keys if k in cfg}
    return _from_dict(EnvConfig, subset)


def build_ddpg_config(cfg: Mapping[str, Any]) -> DDPGConfig:
    """Build a strictly typed DDPGConfig from a loaded YAML dict (root or `ddpg` sub-key)."""
    section = cfg.get("ddpg", cfg)
    return _from_dict(DDPGConfig, section, prefix="ddpg" if "ddpg" in cfg else "")


def build_network_config(cfg: Mapping[str, Any]) -> NetworkConfig:
    """Build a strictly typed NetworkConfig from a loaded YAML dict."""
    section = cfg.get("network", cfg)
    return _from_dict(NetworkConfig, section, prefix="network" if "network" in cfg else "")


def build_noise_config(cfg: Mapping[str, Any]) -> NoiseConfig:
    """Build a strictly typed NoiseConfig from a loaded YAML dict."""
    section = cfg.get("noise", cfg)
    return _from_dict(NoiseConfig, section, prefix="noise" if "noise" in cfg else "")


__all__ = [
    "AircraftConfig",
    "CommandConfig",
    "DDPGConfig",
    "EnvConfig",
    "InitialConditionConfig",
    "NetworkConfig",
    "NoiseConfig",
    "ObservationConfig",
    "RewardChannelConfig",
    "RewardConfig",
    "TerminationConfig",
    "build_ddpg_config",
    "build_env_config",
    "build_network_config",
    "build_noise_config",
    "load_config",
]
