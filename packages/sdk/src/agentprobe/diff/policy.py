"""Configurable behavior diff policies loadable from presets, JSON, TOML, or YAML."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentprobe.cassette.fingerprint import DEFAULT_IGNORE_KEYS


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Dependency-free parser supporting common flat/list YAML policy files."""
    data: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("- "):
            if current_list_key is not None and isinstance(data.get(current_list_key), list):
                data[current_list_key].append(_parse_scalar(stripped[2:]))
            continue
        if ":" in stripped:
            key, val_part = stripped.split(":", 1)
            key = key.strip()
            val_part = val_part.strip()
            if not val_part:
                data[key] = []
                current_list_key = key
            elif val_part.startswith("[") and val_part.endswith("]"):
                inner = val_part[1:-1].strip()
                data[key] = (
                    [_parse_scalar(part) for part in inner.split(",") if part.strip()]
                    if inner
                    else []
                )
                current_list_key = None
            else:
                data[key] = _parse_scalar(val_part)
                current_list_key = None
    return data


def _parse_simple_toml(text: str) -> dict[str, Any]:
    """Fallback dependency-free TOML parser for Python 3.10 where stdlib tomllib is absent."""
    try:
        import tomllib

        return dict(tomllib.loads(text))
    except ModuleNotFoundError:
        pass

    data: dict[str, Any] = {}
    target: dict[str, Any] = data
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].split("#", 1)[0].strip()
        idx += 1
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section == "policy" or section == "diff":
                target = data
            else:
                sub = data.setdefault(section, {})
                if isinstance(sub, dict):
                    target = sub
            continue
        if "=" in line:
            key, val_part = line.split("=", 1)
            key = key.strip()
            val_part = val_part.strip()
            while val_part.startswith("[") and not val_part.endswith("]") and idx < len(lines):
                val_part += " " + lines[idx].split("#", 1)[0].strip()
                idx += 1
            if val_part.startswith("[") and val_part.endswith("]"):
                inner = val_part[1:-1].strip()
                target[key] = (
                    [_parse_scalar(p) for p in inner.split(",") if p.strip()] if inner else []
                )
            else:
                target[key] = _parse_scalar(val_part)
    return data


def parse_ordering_constraint(spec: str) -> tuple[str, str]:
    """Parse an ordering constraint like 'get_order_status before send_email'."""
    match = re.match(r"^\s*([a-zA-Z0-9_.\-]+)\s+(?:before|->)\s+([a-zA-Z0-9_.\-]+)\s*$", spec)
    if not match:
        raise ValueError(
            f"Invalid ordering constraint {spec!r}. Expected format: '<tool_a> before <tool_b>'."
        )
    return match.group(1), match.group(2)


@dataclass
class DiffPolicy:
    """Declarative policy governing what behavioral or metric shifts constitute a regression."""

    name: str = "default"
    ignore_keys: list[str] = field(default_factory=lambda: sorted(DEFAULT_IGNORE_KEYS))
    regex_masks: list[tuple[str, str]] = field(default_factory=list)
    latency_tolerance_pct: float = 25.0
    token_tolerance_pct: float = 15.0
    cost_tolerance_pct: float = 15.0
    allowed_new_tools: list[str] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    ordering_constraints: list[str] = field(default_factory=list)
    output_change_is_regression: bool = True
    similarity_threshold: float = 0.80
    fail_on_tool_args_change: bool = True
    fail_on_tool_result_change: bool = False
    fail_on_new_error: bool = True
    fail_on_reorder: bool = False

    @classmethod
    def strict(cls) -> DiffPolicy:
        """Zero-tolerance policy treating any structural, argument, or output drift as regression."""
        return cls(
            name="strict",
            latency_tolerance_pct=10.0,
            token_tolerance_pct=5.0,
            cost_tolerance_pct=5.0,
            output_change_is_regression=True,
            similarity_threshold=0.95,
            fail_on_tool_args_change=True,
            fail_on_tool_result_change=True,
            fail_on_new_error=True,
            fail_on_reorder=True,
        )

    @classmethod
    def default(cls) -> DiffPolicy:
        """Balanced policy permitting small metric noise while catching errors, arg drift, and safety violations."""
        return cls(name="default")

    @classmethod
    def lenient(cls) -> DiffPolicy:
        """Permissive policy tolerating larger metric variance and moderate lexical paraphrasing."""
        return cls(
            name="lenient",
            latency_tolerance_pct=100.0,
            token_tolerance_pct=50.0,
            cost_tolerance_pct=50.0,
            output_change_is_regression=False,
            similarity_threshold=0.50,
            fail_on_tool_args_change=False,
            fail_on_tool_result_change=False,
            fail_on_new_error=True,
            fail_on_reorder=False,
        )

    @classmethod
    def from_name(cls, name: str) -> DiffPolicy:
        """Resolve a named built-in policy preset ('strict', 'default', 'lenient')."""
        clean = name.strip().lower()
        if clean == "strict":
            return cls.strict()
        if clean == "default":
            return cls.default()
        if clean == "lenient":
            return cls.lenient()
        raise ValueError(f"Unknown DiffPolicy preset {name!r}. Expected strict|default|lenient.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiffPolicy:
        """Construct a DiffPolicy from a dictionary mapping."""
        base_name = str(data.get("name", "custom")).strip().lower()
        base = (
            cls.from_name(base_name)
            if base_name in ("strict", "default", "lenient")
            else cls(name=str(data.get("name", "custom")))
        )
        valid_fields = {
            "name",
            "ignore_keys",
            "regex_masks",
            "latency_tolerance_pct",
            "token_tolerance_pct",
            "cost_tolerance_pct",
            "allowed_new_tools",
            "forbidden_tools",
            "ordering_constraints",
            "output_change_is_regression",
            "similarity_threshold",
            "fail_on_tool_args_change",
            "fail_on_tool_result_change",
            "fail_on_new_error",
            "fail_on_reorder",
        }
        kwargs: dict[str, Any] = asdict(base)
        for k, v in data.items():
            if k in valid_fields and v is not None:
                if k == "regex_masks":
                    kwargs[k] = [(str(pair[0]), str(pair[1])) for pair in v]
                else:
                    kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str | Path) -> DiffPolicy:
        """Load a DiffPolicy from a .json, .toml, or .yaml/.yml configuration file."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"DiffPolicy file not found: {file_path}")
        raw = file_path.read_text(encoding="utf-8")
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            parsed = json.loads(raw)
        elif suffix == ".toml":
            parsed = _parse_simple_toml(raw)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore[import-untyped]

                parsed = yaml.safe_load(raw) or {}
            except ImportError:
                parsed = _parse_simple_yaml(raw)
        else:
            raise ValueError(
                f"Unsupported policy file extension {suffix!r} (expected json/toml/yaml)."
            )
        if not isinstance(parsed, dict):
            raise ValueError(f"Policy file {file_path} must decode to a key-value mapping.")
        return cls.from_dict(parsed)

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy to plain JSON-compatible dictionary."""
        return asdict(self)


def resolve_policy(policy: DiffPolicy | str | dict[str, Any] | None) -> DiffPolicy:
    """Resolve a DiffPolicy from preset name, file path, dict, instance, or None."""
    if policy is None:
        return DiffPolicy.default()
    if isinstance(policy, DiffPolicy):
        return policy
    if isinstance(policy, dict):
        return DiffPolicy.from_dict(policy)
    if isinstance(policy, str):
        stripped = policy.strip()
        if stripped.lower() in ("strict", "default", "lenient"):
            return DiffPolicy.from_name(stripped)
        p = Path(stripped)
        if p.exists():
            return DiffPolicy.from_file(p)
        raise ValueError(
            f"Unknown diff policy {policy!r}: neither a built-in preset nor an existing file."
        )
    raise TypeError(f"Unsupported policy type: {type(policy).__name__}")
