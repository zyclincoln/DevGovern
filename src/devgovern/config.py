"""Structured config & data file loader/saver (JSON native + optional PyYAML)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml as _yaml  # type: ignore
except ImportError:
    _yaml = None

DEFAULT_CONFIG: dict[str, Any] = {
    "project": "unknown",
    "verify": {
        "commands": [],
    },
    "review": {
        "provider": "auto",
        "providers": [
            {
                "name": "local_gateway",
                "type": "http_openai",
                "base_url": "http://127.0.0.1:15721/v1",
                "model": "gpt-6.3-astra",
                "api_key_env": "DEVGOVERN_API_KEY",
                "fallback_api_key": "local",
                "timeout_sec": 120,
            },
            {
                "name": "claude_cli",
                "type": "cli",
                "command": 'claude -p --no-session-persistence --tools "" --output-format text',
                "timeout_sec": 120,
            },
        ],
    },
    "policy": {
        "require_verify": True,
        "require_review": True,
        "block_on_unexpected_severity": ["blocker", "high"],
        "block_on_could_not_verify": False,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_structured(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        if _yaml is None:
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Cannot parse YAML file {path}: PyYAML is not installed. "
                    "Install PyYAML (`pip install pyyaml`) or use JSON (.json)."
                ) from exc
        data = _yaml.safe_load(text)
        return {} if data is None else data
    return json.loads(text)


def save_structured(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml") and _yaml is not None:
        text = _yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (
            (candidate / ".govern.json").exists()
            or (candidate / ".govern.yaml").exists()
            or (candidate / ".govern.yml").exists()
            or (candidate / ".git").exists()
        ):
            return candidate
    return cur


def govern_dir(root: Path) -> Path:
    return root / ".govern"


def find_config_path(root: Path) -> Path | None:
    for name in (".govern.json", ".govern.yaml", ".govern.yml"):
        p = root / name
        if p.exists():
            return p
    return None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(root: Path) -> dict[str, Any]:
    cfg_path = find_config_path(root)
    if cfg_path is None:
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        cfg["project"] = root.name
        return cfg
    raw = load_structured(cfg_path)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {cfg_path} must contain a mapping/object.")
    return _deep_merge(DEFAULT_CONFIG, raw)
