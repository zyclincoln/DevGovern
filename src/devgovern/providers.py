"""Pluggable stateless LLM providers for isolated blind review & PM pre-flight.

Supports cross-machine portability:
- `http_openai`: Standard OpenAI-compatible `/chat/completions` (e.g. local gateway 127.0.0.1:15721)
- `http_anthropic`: Standard Anthropic-compatible `/messages`
- `cli`: External stateless CLI command (e.g. `claude -p --no-session-persistence --tools ""`)
- `auto`: Probes configured providers in order and picks the first reachable/available one.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderResult:
    provider_name: str
    provider_type: str
    model: str
    text: str


class ProviderError(RuntimeError):
    """Raised when no configured provider can fulfill a stateless call."""


def _is_cli_available(command: str) -> bool:
    try:
        parts = shlex.split(command)
    except ValueError:
        return False
    if not parts:
        return False
    return shutil.which(parts[0]) is not None


def _is_http_reachable(base_url: str, timeout: float = 2.0) -> bool:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except urllib.error.HTTPError as exc:
        # 401/403/404 still means the HTTP server is up and listening
        return 400 <= exc.code < 500
    except Exception:
        return False


def _resolve_api_key(spec: dict[str, Any]) -> str:
    env_name = str(spec.get("api_key_env") or "")
    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    # Never read inline secrets from repo config files; use api_key_env or fallback_api_key.
    return str(spec.get("fallback_api_key") or "")


def _call_http_openai(spec: dict[str, Any], system_prompt: str, user_prompt: str) -> ProviderResult:
    base_url = str(spec.get("base_url") or "").rstrip("/")
    model = str(spec.get("model") or "")
    timeout = int(spec.get("timeout_sec") or 120)
    api_key = _resolve_api_key(spec)

    if not base_url or not model:
        raise ProviderError(f"Provider '{spec.get('name')}' requires base_url and model.")

    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise ProviderError(f"http_openai '{spec.get('name')}' failed: {exc}") from exc

    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"Unexpected OpenAI response format: {body}") from exc

    return ProviderResult(
        provider_name=str(spec.get("name") or "http_openai"),
        provider_type="http_openai",
        model=model,
        text=str(text or ""),
    )


def _call_http_anthropic(spec: dict[str, Any], system_prompt: str, user_prompt: str) -> ProviderResult:
    base_url = str(spec.get("base_url") or "").rstrip("/")
    model = str(spec.get("model") or "")
    timeout = int(spec.get("timeout_sec") or 120)
    api_key = _resolve_api_key(spec)

    if not base_url or not model:
        raise ProviderError(f"Provider '{spec.get('name')}' requires base_url and model.")

    url = f"{base_url}/messages"
    payload = {
        "model": model,
        "max_tokens": int(spec.get("max_tokens") or 4096),
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if api_key:
        headers["x-api-key"] = api_key

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise ProviderError(f"http_anthropic '{spec.get('name')}' failed: {exc}") from exc

    blocks = body.get("content") or []
    texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
    if not texts:
        raise ProviderError(f"Unexpected Anthropic response format: {body}")

    return ProviderResult(
        provider_name=str(spec.get("name") or "http_anthropic"),
        provider_type="http_anthropic",
        model=model,
        text="\n".join(texts),
    )


_SAFE_CLI_ENV_KEYS = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "DEVGOVERN_API_KEY",
)


def _build_sanitized_cli_env(iso_dir: str | None = None) -> dict[str, str]:
    """Build a minimal environment for CLI providers, stripping host session & profile vars.

    When `iso_dir` is provided, explicitly points HOME/USERPROFILE/XDG_* to `iso_dir`
    so child processes cannot fall back to the host user's home directory config/session state.
    """
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        if k.upper() in _SAFE_CLI_ENV_KEYS:
            clean[k] = v
    if iso_dir is not None:
        clean["HOME"] = iso_dir
        clean["USERPROFILE"] = iso_dir
        clean["XDG_CONFIG_HOME"] = iso_dir
        clean["XDG_CACHE_HOME"] = iso_dir
    return clean


_CLAUDE_FORBIDDEN_SESSION_FLAGS = (
    "--resume",
    "-r",
    "--continue",
    "-c",
    "--session-id",
)


def _verify_cli_isolation(spec: dict[str, Any], parts: list[str]) -> None:
    """Enforce INV-004 isolation guardrails for CLI providers."""
    exe_name = os.path.basename(parts[0]).lower()
    for ext in (".exe", ".cmd", ".bat", ".ps1"):
        if exe_name.endswith(ext):
            exe_name = exe_name[: -len(ext)]
            break

    args = parts[1:]
    if exe_name == "claude":
        for a in args:
            if a in _CLAUDE_FORBIDDEN_SESSION_FLAGS or any(
                a.startswith(f"{flag}=") for flag in ("--resume", "--session-id")
            ):
                raise ProviderError(
                    f"CLI provider '{spec.get('name')}' uses forbidden session-resume flag '{a}' "
                    "which violates INV-004 stateless isolation."
                )

        has_no_persist = "--no-session-persistence" in args
        has_empty_tools = False
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("--tools="):
                val = a[len("--tools="):]
                if val != "":
                    raise ProviderError(
                        f"CLI provider '{spec.get('name')}' uses 'claude' with non-empty "
                        f"'--tools' value ({val!r}); INV-004 requires '--tools \"\"'."
                    )
                has_empty_tools = True
            elif a == "--tools":
                if i + 1 >= len(args) or args[i + 1] != "":
                    val = args[i + 1] if i + 1 < len(args) else "<missing>"
                    raise ProviderError(
                        f"CLI provider '{spec.get('name')}' uses 'claude' with non-empty "
                        f"'--tools' value ({val!r}); INV-004 requires '--tools \"\"'."
                    )
                has_empty_tools = True
                i += 1
            i += 1

        if not (has_no_persist and has_empty_tools):
            raise ProviderError(
                f"CLI provider '{spec.get('name')}' uses 'claude' without required INV-004 "
                "isolation flags ('--no-session-persistence' and '--tools \"\"')."
            )
    else:
        raise ProviderError(
            f"CLI provider '{spec.get('name')}' ('{parts[0]}') is not an audited stateless CLI "
            "adapter; only explicitly audited stateless CLI adapters (currently: claude) are "
            "permitted under INV-004."
        )


def _call_cli(spec: dict[str, Any], system_prompt: str, user_prompt: str) -> ProviderResult:
    command = str(spec.get("command") or "").strip()
    timeout = int(spec.get("timeout_sec") or 120)
    if not command:
        raise ProviderError(f"CLI provider '{spec.get('name')}' has empty command.")

    try:
        parts = shlex.split(command)
    except ValueError as exc:
        raise ProviderError(f"CLI provider '{spec.get('name')}' has invalid command syntax: {exc}") from exc
    if not parts or shutil.which(parts[0]) is None:
        raise ProviderError(f"CLI executable '{parts[0] if parts else ''}' not found in PATH.")

    _verify_cli_isolation(spec, parts)

    combined_prompt = (
        "=== SYSTEM INSTRUCTIONS ===\n"
        f"{system_prompt}\n\n"
        "=== TASK INPUT ===\n"
        f"{user_prompt}\n"
    )
    # Run CLI provider inside an isolated empty temporary directory with a sanitized
    # environment (no host session env vars, no repo CWD) to enforce INV-004.
    with tempfile.TemporaryDirectory(prefix="devgovern_isolated_") as iso_dir:
        try:
            proc = subprocess.run(
                parts,
                cwd=iso_dir,
                env=_build_sanitized_cli_env(iso_dir),
                input=combined_prompt.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderError(
                f"CLI provider '{spec.get('name')}' timed out after {timeout}s."
            ) from exc
        except OSError as exc:
            raise ProviderError(
                f"CLI provider '{spec.get('name')}' failed to launch: {exc}"
            ) from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ProviderError(
            f"CLI provider '{spec.get('name')}' exited with {proc.returncode}: {err[:400]}"
        )

    return ProviderResult(
        provider_name=str(spec.get("name") or "cli"),
        provider_type="cli",
        model=str(spec.get("model") or parts[0]),
        text=proc.stdout.decode("utf-8", errors="replace"),
    )


def select_candidates(review_cfg: dict[str, Any], preferred: str | None = None) -> list[dict[str, Any]]:
    providers: list[dict[str, Any]] = list(review_cfg.get("providers") or [])
    choice = preferred or str(review_cfg.get("provider") or "auto")
    if choice != "auto":
        matched = [p for p in providers if p.get("name") == choice]
        if not matched:
            raise ProviderError(f"Configured provider '{choice}' not found in review.providers.")
        return matched
    return providers


def call_stateless_llm(
    review_cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    preferred_provider: str | None = None,
) -> ProviderResult:
    """Invoke the first available stateless provider. Fail-Closed if none work."""
    candidates = select_candidates(review_cfg, preferred=preferred_provider)
    errors: list[str] = []

    for spec in candidates:
        ptype = str(spec.get("type") or "")
        name = str(spec.get("name") or ptype)
        try:
            if ptype == "http_openai":
                return _call_http_openai(spec, system_prompt, user_prompt)
            elif ptype == "http_anthropic":
                return _call_http_anthropic(spec, system_prompt, user_prompt)
            elif ptype == "cli":
                cmd = str(spec.get("command") or "")
                if not _is_cli_available(cmd):
                    errors.append(f"{name}: CLI executable not found ({cmd.split()[0] if cmd else ''})")
                    continue
                return _call_cli(spec, system_prompt, user_prompt)
            else:
                errors.append(f"{name}: unsupported provider type '{ptype}'")
        except ProviderError as exc:
            errors.append(f"{name}: {exc}")

    detail = "; ".join(errors) if errors else "no providers configured"
    raise ProviderError(f"All stateless LLM providers failed: {detail}")
