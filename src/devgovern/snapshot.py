"""Deterministic workspace snapshot hashing and diff extraction.

Guarantees INV-003 (Fail-Closed):
- Fails explicitly if the directory is not a valid Git repository or git errors.
- Always anchors to the Git worktree top-level root so subdirectories cannot
  silently omit sibling workspace changes.
- Uses strict path decoding (Fail-Closed on undecodable paths).
- Hashes HEAD + index + exact raw bytes + file mode bits of every tracked and
  untracked non-ignored file (handling unborn repos and symlinks without
  following symlinks outside the repository).
- Tracks whether rendered diff text was truncated so callers can fail closed.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GOVERN_RUNTIME_PREFIXES = (
    ".govern/evidence/",
    ".govern/reviews/",
    ".govern/briefs/",
)

GOVERN_CONFIG_FILES = (
    ".govern.json",
    ".govern.yaml",
    ".govern.yml",
    ".govern/ledger.json",
    ".govern/ledger.yaml",
    ".govern/ledger.yml",
)


class SnapshotError(RuntimeError):
    """Raised when workspace snapshot cannot be deterministically computed."""


@dataclass(frozen=True)
class Snapshot:
    head: str
    diff_hash: str
    tracked_files: list[str]
    untracked_files: list[str]
    diff_text: str
    diff_truncated: bool = False
    truncated_files: list[str] = field(default_factory=list)

    def to_meta(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "diff_hash": self.diff_hash,
            "tracked_files": self.tracked_files,
            "untracked_files": self.untracked_files,
            "diff_truncated": self.diff_truncated,
            "truncated_files": self.truncated_files,
        }


def _run_git(root: Path, args: list[str]) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise SnapshotError(f"Failed to execute git: {exc}") from exc


def _resolve_git_toplevel(root: Path) -> Path:
    res = _run_git(root, ["rev-parse", "--show-toplevel"])
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise SnapshotError(f"Not a valid Git work tree ({root}): {err}")
    raw = res.stdout.strip()
    try:
        top = Path(raw.decode("utf-8")).resolve()
    except UnicodeDecodeError as exc:
        raise SnapshotError(f"Git toplevel path is not valid UTF-8: {exc}") from exc
    if top != root.resolve():
        raise SnapshotError(
            f"Snapshot root ({root.resolve()}) must match Git worktree root ({top}) "
            "to guarantee whole-workspace coverage (INV-003)."
        )
    return top


def _is_runtime_artifact(rel_path: str) -> bool:
    # Git always emits forward slashes as directory separators even on Windows;
    # do not rewrite literal backslashes on POSIX.
    return any(rel_path.startswith(p) for p in GOVERN_RUNTIME_PREFIXES)


def _get_head(root: Path) -> str:
    res = _run_git(root, ["rev-parse", "--verify", "-q", "HEAD"])
    if res.returncode == 0:
        return res.stdout.decode("utf-8", errors="strict").strip()
    sym = _run_git(root, ["symbolic-ref", "-q", "HEAD"])
    if sym.returncode == 0:
        return "UNBORN"
    err = res.stderr.decode("utf-8", errors="replace").strip()
    raise SnapshotError(f"Failed to resolve HEAD: {err}")


def _git_z_paths(root: Path, args: list[str], exclude_runtime: bool = False) -> list[str]:
    res = _run_git(root, args)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise SnapshotError(f"git {' '.join(args)} failed: {err}")
    paths: list[str] = []
    for raw_entry in res.stdout.split(b"\0"):
        if not raw_entry:
            continue
        try:
            rel = raw_entry.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise SnapshotError(
                f"Undecodable non-UTF-8 path in git output: {raw_entry!r}"
            ) from exc
        if exclude_runtime and _is_runtime_artifact(rel):
            continue
        paths.append(rel)
    return sorted(paths)


def _hash_fs_entry(hasher: "hashlib._Hash", root: Path, rel: str) -> None:
    full = root / rel
    hasher.update(f"PATH:{rel}\0".encode("utf-8"))
    try:
        st = os.lstat(full)
    except (FileNotFoundError, NotADirectoryError):
        hasher.update(b"DELETED\n")
        return
    except OSError as exc:
        raise SnapshotError(f"Failed to stat {rel}: {exc}") from exc

    mode = st.st_mode
    hasher.update(f"MODE:{stat.S_IFMT(mode):o}:{stat.S_IMODE(mode):o}\0".encode("ascii"))

    if stat.S_ISLNK(mode):
        target = os.readlink(full)
        hasher.update(b"SYMLINK:")
        hasher.update(target.encode("utf-8", errors="surrogateescape"))
    elif stat.S_ISREG(mode):
        data = full.read_bytes()
        hasher.update(b"FILE:")
        hasher.update(hashlib.sha256(data).hexdigest().encode("ascii"))
        hasher.update(f":{len(data)}".encode("ascii"))
    elif stat.S_ISDIR(mode):
        if (full / ".git").exists():
            sub_snap = compute_snapshot(full, include_diff_text=False)
            hasher.update(b"SUBMODULE:")
            hasher.update(sub_snap.diff_hash.encode("ascii"))
        else:
            hasher.update(b"DIR_ENTRIES:[\n")
            try:
                names = sorted(os.listdir(full))
            except OSError as exc:
                raise SnapshotError(f"Failed to list directory {rel}: {exc}") from exc
            prefix = rel.rstrip("/")
            for name in names:
                child_rel = f"{prefix}/{name}" if prefix else name
                _hash_fs_entry(hasher, root, child_rel)
            hasher.update(b"]")
    else:
        hasher.update(b"OTHER")
    hasher.update(b"\n")


def _git_numstat_binary_paths(root: Path, args: list[str]) -> list[str]:
    """Return locale-independent binary file paths from `git diff ... --numstat -z`."""
    res = _run_git(root, args)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise SnapshotError(f"git {' '.join(args)} failed: {err}")
    tokens = res.stdout.split(b"\0")
    binary_paths: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok:
            i += 1
            continue
        parts = tok.split(b"\t", 2)
        if len(parts) == 3:
            is_binary = parts[0] == b"-" and parts[1] == b"-"
            if parts[2] == b"":
                # Rename/copy entry: <add>\t<del>\t\0<old_path>\0<new_path>\0
                raw_path = tokens[i + 2] if i + 2 < len(tokens) and tokens[i + 2] else (
                    tokens[i + 1] if i + 1 < len(tokens) else b""
                )
                i += 3
            else:
                raw_path = parts[2]
                i += 1
            if is_binary and raw_path:
                try:
                    rel = raw_path.decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise SnapshotError(
                        f"Undecodable non-UTF-8 path in git numstat output: {raw_path!r}"
                    ) from exc
                if rel not in seen:
                    seen.add(rel)
                    binary_paths.append(rel)
        else:
            i += 1
    return binary_paths


def _annotate_tracked_binaries(
    root: Path, diff_text: str, binary_paths: list[str]
) -> tuple[str, list[str]]:
    if not binary_paths:
        return diff_text, []
    summary_lines = ["=== BINARY FILES SUMMARY (UNREVIEWABLE CONTENT) ==="]
    for rel in binary_paths:
        full = root / rel
        if full.is_file() and not full.is_symlink():
            data = full.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            summary_lines.append(f"binary file: {rel} ({len(data)} bytes, sha256={sha})")
        else:
            summary_lines.append(f"binary file: {rel} (deleted or non-regular)")
    return diff_text + "\n" + "\n".join(summary_lines) + "\n", binary_paths


def _get_tracked_diff_text(
    root: Path, head: str, changed_tracked: list[str] | None = None
) -> tuple[str, list[str]]:
    r_cached = _run_git(root, ["diff", "--cached"])
    if r_cached.returncode != 0:
        raise SnapshotError(
            f"git diff --cached failed: {r_cached.stderr.decode('utf-8', errors='replace')}"
        )
    r_unstaged = _run_git(root, ["diff"])
    if r_unstaged.returncode != 0:
        raise SnapshotError(
            f"git diff failed: {r_unstaged.stderr.decode('utf-8', errors='replace')}"
        )

    non_utf8 = False
    try:
        cached_text = r_cached.stdout.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        cached_text = r_cached.stdout.decode("utf-8", errors="replace")
        non_utf8 = True
    try:
        unstaged_text = r_unstaged.stdout.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        unstaged_text = r_unstaged.stdout.decode("utf-8", errors="replace")
        non_utf8 = True

    cached_bins = _git_numstat_binary_paths(root, ["diff", "--cached", "--numstat", "-z"])
    unstaged_bins = _git_numstat_binary_paths(root, ["diff", "--numstat", "-z"])
    binary_paths = sorted(set(cached_bins) | set(unstaged_bins))

    dir_paths: list[str] = []
    for rel in changed_tracked or []:
        try:
            st = os.lstat(root / rel)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            dir_paths.append(rel)

    parts: list[str] = []
    if head == "UNBORN":
        if cached_text.strip():
            parts.append("=== STAGED DIFF ===\n" + cached_text)
        if unstaged_text.strip():
            parts.append("=== UNSTAGED DIFF ===\n" + unstaged_text)
    else:
        if cached_text.strip() and unstaged_text.strip():
            parts.append("=== STAGED DIFF ===\n" + cached_text)
            parts.append("=== UNSTAGED DIFF ===\n" + unstaged_text)
        elif cached_text.strip():
            parts.append("=== STAGED DIFF ===\n" + cached_text)
        elif unstaged_text.strip():
            parts.append("=== UNSTAGED DIFF ===\n" + unstaged_text)

    combined = "\n".join(parts)
    if combined.strip() or binary_paths:
        combined, _ = _annotate_tracked_binaries(root, combined, binary_paths)

    unreviewable: list[str] = list(binary_paths)
    if non_utf8:
        unreviewable.append("<non-utf8-tracked-diff>")
    for dpath in dir_paths:
        if dpath not in unreviewable:
            unreviewable.append(dpath)

    return combined, unreviewable


def _render_untracked_diff(
    root: Path, rel_path: str, max_bytes: int = 128_000
) -> tuple[str, bool]:
    full = root / rel_path
    if full.is_symlink():
        target = os.readlink(full)
        return (
            f"diff --git a/{rel_path} b/{rel_path}\n"
            f"new symlink -> {target}\n",
            False,
        )
    if full.is_dir():
        return (
            f"diff --git a/{rel_path} b/{rel_path}\n"
            "untracked directory or nested repository (unreviewable content)\n",
            True,
        )
    if not full.is_file():
        return "", False
    data = full.read_bytes()
    if b"\x00" in data:
        sha = hashlib.sha256(data).hexdigest()
        return (
            f"diff --git a/{rel_path} b/{rel_path}\n"
            f"new binary file ({len(data)} bytes, sha256={sha})\n",
            True,
        )
    truncated = len(data) > max_bytes
    try:
        text = data[:max_bytes].decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        text = data[:max_bytes].decode("utf-8", errors="replace")
        truncated = True
    lines = text.splitlines()
    body = "\n".join(f"+{line}" for line in lines)
    suffix = "\n+... [truncated]" if truncated else ""
    rendered = (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"new file\n"
        f"--- /dev/null\n"
        f"+++ b/{rel_path}\n"
        f"{body}{suffix}\n"
    )
    return rendered, truncated


def _git_hidden_worktree_paths(root: Path) -> list[str]:
    """Return tracked paths marked assume-unchanged (lowercase tag, e.g. 'h') or skip-worktree ('S')."""
    res = _run_git(root, ["ls-files", "-v", "-z"])
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise SnapshotError(f"git ls-files -v -z failed: {err}")
    hidden: list[str] = []
    for raw_entry in res.stdout.split(b"\0"):
        if not raw_entry or len(raw_entry) < 3 or raw_entry[1:2] != b" ":
            continue
        tag = raw_entry[0:1].decode("ascii", errors="replace")
        if tag.islower() or tag == "S":
            raw_path = raw_entry[2:]
            try:
                rel = raw_path.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise SnapshotError(
                    f"Undecodable non-UTF-8 path in git ls-files -v output: {raw_path!r}"
                ) from exc
            hidden.append(rel)
    return sorted(set(hidden))


def compute_snapshot(
    root: Path,
    include_diff_text: bool = False,
    max_file_bytes: int = 128_000,
) -> Snapshot:
    """Compute a deterministic Fail-Closed hash over HEAD + exact workspace bytes & modes."""
    top = _resolve_git_toplevel(root)
    head = _get_head(top)

    all_tracked = _git_z_paths(top, ["ls-files", "-z"])
    untracked_files = _git_z_paths(
        top, ["ls-files", "--others", "--exclude-standard", "-z"], exclude_runtime=True
    )

    staged = set(_git_z_paths(top, ["diff", "--cached", "--name-only", "-z"]))
    unstaged = set(_git_z_paths(top, ["diff", "--name-only", "-z"]))
    changed_tracked = sorted(staged | unstaged)

    index_res = _run_git(top, ["ls-files", "--stage", "-z"])
    if index_res.returncode != 0:
        raise SnapshotError(
            f"git ls-files --stage failed: {index_res.stderr.decode('utf-8', errors='replace')}"
        )
    flags_res = _run_git(top, ["ls-files", "-v", "-z"])
    if flags_res.returncode != 0:
        raise SnapshotError(
            f"git ls-files -v -z failed: {flags_res.stderr.decode('utf-8', errors='replace')}"
        )
    status_res = _run_git(top, ["status", "--porcelain=v1", "-z", "--untracked-files=no"])
    if status_res.returncode != 0:
        raise SnapshotError(
            f"git status --porcelain=v1 -z failed: {status_res.stderr.decode('utf-8', errors='replace')}"
        )

    hasher = hashlib.sha256()
    hasher.update(f"HEAD:{head}\n".encode("utf-8"))
    hasher.update(b"INDEX:\n")
    hasher.update(hashlib.sha256(index_res.stdout).hexdigest().encode("ascii"))
    hasher.update(b"\nINDEX_FLAGS:\n")
    hasher.update(hashlib.sha256(flags_res.stdout).hexdigest().encode("ascii"))
    hasher.update(b"\nSTATUS_PORCELAIN:\n")
    hasher.update(hashlib.sha256(status_res.stdout).hexdigest().encode("ascii"))
    hasher.update(b"\nTRACKED_BYTES:\n")
    for rel in all_tracked:
        _hash_fs_entry(hasher, top, rel)
    hasher.update(b"UNTRACKED_BYTES:\n")
    for rel in untracked_files:
        _hash_fs_entry(hasher, top, rel)
    hasher.update(b"GOVERN_CONFIG:\n")
    for rel in GOVERN_CONFIG_FILES:
        cfg_path = top / rel
        if os.path.lexists(cfg_path):
            _hash_fs_entry(hasher, top, rel)
            if cfg_path.is_symlink():
                try:
                    resolved = cfg_path.resolve(strict=True)
                except OSError:
                    resolved = None
                if resolved is not None and resolved.is_file():
                    try:
                        target_data = resolved.read_bytes()
                    except OSError as exc:
                        raise SnapshotError(
                            f"Failed to read symlink target for {rel}: {exc}"
                        ) from exc
                    hasher.update(f"SYMLINK_TARGET_FILE:{rel}\0".encode("utf-8"))
                    hasher.update(hashlib.sha256(target_data).hexdigest().encode("ascii"))
                    hasher.update(f":{len(target_data)}\n".encode("ascii"))
                else:
                    hasher.update(f"SYMLINK_TARGET_MISSING:{rel}\n".encode("utf-8"))

    diff_hash = hasher.hexdigest()

    diff_text = ""
    diff_truncated = False
    truncated_files: list[str] = []
    if include_diff_text:
        parts = []
        td, tracked_binaries = _get_tracked_diff_text(top, head, changed_tracked)
        if td.strip():
            parts.append(td)
        if tracked_binaries:
            diff_truncated = True
            for bpath in tracked_binaries:
                if bpath not in truncated_files:
                    truncated_files.append(bpath)
        hidden_paths = _git_hidden_worktree_paths(top)
        if hidden_paths:
            diff_truncated = True
            for hpath in hidden_paths:
                if hpath not in truncated_files:
                    truncated_files.append(hpath)
        for rel in untracked_files:
            rendered, was_trunc = _render_untracked_diff(top, rel, max_bytes=max_file_bytes)
            if rendered:
                parts.append(rendered)
            if was_trunc:
                diff_truncated = True
                if rel not in truncated_files:
                    truncated_files.append(rel)
        # Redact inline secrets (e.g. api_key) if rendering ignored governance config files
        tracked_set = set(all_tracked)
        untracked_set = set(untracked_files)
        for rel in GOVERN_CONFIG_FILES:
            if rel in tracked_set or rel in untracked_set:
                continue
            cfg_path = top / rel
            if os.path.lexists(cfg_path):
                rendered, was_trunc = _render_untracked_diff(top, rel, max_bytes=max_file_bytes)
                if rendered:
                    import re as _re
                    rendered = _re.sub(
                        r'("api_key"\s*:\s*)"[^"]*"',
                        r'\1"[REDACTED]"',
                        rendered,
                    )
                    rendered = _re.sub(
                        r'(api_key\s*:\s*)[^\s\n]+',
                        r'\1[REDACTED]',
                        rendered,
                    )
                    parts.append(rendered)
                if was_trunc:
                    diff_truncated = True
                    if rel not in truncated_files:
                        truncated_files.append(rel)
        diff_text = "\n".join(parts)

    return Snapshot(
        head=head,
        diff_hash=diff_hash,
        tracked_files=changed_tracked,
        untracked_files=untracked_files,
        diff_text=diff_text,
        diff_truncated=diff_truncated,
        truncated_files=truncated_files,
    )
