"""Ledger management: Intent, Invariants, Assumptions (with cascading invalidation), Observations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from devgovern.config import govern_dir, load_structured, save_structured, utc_now


def ledger_path(root: Path) -> Path:
    gdir = govern_dir(root)
    for name in ("ledger.json", "ledger.yaml", "ledger.yml"):
        p = gdir / name
        if p.exists():
            return p
    return gdir / "ledger.json"


def empty_ledger(project: str) -> dict[str, Any]:
    return {
        "version": 1,
        "project": project,
        "intent": {
            "id": "INT-001",
            "summary": "",
            "non_goals": [],
            "updated_at": utc_now(),
        },
        "invariants": [],
        "assumptions": [],
        "observations": [],
    }


def load_ledger(root: Path) -> dict[str, Any]:
    p = ledger_path(root)
    if not p.exists():
        return empty_ledger(root.name)
    data = load_structured(p)
    if not isinstance(data, dict):
        raise ValueError(f"Ledger file {p} must be a JSON/YAML object.")
    data.setdefault("version", 1)
    data.setdefault("project", root.name)
    data.setdefault("intent", {"id": "INT-001", "summary": "", "non_goals": [], "updated_at": utc_now()})
    data.setdefault("invariants", [])
    data.setdefault("assumptions", [])
    data.setdefault("observations", [])
    return data


def save_ledger(root: Path, data: dict[str, Any]) -> Path:
    p = ledger_path(root)
    save_structured(p, data)
    return p


def _next_id(items: list[dict[str, Any]], prefix: str) -> str:
    max_num = 0
    for item in items:
        raw_id = str(item.get("id", ""))
        if raw_id.startswith(prefix + "-"):
            tail = raw_id[len(prefix) + 1 :]
            if tail.isdigit():
                max_num = max(max_num, int(tail))
    return f"{prefix}-{max_num + 1:03d}"


def set_intent(root: Path, summary: str, non_goals: list[str] | None = None) -> dict[str, Any]:
    data = load_ledger(root)
    intent = data.get("intent") or {}
    intent["id"] = intent.get("id") or "INT-001"
    intent["summary"] = summary.strip()
    if non_goals is not None:
        intent["non_goals"] = [g.strip() for g in non_goals if g.strip()]
    intent["updated_at"] = utc_now()
    data["intent"] = intent
    save_ledger(root, data)
    return intent


def add_invariant(root: Path, statement: str, scope: str = "global") -> dict[str, Any]:
    data = load_ledger(root)
    item = {
        "id": _next_id(data["invariants"], "INV"),
        "statement": statement.strip(),
        "scope": scope.strip() or "global",
        "status": "active",
        "created_at": utc_now(),
    }
    data["invariants"].append(item)
    save_ledger(root, data)
    return item


def add_assumption(
    root: Path,
    statement: str,
    depends_on: list[str] | None = None,
) -> dict[str, Any]:
    data = load_ledger(root)
    deps = [d.strip() for d in (depends_on or []) if d.strip()]
    by_id = {str(a.get("id")): a for a in data["assumptions"]}
    broken_deps: list[str] = []
    for dep in deps:
        if dep not in by_id:
            raise KeyError(f"Dependency assumption not found: {dep}")
        if by_id[dep].get("status") in ("refuted", "invalidated"):
            broken_deps.append(dep)

    now = utc_now()
    item: dict[str, Any] = {
        "id": _next_id(data["assumptions"], "ASM"),
        "statement": statement.strip(),
        "status": "invalidated" if broken_deps else "active",
        "depends_on": deps,
        "created_at": now,
    }
    if broken_deps:
        item["invalidated_by"] = broken_deps
        item["invalidated_at"] = now
    data["assumptions"].append(item)
    save_ledger(root, data)
    return item


def add_observation(
    root: Path,
    statement: str,
    related_ids: list[str] | None = None,
) -> dict[str, Any]:
    data = load_ledger(root)
    item = {
        "id": _next_id(data["observations"], "OBS"),
        "statement": statement.strip(),
        "related_ids": [r.strip() for r in (related_ids or []) if r.strip()],
        "created_at": utc_now(),
    }
    data["observations"].append(item)
    save_ledger(root, data)
    return item


def refute_assumption(root: Path, assumption_id: str, reason: str) -> dict[str, Any]:
    """Mark an assumption as `refuted` and transitively invalidate dependents.

    Any active assumption whose `depends_on` references a refuted/invalidated
    assumption is automatically marked `invalidated` with `invalidated_by`.
    """
    data = load_ledger(root)
    assumptions: list[dict[str, Any]] = data["assumptions"]

    target = None
    for asm in assumptions:
        if asm.get("id") == assumption_id:
            target = asm
            break
    if target is None:
        raise KeyError(f"Assumption not found: {assumption_id}")

    now = utc_now()
    target["status"] = "refuted"
    target["refuted_reason"] = reason.strip()
    target["refuted_at"] = now

    broken: set[str] = {assumption_id}
    cascaded: list[str] = []

    changed = True
    while changed:
        changed = False
        for asm in assumptions:
            aid = str(asm.get("id", ""))
            if aid in broken:
                continue
            deps = [str(d) for d in (asm.get("depends_on") or [])]
            hit = [d for d in deps if d in broken]
            if hit and asm.get("status") not in ("refuted", "invalidated"):
                asm["status"] = "invalidated"
                asm["invalidated_by"] = hit
                asm["invalidated_at"] = now
                broken.add(aid)
                cascaded.append(aid)
                changed = True

    data["observations"].append(
        {
            "id": _next_id(data["observations"], "OBS"),
            "statement": f"Refuted {assumption_id}: {reason.strip()}"
            + (f" (cascaded invalidation: {', '.join(cascaded)})" if cascaded else ""),
            "related_ids": [assumption_id, *cascaded],
            "created_at": now,
        }
    )

    save_ledger(root, data)
    return {"refuted": assumption_id, "cascaded": cascaded}
