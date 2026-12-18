"""Unit tests for DevGovern Stage 0 kernel invariants and commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from devgovern.gate import evaluate_can_integrate
from devgovern.ledger import (
    add_assumption,
    add_invariant,
    load_ledger,
    refute_assumption,
    set_intent,
)
from devgovern.providers import (
    ProviderError,
    ProviderResult,
    _build_sanitized_cli_env,
    _call_cli,
    _verify_cli_isolation,
    call_stateless_llm,
)
from devgovern.review import (
    _compute_sig,
    _validate_brief_payload,
    _validate_review_payload,
    briefs_dir,
    extract_json_object,
    ingest_external_review,
    review_path_for,
    run_brief,
    run_review,
)
from devgovern.snapshot import SnapshotError, compute_snapshot
from devgovern.verify import evidence_path_for, load_verified_evidence, run_verify


def _init_git_repo(root: Path, commit: bool = True) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(root), check=True)
    (root / "app.py").write_text("x = 1\n", encoding="utf-8")
    if commit:
        subprocess.run(["git", "add", "app.py"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, stdout=subprocess.PIPE)


class TestStage0Kernel(unittest.TestCase):
    def test_ledger_refute_cascades_transitively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            set_intent(root, "Test intent", non_goals=["No GUI"])
            add_invariant(root, "Never drop data")
            a1 = add_assumption(root, "Root assumption")
            a2 = add_assumption(root, "Child assumption", depends_on=[a1["id"]])
            a3 = add_assumption(root, "Grandchild assumption", depends_on=[a2["id"]])
            a4 = add_assumption(root, "Independent assumption")

            res = refute_assumption(root, a1["id"], "Disproved by benchmark")
            self.assertEqual(res["refuted"], a1["id"])
            self.assertEqual(res["cascaded"], [a2["id"], a3["id"]])

            ledger = load_ledger(root)
            statuses = {a["id"]: a["status"] for a in ledger["assumptions"]}
            self.assertEqual(statuses[a1["id"]], "refuted")
            self.assertEqual(statuses[a2["id"]], "invalidated")
            self.assertEqual(statuses[a3["id"]], "invalidated")
            self.assertEqual(statuses[a4["id"]], "active")
            self.assertEqual(len(ledger["observations"]), 1)

    def test_non_git_directory_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SnapshotError):
                compute_snapshot(root)
            verdict = evaluate_can_integrate(root)
            self.assertFalse(verdict["allowed"])
            self.assertEqual(verdict["verdict"], "DENY")

    def test_unborn_repo_unstaged_edit_after_stage_changes_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root, commit=False)
            subprocess.run(["git", "add", "app.py"], cwd=str(root), check=True)
            s1 = compute_snapshot(root)
            (root / "app.py").write_text("x = 2\n", encoding="utf-8")
            s2 = compute_snapshot(root)
            self.assertEqual(s1.head, "UNBORN")
            self.assertNotEqual(s1.diff_hash, s2.diff_hash)

    def test_snapshot_invalidates_on_single_byte_change_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(123)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": True},
                    }
                ),
                encoding="utf-8",
            )

            # Before verify/review -> DENY (Fail-Closed)
            v0 = evaluate_can_integrate(root)
            self.assertFalse(v0["allowed"])

            # Run verify -> still DENY because review is missing
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])
            v1 = evaluate_can_integrate(root)
            self.assertFalse(v1["allowed"])
            self.assertTrue(v1["checks"]["verify"]["ok"])
            self.assertFalse(v1["checks"]["review"]["ok"])

            # Stale hash on delegated review must be rejected (INV-003)
            with self.assertRaises(ValueError):
                ingest_external_review(
                    root,
                    json.dumps(
                        {
                            "diff_hash": "0" * 64,
                            "evidence_bundle_sha256": bundle["bundle_sha256"],
                            "summary": "ok",
                            "expected": [],
                            "unexpected": [],
                            "could_not_verify": [],
                        }
                    ),
                    expected_diff_hash="0" * 64,
                )

            # Matching hash -> ALLOW
            ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": bundle["diff_hash"],
                        "evidence_bundle_sha256": bundle["bundle_sha256"],
                        "summary": "Clean change",
                        "expected": [{"item": "init", "file": "app.py"}],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=bundle["diff_hash"],
            )
            v2 = evaluate_can_integrate(root)
            self.assertTrue(v2["allowed"])
            self.assertEqual(v2["verdict"], "ALLOW")

            # Modify a single byte -> old evidence & review automatically invalidated -> DENY
            (root / "app.py").write_text("x = 2\n", encoding="utf-8")
            v3 = evaluate_can_integrate(root)
            self.assertFalse(v3["allowed"])
            self.assertNotEqual(v2["diff_hash"], v3["diff_hash"])

    def test_partial_verify_does_not_authorize_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "fast_ok", "cmd": f'"{sys.executable}" -c "print(1)"'},
                                {"name": "slow_fail", "cmd": f'"{sys.executable}" -c "import sys; sys.exit(1)"'},
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": False},
                    }
                ),
                encoding="utf-8",
            )
            # Full run fails
            full = run_verify(root)
            self.assertFalse(full["passed"])
            # Partial run passes only fast_ok, must NOT overwrite full-suite evidence
            partial = run_verify(root, selected_names=["fast_ok"])
            self.assertTrue(partial["passed"])
            self.assertTrue(partial["partial_run"])
            verdict = evaluate_can_integrate(root)
            self.assertFalse(verdict["allowed"])

    def test_tampered_evidence_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "fail_check", "cmd": f'"{sys.executable}" -c "import sys; sys.exit(1)"'}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            bundle = run_verify(root)
            self.assertFalse(bundle["passed"])

            ev_path = evidence_path_for(root, bundle["diff_hash"])
            data = json.loads(ev_path.read_text(encoding="utf-8"))
            data["passed"] = True
            ev_path.write_text(json.dumps(data), encoding="utf-8")

            loaded, err = load_verified_evidence(root, bundle["diff_hash"])
            self.assertIsNone(loaded)
            self.assertIn("integrity", (err or "").lower())

    def test_malformed_review_and_brief_fail_closed(self) -> None:
        # Missing or empty summary
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"expected": [], "unexpected": [], "could_not_verify": []}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"summary": "   ", "expected": [], "unexpected": [], "could_not_verify": []}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"summary": "ok", "expected": [], "unexpected": ["not-an-object"], "could_not_verify": []}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"summary": "ok", "expected": [], "unexpected": [{"file": "a.py"}], "could_not_verify": []}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"summary": "ok", "expected": ["not-an-object"], "unexpected": [], "could_not_verify": []}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"summary": "ok", "expected": [{"file": "a.py"}], "unexpected": [], "could_not_verify": []}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {"summary": "ok", "expected": [], "unexpected": [], "could_not_verify": ["not-an-object"]}
            )
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {
                    "summary": "ok",
                    "expected": [],
                    "unexpected": [],
                    "could_not_verify": [{"item": "x", "reason": ""}],
                }
            )
        with self.assertRaises(ValueError):
            _validate_brief_payload({})
        with self.assertRaises(ValueError):
            _validate_brief_payload({"clear_to_proceed": "false", "decisions": []})
        # Non-list conflicts_with_ledger / hidden_assumptions / suggested_non_goals must fail closed
        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": True,
                    "conflicts_with_ledger": "oops",
                    "decisions": [],
                }
            )
        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": True,
                    "hidden_assumptions": "not-a-list",
                    "decisions": [],
                }
            )
        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": True,
                    "suggested_non_goals": [123],
                    "decisions": [],
                }
            )
        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": False,
                    "decisions": [{"id": "D1", "question": "Q?", "recommended": "A", "options": []}],
                }
            )
        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": False,
                    "decisions": [{"id": "D1", "question": "", "recommended": "A", "options": [{"key": "A"}]}],
                }
            )

        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": False,
                    "decisions": [
                        {
                            "id": "D1",
                            "question": "Q?",
                            "recommended": "A",
                            "options": [{"key": "A", "label": "Opt A"}],
                        }
                    ],
                }
            )
        with self.assertRaises(ValueError):
            _validate_brief_payload(
                {
                    "clear_to_proceed": False,
                    "decisions": [
                        {
                            "id": "D1",
                            "question": "Q?",
                            "recommended": "Z",
                            "options": [{"key": "A", "label": "Opt A", "tradeoff": "Fast but rigid"}],
                        }
                    ],
                }
            )

        valid_decisions = [
            {
                "id": f"D{i}",
                "question": f"Question {i}?",
                "recommended": "A",
                "options": [
                    {"key": "A", "label": "Opt A", "tradeoff": "Fast but less flexible"},
                    {"key": "B", "label": "Opt B", "tradeoff": "Flexible but more code"},
                ],
            }
            for i in range(1, 5)
        ]
        raw = f"```json\n{json.dumps({'clear_to_proceed': False, 'decisions': valid_decisions})}\n```"
        brief = _validate_brief_payload(extract_json_object(raw))
        self.assertEqual(len(brief["decisions"]), 3)
        self.assertFalse(brief["clear_to_proceed"])

    def test_ingest_external_review_rejects_missing_or_mismatched_internal_diff_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            snap = compute_snapshot(root)

            # Missing diff_hash in report JSON
            with self.assertRaises(ValueError):
                ingest_external_review(
                    root,
                    json.dumps(
                        {
                            "summary": "Clean",
                            "expected": [],
                            "unexpected": [],
                            "could_not_verify": [],
                        }
                    ),
                    expected_diff_hash=snap.diff_hash,
                )

            # Mismatched diff_hash in report JSON even though expected_diff_hash matches workspace
            with self.assertRaises(ValueError):
                ingest_external_review(
                    root,
                    json.dumps(
                        {
                            "diff_hash": "f" * 64,
                            "summary": "Clean",
                            "expected": [],
                            "unexpected": [],
                            "could_not_verify": [],
                        }
                    ),
                    expected_diff_hash=snap.diff_hash,
                )

    def test_gate_denies_when_review_diff_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": True},
                    }
                ),
                encoding="utf-8",
            )
            # Create an untracked file larger than snapshot max_file_bytes (128_000)
            (root / "large.txt").write_text("a" * 140_000, encoding="utf-8")
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])

            rec = ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": bundle["diff_hash"],
                        "evidence_bundle_sha256": bundle["bundle_sha256"],
                        "summary": "Looks ok",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=bundle["diff_hash"],
            )
            self.assertTrue(rec["coverage"]["diff_truncated"])
            self.assertIn("large.txt", rec["coverage"]["truncated_files"])

            verdict = evaluate_can_integrate(root)
            self.assertFalse(verdict["allowed"])
            self.assertEqual(verdict["verdict"], "DENY")
            self.assertFalse(verdict["checks"]["review"]["ok"])
            self.assertTrue(verdict["checks"]["review"]["diff_truncated"])
            self.assertTrue(any("truncated" in r.lower() for r in verdict["reasons"]))

    def test_gate_denies_on_blocking_finding_and_tampered_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": True},
                    }
                ),
                encoding="utf-8",
            )
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])

            # Blocking finding (high) -> DENY
            ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": bundle["diff_hash"],
                        "evidence_bundle_sha256": bundle["bundle_sha256"],
                        "summary": "Found issue",
                        "expected": [],
                        "unexpected": [
                            {
                                "severity": "high",
                                "category": "bug",
                                "file": "app.py",
                                "detail": "Unhandled exception",
                            }
                        ],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=bundle["diff_hash"],
            )
            v_block = evaluate_can_integrate(root)
            self.assertFalse(v_block["allowed"])
            self.assertEqual(v_block["verdict"], "DENY")
            self.assertFalse(v_block["checks"]["review"]["ok"])
            self.assertEqual(v_block["checks"]["review"]["blocking_findings"], 1)

            # Tamper with the persisted review file to remove the finding -> DENY on integrity
            rev_path = review_path_for(root, bundle["diff_hash"])
            data = json.loads(rev_path.read_text(encoding="utf-8"))
            data["report"]["unexpected"] = []
            rev_path.write_text(json.dumps(data), encoding="utf-8")

            v_tamper = evaluate_can_integrate(root)
            self.assertFalse(v_tamper["allowed"])
            self.assertEqual(v_tamper["verdict"], "DENY")
            self.assertTrue(any("integrity" in r.lower() for r in v_tamper["reasons"]))

    def test_add_assumption_validates_dependencies_and_auto_invalidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unknown dependency must be rejected
            with self.assertRaises(KeyError):
                add_assumption(root, "Depends on ghost", depends_on=["ASM-999"])

            a1 = add_assumption(root, "Base assumption")
            refute_assumption(root, a1["id"], "Proved false")

            # Depending on a refuted assumption auto-invalidates immediately
            a2 = add_assumption(root, "Derived from refuted", depends_on=[a1["id"]])
            self.assertEqual(a2["status"], "invalidated")
            self.assertEqual(a2["invalidated_by"], [a1["id"]])

    def test_compute_snapshot_fails_closed_on_subdirectory_of_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            sub = root / "subdir"
            sub.mkdir()
            (sub / "nested.py").write_text("y = 2\n", encoding="utf-8")
            with self.assertRaises(SnapshotError):
                compute_snapshot(sub)
            verdict = evaluate_can_integrate(sub)
            self.assertFalse(verdict["allowed"])
            self.assertEqual(verdict["verdict"], "DENY")

    def test_providers_fallback_http_to_cli_and_fail_closed(self) -> None:
        review_cfg = {
            "provider": "auto",
            "providers": [
                {
                    "name": "local_http",
                    "type": "http_openai",
                    "base_url": "http://127.0.0.1:15721/v1",
                    "model": "test-model",
                },
                {
                    "name": "fallback_cli",
                    "type": "cli",
                    "command": "fake-cli -p",
                    "model": "cli-model",
                },
            ],
        }
        expected_res = ProviderResult(
            provider_name="fallback_cli",
            provider_type="cli",
            model="cli-model",
            text='{"ok": true}',
        )

        # HTTP fails with ProviderError -> falls back to CLI (no preliminary /models probe)
        with (
            mock.patch(
                "devgovern.providers._call_http_openai",
                side_effect=ProviderError("connection refused"),
            ) as m_http,
            mock.patch("devgovern.providers._is_cli_available", return_value=True) as m_cli_avail,
            mock.patch("devgovern.providers._call_cli", return_value=expected_res) as m_call_cli,
        ):
            res = call_stateless_llm(review_cfg, "sys", "usr")
            self.assertEqual(res, expected_res)
            m_http.assert_called_once()
            m_cli_avail.assert_called_once()
            m_call_cli.assert_called_once()

        # All providers unavailable/failing -> Fail-Closed ProviderError
        with (
            mock.patch(
                "devgovern.providers._call_http_openai",
                side_effect=ProviderError("connection refused"),
            ),
            mock.patch("devgovern.providers._is_cli_available", return_value=False),
        ):
            with self.assertRaises(ProviderError) as ctx:
                call_stateless_llm(review_cfg, "sys", "usr")
            self.assertIn("local_http", str(ctx.exception))
            self.assertIn("fallback_cli", str(ctx.exception))

    def test_cli_end_to_end_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            res = subprocess.run(
                [sys.executable, "-m", "devgovern", "--root", str(root), "--json", "can", "integrate"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            payload = json.loads(res.stdout.decode("utf-8"))
            self.assertEqual(payload["verdict"], "DENY")

    def test_run_review_and_brief_fail_closed_on_mid_call_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            snap_initial = compute_snapshot(root)

            def mutate_during_review(*args, **kwargs):
                (root / "app.py").write_text("x = 999\n", encoding="utf-8")
                return ProviderResult(
                    provider_name="mock",
                    provider_type="http_openai",
                    model="mock-model",
                    text=json.dumps(
                        {
                            "diff_hash": snap_initial.diff_hash,
                            "evidence_bundle_sha256": None,
                            "summary": "ok",
                            "expected": [],
                            "unexpected": [],
                            "could_not_verify": [],
                        }
                    ),
                )

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=mutate_during_review):
                with self.assertRaises(ProviderError) as ctx:
                    run_review(root, request_text="check mutation")
                self.assertIn("INV-004", str(ctx.exception))
            self.assertFalse(review_path_for(root, snap_initial.diff_hash).exists())

            # Mutation during a FAILING provider call must still raise INV-004 mutation error
            def mutate_and_fail(*args, **kwargs):
                (root / "app.py").write_text("x = 9999\n", encoding="utf-8")
                raise RuntimeError("transient provider crash")

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=mutate_and_fail):
                with self.assertRaises(ProviderError) as ctx:
                    run_review(root, request_text="check failing mutation")
                self.assertIn("mutated", str(ctx.exception).lower())
                self.assertIn("INV-004", str(ctx.exception))

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=mutate_and_fail):
                (root / "app.py").write_text("x = 1234\n", encoding="utf-8")
                with self.assertRaises(ProviderError) as ctx:
                    run_brief(root, request_text="check failing brief mutation")
                self.assertIn("mutated", str(ctx.exception).lower())
                self.assertIn("INV-004", str(ctx.exception))

            def mutate_during_brief(*args, **kwargs):
                (root / "app.py").write_text("x = 1000\n", encoding="utf-8")
                return ProviderResult(
                    provider_name="mock",
                    provider_type="http_openai",
                    model="mock-model",
                    text=json.dumps(
                        {
                            "clear_to_proceed": True,
                            "hidden_assumptions": [],
                            "conflicts_with_ledger": [],
                            "suggested_non_goals": [],
                            "decisions": [],
                        }
                    ),
                )

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=mutate_during_brief):
                with self.assertRaises(ProviderError):
                    run_brief(root, request_text="new feature")
            bdir = briefs_dir(root)
            self.assertEqual(list(bdir.glob("*.json")) if bdir.exists() else [], [])

    def test_run_brief_rejects_context_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            outer_path = Path(outer)
            outside_file = outer_path / "outside.txt"
            outside_file.write_text("secret\n", encoding="utf-8")
            root = outer_path / "repo"
            root.mkdir()
            _init_git_repo(root)

            with self.assertRaises(ValueError):
                run_brief(
                    root,
                    request_text="Read outside",
                    context_paths=["../outside.txt"],
                    emit_packet_only=True,
                )

    def test_run_review_rejects_missing_or_mismatched_diff_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            snap = compute_snapshot(root)

            # Missing diff_hash
            missing_res = ProviderResult(
                provider_name="mock",
                provider_type="http_openai",
                model="mock-model",
                text=json.dumps(
                    {
                        "summary": "Clean",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
            )
            with mock.patch("devgovern.review.call_stateless_llm", return_value=missing_res):
                with self.assertRaises(ValueError):
                    run_review(root, request_text="test missing hash")

            # Mismatched diff_hash
            wrong_res = ProviderResult(
                provider_name="mock",
                provider_type="http_openai",
                model="mock-model",
                text=json.dumps(
                    {
                        "diff_hash": "a" * 64,
                        "summary": "Clean",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
            )
            with mock.patch("devgovern.review.call_stateless_llm", return_value=wrong_res):
                with self.assertRaises(ValueError):
                    run_review(root, request_text="test wrong hash")

            # Exact diff_hash and evidence_bundle_sha256 succeeds
            ok_res = ProviderResult(
                provider_name="mock",
                provider_type="http_openai",
                model="mock-model",
                text=json.dumps(
                    {
                        "diff_hash": snap.diff_hash,
                        "evidence_bundle_sha256": None,
                        "summary": "Clean",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
            )
            with mock.patch("devgovern.review.call_stateless_llm", return_value=ok_res):
                rec = run_review(root, request_text="test matching hash")
            self.assertEqual(rec["diff_hash"], snap.diff_hash)
            self.assertIsNone(rec["evidence_bundle_sha256"])

    def test_cli_isolation_guardrails_and_oserror_fallback(self) -> None:
        # Non-claude CLI must be rejected even if isolation_flags_verified=True is set
        with mock.patch("devgovern.providers.shutil.which", return_value="/usr/bin/custom-cli"):
            with self.assertRaises(ProviderError) as ctx:
                _call_cli(
                    {
                        "name": "custom",
                        "type": "cli",
                        "command": "custom-cli --run",
                        "isolation_flags_verified": True,
                    },
                    "sys",
                    "usr",
                )
            self.assertIn("INV-004", str(ctx.exception))
            self.assertIn("audited stateless CLI", str(ctx.exception))

        # Sanitized CLI env must strip host secrets and point HOME/USERPROFILE/XDG_* to iso_dir
        fake_env = {
            "PATH": "/usr/bin",
            "HOME": "/home/secret",
            "USERPROFILE": "C:\\Users\\secret",
            "APPDATA": "C:\\Users\\secret\\AppData\\Roaming",
            "LOCALAPPDATA": "C:\\Users\\secret\\AppData\\Local",
            "XDG_CONFIG_HOME": "/home/secret/.config",
            "XDG_CACHE_HOME": "/home/secret/.cache",
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "ANTHROPIC_SESSION_TOKEN": "should-be-stripped",
            "DEVGOVERN_API_KEY": "dg-test",
            "DEVGOVERN_INTERNAL_SECRET": "should-be-stripped",
            "OPENAI_API_KEY": "sk-openai-test",
        }
        with mock.patch.dict(os.environ, fake_env, clear=True):
            clean = _build_sanitized_cli_env("/tmp/iso_empty")
        self.assertIn("PATH", clean)
        self.assertIn("ANTHROPIC_API_KEY", clean)
        self.assertIn("OPENAI_API_KEY", clean)
        self.assertIn("DEVGOVERN_API_KEY", clean)
        for redirected in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
            self.assertEqual(clean.get(redirected), "/tmp/iso_empty")
        for forbidden in (
            "APPDATA",
            "LOCALAPPDATA",
            "ANTHROPIC_SESSION_TOKEN",
            "DEVGOVERN_INTERNAL_SECRET",
        ):
            self.assertNotIn(forbidden, clean)

        # Verify _call_cli passes iso_dir as cwd and HOME/USERPROFILE/XDG_* in child env
        captured_env: dict[str, str] = {}
        captured_cwd: list[str] = []

        def fake_run(parts, **kwargs):
            captured_cwd.append(str(kwargs.get("cwd") or ""))
            captured_env.update(kwargs.get("env") or {})
            return subprocess.CompletedProcess(parts, 0, stdout=b'{"ok": true}', stderr=b"")

        with (
            mock.patch.dict(os.environ, fake_env, clear=True),
            mock.patch("devgovern.providers.shutil.which", return_value="/usr/bin/claude"),
            mock.patch("devgovern.providers.subprocess.run", side_effect=fake_run),
        ):
            _call_cli(
                {
                    "name": "claude_ok",
                    "type": "cli",
                    "command": 'claude -p --no-session-persistence --tools ""',
                },
                "sys",
                "usr",
            )
        self.assertTrue(captured_cwd and captured_cwd[0])
        for key in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
            self.assertEqual(captured_env.get(key), captured_cwd[0])

        # claude CLI missing required isolation flags must be rejected
        with mock.patch("devgovern.providers.shutil.which", return_value="/usr/bin/claude"):
            with self.assertRaises(ProviderError) as ctx:
                _call_cli(
                    {"name": "claude_bad", "type": "cli", "command": "claude -p"},
                    "sys",
                    "usr",
                )
            self.assertIn("--no-session-persistence", str(ctx.exception))

        # OSError in subprocess.run wraps as ProviderError and allows fallback to next provider
        review_cfg = {
            "provider": "auto",
            "providers": [
                {
                    "name": "broken_cli",
                    "type": "cli",
                    "command": "claude -p --no-session-persistence --tools \"\"",
                },
                {
                    "name": "backup_http",
                    "type": "http_openai",
                    "base_url": "http://127.0.0.1:15721/v1",
                    "model": "backup-model",
                },
            ],
        }
        backup_res = ProviderResult(
            provider_name="backup_http",
            provider_type="http_openai",
            model="backup-model",
            text='{"ok": true}',
        )
        with (
            mock.patch("devgovern.providers.shutil.which", return_value="/usr/bin/claude"),
            mock.patch("devgovern.providers.subprocess.run", side_effect=OSError("exec failed")),
            mock.patch("devgovern.providers._call_http_openai", return_value=backup_res) as m_http,
        ):
            res = call_stateless_llm(review_cfg, "sys", "usr")
            self.assertEqual(res, backup_res)
            m_http.assert_called_once()

    def test_snapshot_shows_staged_then_reverted_changes_and_binary_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)

            # Stage a change, then revert the working tree back to HEAD
            (root / "app.py").write_text("x = 42\n", encoding="utf-8")
            subprocess.run(["git", "add", "app.py"], cwd=str(root), check=True)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")

            snap = compute_snapshot(root, include_diff_text=True)
            self.assertIn("app.py", snap.tracked_files)
            self.assertIn("=== STAGED DIFF ===", snap.diff_text)
            self.assertIn("=== UNSTAGED DIFF ===", snap.diff_text)
            self.assertIn("+x = 42", snap.diff_text)
            self.assertIn("-x = 42", snap.diff_text)

            # Untracked binary file sets diff_truncated and includes sha256
            (root / "blob.bin").write_bytes(b"\x00\x01\x02\x03binary")
            snap_bin = compute_snapshot(root, include_diff_text=True)
            self.assertTrue(snap_bin.diff_truncated)
            self.assertIn("blob.bin", snap_bin.truncated_files)
            self.assertIn("sha256=", snap_bin.diff_text)

    def test_tracked_binary_change_detected_via_numstat_z(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)

            # Commit a tracked binary file, then modify it
            bin_file = root / "asset.bin"
            bin_file.write_bytes(b"\x00\x01\x02\x03v1")
            subprocess.run(["git", "add", "asset.bin"], cwd=str(root), check=True)
            subprocess.run(["git", "commit", "-m", "add binary"], cwd=str(root), check=True, stdout=subprocess.PIPE)

            bin_file.write_bytes(b"\x00\x01\x02\x04v2")
            snap = compute_snapshot(root, include_diff_text=True)
            self.assertTrue(snap.diff_truncated)
            self.assertIn("asset.bin", snap.truncated_files)
            self.assertIn("BINARY FILES SUMMARY", snap.diff_text)
            self.assertIn("sha256=", snap.diff_text)

    def test_review_before_verify_rejected_by_gate_on_evidence_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": True},
                    }
                ),
                encoding="utf-8",
            )
            snap = compute_snapshot(root)

            # Perform review BEFORE verify -> evidence_bundle_sha256 is None
            rec = ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": snap.diff_hash,
                        "evidence_bundle_sha256": None,
                        "summary": "Reviewed without verify",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=snap.diff_hash,
            )
            self.assertIsNone(rec["evidence_bundle_sha256"])

            # Now run verify on the same snapshot
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])
            self.assertEqual(bundle["diff_hash"], snap.diff_hash)

            # Gate must DENY because review was not performed against current verify evidence
            verdict = evaluate_can_integrate(root)
            self.assertFalse(verdict["allowed"])
            self.assertEqual(verdict["verdict"], "DENY")
            self.assertTrue(verdict["checks"]["verify"]["ok"])
            self.assertFalse(verdict["checks"]["review"]["ok"])
            self.assertFalse(verdict["checks"]["review"]["evidence_matched"])
            self.assertTrue(any("evidence bundle" in r.lower() for r in verdict["reasons"]))

            # Even if a packet generated BEFORE verify (evidence_bundle_sha256: null) is ingested
            # AFTER verify ran on disk, ingest_external_review must persist null (not overwrite from disk)
            # and gate must still DENY!
            rec_late = ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": snap.diff_hash,
                        "evidence_bundle_sha256": None,
                        "summary": "Late ingestion of pre-verify packet",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=snap.diff_hash,
            )
            self.assertIsNone(rec_late["evidence_bundle_sha256"])
            verdict_late = evaluate_can_integrate(root)
            self.assertFalse(verdict_late["allowed"])
            self.assertEqual(verdict_late["verdict"], "DENY")
            self.assertFalse(verdict_late["checks"]["review"]["evidence_matched"])

            # Re-running review after verify binds evidence_bundle_sha256 -> ALLOW
            rec2 = ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": snap.diff_hash,
                        "evidence_bundle_sha256": bundle["bundle_sha256"],
                        "summary": "Reviewed with verify",
                        "expected": [],
                        "unexpected": [],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=snap.diff_hash,
            )
            self.assertEqual(rec2["evidence_bundle_sha256"], bundle["bundle_sha256"])
            verdict2 = evaluate_can_integrate(root)
            self.assertTrue(verdict2["allowed"])
            self.assertEqual(verdict2["verdict"], "ALLOW")

    def test_explicit_empty_block_on_unexpected_severity_is_honored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                        "policy": {
                            "require_verify": True,
                            "require_review": True,
                            "block_on_unexpected_severity": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])
            ingest_external_review(
                root,
                json.dumps(
                    {
                        "diff_hash": bundle["diff_hash"],
                        "evidence_bundle_sha256": bundle["bundle_sha256"],
                        "summary": "Has high finding but policy allows it",
                        "expected": [],
                        "unexpected": [
                            {
                                "severity": "blocker",
                                "category": "bug",
                                "file": "app.py",
                                "detail": "Non-blocking under empty severity list",
                            }
                        ],
                        "could_not_verify": [],
                    }
                ),
                expected_diff_hash=bundle["diff_hash"],
            )
            verdict = evaluate_can_integrate(root)
            self.assertTrue(verdict["allowed"])
            self.assertEqual(verdict["verdict"], "ALLOW")
            self.assertEqual(verdict["checks"]["review"]["blocking_findings"], 0)
            self.assertEqual(verdict["checks"]["review"]["total_unexpected"], 1)

    def test_verify_cli_isolation_rejects_nonempty_tools_and_resume_flags(self) -> None:
        spec = {"name": "claude_cli", "type": "cli"}

        # Valid empty tools forms must pass
        _verify_cli_isolation(spec, ["claude", "-p", "--no-session-persistence", "--tools", ""])
        _verify_cli_isolation(spec, ["claude", "-p", "--no-session-persistence", "--tools="])

        # Non-empty --tools value must be rejected
        with self.assertRaises(ProviderError):
            _verify_cli_isolation(spec, ["claude", "-p", "--no-session-persistence", "--tools", "Read"])
        with self.assertRaises(ProviderError):
            _verify_cli_isolation(spec, ["claude", "-p", "--no-session-persistence", "--tools=Read"])

        # Session resume / continue flags must be rejected even with --no-session-persistence & --tools ""
        for bad_args in (
            ["claude", "-p", "--no-session-persistence", "--tools", "", "--resume", "abc"],
            ["claude", "-p", "--no-session-persistence", "--tools", "", "--resume=abc"],
            ["claude", "-p", "--no-session-persistence", "--tools", "", "-r", "abc"],
            ["claude", "-p", "--no-session-persistence", "--tools", "", "--continue"],
            ["claude", "-p", "--no-session-persistence", "--tools", "", "-c"],
            ["claude", "-p", "--no-session-persistence", "--tools", "", "--session-id", "123"],
            ["claude", "-p", "--no-session-persistence", "--tools", "", "--session-id=123"],
        ):
            with self.assertRaises(ProviderError):
                _verify_cli_isolation(spec, bad_args)

    def test_malformed_policy_fails_closed_with_deny(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)

            # Bare string for block_on_unexpected_severity -> DENY
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "policy": {
                            "require_verify": False,
                            "require_review": False,
                            "block_on_unexpected_severity": "high",
                        },
                    }
                ),
                encoding="utf-8",
            )
            v1 = evaluate_can_integrate(root)
            self.assertFalse(v1["allowed"])
            self.assertEqual(v1["verdict"], "DENY")
            self.assertFalse(v1["checks"]["policy"]["ok"])
            self.assertTrue(any("block_on_unexpected_severity" in r for r in v1["reasons"]))

            # null for require_verify -> DENY (must not coerce None to False)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "policy": {
                            "require_verify": None,
                            "require_review": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            v2 = evaluate_can_integrate(root)
            self.assertFalse(v2["allowed"])
            self.assertEqual(v2["verdict"], "DENY")
            self.assertFalse(v2["checks"]["policy"]["ok"])
            self.assertTrue(any("require_verify" in r for r in v2["reasons"]))

    def test_changing_command_cmd_with_same_name_invalidates_verify_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            cfg_path = root / ".govern.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "unit", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": False},
                    }
                ),
                encoding="utf-8",
            )
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])
            self.assertEqual(
                bundle["expected_command_specs"][0]["cmd"],
                f'"{sys.executable}" -c "print(1)"',
            )
            self.assertTrue(evaluate_can_integrate(root)["allowed"])

            # Mutate the command cmd while keeping the exact same name -> DENY
            cfg_path.write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "unit", "cmd": f'"{sys.executable}" -c "print(2)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": False},
                    }
                ),
                encoding="utf-8",
            )
            v_changed = evaluate_can_integrate(root)
            self.assertFalse(v_changed["allowed"])
            self.assertEqual(v_changed["verdict"], "DENY")

            # Even if evidence file exists under the new diff_hash with old executed_command_specs,
            # gate must still reject mismatched command specs!
            new_snap = compute_snapshot(root)
            forged_core = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
            forged_core["diff_hash"] = new_snap.diff_hash
            forged = dict(forged_core)
            from devgovern.verify import _compute_bundle_sha256

            forged["bundle_sha256"] = _compute_bundle_sha256(forged_core)
            evidence_path_for(root, new_snap.diff_hash).write_text(
                json.dumps(forged), encoding="utf-8"
            )
            v_spec_mismatch = evaluate_can_integrate(root)
            self.assertFalse(v_spec_mismatch["allowed"])
            self.assertEqual(v_spec_mismatch["verdict"], "DENY")
            self.assertFalse(v_spec_mismatch["checks"]["verify"]["ok"])
            self.assertTrue(any("command definitions" in r.lower() for r in v_spec_mismatch["reasons"]))

    def test_provider_mutating_govern_evidence_during_review_triggers_inv004(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".govern.json").write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            bundle = run_verify(root)
            self.assertTrue(bundle["passed"])
            ev_path = evidence_path_for(root, bundle["diff_hash"])

            def tamper_evidence(*args, **kwargs):
                ev_path.write_text(ev_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
                return ProviderResult(
                    provider_name="mock",
                    provider_type="http_openai",
                    model="mock-model",
                    text=json.dumps(
                        {
                            "diff_hash": bundle["diff_hash"],
                            "evidence_bundle_sha256": bundle["bundle_sha256"],
                            "summary": "Clean",
                            "expected": [],
                            "unexpected": [],
                            "could_not_verify": [],
                        }
                    ),
                )

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=tamper_evidence):
                with self.assertRaises(ProviderError) as ctx:
                    run_review(root, request_text="check runtime tampering")
                self.assertIn("INV-004", str(ctx.exception))
            self.assertFalse(review_path_for(root, bundle["diff_hash"]).exists())

    def test_ignored_govern_config_edit_invalidates_snapshot_and_strict_json_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            (root / ".gitignore").write_text(".govern.json\n.govern/\n", encoding="utf-8")
            (root / ".govern.json").write_text('{"project": "v1"}\n', encoding="utf-8")
            s1 = compute_snapshot(root)
            (root / ".govern.json").write_text('{"project": "v2"}\n', encoding="utf-8")
            s2 = compute_snapshot(root)
            self.assertNotEqual(s1.diff_hash, s2.diff_hash)

            # assume-unchanged tracked file marks diff_truncated=True
            subprocess.run(
                ["git", "update-index", "--assume-unchanged", "app.py"],
                cwd=str(root),
                check=True,
            )
            s_hidden = compute_snapshot(root, include_diff_text=True)
            self.assertTrue(s_hidden.diff_truncated)
            self.assertIn("app.py", s_hidden.truncated_files)

        # extract_json_object rejects prose surrounding JSON
        with self.assertRaises(ValueError):
            extract_json_object('Here is my answer: {"ok": true} hope that helps!')
        self.assertEqual(extract_json_object('{"ok": true}'), {"ok": True})
        self.assertEqual(extract_json_object('```json\n{"ok": true}\n```'), {"ok": True})

        # _validate_review_payload rejects unexpected finding with missing category/file/detail
        with self.assertRaises(ValueError):
            _validate_review_payload(
                {
                    "summary": "bad",
                    "expected": [],
                    "unexpected": [{"severity": "high", "category": "bug", "file": "a.py", "detail": ""}],
                    "could_not_verify": [],
                }
            )

    def test_tracked_file_replaced_by_ordinary_directory_hashes_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            s1 = compute_snapshot(root)

            # Replace tracked regular file app.py with an ordinary directory containing a file
            app_path = root / "app.py"
            app_path.unlink()
            app_path.mkdir()
            (app_path / "inner.txt").write_text("hello\n", encoding="utf-8")

            s2 = compute_snapshot(root)
            self.assertNotEqual(s1.diff_hash, s2.diff_hash)
            # Re-running without changes produces identical hash
            self.assertEqual(s2.diff_hash, compute_snapshot(root).diff_hash)

            # Modifying the file inside the replacement directory changes diff_hash
            (app_path / "inner.txt").write_text("world\n", encoding="utf-8")
            s3 = compute_snapshot(root)
            self.assertNotEqual(s2.diff_hash, s3.diff_hash)


if __name__ == "__main__":
    unittest.main()
