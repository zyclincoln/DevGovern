"""Unit and end-to-end tests for DevGovern Stage 1 (MCP stdio server & devgovern init)."""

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

from devgovern import __version__
from devgovern.init_cmd import HOOK_MARKER, MARKER_END, MARKER_START, init_project
from devgovern.ledger import load_ledger
from devgovern.mcp_server import PROTOCOL_VERSION, handle_request
from devgovern.providers import ProviderResult
from devgovern.snapshot import compute_snapshot
from devgovern.verify import load_verified_evidence


def _init_git_repo(root: Path, commit: bool = True) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(root), check=True)
    (root / "app.py").write_text("x = 1\n", encoding="utf-8")
    if commit:
        subprocess.run(["git", "add", "app.py"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, stdout=subprocess.PIPE)


def _rpc(req_id: int | str | None, method: str, params: dict | None = None) -> dict:
    msg: dict = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params is not None:
        msg["params"] = params
    return msg


def _parse_tool_payload(resp: dict) -> tuple[dict, bool]:
    result = resp["result"]
    is_error = bool(result.get("isError", False))
    content = result["content"]
    assert len(content) == 1 and content[0]["type"] == "text"
    return json.loads(content[0]["text"]), is_error


class TestStage1MCPServer(unittest.TestCase):
    def test_lifecycle_initialize_ping_notifications_and_unknown_method(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # initialize
            init_resp = handle_request(root, _rpc(1, "initialize", {"clientInfo": {"name": "test"}}))
            assert init_resp is not None
            self.assertEqual(init_resp["jsonrpc"], "2.0")
            self.assertEqual(init_resp["id"], 1)
            self.assertEqual(init_resp["result"]["protocolVersion"], PROTOCOL_VERSION)
            self.assertEqual(init_resp["result"]["capabilities"], {"tools": {}})
            self.assertEqual(
                init_resp["result"]["serverInfo"],
                {"name": "devgovern", "version": __version__},
            )

            # notifications/initialized -> no response
            notif_resp = handle_request(root, _rpc(None, "notifications/initialized"))
            self.assertIsNone(notif_resp)

            # ping
            ping_resp = handle_request(root, _rpc(2, "ping"))
            assert ping_resp is not None
            self.assertEqual(ping_resp["result"], {})

            # unknown method -> -32601
            unk_resp = handle_request(root, _rpc(3, "resources/list"))
            assert unk_resp is not None
            self.assertIn("error", unk_resp)
            self.assertEqual(unk_resp["error"]["code"], -32601)

    def test_tools_list_exposes_all_six_tools_with_valid_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resp = handle_request(root, _rpc(10, "tools/list"))
            assert resp is not None
            tools = resp["result"]["tools"]
            names = [t["name"] for t in tools]
            self.assertEqual(
                names,
                [
                    "govern_brief",
                    "govern_lock_intent",
                    "govern_check",
                    "govern_remember",
                    "govern_refute",
                    "govern_ingest_review",
                ],
            )
            for tool in tools:
                self.assertIsInstance(tool["description"], str)
                self.assertTrue(tool["description"].strip())
                schema = tool["inputSchema"]
                self.assertEqual(schema["type"], "object")
                self.assertIsInstance(schema["properties"], dict)
                self.assertIsInstance(schema["required"], list)
                self.assertFalse(schema.get("additionalProperties", True))
                # Ensure no tool exposes a repo-switching root parameter
                self.assertNotIn("root", schema["properties"])

    def test_tools_call_intent_remember_and_refute_cascade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # govern_lock_intent
            resp = handle_request(
                root,
                _rpc(
                    1,
                    "tools/call",
                    {
                        "name": "govern_lock_intent",
                        "arguments": {
                            "summary": "Build Stage 1 MCP",
                            "non_goals": ["No HTTP transport", "No SDK"],
                        },
                    },
                ),
            )
            assert resp is not None
            payload, is_err = _parse_tool_payload(resp)
            self.assertFalse(is_err)
            self.assertEqual(payload["summary"], "Build Stage 1 MCP")
            self.assertEqual(payload["non_goals"], ["No HTTP transport", "No SDK"])

            # govern_remember: invariant
            r_inv = handle_request(
                root,
                _rpc(
                    2,
                    "tools/call",
                    {
                        "name": "govern_remember",
                        "arguments": {
                            "statement": "Never write logs to stdout in MCP mode",
                            "kind": "invariant",
                            "scope": "mcp",
                        },
                    },
                ),
            )
            assert r_inv is not None
            p_inv, is_err = _parse_tool_payload(r_inv)
            self.assertFalse(is_err)
            self.assertEqual(p_inv["kind"], "invariant")
            self.assertEqual(p_inv["entry"]["id"], "INV-001")
            self.assertEqual(p_inv["entry"]["scope"], "mcp")

            # govern_remember: assumption chain (ASM-001 -> ASM-002)
            r_a1 = handle_request(
                root,
                _rpc(
                    3,
                    "tools/call",
                    {
                        "name": "govern_remember",
                        "arguments": {"statement": "Base assumption", "kind": "assumption"},
                    },
                ),
            )
            assert r_a1 is not None
            p_a1, is_err = _parse_tool_payload(r_a1)
            self.assertFalse(is_err)
            a1_id = p_a1["entry"]["id"]

            r_a2 = handle_request(
                root,
                _rpc(
                    4,
                    "tools/call",
                    {
                        "name": "govern_remember",
                        "arguments": {
                            "statement": "Dependent assumption",
                            "kind": "assumption",
                            "depends_on": [a1_id],
                        },
                    },
                ),
            )
            assert r_a2 is not None
            p_a2, is_err = _parse_tool_payload(r_a2)
            self.assertFalse(is_err)
            a2_id = p_a2["entry"]["id"]

            # govern_remember: observation
            r_obs = handle_request(
                root,
                _rpc(
                    5,
                    "tools/call",
                    {
                        "name": "govern_remember",
                        "arguments": {
                            "statement": "Observed stdio buffering behavior",
                            "kind": "observation",
                            "related_ids": [a1_id],
                        },
                    },
                ),
            )
            assert r_obs is not None
            p_obs, is_err = _parse_tool_payload(r_obs)
            self.assertFalse(is_err)
            self.assertEqual(p_obs["kind"], "observation")
            self.assertEqual(p_obs["entry"]["related_ids"], [a1_id])

            # govern_refute: cascades invalidation from a1 -> a2
            r_ref = handle_request(
                root,
                _rpc(
                    6,
                    "tools/call",
                    {
                        "name": "govern_refute",
                        "arguments": {"id": a1_id, "reason": "Disproved by unit test"},
                    },
                ),
            )
            assert r_ref is not None
            p_ref, is_err = _parse_tool_payload(r_ref)
            self.assertFalse(is_err)
            self.assertEqual(p_ref["refuted"], a1_id)
            self.assertEqual(p_ref["cascaded"], [a2_id])

            ledger = load_ledger(root)
            statuses = {a["id"]: a["status"] for a in ledger["assumptions"]}
            self.assertEqual(statuses[a1_id], "refuted")
            self.assertEqual(statuses[a2_id], "invalidated")

    def test_tools_call_govern_brief_packet_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            resp = handle_request(
                root,
                _rpc(
                    7,
                    "tools/call",
                    {
                        "name": "govern_brief",
                        "arguments": {
                            "request": "Add caching layer",
                            "context_paths": ["app.py"],
                            "packet_only": True,
                        },
                    },
                ),
            )
            assert resp is not None
            payload, is_err = _parse_tool_payload(resp)
            self.assertFalse(is_err)
            self.assertEqual(payload["mode"], "packet_only")
            self.assertIn("Add caching layer", payload["user_prompt"])
            self.assertIn("app.py", payload["user_prompt"])

    def test_tools_call_govern_check_allow_and_skip_review_on_verify_failure(self) -> None:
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
                                {"name": "ok_check", "cmd": f'"{sys.executable}" -c "print(1)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": True},
                    }
                ),
                encoding="utf-8",
            )

            def fake_llm(*args, **kwargs):
                snap = compute_snapshot(root, include_diff_text=False)
                ev, _ = load_verified_evidence(root, snap.diff_hash)
                assert ev is not None
                return ProviderResult(
                    provider_name="mock",
                    provider_type="http_openai",
                    model="mock-model",
                    text=json.dumps(
                        {
                            "diff_hash": snap.diff_hash,
                            "evidence_bundle_sha256": ev["bundle_sha256"],
                            "summary": "Clean change",
                            "expected": [{"item": "init", "file": "app.py"}],
                            "unexpected": [],
                            "could_not_verify": [],
                        }
                    ),
                )

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=fake_llm) as m_llm:
                resp = handle_request(
                    root,
                    _rpc(
                        20,
                        "tools/call",
                        {
                            "name": "govern_check",
                            "arguments": {"request": "verify everything"},
                        },
                    ),
                )
                assert resp is not None
                payload, is_err = _parse_tool_payload(resp)
                self.assertFalse(is_err)
                self.assertEqual(payload["verdict"], "ALLOW")
                self.assertTrue(payload["allowed"])
                self.assertTrue(payload["verify"]["passed"])
                self.assertFalse(payload["review"]["skipped"])
                self.assertEqual(payload["reasons"], [])
                m_llm.assert_called_once()

            # Now configure a failing verify command -> review must be skipped and verdict DENY
            cfg_path.write_text(
                json.dumps(
                    {
                        "project": "demo",
                        "verify": {
                            "commands": [
                                {"name": "fail_check", "cmd": f'"{sys.executable}" -c "import sys; sys.exit(1)"'}
                            ]
                        },
                        "policy": {"require_verify": True, "require_review": True},
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch("devgovern.review.call_stateless_llm", side_effect=fake_llm) as m_llm_fail:
                resp_fail = handle_request(
                    root,
                    _rpc(21, "tools/call", {"name": "govern_check", "arguments": {}}),
                )
                assert resp_fail is not None
                payload_fail, is_err = _parse_tool_payload(resp_fail)
                self.assertFalse(is_err)
                self.assertEqual(payload_fail["verdict"], "DENY")
                self.assertFalse(payload_fail["allowed"])
                self.assertFalse(payload_fail["verify"]["passed"])
                self.assertTrue(payload_fail["review"]["skipped"])
                m_llm_fail.assert_not_called()

    def test_tools_call_govern_check_pure_gate_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            with (
                mock.patch("devgovern.mcp_server.run_verify") as m_verify,
                mock.patch("devgovern.mcp_server.run_review") as m_review,
            ):
                resp = handle_request(
                    root,
                    _rpc(
                        25,
                        "tools/call",
                        {
                            "name": "govern_check",
                            "arguments": {"run_verify": False, "run_review": False},
                        },
                    ),
                )
                assert resp is not None
                payload, is_err = _parse_tool_payload(resp)
                self.assertFalse(is_err)
                self.assertEqual(payload["verdict"], "DENY")
                self.assertFalse(payload["allowed"])
                self.assertIsNone(payload["verify"])
                self.assertIsNone(payload["review"])
                self.assertTrue(len(payload["reasons"]) > 0)
                m_verify.assert_not_called()
                m_review.assert_not_called()

    def test_tools_call_govern_ingest_review_valid_and_stale_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            snap = compute_snapshot(root, include_diff_text=False)
            review_payload = json.dumps(
                {
                    "diff_hash": snap.diff_hash,
                    "evidence_bundle_sha256": None,
                    "summary": "Host subagent review passed",
                    "expected": [{"item": "init", "file": "app.py"}],
                    "unexpected": [],
                    "could_not_verify": [],
                }
            )

            # Valid ingestion
            resp_ok = handle_request(
                root,
                _rpc(
                    30,
                    "tools/call",
                    {
                        "name": "govern_ingest_review",
                        "arguments": {
                            "review_json": review_payload,
                            "expected_diff_hash": snap.diff_hash,
                            "provider_label": "antigravity_subagent",
                            "request": "Initial check",
                        },
                    },
                ),
            )
            assert resp_ok is not None
            payload_ok, is_err = _parse_tool_payload(resp_ok)
            self.assertFalse(is_err)
            self.assertEqual(payload_ok["diff_hash"], snap.diff_hash)
            self.assertEqual(payload_ok["provider"]["name"], "antigravity_subagent")
            self.assertEqual(payload_ok["report"]["summary"], "Host subagent review passed")

            # Stale expected_diff_hash rejection
            resp_stale = handle_request(
                root,
                _rpc(
                    31,
                    "tools/call",
                    {
                        "name": "govern_ingest_review",
                        "arguments": {
                            "review_json": review_payload,
                            "expected_diff_hash": "0" * 64,
                        },
                    },
                ),
            )
            assert resp_stale is not None
            payload_stale, is_err = _parse_tool_payload(resp_stale)
            self.assertTrue(is_err)
            self.assertIn("Stale delegated review rejected", payload_stale["error"])

    def test_tools_call_rejects_unknown_and_null_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)

            # Misspelled unknown argument (e.g. run_revew)
            resp_unk = handle_request(
                root,
                _rpc(
                    40,
                    "tools/call",
                    {
                        "name": "govern_check",
                        "arguments": {"run_revew": False},
                    },
                ),
            )
            assert resp_unk is not None
            payload_unk, is_err = _parse_tool_payload(resp_unk)
            self.assertTrue(is_err)
            self.assertIn("Unknown argument(s)", payload_unk["error"])
            self.assertIn("run_revew", payload_unk["error"])

            # Null value for typed argument
            resp_null = handle_request(
                root,
                _rpc(
                    41,
                    "tools/call",
                    {
                        "name": "govern_check",
                        "arguments": {"run_verify": None},
                    },
                ),
            )
            assert resp_null is not None
            payload_null, is_err = _parse_tool_payload(resp_null)
            self.assertTrue(is_err)
            self.assertIn("Null value not allowed", payload_null["error"])
            self.assertIn("run_verify", payload_null["error"])

    def test_mcp_stdio_subprocess_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")

            with subprocess.Popen(
                [sys.executable, "-m", "devgovern", "--root", str(root), "mcp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                encoding="utf-8",
            ) as proc:
                messages = [
                    _rpc(1, "initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}}),
                    _rpc(None, "notifications/initialized"),
                    _rpc(2, "tools/list"),
                    _rpc(3, "ping"),
                ]
                input_payload = "".join(json.dumps(m) + "\n" for m in messages)
                stdout_data, stderr_data = proc.communicate(input=input_payload, timeout=15)
                exit_code = proc.returncode

            self.assertEqual(exit_code, 0, msg=f"stderr={stderr_data}")
            lines = [ln for ln in stdout_data.splitlines() if ln.strip()]
            # 3 responses (initialize, tools/list, ping); notification produces none
            self.assertEqual(len(lines), 3, msg=f"stdout={stdout_data}")
            r1, r2, r3 = (json.loads(ln) for ln in lines)
            self.assertEqual(r1["id"], 1)
            self.assertEqual(r1["result"]["serverInfo"]["name"], "devgovern")
            self.assertEqual(r2["id"], 2)
            self.assertEqual(len(r2["result"]["tools"]), 6)
            self.assertEqual(r3["id"], 3)
            self.assertEqual(r3["result"], {})


class TestStage1InitCommand(unittest.TestCase):
    def test_init_idempotent_non_destructive_and_preserves_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)

            # Pre-existing CLAUDE.md and custom .govern.json
            claude_path = root / "CLAUDE.md"
            claude_path.write_text("# Existing Project Rules\n\nKeep code clean.\n", encoding="utf-8")
            custom_cfg = {"project": "my-custom-name", "verify": {"commands": [{"name": "t", "cmd": "pytest"}]}}
            (root / ".govern.json").write_text(json.dumps(custom_cfg), encoding="utf-8")

            # First init
            res1 = init_project(root)
            self.assertEqual(res1["actions"][".govern.json"], "skipped")
            self.assertEqual(res1["actions"][".govern/ledger.json"], "created")
            self.assertEqual(res1["actions"]["CLAUDE.md"], "appended")
            self.assertEqual(res1["actions"][".antigravity/rules.md"], "created")

            # Existing .govern.json untouched
            self.assertEqual(json.loads((root / ".govern.json").read_text(encoding="utf-8")), custom_cfg)
            # Existing CLAUDE.md content preserved + protocol appended once
            claude_text = claude_path.read_text(encoding="utf-8")
            self.assertIn("# Existing Project Rules", claude_text)
            self.assertEqual(claude_text.count(MARKER_START), 1)
            self.assertEqual(claude_text.count(MARKER_END), 1)
            # .antigravity/rules.md created with protocol
            ag_text = (root / ".antigravity" / "rules.md").read_text(encoding="utf-8")
            self.assertEqual(ag_text.count(MARKER_START), 1)

            # Second init: strictly idempotent, no duplication
            res2 = init_project(root)
            self.assertEqual(res2["actions"][".govern.json"], "skipped")
            self.assertEqual(res2["actions"][".govern/ledger.json"], "skipped")
            self.assertEqual(res2["actions"]["CLAUDE.md"], "skipped")
            self.assertEqual(res2["actions"][".antigravity/rules.md"], "skipped")
            self.assertEqual(claude_path.read_text(encoding="utf-8").count(MARKER_START), 1)
            self.assertEqual((root / ".antigravity" / "rules.md").read_text(encoding="utf-8").count(MARKER_START), 1)

    def test_init_fresh_project_creates_fail_closed_config_and_safe_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)

            # Install custom pre-existing hook first
            hook_path = root / ".git" / "hooks" / "pre-commit"
            hook_path.parent.mkdir(parents=True, exist_ok=True)
            hook_path.write_text("#!/bin/sh\necho custom hook\n", encoding="utf-8")

            res = init_project(root, install_hook=True, strict_hook=False)
            self.assertEqual(res["actions"][".govern.json"], "created")
            self.assertEqual(res["actions"][".git/hooks/pre-commit"], "refused")
            self.assertTrue(any("not overwritten" in w.lower() for w in res["warnings"]))
            # Custom hook preserved even if strict_hook is requested
            res_strict_custom = init_project(root, install_hook=True, strict_hook=True)
            self.assertEqual(res_strict_custom["actions"][".git/hooks/pre-commit"], "refused")
            self.assertIn("echo custom hook", hook_path.read_text(encoding="utf-8"))

            # Fail-Closed empty verify.commands in generated .govern.json
            cfg = json.loads((root / ".govern.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["project"], root.name)
            self.assertEqual(cfg["verify"]["commands"], [])

            # Remove custom hook, install advisory DevGovern hook, then upgrade to strict
            hook_path.unlink()
            # Mutate .govern.json and .govern/ledger.json to prove hook upgrade never touches them
            cfg["project"] = "preserved-project"
            (root / ".govern.json").write_text(json.dumps(cfg), encoding="utf-8")
            ledger_file = root / ".govern" / "ledger.json"
            ledger_before = ledger_file.read_text(encoding="utf-8")

            res_adv = init_project(root, install_hook=True, strict_hook=False)
            self.assertEqual(res_adv["actions"][".git/hooks/pre-commit"], "installed")
            adv_text = hook_path.read_text(encoding="utf-8")
            self.assertIn(HOOK_MARKER, adv_text)
            self.assertIn("python -m devgovern can integrate", adv_text)
            self.assertIn("git diff --quiet", adv_text)
            self.assertIn("git ls-files --others --exclude-standard", adv_text)
            self.assertIn('STRICT="${DEVGOVERN_STRICT:-0}"', adv_text)

            # Re-running same mode is skipped
            res_adv_again = init_project(root, install_hook=True, strict_hook=False)
            self.assertEqual(res_adv_again["actions"][".git/hooks/pre-commit"], "skipped")

            # Upgrading advisory -> strict updates hook in place without touching config or ledger
            res_strict = init_project(root, install_hook=True, strict_hook=True)
            self.assertEqual(res_strict["actions"][".git/hooks/pre-commit"], "updated")
            self.assertEqual(res_strict["actions"][".govern.json"], "skipped")
            self.assertEqual(res_strict["actions"][".govern/ledger.json"], "skipped")
            strict_text = hook_path.read_text(encoding="utf-8")
            self.assertIn(HOOK_MARKER, strict_text)
            self.assertIn('STRICT="${DEVGOVERN_STRICT:-1}"', strict_text)
            self.assertEqual(
                json.loads((root / ".govern.json").read_text(encoding="utf-8"))["project"],
                "preserved-project",
            )
            self.assertEqual(ledger_file.read_text(encoding="utf-8"), ledger_before)

    def test_init_hook_chmod_failure_records_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            with mock.patch("devgovern.init_cmd.os.chmod", side_effect=OSError("permission denied")):
                res = init_project(root, install_hook=True, strict_hook=False)
            self.assertEqual(res["actions"][".git/hooks/pre-commit"], "installed")
            self.assertTrue(any("executable" in w.lower() for w in res["warnings"]))

    def test_cli_init_json_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git_repo(root)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            res = subprocess.run(
                [sys.executable, "-m", "devgovern", "--root", str(root), "--json", "init", "--hook"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr.decode("utf-8", errors="replace"))
            payload = json.loads(res.stdout.decode("utf-8"))
            self.assertEqual(payload["actions"][".govern.json"], "created")
            self.assertEqual(payload["actions"][".git/hooks/pre-commit"], "installed")
            hook_text = (root / ".git" / "hooks" / "pre-commit").read_text(encoding="utf-8")
            self.assertIn('STRICT="${DEVGOVERN_STRICT:-0}"', hook_text)


if __name__ == "__main__":
    unittest.main()
