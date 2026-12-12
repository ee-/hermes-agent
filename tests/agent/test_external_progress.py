"""Interface-level tests for agent.external_progress and TurnRuntime integration."""

from __future__ import annotations

from types import SimpleNamespace

from agent import turn_runtime
from agent.external_progress import (
    ExternalProgressReporter,
    canonical_display_name,
    format_paths_preview,
    unwrap_shell_command,
)
from agent.turn_runtime import TurnRuntimeContext, TurnRuntimeProvider, TurnRuntimeResult


def _fake_agent(*, delegate_depth: int = 1):
    log = {
        "progress": [],
        "stream": [],
        "reasoning": [],
        "tool_start": [],
        "tool_complete": [],
        "activity": [],
    }
    agent = SimpleNamespace(
        _delegate_depth=delegate_depth,
        tool_progress_callback=lambda *a, **kw: log["progress"].append((a, kw)),
        _fire_stream_delta=lambda t: log["stream"].append(t),
        _fire_reasoning_delta=lambda t: log["reasoning"].append(t),
        tool_start_callback=lambda cid, name, args: log["tool_start"].append((cid, name, args)),
        tool_complete_callback=lambda cid, name, args, res: log["tool_complete"].append((cid, name, args, res)),
        _touch_activity=lambda desc: log["activity"].append(desc),
    )
    return agent, log


def test_canonical_display_name_maps_standard_and_acp_prefixed_kinds():
    assert canonical_display_name("read") == "read_file"
    assert canonical_display_name("acp_read") == "read_file"
    assert canonical_display_name("search") == "search_files"
    assert canonical_display_name("edit") == "patch"
    assert canonical_display_name("execute") == "terminal"
    assert canonical_display_name("fetch") == "web_search"
    assert canonical_display_name("exec_command") == "terminal"
    assert canonical_display_name("apply_patch") == "patch"
    assert canonical_display_name("mcp.custom.tool") == "mcp.custom.tool"


def test_think_tool_kind_routes_to_subagent_thinking_not_tool_started():
    agent, log = _fake_agent(delegate_depth=1)
    rep = ExternalProgressReporter(agent, source="acp")
    rep.on_tool_started("t1", "think", preview="Evaluating invariants", args={})
    rep.on_tool_completed("t1", "think")
    assert log["progress"] == [(("_thinking", "Evaluating invariants"), {})]
    assert log["tool_start"] == []
    assert log["tool_complete"] == []


def test_unwrap_shell_command_strips_wrappers_and_worktree_cd_preamble():
    assert unwrap_shell_command("/bin/bash -lc \"sed -n 1,120p foo.py; echo ok\"") == "sed -n 1,120p foo.py; echo ok"
    assert unwrap_shell_command("/bin/sh -c 'pytest -q tests/'") == "pytest -q tests/"
    assert (
        unwrap_shell_command(
            "/bin/bash -lc \"cd /home/hermes/repos/semi-moves/.worktrees/subagent-sa-0-8b294ff8 && rg -n 'fab_workbook|wait_'\""
        )
        == "rg -n 'fab_workbook|wait_'"
    )
    assert (
        unwrap_shell_command("set -euo pipefail; cd \"/tmp/my worktree\" && pytest -q tests/test_x.py")
        == "pytest -q tests/test_x.py"
    )
    assert unwrap_shell_command("pytest -q") == "pytest -q"


def test_format_paths_preview():
    assert format_paths_preview([]) is None
    assert format_paths_preview(["a.py", "b.py"]) == "a.py, b.py"
    assert format_paths_preview(["a.py", "b.py", "c.py", "d.py"]) == "a.py, b.py, c.py, +1 more"


def test_thinking_throttle_respects_interval_including_t_zero_and_word_boundaries():
    now = [0.0]
    agent, log = _fake_agent(delegate_depth=1)
    rep = ExternalProgressReporter(agent, source="codex", clock=lambda: now[0], thinking_interval_s=2.0)

    rep.on_thinking("**Inspecting schedule tests**\n")
    assert log["progress"] == [(("_thinking", "Inspecting schedule tests"), {})]

    now[0] = 0.5
    rep.on_thinking("Step 1 checking parser\nStep 2 checking fixtures\n")
    assert len(log["progress"]) == 1

    now[0] = 2.1
    rep.on_thinking("Step 3 checking runner\n")
    assert log["progress"][-1] == (("_thinking", "Step 3 checking runner"), {})

    now[0] = 4.5
    rep.on_thinking("Short chunk under 80 chars")
    assert len(log["progress"]) == 2
    rep.on_thinking(" plus enough extra words to cross the eighty character threshold cleanly without splitting")
    assert len(log["progress"]) == 3
    emitted = log["progress"][-1][0][1]
    assert not emitted.endswith("splitt")
    rep.flush()
    assert len(log["progress"]) == 4


def test_centralized_secret_redaction_covers_preview_args_result_and_thinking():
    agent, log = _fake_agent(delegate_depth=1)
    rep = ExternalProgressReporter(agent, source="acp")
    secret = "sk-proj-1234567890abcdefghijklmnopqrstuvwxyz"

    rep.on_thinking(f"Using key {secret}\n")
    rep.on_tool_started("t1", "exec_command", preview=f"curl -H \"Authorization: Bearer {secret}\"", args={"command": f"echo {secret}"})
    rep.on_tool_completed("t1", "exec_command", result=f"leaked {secret}")

    assert secret not in str(log["progress"])
    assert secret not in str(log["tool_start"])
    assert secret not in str(log["tool_complete"])


def test_tool_completed_preserves_started_args_and_canonical_progress_names():
    now = [10.0]
    agent, log = _fake_agent(delegate_depth=1)
    rep = ExternalProgressReporter(agent, source="codex", clock=lambda: now[0])

    rep.on_tool_started("c1", "exec_command", preview="pytest -q", args={"command": "pytest -q", "cwd": "/repo"})
    assert log["progress"][0][0][1] == "terminal"
    assert log["tool_start"][0][1] == "exec_command"

    now[0] = 11.5
    rep.on_tool_completed("c1", "exec_command", result="ok", args={"command": "", "cwd": ""})
    assert log["progress"][-1][0][1] == "terminal"
    assert log["progress"][-1][1]["duration"] == 1.5
    assert log["tool_complete"][-1] == ("c1", "exec_command", {"command": "pytest -q", "cwd": "/repo"}, "ok")


def test_turn_runtime_context_normalizes_plugin_progress_and_thinking(tmp_path, monkeypatch):
    class _ProbeRuntime(TurnRuntimeProvider):
        @property
        def name(self) -> str:
            return "probe_acp"

        def run_turn(self, ctx: TurnRuntimeContext) -> TurnRuntimeResult:
            ctx.emit_tool_progress("_thinking", "Checking config\n")
            ctx.emit_tool_progress("tool.started", "read", "", {}, call_id="c1")
            ctx.emit_tool_progress("tool.completed", "", "src/app.py", {"path": "src/app.py"}, call_id="c1")
            ctx.emit_delta("done")
            return TurnRuntimeResult(response="done")

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  turn_runtime: probe_acp\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    turn_runtime._reset_for_tests()
    try:
        turn_runtime.register_provider(_ProbeRuntime())
        agent, log = _fake_agent(delegate_depth=1)
        agent.session_cwd = str(tmp_path)
        agent.session_id = "s1"
        agent._profile_name = "gemini"
        agent._delegate_profile_home = tmp_path
        agent._interrupt_requested = False
        agent._drain_pending_steer = lambda: None
        state = SimpleNamespace(
            original_user_message="inspect",
            effective_task_id="t1",
            final_response="",
            failed=False,
            interrupted=False,
            _turn_exit_reason="",
        )
        assert turn_runtime.run_configured_turn_runtime(agent, state) is True
        assert state.final_response == "done"
        assert (("_thinking", "Checking config"), {}) in log["progress"]
        started = [a for a, _ in log["progress"] if a[0] == "tool.started"]
        assert started[-1][1] == "read_file"
        assert started[-1][2] == "src/app.py"
    finally:
        turn_runtime._reset_for_tests()
