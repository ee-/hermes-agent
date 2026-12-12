"""Regression tests for live Codex app-server events.

The history projector is completion-only. These tests protect the parallel
display bridge (make_codex_app_server_event_bridge) that makes deltas and
tool cards visible before resume: it fires both the tool_progress bubbles
AND the authoritative stable-ID tool_start/tool_complete callbacks the TUI
tool cards depend on.

Grafted from PR #65412 (@HaiderSultanArc) onto the merged bridge.
"""

from types import SimpleNamespace

from agent.codex_runtime import (
    _codex_item_completion_payload,
    make_codex_app_server_event_bridge,
)
from agent.transports.codex_event_projector import _deterministic_call_id


def _recording_agent():
    calls = {
        "stream": [],
        "reasoning": [],
        "tool_progress": [],
        "tool_start": [],
        "tool_complete": [],
    }
    agent = SimpleNamespace(
        _fire_stream_delta=lambda text: calls["stream"].append(text),
        _fire_reasoning_delta=lambda text: calls["reasoning"].append(text),
        tool_progress_callback=lambda *args, **kwargs: calls["tool_progress"].append((
            args,
            kwargs,
        )),
        tool_start_callback=lambda call_id, name, args: calls["tool_start"].append((
            call_id,
            name,
            args,
        )),
        tool_complete_callback=lambda call_id, name, args, result: calls[
            "tool_complete"
        ].append((call_id, name, args, result)),
        _emit_interim_assistant_message=None,
        show_commentary=True,
    )
    return agent, calls






def test_stable_ids_match_history_projector():
    """The bridge's stable call ids mirror CodexEventProjector so a live
    TUI tool card correlates with the projected history entry after
    resume."""
    agent, calls = _recording_agent()
    bridge = make_codex_app_server_event_bridge(agent)

    mcp = {
        "type": "mcpToolCall",
        "id": "m1",
        "server": "filesystem",
        "tool": "read",
        "arguments": {"path": "a.py"},
    }
    bridge({"method": "item/started", "params": {"item": mcp}})
    call_id, name, args = calls["tool_start"][0]
    assert call_id == _deterministic_call_id("mcp__filesystem__read", "m1")
    assert name == "mcp.filesystem.read"
    assert args == {"path": "a.py"}

    calls["tool_start"].clear()
    patch = {
        "type": "fileChange",
        "id": "p1",
        "changes": [{"kind": {"type": "add"}, "path": "a.py"}],
    }
    bridge({"method": "item/started", "params": {"item": patch}})
    call_id, name, args = calls["tool_start"][0]
    assert call_id == _deterministic_call_id("apply_patch", "p1")
    assert name == "apply_patch"
    assert args == {"changes": [{"kind": "add", "path": "a.py"}]}


def test_failed_command_result_and_error_flag_are_preserved():
    agent, calls = _recording_agent()
    bridge = make_codex_app_server_event_bridge(agent)
    item = {
        "type": "commandExecution",
        "id": "failed",
        "command": "false",
        "aggregatedOutput": "boom",
        "exitCode": 2,
    }

    bridge({"method": "item/completed", "params": {"item": item}})

    result, is_error = _codex_item_completion_payload(item)
    assert result == "[exit 2]\nboom"
    assert is_error is True
    assert calls["tool_progress"][0][1]["is_error"] is True
    assert calls["tool_complete"][0][3] == "[exit 2]\nboom"






def test_subagent_reasoning_commentary_and_shell_preview_are_canonical():
    agent, calls = _recording_agent()
    agent._delegate_depth = 1
    activity = []
    agent._touch_activity = activity.append
    bridge = make_codex_app_server_event_bridge(agent)

    bridge({
        "method": "item/reasoning/summaryTextDelta",
        "params": {"delta": "**Inspecting tests/experiment/test_schedule.py**\n"},
    })
    assert (("_thinking", "Inspecting tests/experiment/test_schedule.py"), {}) in calls["tool_progress"]
    assert "codex app-server: item/reasoning/summaryTextDelta" in activity

    bridge({
        "method": "item/started",
        "params": {
            "item": {
                "type": "commandExecution",
                "id": "cmd1",
                "command": '/bin/bash -lc "cd /home/hermes/repos/semi-moves/.worktrees/sa-0 && rg -n fab_workbook"',
                "cwd": "/tmp",
            }
        },
    })
    tool_events = [a for a, _ in calls["tool_progress"] if a and a[0] == "tool.started"]
    assert tool_events[-1][1] == "terminal"
    assert tool_events[-1][2] == "rg -n fab_workbook"

    bridge({
        "method": "item/completed",
        "params": {"item": {"type": "commandExecution", "id": "cmd1", "exitCode": 0, "aggregatedOutput": "ok"}},
    })
    assert "rg -n fab_workbook" in calls["tool_complete"][-1][2]["command"]

    bridge({"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": "Running tests\nMore"}}})
    assert (("_thinking", "Running tests"), {}) in calls["tool_progress"]

    calls["tool_progress"].clear()
    agent.show_commentary = False
    bridge({"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": "Hidden"}}})
    assert calls["tool_progress"] == []
