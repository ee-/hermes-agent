"""Shared progress reporter for whole-turn external CLI runtimes (Codex app-server, TurnRuntime plugins).

Sits at the seam between protocol-specific CLI adapters and Hermes display/liveness hooks.
Adapters translate wire JSON into five semantic calls (``on_thinking``, ``on_tool_started``,
``on_tool_completed``, ``on_message_delta``, ``on_commentary``); this module owns canonical
``ToolKind`` normalization to Hermes native tool names, shell-wrapper and worktree-``cd``
stripping, thinking-delta buffering/throttling, ACP late-title refinement, secret redaction
across previews/args/results, activity heartbeats, and callback error isolation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import re
import shlex
import time
from typing import Any

from agent.display import redact_tool_args_for_display
from agent.redact import redact_sensitive_text

logger = logging.getLogger(__name__)

_SHELL_TOOLS = frozenset({"exec_command", "terminal", "bash", "shell", "command", "execute"})
_GENERIC_TOOL_NAMES = frozenset({"", "tool", "unknown", "other", "acp_tool"})
# Standard ACP ToolKind enum + Codex static tool names -> Hermes canonical native tool names.
_CANONICAL_DISPLAY_NAMES: dict[str, str] = {
    "read": "read_file",
    "search": "search_files",
    "edit": "patch",
    "delete": "patch",
    "move": "patch",
    "execute": "terminal",
    "fetch": "web_search",
    "exec_command": "terminal",
    "apply_patch": "patch",
    "web_search": "web_search",
}
_SHELL_WRAPPER_RE = re.compile(r"^(?:/usr)?(?:/bin/)?(?:ba|z|da|k)?sh\s+-[a-zA-Z]*c\s+(.+)$", re.DOTALL)
_SET_PREAMBLE_RE = re.compile(r"^set\s+(?:-[a-zA-Z]+(?:\s+\w+)?\s*)+(?:&&|;|\n)\s*")
_CD_PREAMBLE_RE = re.compile(r"^cd\s+(?:\"[^\"]+\"|\x27[^\x27]+\x27|\S+)\s*(?:&&|;|\n)\s*")
_MD_PREFIX_RE = re.compile(r"^(?:[#>]+\s*|[-*•]\s+)+")
_MD_WRAP_RE = re.compile(r"^\*\*(.+?)\*\*$")
_MAX_PREVIEW = 120
_MAX_THINKING = 140
_STREAM_THINKING_MIN_CHARS = 80


@dataclass
class _OpenTool:
    name: str
    args: dict[str, Any]
    started_at: float
    preview: str | None


def canonical_display_name(tool_name: str) -> str:
    """Map standard external tool kinds/names to Hermes canonical native tool names for UI progress."""
    raw = (tool_name or "").strip()
    key = raw.lower()
    key = key.removeprefix("acp_")
    return _CANONICAL_DISPLAY_NAMES.get(key, raw or "tool")


def _compact(text: str, limit: int) -> str:
    line = " ".join(text.split())
    if not line:
        return ""
    return (line[: limit - 1] + "…") if len(line) > limit else line


def format_paths_preview(paths: Sequence[str], *, limit: int = 3) -> str | None:
    """Compact path list for tool previews (up to *limit* paths plus ``+N more``)."""
    clean = [p.strip() for p in paths if isinstance(p, str) and p.strip()]
    if not clean:
        return None
    head = ", ".join(clean[:limit])
    return f"{head}, +{len(clean) - limit} more" if len(clean) > limit else head


def unwrap_shell_command(command: str) -> str:
    """Strip outer ``/bin/bash -lc`` wrappers and leading ``set``/``cd <dir> &&`` boilerplate."""
    raw = (command or "").strip()
    if not raw:
        return ""
    try:
        tokens = shlex.split(raw)
        if len(tokens) >= 3 and re.fullmatch(r"(?:/usr)?(?:/bin/)?(?:ba|z|da|k)?sh", tokens[0]):
            if re.fullmatch(r"-[a-zA-Z]*c", tokens[1]):
                raw = tokens[2].strip()
    except ValueError:
        match = _SHELL_WRAPPER_RE.match(raw)
        if match:
            inner = match.group(1).strip()
            if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in ("\"", "\x27"):
                inner = inner[1:-1]
            elif inner[:1] in ("\"", "\x27"):
                inner = inner[1:]
            raw = inner.strip()
    while True:
        stripped = _SET_PREAMBLE_RE.sub("", raw, count=1)
        stripped = _CD_PREAMBLE_RE.sub("", stripped, count=1)
        if stripped == raw or not stripped:
            break
        raw = stripped
    return raw.strip()


def _clean_thinking_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _MD_PREFIX_RE.sub("", raw_line.strip()).strip()
        if not line:
            continue
        wrap = _MD_WRAP_RE.match(line)
        if wrap:
            line = wrap.group(1).strip()
        line = _compact(redact_sensitive_text(line, force=True), _MAX_THINKING)
        if line:
            lines.append(line)
    return lines


def _clean_preview(name: str, preview: str | None) -> str | None:
    if not preview:
        return None
    text = str(preview)
    norm = name.lower().removeprefix("acp_")
    if norm in _SHELL_TOOLS or _SHELL_WRAPPER_RE.match(text.strip()) or _CD_PREAMBLE_RE.match(text.strip()):
        text = unwrap_shell_command(text)
    cleaned = _compact(redact_sensitive_text(text, force=True), _MAX_PREVIEW)
    return cleaned or None


def _redact_args(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(args, dict) or not args:
        return {}
    norm = name.lower().removeprefix("acp_")
    if norm in _SHELL_TOOLS and isinstance(args.get("command"), str):
        args = {**args, "command": redact_sensitive_text(args["command"], force=True)}
    redacted = redact_tool_args_for_display(name, args)
    return redacted if isinstance(redacted, dict) else args


def _has_nonempty_values(args: dict[str, Any]) -> bool:
    return any(v not in (None, "", [], {}) for v in args.values())


class ExternalProgressReporter:
    """Normalises external CLI turn events into Hermes UI and subagent progress callbacks."""

    def __init__(
        self,
        agent: Any,
        *,
        source: str,
        clock: Callable[[], float] = time.monotonic,
        thinking_interval_s: float = 1.5,
        touch_activity: bool = True,
    ) -> None:
        self._agent = agent
        self._source = source
        self._clock = clock
        self._thinking_interval_s = thinking_interval_s
        self._touch_activity_enabled = touch_activity
        self._thinking_buf = ""
        self._pending_thinking_line = ""
        self._last_thinking_emit: float | None = None
        self._last_thinking_line = ""
        self._open_tools: dict[str, _OpenTool] = {}

    @property
    def _is_subagent(self) -> bool:
        return bool(getattr(self._agent, "_delegate_depth", 0) > 0 or getattr(self._agent, "is_subagent", False))

    def _call(self, attr: str, *args: Any, **kwargs: Any) -> None:
        fn = getattr(self._agent, attr, None)
        if not callable(fn):
            return
        try:
            fn(*args, **kwargs)
        except Exception:
            logger.debug("%s: %s callback raised", self._source, attr, exc_info=True)

    def _touch(self, label: str) -> None:
        if self._touch_activity_enabled:
            self._call("_touch_activity", f"{self._source}: {label}")

    def _can_emit_thinking(self, now: float) -> bool:
        if self._last_thinking_emit is None:
            return True
        return (now - self._last_thinking_emit) >= self._thinking_interval_s

    def _emit_thinking_line(self, line: str, *, force: bool = False) -> None:
        if not line or line == self._last_thinking_line:
            return
        now = self._clock()
        if not force and not self._can_emit_thinking(now):
            self._pending_thinking_line = line
            return
        self._pending_thinking_line = ""
        self._last_thinking_line = line
        self._last_thinking_emit = now
        self._call("tool_progress_callback", "_thinking", line)

    def _drain_thinking_buf(self, *, force: bool = False) -> None:
        if force:
            lines = _clean_thinking_lines(self._thinking_buf)
            self._thinking_buf = ""
            candidate = lines[-1] if lines else self._pending_thinking_line
            if candidate:
                self._emit_thinking_line(candidate, force=True)
            return

        if "\n" in self._thinking_buf:
            head, tail = self._thinking_buf.rsplit("\n", 1)
            self._thinking_buf = tail
            lines = _clean_thinking_lines(head)
            if lines:
                self._emit_thinking_line(lines[-1], force=False)
            return

        stripped = self._thinking_buf.strip()
        if len(stripped) >= _STREAM_THINKING_MIN_CHARS and self._can_emit_thinking(self._clock()):
            cut = stripped.rfind(" ", 0, _MAX_THINKING)
            if cut > 20:
                chunk, remainder = stripped[:cut], stripped[cut + 1 :]
                lines = _clean_thinking_lines(chunk)
                if lines:
                    self._thinking_buf = remainder
                    self._emit_thinking_line(lines[-1], force=False)
        elif self._pending_thinking_line and self._can_emit_thinking(self._clock()):
            self._emit_thinking_line(self._pending_thinking_line, force=False)

    def on_thinking(self, delta: str) -> None:
        """Record a streaming reasoning/thinking delta."""
        if not isinstance(delta, str) or not delta:
            return
        self._touch("thinking")
        self._call("_fire_reasoning_delta", delta)
        if not self._is_subagent:
            return
        self._thinking_buf += delta
        self._drain_thinking_buf(force=False)

    def on_tool_started(
        self,
        call_id: str,
        name: str,
        preview: str | None = None,
        args: dict[str, Any] | None = None,
    ) -> None:
        """Record a tool start or an in-progress preview refinement (e.g. ACP tool_call_update)."""
        raw_name = (name or "").strip()
        # ACP ToolKind="think" is reasoning, not a Hermes tool: route to subagent _thinking.
        if raw_name.lower().removeprefix("acp_") == "think":
            if preview:
                self.on_commentary(str(preview))
            return

        self._drain_thinking_buf(force=True)
        prior = self._open_tools.get(call_id) if call_id else None
        if prior is not None:
            effective_name = prior.name if raw_name.lower() in _GENERIC_TOOL_NAMES else raw_name
            redacted_new = _redact_args(effective_name, args)
            merged_args = redacted_new if _has_nonempty_values(redacted_new) else prior.args
            cleaned = _clean_preview(effective_name, preview)
            prior.name = effective_name
            prior.args = merged_args
            if cleaned and cleaned != prior.preview:
                prior.preview = cleaned
                display_name = canonical_display_name(effective_name)
                self._touch(f"{display_name}: {cleaned[:60]}")
                self._call("tool_progress_callback", "tool.started", display_name, cleaned, merged_args)
            return

        tool_name = raw_name or "tool"
        display_name = canonical_display_name(tool_name)
        shown_args = _redact_args(tool_name, args)
        cleaned = _clean_preview(tool_name, preview)
        if call_id:
            self._open_tools[call_id] = _OpenTool(
                name=tool_name, args=shown_args, started_at=self._clock(), preview=cleaned,
            )
        self._touch(f"{display_name}: {cleaned[:60]}" if cleaned else display_name)
        self._call("tool_progress_callback", "tool.started", display_name, cleaned, shown_args)
        if call_id:
            self._call("tool_start_callback", call_id, tool_name, shown_args)

    def on_tool_completed(
        self,
        call_id: str,
        name: str = "",
        *,
        preview: str | None = None,
        duration: float | None = None,
        is_error: bool = False,
        result: str | None = None,
        args: dict[str, Any] | None = None,
    ) -> None:
        """Record tool completion, preserving started args/name and refining late previews."""
        raw_name = (name or "").strip()
        if raw_name.lower().removeprefix("acp_") == "think":
            return

        prior = self._open_tools.pop(call_id, None) if call_id else None
        if prior is not None:
            tool_name = prior.name if raw_name.lower() in _GENERIC_TOOL_NAMES else raw_name
        else:
            tool_name = raw_name or "tool"

        redacted_incoming = _redact_args(tool_name, args)
        if prior is not None and _has_nonempty_values(prior.args):
            effective_args = prior.args
        elif _has_nonempty_values(redacted_incoming):
            effective_args = redacted_incoming
        else:
            effective_args = prior.args if prior is not None else redacted_incoming

        display_name = canonical_display_name(tool_name)
        if preview and (prior is None or not prior.preview):
            cleaned = _clean_preview(tool_name, preview)
            if cleaned:
                self._call("tool_progress_callback", "tool.started", display_name, cleaned, effective_args)

        effective_duration = duration if duration is not None else (
            max(0.0, self._clock() - prior.started_at) if prior is not None else None
        )
        redacted_result = redact_sensitive_text(result, force=True) if isinstance(result, str) and result else result
        self._touch(f"{display_name} done")
        self._call(
            "tool_progress_callback",
            "tool.completed",
            display_name,
            None,
            None,
            duration=effective_duration,
            is_error=bool(is_error),
            result=redacted_result,
        )
        if call_id:
            self._call("tool_complete_callback", call_id, tool_name, effective_args, redacted_result or "")

    def on_message_delta(self, delta: str) -> None:
        """Record a streaming assistant text delta."""
        if not isinstance(delta, str) or not delta:
            return
        self._touch("responding")
        self._call("_fire_stream_delta", delta)

    def on_commentary(self, text: str) -> None:
        """Record completed interim narration as a subagent thinking preview."""
        if not isinstance(text, str) or not text or not self._is_subagent:
            return
        self._drain_thinking_buf(force=True)
        lines = _clean_thinking_lines(text)
        if lines:
            self._emit_thinking_line(lines[0], force=True)

    def flush(self) -> None:
        """Flush any buffered thinking preview at turn or reasoning-block end."""
        if self._is_subagent:
            self._drain_thinking_buf(force=True)
