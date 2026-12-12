"""Personal gemini worker. Each delegation runs one read-only expert task in the official AGY runtime."""
import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import tempfile

logger = logging.getLogger(__name__)


async def _task(agent, task, cwd):
    # Keep the CLI's own authentication. Never forward Hermes model credentials.
    env = {k: os.environ[k] for k in ("HOME", "PATH", "USER", "LANG", "XDG_RUNTIME_DIR") if k in os.environ}
    proc = await asyncio.create_subprocess_exec(
        str(Path.home() / ".local/bin/agy"), "acp", "--sandbox", cwd=cwd, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, start_new_session=True, limit=4 * 1024 * 1024,  # detached-spawn: ok — awaited with 300s timeout and group kill in finally
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("AGY stdio pipes unavailable")
    stdin, stdout = proc.stdin, proc.stdout
    chunks = []

    def send(**msg):
        stdin.write((json.dumps(dict(jsonrpc="2.0", **msg)) + "\n").encode())

    async def call(i, method, **params):
        send(id=i, method=method, params=params)
        while True:
            line = await stdout.readline()
            if not line:
                raise RuntimeError("AGY disconnected")
            msg = json.loads(line)
            if "method" not in msg:
                if msg.get("id") != i:
                    continue
                if "error" in msg:
                    raise RuntimeError(str(msg["error"].get("message", "ACP error"))[:300])
                return msg["result"]
            if "id" in msg:
                if msg["method"] == "session/request_permission":
                    send(id=msg["id"], result={"outcome": {"outcome": "cancelled"}})
                else:
                    send(id=msg["id"], error={"code": -32601, "message": "Unsupported"})
            u = msg.get("params", {}).get("update", {})
            kind = u.get("sessionUpdate")
            if kind == "agent_message_chunk":
                text = u["content"].get("text", "")
                chunks.append(text)
                agent._fire_stream_delta(text)
            elif kind == "tool_call" and agent.tool_progress_callback:
                agent.tool_progress_callback("tool.started", "agy_" + str(u.get("kind", "tool")), str(u.get("title", ""))[:160], {})
            elif kind == "tool_call_update" and u.get("status") in ("completed", "failed") and agent.tool_progress_callback:
                agent.tool_progress_callback("tool.completed", "agy_" + str(u.get("kind", "tool")), "", {}, is_error=u["status"] == "failed")

    async def run():
        await call(1, "initialize", protocolVersion=1, clientCapabilities={})
        session = await call(2, "session/new", cwd=cwd, mcpServers=[])
        sid = session["sessionId"]
        prompt = task
        i = 3
        while prompt:
            result = await call(i, "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": prompt}])
            if result.get("stopReason") != "end_turn":
                raise RuntimeError(str(result.get("stopReason")))
            prompt = agent._drain_pending_steer()
            i += 1
        if not "".join(chunks).strip():
            raise RuntimeError("No AGY answer")
        return "".join(chunks)

    future = asyncio.create_task(run())
    try:
        async with asyncio.timeout(300):
            while not future.done():
                if agent._interrupt_requested:
                    raise InterruptedError("AGY stopped")
                await asyncio.wait([future], timeout=0.25)
            return future.result()
    finally:
        future.cancel()
        await asyncio.gather(future, return_exceptions=True)
        if proc.returncode is None:
            killpg = getattr(os, "killpg", None)
            sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
            try:
                if killpg is not None:
                    killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                await asyncio.wait_for(proc.wait(), 4)
            except TimeoutError:
                if killpg is not None:
                    killpg(proc.pid, sigkill)
                else:
                    proc.kill()
                try:
                    await asyncio.wait_for(proc.wait(), 4)
                except TimeoutError:
                    pass
            except ProcessLookupError:
                pass


def run_worker(agent, s):
    try:
        if not isinstance(s.original_user_message, str):
            raise ValueError("AGY requires a text task")
        from tools.terminal_tool import get_session_cwd
        raw_cwd = agent.session_cwd or get_session_cwd(s.effective_task_id)
        cwd_path = Path(raw_cwd).resolve() if raw_cwd else None
        use_repo_cwd = (
            cwd_path is not None
            and cwd_path.is_dir()
            and cwd_path not in (Path.home().resolve(), Path("/"))
        )
        prefix = (
            "Read-only expert task (research, code review, or bug diagnosis). "
            "Use web search and/or inspect files in the workspace as needed. "
            "Do not edit files or bypass the sandbox. Cite sources or file paths and line numbers.\n"
        )
        if use_repo_cwd:
            text = asyncio.run(_task(agent, prefix + s.original_user_message, str(cwd_path)))
        else:
            with tempfile.TemporaryDirectory() as tmp_cwd:
                text = asyncio.run(_task(agent, prefix + s.original_user_message, tmp_cwd))
        s.final_response = text
        s._turn_exit_reason = "text_response(agy)"
    except InterruptedError:
        s.interrupted = True
        s._turn_exit_reason = "interrupted"
    except Exception as exc:
        logger.exception("AGY task failed")
        s.failed = True
        s._turn_exit_reason = "agy_task_failed"
        s.final_response = f"AGY task failed: {type(exc).__name__}: {exc}"
