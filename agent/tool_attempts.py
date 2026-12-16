"""Bind registry attempts to the flushed assistant request, never to the agent's next turn."""

from contextlib import contextmanager
from threading import Event
from uuid import uuid4

from agent.agent_init_session import agent_interface
from session_rules.turns import TOOL_CALL_UIDS, coalesce_tool_call_id, message_uid_or_none
from tools.context import CallIds, before_tool_handler


@contextmanager
def record_tool_attempts(agent, request):
    lease = getattr(agent, "_active_session_turn_lease_holder", None)
    store = agent_interface(agent) if lease and not getattr(agent, "_persist_disabled", False) else None
    session_id = getattr(agent, "session_id", None)
    message_uid = message_uid_or_none(request)
    call_ids = {coalesce_tool_call_id(tc) for tc in request.get("tool_calls") or ()}
    calls = dict(request.get(TOOL_CALL_UIDS) or {})
    closed = Event()
    failures = []

    def record(ids: CallIds) -> None:
        call_id = ids.tool_call_id
        if ids.session_id != session_id or not call_id or call_id not in call_ids:
            return
        if closed.is_set() or failures:
            raise RuntimeError("Tool not started: request no longer active")
        try:
            uid = calls.get(call_id)
            if not (store is not None and message_uid and isinstance(uid, str) and store.messages.record_tool_attempt(
                session_id, message_uid=message_uid, call_id=call_id, call_uid=uid,
                attempt_uid=uuid4().hex, turn_lease_holder=lease,
            )):
                raise RuntimeError("Tool request no longer matches the transcript")
        except Exception as exc:
            from storage_errors import classify_persistence_error
            failures.append(classify_persistence_error(exc))
            raise RuntimeError("Tool not started: could not record dispatch") from exc
        if closed.is_set():
            raise RuntimeError("Tool not started: request no longer active")

    token = before_tool_handler.set(record if store is not None else None)
    try:
        yield
    finally:
        closed.set()
        before_tool_handler.reset(token)
        if failures:
            agent._incremental_persistence_failed = True
            agent._last_persistence_error_cause = failures[0]
