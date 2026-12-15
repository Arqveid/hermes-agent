"""The drain binds network-wait evidence only for a native foreground Telegram turn, under the claim's own fence,
for its own top-level agent; /status reads it back for the caller's conversation without writing anything."""
from types import SimpleNamespace

import pytest

from agent.turn_wait_evidence import admission_wait
from gateway.config import Platform
from gateway import session_ingress
from persistence.authority.admissions import AdmissionWait


class _Admissions:
    def __init__(self):
        self.calls = []

    def record_wait(self, **kw):
        self.calls.append(("record", kw))

    def clear_wait(self, **kw):
        self.calls.append(("clear", kw))


def _authority(admissions, lineage=None):
    lineage = lineage or {"tip": "root", "root": "root"}
    return SimpleNamespace(epoch=7, logical_owner=lambda sid: lineage.get(sid, sid), _store=SimpleNamespace(admissions=admissions))


def _row(**payload):
    return {"admission_id": "adm1", "generation": 3, "payload": payload or {"native_text_v1": {"text": "secret words"}}}


def _bound(monkeypatch, authority, row, platform=Platform.TELEGRAM, internal=False):
    monkeypatch.setattr(session_ingress, "authority_persistence", lambda a: a._store)
    with session_ingress._wait_evidence(authority, SimpleNamespace(session_id="root"), row,
                                        SimpleNamespace(platform=platform), SimpleNamespace(internal=internal)):
        return admission_wait.get()


def test_a_native_telegram_turn_binds_its_claims_fence(monkeypatch):
    admissions = _Admissions()
    binding = _bound(monkeypatch, _authority(admissions), _row())
    assert admission_wait.get() is None  # bound only for the turn
    agent = SimpleNamespace(platform="telegram", _delegate_depth=0, session_id="tip")  # compressed mid-turn
    assert binding.owns(agent)
    binding.record(10.0, 70.0)
    binding.clear()
    fence = {"epoch": 7, "admission_id": "adm1", "generation": 3}
    assert admissions.calls == [("record", {**fence, "reason": "route_unreachable", "first_observed_at": 10.0, "deadline_at": 70.0}),
                                ("clear", fence)]
    assert "secret" not in repr(admissions.calls)


def test_subagents_other_lineages_and_platforms_are_not_this_turn(monkeypatch):
    binding = _bound(monkeypatch, _authority(_Admissions()), _row())
    assert not binding.owns(SimpleNamespace(platform="telegram", _delegate_depth=1, session_id="tip"))
    assert not binding.owns(SimpleNamespace(platform="subagent", _delegate_depth=0, session_id="tip"))
    assert not binding.owns(SimpleNamespace(platform="telegram", _delegate_depth=0, session_id="sibling"))


def test_unsupported_rows_bind_nothing(monkeypatch):
    authority = _authority(_Admissions())
    assert _bound(monkeypatch, authority, _row(text="api"), platform=Platform.TELEGRAM) is None
    assert _bound(monkeypatch, authority, _row(), platform=Platform.API_SERVER) is None
    assert _bound(monkeypatch, authority, _row(), platform=Platform.DISCORD) is None
    assert _bound(monkeypatch, authority, _row(), internal=True) is None
    assert _bound(monkeypatch, authority, {**_row(), "generation": None}) is None


def _status_runner(monkeypatch, waits, statuses):
    rows = [SimpleNamespace(admission_id=f"a{i}", status=s) for i, s in enumerate(statuses)]
    reads = []

    class _Reads:
        def list(self, *, session_id):
            reads.append(("list", session_id))
            return rows if session_id == "root" else []

        def wait(self, *, admission_id):
            reads.append(("wait", admission_id))
            return waits.get(admission_id)
    authority = _authority(_Reads())
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: authority)
    monkeypatch.setattr("gateway.session_persistence.authority_persistence", lambda a: a._store)
    return reads


def _wait(state):
    return AdmissionWait(admission_id="a0", owner_epoch=1, generation=1, reason="route_unreachable",
                         first_observed_at=0.0, deadline_at=3600.0, claim_status=state)


def _lines():
    from gateway.slash_commands_status import GatewayStatusCommandsMixin
    return lambda sid: GatewayStatusCommandsMixin._status_wait_lines(SimpleNamespace(), sid)


def test_status_reports_the_record_not_current_connectivity(monkeypatch):
    reads = _status_runner(monkeypatch, {"a0": _wait("started")}, ["started"])
    lines = _lines()("tip")
    assert len(lines) == 1 and "Network wait recorded" in lines[0] and "original limit" in lines[0]
    assert "unreachable since" not in lines[0]
    assert "restart" not in lines[0] and "resume" not in lines[0]
    assert "192.0.2" not in lines[0] and "offline" not in lines[0].lower()
    assert reads == [("list", "root"), ("wait", "a0")]


def test_status_reports_an_unresolved_turn_without_inferring_when_it_stopped(monkeypatch):
    _status_runner(monkeypatch, {"a0": _wait("unknown")}, ["unknown"])
    lines = _lines()("tip")
    assert len(lines) == 1 and "Unresolved turn" in lines[0] and "network wait recorded" in lines[0]
    assert not any(word in lines[0] for word in ("restart", "resume", "stopped during"))


def test_status_shows_nothing_without_a_wait_or_on_a_read_failure(monkeypatch):
    _status_runner(monkeypatch, {}, ["started", "queued"])
    assert _lines()("tip") == []

    def broken(runner):
        raise RuntimeError("store down")
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: SimpleNamespace(
        logical_owner=broken, _store=None))
    assert _lines()("tip") == []


@pytest.mark.asyncio
async def test_status_reads_only_the_selected_telegram_session(monkeypatch):
    from dataclasses import replace
    from unittest.mock import AsyncMock
    from tests.gateway.test_status_command import _make_event, _runner_with_session_override

    runner = _runner_with_session_override({"model": "local", "provider": "custom"}, last_prompt_tokens=0)
    runner._resolve_route_context = AsyncMock(return_value=None)
    runner._status_egress_lines = lambda source: []
    runner._status_account_usage_lines = lambda source, provider: []
    selected = runner.session_store.get_or_create_session
    selected.return_value = replace(selected.return_value, session_id="tip")
    reads = _status_runner(monkeypatch, {"a0": _wait("started")}, ["started"])
    telegram = _make_event("/status")
    assert "Network wait recorded" in await runner._handle_status_command(telegram)
    assert reads == [("list", "root"), ("wait", "a0")]

    reads.clear()
    discord = _make_event("/status", platform=Platform.DISCORD)
    assert "Network wait recorded" not in await runner._handle_status_command(discord)
    assert not reads

    selected.return_value = replace(selected.return_value, session_id="other")
    assert "Network wait recorded" not in await runner._handle_status_command(telegram)
    assert reads == [("list", "other")]


def test_every_locale_translates_both_wait_lines_with_their_placeholders():
    from pathlib import Path
    import hermes_yaml as yaml
    packs = sorted(Path(__file__).resolve().parents[2].joinpath("locales").glob("*.yaml"))
    packs = [p for p in packs if not p.name.endswith(".tui.yaml")]
    status = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8"))["gateway"]["status"] for p in packs}
    assert "en" in status and len(status) > 1
    for lang, lines in status.items():
        assert {"{since}", "{deadline}"} <= set(_fields(lines["network_wait"])), lang
        assert _fields(lines["network_wait_interrupted"]) == ["{since}"], lang
        if lang != "en":
            assert lines["network_wait"] != status["en"]["network_wait"], lang
            assert lines["network_wait_interrupted"] != status["en"]["network_wait_interrupted"], lang


def _fields(text):
    import re
    return re.findall(r"\{[a-z_]+\}", text)
