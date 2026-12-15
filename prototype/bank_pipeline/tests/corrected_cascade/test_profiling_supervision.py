"""
PR 47 Step 3A revision 2: the profiling run under its registered limits, on
fixtures with short synthetic deadlines (no real corrected fit). A step over
its limit, or over what is left of the total, is stopped with its whole
process tree (a CBC stand-in child included) and recorded with the permitted
progress it reported; an interruption stops every worker and still writes an
incomplete record; nothing fitted is persisted. Executability only: no
fixture number is a result.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import time
from pathlib import Path

import pytest

from corrected_cascade import execution as EX
from corrected_cascade import profiling as P
from tests.support import graph_world as GW


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (GW.SCRIPT_ENV, GW.FAIL_ENV, GW.SLOW_ENV, GW.PREDICTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    yield
    GW.restore()


def _alive(pid: int) -> bool:
    if os.name == "nt":                             # never os.kill(pid, 0) on Windows: 0 is CTRL_C_EVENT
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)    # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                            # a zombie awaiting its reaper is not running
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] not in ("Z", "X")
    except OSError:
        return True


def _workers_left():
    """Profiling workers still running (other tests' joblib workers are not counted)."""
    return [p for p in multiprocessing.active_children()
            if getattr(p, "_target", None) in (P._serial_worker, P._probe_worker)]


def _gone(pids, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.2)
    return False


def _children(folder: Path):
    return [int(p.read_text()) for p in folder.glob("*.pid")]


def _slow(monkeypatch, tmp_path, seconds=600):
    kids = tmp_path / "kids"
    kids.mkdir()
    monkeypatch.setenv(GW.SLOW_ENV, json.dumps({"seconds": seconds, "children": str(kids)}))
    return kids


def _run(root, workers=2):
    return P.run(workers=workers, root=root, source=GW.SOURCE, settings_spec=GW.PROVIDER, write=True)


def _record(root: Path):
    (folder,) = list(root.glob("c3_*"))
    assert sorted(p.name for p in folder.iterdir()) == ["step3a_profile.json", "step3a_profile.json.sha256"]
    from feature_research import research_records as records
    return records.read_run_record(folder.name, P.RECORD, root=root)


def _only_permitted(rec):
    for s in rec["steps"]:
        assert set(s) <= set(P.PERMITTED), s
        for c in s.get("copies", []):
            assert set(c) <= set(P.PERMITTED), c
        assert set((s.get("meter") or {}).get("details", {})) <= set(P.METER_DETAILS)


def test_a_complete_fixture_profile_persists_timings_only_and_is_sufficient(tmp_path):
    body = _run(tmp_path / "logs")
    rec = _record(tmp_path / "logs")
    assert rec["attempt"] == {"status": "complete", "complete": True, "stopped": None} and rec["complete"]
    assert rec["sufficiency"]["sufficient"] and P.sufficiency(rec)["sufficient"]
    assert rec["procedure"] == P.PROCEDURE and rec["configuration"]["workers"] == 2
    p3 = {s["kind"]: s for s in rec["steps"] if s["step"] == "P3"}
    assert {k: (v["status"], v["completed_copies"]) for k, v in p3.items()} == {"glass": ("complete", 2),
                                                                                "lr": ("complete", 2)}
    _only_permitted(rec)
    assert not _workers_left()
    # The decision authenticates it against the fixture identity; the scripted search has no CBC phases, so
    # the concurrency evidence is empty and GLASS falls back to running alone.
    current = P.current_identity(GW.SOURCE, GW.PROVIDER)
    GW.restore()
    d = P.decide(rec, allocation_hours=500, workers=2, current=current)
    assert d["authentication"]["authenticated"] and d["design"] == "excluded_block"
    assert d["policy"]["parallel_glass"] is False and "the serial CBC phase-state evidence is empty" in \
        d["policy"]["clearance"]["reasons"]
    other = dict(current, code_sha256="0" * 64)
    assert P.decide(rec, allocation_hours=500, workers=2, current=other)["design"] is None
    assert body["run_id"] == rec["run"]["run_id"]


def test_a_step_over_its_limit_is_stopped_with_its_process_tree_and_recorded(tmp_path, monkeypatch):
    kids = _slow(monkeypatch, tmp_path)
    monkeypatch.setitem(P.LIMITS, "node", 15)
    t0 = time.time()
    _run(tmp_path / "logs")
    assert time.time() - t0 < 120
    rec = _record(tmp_path / "logs")
    assert rec["attempt"]["status"] == "stopped" and rec["attempt"]["stopped"].startswith("P2 lr: exceeded")
    lr = [s for s in rec["steps"] if s["step"] == "P2" and s["kind"] == "lr"]
    assert len(lr) == 1 and lr[0]["status"] == "timed_out" and lr[0]["partial"] and lr[0]["limit_seconds"] == 15
    assert lr[0]["meter"]["calls"].get("lr_fits", 0) >= 1                    # the progress it had reported
    assert [s["kind"] for s in rec["steps"] if s["step"] == "P2"] == ["pool", "stage3_block", "lr"]
    assert not [s for s in rec["steps"] if s["step"] == "P3"]
    suff = P.sufficiency(rec)
    assert not suff["sufficient"] and suff["disposition"].startswith("stop: the profile lacks")
    assert _children(kids) and _gone(_children(kids))                        # the CBC stand-in was stopped too
    assert not _workers_left()
    _only_permitted(rec)


def test_no_step_receives_more_than_what_is_left_of_the_total(tmp_path, monkeypatch):
    _slow(monkeypatch, tmp_path)
    monkeypatch.setitem(P.LIMITS, "total", 30)
    t0 = time.time()
    _run(tmp_path / "logs")
    assert time.time() - t0 < 60
    rec = _record(tmp_path / "logs")
    (halted,) = [s for s in rec["steps"] if s.get("status") == "timed_out"]
    assert halted["limit_seconds"] < 30 <= P.LIMITS["node"] and rec["attempt"]["status"] == "stopped"
    assert not P.sufficiency(rec)["sufficient"] and not _workers_left()


def test_a_concurrency_probe_over_its_limit_leaves_no_worker_and_keeps_its_progress(tmp_path, monkeypatch):
    kids = _slow(monkeypatch, tmp_path)
    step = P.concurrency("lr", 2, source=GW.SOURCE, settings_spec=GW.PROVIDER, limit=40)
    assert step["status"] == "timed_out" and step["completed_copies"] == 0 and step["expected_copies"] == 2
    assert [c["status"] for c in step["copies"]] == ["timed_out", "timed_out"]
    assert all(c["partial"] for c in step["copies"]) and any(c.get("meter") for c in step["copies"])
    assert _children(kids) and _gone(_children(kids)) and not _workers_left()
    assert set(step) <= set(P.PERMITTED)


def test_an_interrupted_run_stops_every_worker_and_records_an_incomplete_attempt(tmp_path, monkeypatch):
    kids = _slow(monkeypatch, tmp_path)
    real, seen = P.perf_counter, {}

    def clock():                                   # the operator interrupts while the slow LR step runs
        if _children(kids) and "raised" not in seen:
            seen.setdefault("at", real())
            if real() - seen["at"] > 6.0:          # three progress heartbeats into the step
                seen["raised"] = True
                raise KeyboardInterrupt
        return real()
    monkeypatch.setattr(P, "perf_counter", clock)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "logs")
    monkeypatch.setattr(P, "perf_counter", real)
    rec = _record(tmp_path / "logs")
    assert rec["attempt"]["status"] == "interrupted" and not rec["complete"]
    (lr,) = [s for s in rec["steps"] if s["step"] == "P2" and s["kind"] == "lr"]
    assert lr["status"] == "interrupted" and lr["partial"] and sum(lr["meter"]["calls"].values()) >= 1
    assert _gone(_children(kids)) and not _workers_left()
    assert not P.sufficiency(rec)["sufficient"]


def test_a_failing_worker_is_recorded_and_leaves_nothing_running(tmp_path):
    body = P.run(workers=2, root=tmp_path / "logs", source="tests.support.graph_world:no_such_population",
                 settings_spec=GW.PROVIDER, write=True)
    assert body["attempt"]["status"] == "stopped" and "failed" in body["attempt"]["stopped"]
    (step,) = body["steps"]
    assert step["step"] == "P1" and step["status"] == "failed" and step["partial"]
    assert not body["sufficiency"]["sufficient"] and not _workers_left()


def test_the_repeat_rule_allows_one_repeat_of_an_insufficient_attempt_only():
    assert P.may_profile([])[0]
    assert P.may_profile([{"run_id": "c3_1", "sufficient": False}])[0]
    assert not P.may_profile([{"run_id": "c3_1", "sufficient": True}])[0]
    assert not P.may_profile([{"run_id": "c3_1", "sufficient": False}, {"run_id": "c3_2", "sufficient": False}])[0]


def test_windows_termination_ends_the_whole_process_tree():
    calls = []

    class Job:
        pid = 4242

        def __init__(self, alive):
            self.alive = alive

        def is_alive(self):
            return self.alive

        def join(self):
            calls.append("join")

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)
    EX.terminate(Job(False), windows=True, run=run)
    assert calls == [["taskkill", "/PID", "4242", "/T", "/F"], "join"]          # /T: CBC children too

    def refused(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 5)
    with pytest.raises(subprocess.CalledProcessError):
        EX.terminate(Job(True), windows=True, run=refused)


def _cbc_stand_in(folder: str) -> None:
    EX.own_process_group()
    child = subprocess.Popen([__import__("sys").executable, "-c", "import time; time.sleep(600)"])
    Path(folder, f"{os.getpid()}.pid").write_text(str(child.pid), encoding="ascii")
    time.sleep(600)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups (Windows: taskkill /T, tested above)")
def test_posix_termination_ends_the_worker_and_its_children(tmp_path):
    proc = multiprocessing.get_context("spawn").Process(target=_cbc_stand_in, args=(str(tmp_path),))
    proc.start()
    end = time.time() + 30
    while not _children(tmp_path) and time.time() < end:
        time.sleep(0.2)
    (child,) = _children(tmp_path)
    EX.terminate(proc)
    assert not proc.is_alive() and _gone([child])
