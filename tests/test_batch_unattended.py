"""Unattended batches: the command-line batch keeps a journal, resumes, waits out an outage, never reports a paper
nobody could look at as clean, keeps the computer awake, writes its summary on Ctrl-C or SIGTERM, refuses a second
runner and warns about a data folder in the temp folder; the batch queue waits out an outage too and syncs its file.
No test touches the network: httpx goes through test_io's mock client, and probes are stubbed."""
from __future__ import annotations

import csv
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from paperinspector import batchqueue, cli, fetch, pipeline
from test_io import _mock_client, no_sleep  # noqa: F401 - no_sleep is an autouse fixture here too


@pytest.fixture
def home(monkeypatch, tmp_path):
    h = tmp_path / "home"
    monkeypatch.setattr(pipeline, "HOME", h)
    monkeypatch.setattr(pipeline, "RUNS", h / "runs")
    return h


def _report(doi: str, level="none", score=0.0, coverage="full", panels=4, n=None) -> dict:
    return {"id": "run-" + doi.split("/")[-1], "score": 5, "verdict": "Nothing notable found",
            "paper": {"title": "Paper " + doi, "doi": doi}, "screening": {"score": score, "level": level, "evidence": []},
            "coverage": coverage, "figures": [{"id": "F1"}] if panels else [], "panels": panels,
            "fetch": {"unreachable": []}}


def _fake(reports=None, calls=None, raise_on=None):
    """A scan_doi stand-in: reports[doi] (or a plain clean report); raise_on[doi] is raised instead."""
    def scan(doi, progress=None, online=True, should_cancel=None, offline_error=False):
        assert offline_error, "the batch asks for an outage to be raised"
        if calls is not None:
            calls.append(doi)
        if raise_on and doi in raise_on:
            ex = raise_on[doi]
            raise ex() if isinstance(ex, type) else ex
        return (reports or {}).get(doi) or _report(doi)
    return scan


def _run(tmp_path, lines, *extra, name="list.txt"):
    f = tmp_path / name
    f.write_text("\n".join(lines) + "\n")
    return cli.main(["batch", str(f), "--allow-sleep", "--csv", str(tmp_path / "out.csv"), *extra])


def _journal(home: Path) -> list[dict]:
    (folder,) = (home / "batches").iterdir()
    return [json.loads(x) for x in (folder / "results.jsonl").read_text().splitlines()]


def _csv(tmp_path) -> list[dict]:
    return list(csv.DictReader(io.StringIO((tmp_path / "out.csv").read_text(encoding="utf-8-sig"))))


# ---------------------------------------------------------------- the list is read whole

def test_a_long_list_is_read_whole_and_the_queue_cap_says_what_it_cut(home, tmp_path, monkeypatch):
    dois = [f"10.1234/p{i}" for i in range(305)]
    entries, skipped = batchqueue.parse_entries(text="\n".join(dois))
    assert len(entries) == batchqueue.MAX_BATCH and "5 more papers" in skipped[-1]["input"]
    assert "left out" in skipped[-1]["reason"]
    entries, skipped = batchqueue.parse_entries(text="\n".join(dois), limit=None)
    assert len(entries) == 305 and skipped == []
    calls = []
    monkeypatch.setattr(pipeline, "scan_doi", _fake(calls=calls))
    assert _run(tmp_path, dois) == 0
    assert len(calls) == 305 and len(_journal(home)) == 305 and len(_csv(tmp_path)) == 305


# ---------------------------------------------------------------- journal, resume (BS-041, BS-042, BS-182)

def test_each_paper_is_one_journal_line_and_the_csv_is_built_from_it(home, tmp_path, monkeypatch):
    bad = RuntimeError(f"could not read {Path.home()}/somewhere/file.pdf")
    monkeypatch.setattr(pipeline, "scan_doi", _fake(raise_on={"10.1234/b": bad}))
    assert _run(tmp_path, ["10.1234/a", "10.1234/b", "10.1234/c"]) == 1
    rows = _journal(home)
    assert [r["status"] for r in rows] == ["done", "error", "done"]
    assert {"key", "input", "doi", "status", "run", "score", "screening", "coverage", "seconds", "time"} <= set(rows[0])
    assert str(Path.home()) not in rows[1]["error"] and "~/somewhere" in rows[1]["error"]
    table = _csv(tmp_path)
    assert [r["input"] for r in table] == ["10.1234/a", "10.1234/b", "10.1234/c"]      # input order
    assert [r["status"] for r in table] == ["done", "error", "done"]


def test_a_crash_then_resume_scans_every_paper_exactly_once(home, tmp_path, monkeypatch):
    dois = [f"10.1234/c{i}" for i in range(1, 6)]
    calls = []
    monkeypatch.setattr(pipeline, "scan_doi", _fake(calls=calls, raise_on={"10.1234/c3": SystemExit}))
    with pytest.raises(SystemExit):
        _run(tmp_path, dois)
    assert [r["doi"] for r in _journal(home)] == ["10.1234/c1", "10.1234/c2"]       # written as they finished
    calls.clear()
    monkeypatch.setattr(pipeline, "scan_doi", _fake(calls=calls))
    # the same list written another way: resume keys on the normalized DOI
    again = ["https://doi.org/10.1234/C1", "10.1234/C2"] + dois[2:]
    assert _run(tmp_path, again, "--resume") == 0
    assert calls == ["10.1234/c3", "10.1234/c4", "10.1234/c5"]
    done = [r["key"] for r in _journal(home) if r["status"] == "done"]
    assert sorted(done) == sorted(dois) and len(done) == len(set(done)) == 5
    assert [r["status"] for r in _csv(tmp_path)] == ["done"] * 5


def test_without_resume_the_earlier_journal_is_kept_aside(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "scan_doi", _fake())
    assert _run(tmp_path, ["10.1234/a"]) == 0
    assert _run(tmp_path, ["10.1234/a"]) == 0
    (folder,) = (home / "batches").iterdir()
    assert len(list(folder.glob("results-*.jsonl"))) == 1 and len(_journal(home)) == 1
    assert "--resume" in capsys.readouterr().err


# ---------------------------------------------------------------- offline (BS-045, BS-046, BS-181)

def _all_down(req):
    raise httpx.ConnectError("offline")


def test_scan_doi_raises_offline_only_when_asked_and_leaves_no_folder(home, monkeypatch):
    _mock_client(monkeypatch, _all_down)
    with pytest.raises(fetch.Offline):
        pipeline.scan_doi("10.1234/abc", online=False, offline_error=True)
    assert not (home / "runs").exists() or not any((home / "runs").iterdir())
    assert not any((home / "cache").iterdir()), "the empty fetch folder is removed too"
    r = pipeline.scan_doi("10.1234/abc", online=False)          # the interactive path is unchanged
    assert r["coverage"] == "metadata only" and {"Crossref", "OpenAlex"} <= set(r["fetch"]["unreachable"])
    assert r["screening"]["level"] == "unchecked" and r["screening"]["score"] == 0.0


def test_a_paper_crossref_knows_is_not_offline_even_when_nothing_was_fetched(home, monkeypatch):
    def handler(req):
        if req.url.host == "api.crossref.org" and "filter" not in str(req.url):
            return httpx.Response(200, json={"message": {"title": ["A closed paper"], "DOI": "10.1234/abc"}})
        raise httpx.ConnectError("down")
    _mock_client(monkeypatch, handler)
    r = pipeline.scan_doi("10.1234/abc", online=False, offline_error=True)
    assert r["coverage"] == "metadata only" and r["screening"]["level"] == "unchecked"


def test_an_outage_in_a_batch_is_retried_and_never_reported_as_clean(home, tmp_path, monkeypatch, capsys):
    """Every source fails for the whole batch (the real scan_doi, httpx mocked): the paper is tried again after each
    probe and is then reported as not scanned, never as done at level none."""
    _mock_client(monkeypatch, _all_down)
    probes = []
    monkeypatch.setattr(fetch, "probe", lambda timeout=15.0: probes.append(1) or True)
    assert _run(tmp_path, ["10.1234/abc"]) == 1
    (row,) = _journal(home)
    assert row["status"] == "offline" and row.get("screening_level") is None
    assert len(probes) == cli.OFFLINE_TRIES - 1
    (line,) = _csv(tmp_path)
    assert line["status"] == "offline" and line["screening_level"] == ""
    out = capsys.readouterr().out
    assert "Could not check" in out and "Screened, no priority flags" not in out
    assert not (home / "runs").exists() or not any((home / "runs").iterdir())


def test_the_batch_waits_for_the_network_then_scans_the_same_paper(home, tmp_path, monkeypatch):
    calls, slept = [], []
    state = {"down": True}

    def scan(doi, progress=None, online=True, should_cancel=None, offline_error=False):
        calls.append(doi)
        if state["down"]:
            raise fetch.Offline(doi=doi)
        return _report(doi)
    answers = iter([False, False, True])

    def probe(timeout=15.0):
        up = next(answers)
        state["down"] = not up
        return up
    monkeypatch.setattr(pipeline, "scan_doi", scan)
    monkeypatch.setattr(fetch, "probe", probe)
    monkeypatch.setattr(time, "sleep", slept.append)
    assert _run(tmp_path, ["10.1234/a", "10.1234/b"]) == 0
    assert calls == ["10.1234/a", "10.1234/a", "10.1234/b"]
    assert slept == [120.0, 240.0, 480.0]                       # two minutes, growing
    assert [r["status"] for r in _journal(home)] == ["done", "done"]


def test_a_network_that_never_comes_back_stops_the_batch_without_burning_papers(home, tmp_path, monkeypatch,
                                                                               capsys):
    monkeypatch.setattr(pipeline, "scan_doi", _fake(raise_on={"10.1234/a": fetch.Offline}))
    monkeypatch.setattr(fetch, "probe", lambda timeout=15.0: False)
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    assert _run(tmp_path, ["10.1234/a", "10.1234/b"], "--offline-wait", "1") == 1
    assert sum(slept) == 3600 and max(slept) == 900.0
    assert [r["status"] for r in _csv(tmp_path)] == ["offline", "pending"]
    assert "--resume" in capsys.readouterr().err


def test_a_lookup_service_that_does_not_answer_is_an_outage_not_a_bad_identifier(monkeypatch):
    inputs = pytest.importorskip("paperinspector.inputs")
    monkeypatch.setattr(inputs, "resolve", lambda t, client=None, should_cancel=None:
                        {"doi": None, "message": "Could not look up PMID 1: no answer.", "error": "network"})
    with pytest.raises(fetch.Offline, match="Could not look up"):
        batchqueue.resolve({"input": "PMID 12345678", "doi": None})


def test_the_probe_counts_either_service_as_up(monkeypatch):
    def crossref_down(req):
        if req.url.host == "api.crossref.org":
            raise httpx.ConnectError("down")
        return httpx.Response(200, json={"results": []})
    seen = _mock_client(monkeypatch, crossref_down)
    assert fetch.probe() is True and [u.host for u in seen] == ["api.crossref.org", "api.openalex.org"]
    seen = _mock_client(monkeypatch, lambda req: httpx.Response(200, json={"message": {}}))
    assert fetch.probe() is True and len(seen) == 1
    _mock_client(monkeypatch, _all_down)
    assert fetch.probe() is False
    _mock_client(monkeypatch, lambda req: httpx.Response(200, text="<html>sign in to the wifi</html>"))
    assert fetch.probe() is False, "a captive portal's page is not an answer"


# ---------------------------------------------------------------- reading order (BS-034)

def test_the_final_list_puts_papers_that_could_not_be_checked_between_flagged_and_clean(home, tmp_path, monkeypatch,
                                                                                         capsys):
    reports = {"10.1234/strong": _report("10.1234/strong", "strong", 5.0),
               "10.1234/clean": _report("10.1234/clean"),
               "10.1234/meta": _report("10.1234/meta", "unchecked", 0.0, "metadata only", 0),
               "10.1234/text": _report("10.1234/text", "none", 0.0, "text only", 0),
               "10.1234/some": _report("10.1234/some", "some", 2.5)}
    order = ["10.1234/strong", "10.1234/clean", "10.1234/meta", "10.1234/bad", "10.1234/text", "10.1234/some"]
    monkeypatch.setattr(pipeline, "scan_doi", _fake(reports, raise_on={"10.1234/bad": ValueError("no")}))
    assert _run(tmp_path, order) == 1
    out = capsys.readouterr().out.splitlines()
    shown = [next(d for d in order if d in line) for line in out if line.strip() and not line.startswith("--")]
    assert shown == ["10.1234/strong", "10.1234/some", "10.1234/meta", "10.1234/bad", "10.1234/text",
                     "10.1234/clean"]
    heads = [line for line in out if line.startswith("--")]
    assert len(heads) == 3 and "Could not check" in heads[1]
    assert [r["input"] for r in _csv(tmp_path)] == order, "the CSV keeps the input order"


# ---------------------------------------------------------------- awake, signals, lock, temp folder

class _Proc:
    def __init__(self, args, **kw):
        self.args, self.stopped = args, False
        _Proc.made.append(self)

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0


def test_the_batch_keeps_a_mac_awake_unless_told_not_to(home, tmp_path, monkeypatch):
    import shutil
    _Proc.made = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(shutil, "which", lambda name, path=None: "/usr/bin/caffeinate")
    monkeypatch.setattr(subprocess, "Popen", _Proc)
    monkeypatch.setattr(pipeline, "scan_doi", _fake())
    f = tmp_path / "l.txt"
    f.write_text("10.1234/a\n")
    assert cli.main(["batch", str(f)]) == 0
    (p,) = _Proc.made
    assert p.args == ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())] and p.stopped
    assert cli.main(["batch", str(f), "--allow-sleep"]) == 0 and len(_Proc.made) == 1
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["batch", str(f)]) == 0 and len(_Proc.made) == 1


def test_ctrl_c_writes_the_csv_and_summary_and_returns_130(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "scan_doi", _fake(raise_on={"10.1234/b": KeyboardInterrupt}))
    assert _run(tmp_path, ["10.1234/a", "10.1234/b", "10.1234/c"]) == 130
    assert [r["status"] for r in _csv(tmp_path)] == ["done", "pending", "pending"]
    err = capsys.readouterr().err
    assert "1 of 3 scanned" in err and "2 not reached" in err


def test_sigterm_takes_the_ctrl_c_path_and_the_handler_is_put_back(home, tmp_path, monkeypatch):
    before = signal.getsignal(signal.SIGTERM)

    def scan(doi, progress=None, online=True, should_cancel=None, offline_error=False):
        if doi.endswith("b"):
            assert callable(signal.getsignal(signal.SIGTERM)), "SIGTERM must be caught during the batch"
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(10000):          # the handler runs at the next bytecode boundaries
                pass
            raise RuntimeError("SIGTERM was not delivered")
        return _report(doi)
    monkeypatch.setattr(pipeline, "scan_doi", scan)
    assert _run(tmp_path, ["10.1234/a", "10.1234/b"]) == 130
    assert [r["status"] for r in _csv(tmp_path)] == ["done", "pending"]
    assert signal.getsignal(signal.SIGTERM) == before


def test_a_second_runner_on_the_same_batch_is_refused(home, tmp_path, monkeypatch, capsys):
    fcntl = pytest.importorskip("fcntl")
    calls = []
    monkeypatch.setattr(pipeline, "scan_doi", _fake(calls=calls))
    folder = home / "batches" / "night1"
    folder.mkdir(parents=True)
    with open(folder / ".lock", "a") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _run(tmp_path, ["10.1234/a"], "--name", "night1") == 2
    assert calls == [] and "already running" in capsys.readouterr().err
    assert _run(tmp_path, ["10.1234/a"], "--name", "night1") == 0, "the lock goes with its holder"


def test_a_data_folder_in_the_temp_folder_gets_a_warning(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "scan_doi", _fake())
    assert _run(tmp_path, ["10.1234/a"]) == 0
    assert "inside the system temp folder" in capsys.readouterr().err        # tmp_path is in the temp folder
    assert not cli._in_temp(Path(sys.prefix))


# ---------------------------------------------------------------- the batch queue

def test_queue_saves_are_synced_to_disk_before_the_rename(tmp_path, monkeypatch):
    order = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: order.append("fsync") or real_fsync(fd))
    monkeypatch.setattr(os, "replace", lambda a, b: order.append("replace") or real_replace(a, b))
    q = batchqueue.BatchQueue(tmp_path / "queue.json", lambda it, p: {})
    q._save()
    assert order[:2] == ["fsync", "replace"] and order.count("fsync") >= 1
    assert json.loads((tmp_path / "queue.json").read_text()) == {"items": [], "batches": {}}


def _wait(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        threading.Event().wait(0.01)
    return False


def test_the_queue_waits_for_the_network_and_then_scans_the_paper(tmp_path):
    calls, probes = [], []

    def runner(item, progress):
        calls.append(item["doi"])
        if len(calls) == 1:
            raise fetch.Offline(doi=item["doi"])
        return {"id": "run-1", "score": 1, "paper": {"title": "T"}, "screening": {"score": 0.0, "level": "none"}}

    def probe():
        probes.append(1)
        return len(probes) >= 2
    q = batchqueue.BatchQueue(tmp_path / "queue.json", runner, poll=0.01, probe=probe)
    q.offline_waits = (0.02, 0.02)
    out = q.add([{"input": "10.1/a", "doi": "10.1/a"}])
    q.start()
    try:
        assert _wait(lambda: q.get(out["added"][0]["id"])["status"] == "done")
    finally:
        q.stop()
    assert calls == ["10.1/a", "10.1/a"] and len(probes) == 2


def test_the_queue_gives_up_on_a_paper_that_keeps_finding_the_network_down(tmp_path):
    def runner(item, progress):
        raise fetch.Offline(doi=item["doi"])
    q = batchqueue.BatchQueue(tmp_path / "queue.json", runner, poll=0.01, probe=lambda: True)
    q.offline_waits = (0.01,)
    out = q.add([{"input": "10.1/a", "doi": "10.1/a"}])
    qid = out["added"][0]["id"]
    q.start()
    try:
        assert _wait(lambda: q.get(qid)["status"] == "error")
    finally:
        q.stop()
    it = q.get(qid)
    assert it["offline_tries"] == batchqueue.OFFLINE_TRIES and "Crossref or OpenAlex" in it["error"]
    assert it["status"] != "done"
    assert q.retry(qid)["offline_tries"] == 0
