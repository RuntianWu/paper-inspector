"""Command line: `paperinspector doi 10.1371/...`, `paperinspector scan paper.pdf`, `paperinspector case a.pdf b.pdf`,
`paperinspector batch dois.txt`, `paperinspector list [words]`, `paperinspector export RUN --format pdf`,
`paperinspector serve`, `paperinspector demo`."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

SEV_MARK = {"critical": "!!", "high": "! ", "medium": "~ ", "low": ". ", "info": "  "}


def _progress(stage: str, frac: float) -> None:
    print(f"\r[{frac:4.0%}] {stage:<48}", end="", file=sys.stderr, flush=True)


def _print(report: dict) -> None:
    print(file=sys.stderr)
    p = report["paper"]
    print(f"{p.get('title') or p['source']}")
    print(f"risk {report['score']}/100 - {report['verdict']}")
    print(f"{len(report['figures'])} figures, {report['panels']} panels, {report['timings'].get('total', 0):.1f}s\n")
    for kind, head in (("integrity", "Integrity signals"), ("quality", "Quality notes")):
        rows = [f for f in report["findings"] if f.get("kind", "integrity") == kind and f["severity"] != "info"]
        if rows:
            print(head)
        for f in rows:
            print(f"  {SEV_MARK[f['severity']]} [{f['severity']:<8}] {f['title']}")
    print(f"\nrun folder: {report['id']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="paperinspector", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="screen one paper (PDF) or one figure (PNG/JPG/TIFF)")
    s.add_argument("path")
    s.add_argument("--json", action="store_true", help="print the full report as JSON")
    s.add_argument("--online", action="store_true", help="also ask Crossref about retracted references")
    s.add_argument("--ai", action="store_true", help="add an AI investigator's review (needs a configured model)")
    s.add_argument("--supplement", "-s", action="append", default=[], help="a supplementary file (repeatable)")
    o = sub.add_parser("doi", help="fetch a paper and its supplementary files by DOI and screen everything")
    o.add_argument("doi")
    o.add_argument("--json", action="store_true")
    o.add_argument("--ai", action="store_true", help="add an AI investigator's review")
    o.add_argument("--no-online", action="store_true",
                   help="skip the reference and publication-record lookups (fetching still uses the network)")
    c = sub.add_parser("case", help="compare images across several papers")
    c.add_argument("paths", nargs="+")
    c.add_argument("--json", action="store_true")
    v = sub.add_parser("serve", help="start the local web app")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--host", default="127.0.0.1")
    b = sub.add_parser("batch", help="screen many papers, one at a time, from a file of DOIs (one per line, or a "
                                     "BibTeX/RIS export)")
    b.add_argument("file", help="a text file, or - to read from standard input")
    b.add_argument("--no-online", action="store_true", help="skip the reference and publication-record lookups")
    b.add_argument("--csv", help="also write a triage table to this CSV file")
    b.add_argument("--resume", action="store_true",
                   help="skip the papers this list's journal already has as done, and scan the rest")
    b.add_argument("--name", help="the batch folder under <data folder>/batches that holds the journal "
                                  "(default: made from the file name)")
    b.add_argument("--allow-sleep", action="store_true",
                   help="on macOS, do not keep the computer awake while the batch runs")
    b.add_argument("--offline-wait", type=float, default=12.0, metavar="HOURS",
                   help="when the network is down, wait up to this long for it to come back before stopping "
                        "(default 12; 0: do not wait, mark the paper as not scanned and go on)")
    ls = sub.add_parser("list", help="list past scans, optionally only those matching some words or a tag")
    ls.add_argument("words", nargs="*")
    ls.add_argument("--tag", action="append", default=[])
    x = sub.add_parser("export", help="export one scan's findings or evidence")
    x.add_argument("run", help="the run id (see `list`)")
    x.add_argument("--format", "-f", choices=("csv", "xlsx", "pdf", "zip"), default="pdf")
    x.add_argument("--out", "-o", help="file to write (default: paperinspector-RUN.<format> here)")
    x.add_argument("--notes", action="store_true", help="include your private notes on findings")
    d = sub.add_parser("demo", help="write the synthetic demo paper")
    d.add_argument("out", nargs="?", default="demo_paper.pdf")
    a = ap.parse_args(argv)
    if os.environ.get("PAPERINSPECTOR_DEBUG"):
        return _run(a)
    try:
        return _run(a)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError) as e:
        print(f"\npaperinspector: {e}", file=sys.stderr)
        return 2
    except Exception as e:              # network errors and the like: one line, not a traceback
        print(f"\npaperinspector: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


def _run(a) -> int:
    if a.cmd == "scan":
        from .pipeline import scan
        r = scan(a.path, progress=_progress, online=a.online, supplements=a.supplement)
        if a.ai:
            from .agent import investigate
            r = investigate(r["id"], progress=_progress)
        print(json.dumps(r, indent=1)) if a.json else _print(r)
    elif a.cmd == "doi":
        from .pipeline import scan_doi
        r = scan_doi(a.doi, progress=_progress, online=not a.no_online)
        if a.ai:
            from .agent import investigate
            r = investigate(r["id"], progress=_progress)
        print(json.dumps(r, indent=1)) if a.json else _print(r)
    elif a.cmd == "case":
        from .pipeline import scan_case
        r = scan_case(a.paths, progress=_progress)
        print(json.dumps(r, indent=1)) if a.json else _print(r)
    elif a.cmd == "batch":
        return _batch(a)
    elif a.cmd == "list":
        from .library import search
        for r in search(" ".join(a.words), a.tag):
            tags = f"  [{', '.join(r['tags'])}]" if r["tags"] else ""
            print(f"{r['id']}  {r['score']:>3}  {r['title'][:70]}{tags}")
    elif a.cmd == "export":
        return _export(a)
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("paperinspector.server:app", host=a.host, port=a.port, log_level="warning")
    elif a.cmd == "demo":
        from .synth import demo_paper, demo_supplement, to_pdf_file
        to_pdf_file(demo_paper(), a.out)
        supp = Path(a.out).with_name("Supplementary_Data_1.xlsx")
        demo_supplement(supp)
        print(Path(a.out).resolve())
        print(supp.resolve())
    return 0


# --- the batch command ----------------------------------------------------------------------------------------------
#
# Every finished paper is one JSON line in <data folder>/batches/<name>/results.jsonl, flushed and synced to disk at
# once, so a crash, a sleep or Ctrl-C loses at most the paper in progress; the CSV and the summary are built from that
# journal.  `--resume` skips the papers whose last line says done.  When the network is down (fetch.Offline) the batch
# waits and probes instead of turning papers into empty results.

OFFLINE_WAITS = (120.0, 240.0, 480.0, 900.0)     # seconds between network probes: two minutes, growing to fifteen
OFFLINE_TRIES = 3          # times one paper may find the network down after a probe said it was back
LEVEL_RANK = {"strong": 0, "some": 1}


class _GaveUp(Exception):
    """The network stayed down for the whole --offline-wait: stop the batch instead of burning the rest."""


def _key(e: dict) -> str:
    """What identifies one input across runs: its normalized DOI (parse_entries normalizes them), else its text."""
    return e.get("doi") or "input:" + " ".join(str(e.get("input", "")).split()).lower()


def _batch_name(a, text: str) -> str:
    import hashlib
    import re
    if a.name:
        name = re.sub(r"[^\w.-]+", "_", a.name).strip("._")
        if not name:
            raise ValueError("--name must contain letters or digits")
        return name[:80]
    if a.file == "-":
        return "stdin-" + hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:8]
    p = Path(a.file).resolve()
    stem = re.sub(r"[^\w.-]+", "_", p.stem).strip("._")[:60] or "list"
    return f"{stem}-{hashlib.sha1(str(p).encode()).hexdigest()[:8]}"


def _in_temp(path: Path) -> bool:
    """Is this folder inside the system temp folder (which macOS clears of old files)?"""
    import tempfile
    try:
        p = Path(path).resolve()
    except OSError:
        return False
    roots = set()
    for r in (tempfile.gettempdir(), "/tmp", "/private/tmp"):
        try:
            roots.add(Path(r).resolve())
        except OSError:
            pass
    return any(p == r or p.is_relative_to(r) for r in roots)


def _lock(folder: Path):
    """An exclusive lock on the batch folder, held until the process ends (the system lets go of it when the
    process dies, so a crash leaves no stale lock).  None: another process holds it.  Where locks are not available
    the batch runs unlocked."""
    try:
        import fcntl
    except ImportError:
        return True
    fh = open(folder / ".lock", "a")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def _read_journal(path: Path) -> dict:
    """The last line per input; a broken line (the process stopped while writing it) is skipped."""
    last: dict = {}
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return last
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("key"):
            last[row["key"]] = row
    return last


def _append(fh, row: dict) -> None:
    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    fh.flush()
    try:
        os.fsync(fh.fileno())
    except OSError:
        pass


def _plain_error(ex: BaseException) -> str:
    """The error text for the journal and the CSV, with the home folder shown as ~."""
    return (str(ex) or type(ex).__name__).replace(str(Path.home()), "~")[:500]


def _keep_awake(allow_sleep: bool):
    """On macOS, the system's caffeinate keeps the computer from idle sleep until this process ends (a sleeping
    computer loses the network).  Closing the lid still sleeps it."""
    import shutil
    import subprocess
    if allow_sleep or sys.platform != "darwin":
        return None
    exe = shutil.which("caffeinate", path="/usr/bin:/bin")
    if not exe:
        return None
    try:
        p = subprocess.Popen([exe, "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    print("keeping the computer awake while the batch runs (closing the lid still sleeps it; --allow-sleep turns "
          "this off)", file=sys.stderr)
    return p


def _stop_awake(p) -> None:
    if p is None:
        return
    try:
        p.terminate()
        p.wait(timeout=5)
    except Exception:          # noqa: BLE001 - it ends with this process anyway (-w)
        pass


def _on_sigterm():
    """A SIGTERM takes the same path as Ctrl-C: the journal so far becomes the CSV and the summary."""
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt()
    try:
        return signal.signal(signal.SIGTERM, stop)
    except (ValueError, OSError, AttributeError):      # not the main thread, or no SIGTERM here
        return None


def _restore_sigterm(old) -> None:
    import signal
    if old is None:
        return
    try:
        signal.signal(signal.SIGTERM, old)
    except (ValueError, OSError, AttributeError):
        pass


def _wait_for_network(limit: float) -> bool:
    """Wait for the network, probing Crossref and then OpenAlex (fetch.probe) after two minutes, the waits growing
    to fifteen; True as soon as either answers, False once `limit` seconds have passed without an answer."""
    from . import fetch
    waited, n = 0.0, 0
    while waited < limit:
        step = min(OFFLINE_WAITS[min(n, len(OFFLINE_WAITS) - 1)], limit - waited)
        print(f"\n  the network seems down (Crossref and OpenAlex did not answer); checking again in "
              f"{max(1, round(step / 60))} min", file=sys.stderr)
        time.sleep(step)
        waited += step
        n += 1
        if fetch.probe():
            print("  the network is back", file=sys.stderr)
            return True
    return False


def _scan_one(e: dict, a, resolve, scan_doi) -> dict:
    """Scan one entry, waiting out an outage.  Returns its journal row (without key and time)."""
    from . import fetch
    t0 = time.time()
    row: dict = {"input": e["input"], "doi": e.get("doi"), "status": "error"}
    tries = 0
    while True:
        try:
            r = scan_doi(resolve(e), progress=_progress, online=not a.no_online, offline_error=True)
            break
        except fetch.Offline as ex:
            tries += 1
            limit = max(0.0, float(a.offline_wait)) * 3600
            if tries >= OFFLINE_TRIES or limit <= 0:
                row.update(status="offline", error=_plain_error(ex), seconds=round(time.time() - t0, 1))
                return row
            if not _wait_for_network(limit):
                row.update(status="offline", error=_plain_error(ex), seconds=round(time.time() - t0, 1))
                raise _GaveUp(row)
        except Exception as ex:          # noqa: BLE001 - one bad paper must not stop the batch
            row.update(error=_plain_error(ex), seconds=round(time.time() - t0, 1))
            return row
    p = r.get("paper") or {}
    sc = r.get("screening") or {}
    row.update(status="done", doi=e.get("doi") or p.get("doi"), run=r.get("id"),
               title=p.get("title") or p.get("source"), score=r.get("score"), screening=sc.get("score"),
               screening_level=sc.get("level"), verdict=r.get("verdict"), coverage=r.get("coverage"),
               figures=len(r.get("figures") or []), panels=r.get("panels"),
               unreachable=(r.get("fetch") or {}).get("unreachable") or [], seconds=round(time.time() - t0, 1))
    return row


def _not_checked(r: dict) -> str:
    """Why a row cannot be read as screened ('' when it can): failed, offline, not reached, or no figures examined."""
    if r.get("status") != "done":
        return {"pending": "not reached"}.get(r.get("status"), r.get("status") or "not scanned")
    if r.get("screening_level") == "unchecked":
        return r.get("coverage") if r.get("coverage") not in (None, "full") else "no panels examined"
    if r.get("coverage") not in (None, "full"):
        return r["coverage"]
    if r.get("panels") == 0:
        return "no panels examined"
    return ""


def _cell(v) -> str:
    return "" if v is None else str(v)


def _blocks(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Flagged papers by level and score, then papers that could not be checked, then fully screened ones with no
    flag: a paper nobody could look at never sits among the clean ones."""
    flagged = [r for r in rows if r.get("status") == "done" and r.get("screening_level") in LEVEL_RANK]
    rest = [r for r in rows if not (r.get("status") == "done" and r.get("screening_level") in LEVEL_RANK)]
    unchecked = [r for r in rest if _not_checked(r)]
    clean = [r for r in rest if not _not_checked(r)]
    flagged.sort(key=lambda r: (LEVEL_RANK[r["screening_level"]], -(r.get("screening") or 0)))
    return flagged, unchecked, clean


def _batch(a) -> int:
    from .batchqueue import parse_entries, resolve
    from .pipeline import HOME, RUNS, scan_doi
    text = sys.stdin.read() if a.file == "-" else Path(a.file).read_text(errors="replace")
    entries, skipped = parse_entries(text=text, limit=None)        # the command line has no cap on the list
    for s_ in skipped:
        print(f"skipped {s_['input'][:60]}: {s_['reason']}", file=sys.stderr)
    if _in_temp(HOME):
        print(f"warning: the data folder ({HOME}) is inside the system temp folder, which macOS clears of old "
              "files: runs and the batch journal there can disappear. Set PAPERINSPECTOR_HOME to a folder outside "
              "it for a long batch.", file=sys.stderr)
    folder = HOME / "batches" / _batch_name(a, text)
    folder.mkdir(parents=True, exist_ok=True)
    lock = _lock(folder)
    if lock is None:
        print(f"paperinspector: another batch is already running on this list ({folder}); wait for it to finish, "
              "or stop it first", file=sys.stderr)
        return 2
    try:
        return _batch_locked(a, entries, folder, resolve, scan_doi, RUNS)
    finally:
        if hasattr(lock, "close"):
            lock.close()


def _batch_locked(a, entries: list[dict], folder: Path, resolve, scan_doi, runs: Path) -> int:
    journal = folder / "results.jsonl"
    before = _read_journal(journal) if a.resume else {}
    if not a.resume and journal.exists() and journal.stat().st_size:
        old = journal.with_name(f"results-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        journal.rename(old)
        print(f"an earlier journal of this list was kept as {old.name} (use --resume to skip papers it has as done)",
              file=sys.stderr)
    print(f"journal: {journal}", file=sys.stderr)
    awake = _keep_awake(a.allow_sleep)
    old_term = _on_sigterm()
    interrupted = gave_up = False
    resumed = 0
    try:
        with open(journal, "a", encoding="utf-8") as jf:
            for k, e in enumerate(entries, 1):
                key = _key(e)
                if (before.get(key) or {}).get("status") == "done":
                    resumed += 1
                    continue
                print(f"\n[{k}/{len(entries)}] {e['input'][:70]}", file=sys.stderr)
                try:
                    row = _scan_one(e, a, resolve, scan_doi)
                except _GaveUp as g:
                    row, gave_up = g.args[0], True
                _append(jf, {"key": key, **row, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
                if row["status"] == "done":
                    print(f"\n  risk {row['score']}/100 - {row.get('verdict')}; screening {row.get('screening')} "
                          f"({row.get('screening_level')})", file=sys.stderr)
                else:
                    print(f"\n  {'not scanned (offline)' if row['status'] == 'offline' else 'failed'}: "
                          f"{row.get('error')}", file=sys.stderr)
                if gave_up:
                    print(f"\nthe network stayed down for {a.offline_wait:g} hours; stopped. Run the same command "
                          "with --resume to go on.", file=sys.stderr)
                    break
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: the paper in progress was not kept; run the same command with --resume to go on",
              file=sys.stderr)
    finally:
        _restore_sigterm(old_term)
        _stop_awake(awake)
    last = _read_journal(journal)
    rows = [last.get(_key(e)) or {"input": e["input"], "doi": e.get("doi"), "status": "pending"} for e in entries]
    if a.csv:
        from .exports import batch_csv
        Path(a.csv).write_bytes(batch_csv(rows, runs))      # input order, as the queue's table
    count = {s: sum(r.get("status") == s for r in rows) for s in ("done", "error", "offline", "pending")}
    parts = [f"{count['done']} of {len(rows)} scanned"]
    if resumed:
        parts.append(f"{resumed} of them in an earlier run")
    for s, words in (("error", "failed"), ("offline", "not scanned (offline)"), ("pending", "not reached")):
        if count[s]:
            parts.append(f"{count[s]} {words}")
    print("\n" + "; ".join(parts), file=sys.stderr)
    flagged, unchecked, clean = _blocks(rows)
    for head, block in (("Flagged for review, strongest screening evidence first", flagged),
                        ("Could not check (failed, offline, not reached, or figures not examined)", unchecked),
                        ("Screened, no priority flags", clean)):
        if not block:
            continue
        print(f"-- {head}")
        for r in block:
            why = _not_checked(r)
            print(f"{r.get('run') or '-':<40} {_cell(r.get('score')):>3} {_cell(r.get('screening')):>5} "
                  f"{r.get('screening_level') or '-':<9} {r['input'][:60]}" + (f"  ({why})" if why else ""))
    if interrupted:
        return 130
    return 0 if count["done"] == len(rows) else 1


def _export(a) -> int:
    from . import exports
    from .pipeline import RUNS
    run = RUNS / Path(a.run).name
    if not (run / "report.json").is_file():
        raise ValueError(f"no such run: {a.run}")
    out = Path(a.out or f"paperinspector-{run.name}.{a.format}")
    if a.format == "csv":
        out.write_bytes(exports.findings_csv(exports.load(run), include_notes=a.notes))
    elif a.format == "xlsx":
        out.write_bytes(exports.findings_xlsx(exports.load(run)))
    elif a.format == "pdf":
        out.write_bytes(exports.report_pdf(run, include_notes=a.notes))
    else:
        import shutil
        tmp = exports.evidence_zip(run, out.resolve().parent, include_notes=a.notes)
        shutil.move(tmp, out)
    print(out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
