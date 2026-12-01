# Handover

This note is for the next person working on Paper Inspector. It says what the project is, how to run and test it,
where things live, what changed in the last round of work, and what is left. The status list is in
`docs/ROADMAP.md`; this file is the guide.

## What it is

A local research-integrity screen. Paste a DOI (or a PMID, PMCID, arXiv ID, link or title), and the engine fetches
the paper, its figures and its supplementary files from open sources, then checks images, data, statistics, text,
references and the publication record. Every finding carries its evidence so a person can judge it quickly.

- **Engine**: Python package in `engine/paperinspector` (FastAPI server, CLI, all checks).
- **Web app**: `web/` (Vite + React + TypeScript), served by the engine from `web/dist`. Code map in `web/README.md`.
- **Mac app**: `mac/` (SwiftUI package). It starts and talks to the same local engine.

Findings have a `kind`: **integrity** findings (could mean manipulation) feed the 0-100 risk score; **quality**
findings are listed but not scored. The list of scored checks is `models.INTEGRITY`.

## Running it

```
python3 -m venv .venv && .venv/bin/pip install -e .      # first time only
.venv/bin/paperinspector serve                           # web app on http://127.0.0.1:8765
.venv/bin/paperinspector doi 10.1371/journal.pone.0000000
.venv/bin/paperinspector scan paper.pdf -s data.xlsx --json
.venv/bin/paperinspector demo out.pdf                    # writes the synthetic demo paper and workbook
.venv/bin/paperinspector batch dois.txt --csv out.csv
```

A long batch: set `PAPERINSPECTOR_HOME` to a folder outside the system temp folder, keep the computer on power with
the lid open, and run `batch dois.txt --csv out.csv`. Each finished paper is saved at once to
`$PAPERINSPECTOR_HOME/batches/<list>/results.jsonl`; after a crash, a stop or a reboot run the same command with
`--resume`. When nothing can be fetched and Crossref and OpenAlex are both unreachable, the batch waits for the
network (`--offline-wait HOURS`, default 12) instead of recording an empty paper; on macOS it keeps the computer from
idle sleep (`--allow-sleep` to allow it). In the CSV, trust a screening level `none` only where `coverage` is `full`
and `panels` is above 0 (otherwise the level is `unchecked`).

Set `PAPERINSPECTOR_HOME` to a scratch folder when testing, so runs, settings and the cache stay out of the real
data folder (default `~/.paperinspector`).

Web: `cd web && npm install && npm run dev` (proxies `/api` to the engine) or `npm run build`.
Mac: `cd mac && swift build && swift test`. Live Swift tests run with `PI_ENGINE_URL` pointing at a running engine.
The Mac package also builds `pi-textfind` (`mac/Sources/TextFind`), the engine's reader for text printed inside images
(macOS's own text recognition, Vision). `build_app.sh` puts it in the app, which passes its path to the engine as
`PAPERINSPECTOR_TEXTFIND`; the engine also finds a build in `mac/.build/release`, else uses Tesseract if installed,
else reads no text. `PAPERINSPECTOR_TEXTFIND=off` switches the helper off.
`swift test` needs XCTest, which comes with Xcode, not with the Command Line Tools alone.

## Tests and benchmarks

```
.venv/bin/python -m pytest -q                       # from the repo root; 1205 pass
.venv/bin/python tools/bench.py --n 4 --seed 99     # held-out image benchmark: 196/212 = 92.5%, 0/40 false alarms
.venv/bin/python tools/bench.py                     # development draw: 149/159 = 93.7%, 0/30
cd web && npm run build                             # type-checks and builds
cd mac && swift test                                # 36 tests, 8 skipped without a live engine
```

Real papers (online; set `PAPERINSPECTOR_HOME` to a scratch folder, which also keeps the downloads for a re-run):

```
.venv/bin/python tools/real_cases.py --n 12 --out real.json             # the first 24 papers (12 + 12)
.venv/bin/python tools/real_eval.py --cases real.json --home $PAPERINSPECTOR_HOME
.venv/bin/python tools/real_cases.py --dois tools/real_cases_more_dois.json --n 200 --out more.json
.venv/bin/python tools/real_cases.py --dois tools/real_cases_more2_dois.json --n 300 --out more2.json
.venv/bin/python tools/real_eval.py --cases more.json --home $PAPERINSPECTOR_HOME --truth tools/real_cases_more_truth.json
```

The larger set (`real_cases_more_*`: 102 image retractions, 40 other retractions, 102 matched controls) was drawn
and labelled with `tools/collect_cases.py`: retracted PLOS ONE papers from OpenAlex, their retraction notices from
Crossref and Europe PMC, each notice read by two independent readers. A third set (`real_cases_more2_*`: 210 image
retractions, 40 other retractions, 209 controls from the same journal and year) comes from eight other open-access
journals through Europe PMC (`collect_cases.py --epmc`), labelled the same way; many of its notices also name reuse
from other papers, which a one-paper scan cannot see, so its hit rate is a lower bound. Its labels carry a split: tune thresholds on
`dev` only, and quote `held-out` results. The notice texts name authors, so they are not kept in the repository.

Read a hit rate against the chance level `real_eval.py` prints: papers have many figures, and a control is "hit" on
the figures its matched retraction names about a third of the time. To measure a change to an image detector without
scanning again, run `tools/real_rescan.py --cases more.json --home $PAPERINSPECTOR_HOME --truth
tools/real_cases_more_truth.json [--split dev]`: it re-runs the image checks on each run's saved figures, panel boxes
and masks (all 244 papers in about three minutes) and prints the same numbers (it reads text inside images when
`pi-textfind` or Tesseract is found, as a scan does: set `PAPERINSPECTOR_TEXTFIND=off` to measure without it);
with `--retype` every panel is typed
again by the current classifier, to measure a change to `panels.py`. Both scripts print three counting rules
(`tools/real_score.py`: strict, the headline; medium+; high+) and split them by the truth field `visible` (whether
the notice names a problem a scan of the article alone can see) and by how the main figures were read. Use
`--main-from-pdf matched` for the chance level when retractions' figures were cut from their PDF: it cuts their
controls from their own PDF too. For screening, `tools/real_screen.py --set rescan_out.json:truth.json ...` scores
each paper with `screening.py` (the rescan stores each finding's evidence) and prints, for every cut-off, the share of
controls flagged against the share of retractions caught; `tools/real_cases_screen_*` holds 1,032 more controls for
that (all scanned). `real_cases.py` writes its output only at the end: scan long lists in chunks, on mains
power (a sleeping computer loses the network and every paper comes back empty), and check that papers have figures. Quote `real_cases.py` + `real_eval.py` numbers in documents. Before trusting a precision gain, look at the flags by eye: on this set most
strong flags on controls were printed text, plots and layouts, and a guard that separates synthetic cases can still
drop real copies (keep a table of real and synthetic copies and check none is lost).

Rules the tests rely on: no test touches the network (httpx is mocked), and `tests/conftest.py` sets
`PAPERINSPECTOR_TESTING=1` so the server's loopback-host guard accepts the test client, points
`PAPERINSPECTOR_HOME` at a throwaway folder so no test writes into the real data folder, and sets
`PAPERINSPECTOR_TEXTFIND=off` so the tests do not depend on a built Mac package (`tests/test_text_recheck.py` drives
fake helpers, and the real one when it is built).

Wave 2 test files, one per area: `test_inputs_wave2.py`, `test_backend_wave2.py`, `test_refs_wave2.py`,
`test_data_wave2.py`, `test_stats_wave2.py`, `test_images_wave2.py`, and `test_integration_wave2.py` (pipeline
wiring, cancel, `/api/resolve`, catalogue coverage).

## How a scan flows

`pipeline.py` is the spine. `scan()` (uploaded PDF), `scan_doi()` and `scan_case()` (several papers) all end in
`_analyse()` / `_finish()`, which write `runs/<id>/report.json`, `figures/`, `evidence/` and `masks/` (the PDF's
printed letters and labels each panel comparison ignores, so the blink comparator ignores them too; text inside the
pixels is not kept there, the comparator reads it again).

Order inside `_analyse`:

1. Figures are split into panels (`panels.segment`). Each panel gets a kind (`panels.classify_detail`); a panel the
   chart rules match but that has a camera's look (almost no exactly white pixels, not a piece of a plot) is kept as a
   picture and marked `rescued`, and findings that rest on it are kept at medium (`pipeline._cap_rescued`). The other
   way round, a panel the rules would call a picture is typed chart or text when it is a rendered page (mostly exact
   white, three tones, no noise, an axis or rule) or a small label of crisp glyphs (`panels._drawn`); rows of blot
   bands, dot blots, textured cells and flow-cytometry dot sprays stay pictures.
2. Core image checks (`_image_findings`: reuse, clones, flat patches, splices), then `imgchecks.check` (mirrored
   clones, band rows, negatives, embedded-image reuse) and `imgchecks.label_bik` (Bik category on every duplicate).
   `clone.find` leaves out repeats that look printed (`_typeset_repeat`: hard edges on a page, lined up or mostly
   page), and `clone.find_mirrored` judges a mirror image that sits in line with its twin by the camera noise in its
   calm parts (`_judge_mirror`): dropped when that noise is independent, marked unconfirmed (reported at medium) when
   it cannot confirm a copy. `clone.find` also marks a same-orientation repeat that `lookalike.py` recognises as
   printed matter, a regular layout or a channel beside its merge (`Clone.lookalike`); a panel whose repeats are all
   marked is reported at medium with the reason, and a panel pair that `lookalike.dup_reason` (printed marks, or two
   flow-cytometry plots drawn on one template whose scattered events do not coincide: `plotrepeat.py`) or
   `lookalike.channel_merge` recognises likewise. Text inside images: a panel's repeats, or a panel pair's match,
   that disappear once the text read inside the pixels (`imgutil.ocr_mask`) is left out are marked "text"
   (`pipeline._text_only_clones`, `_text_only_pair`); text is read only for panels a finding rests on, and nothing is
   masked before the comparisons. These rules never remove a finding: planted real copies exist that
   they cannot tell from an honest repeat. The panel comparison seeds OpenCV's random generator before its candidate
   search, so a paper gets the same findings on every scan.
   Every panel match goes through `_duplicate_finding`: two blots that match only through one shared strip of bands
   (a loading control under two different blots) are reported as that strip (`imgchecks.strip_finding`, using
   `blotrows.shared_strip` and `blotrows.pair_rows`), not as "the same image". The case scan uses the same path.
3. Text and statistics (`textcheck.check`, `stats.check`), also on supplementary PDFs and documents.
4. Data (`datacheck.check` with the paper's dates and the supplementary files), then `stats.check_tables`
   (Carlisle baseline balance).
5. References (`refs.check(paper, meta)`, including named sneaked references); online: `refcheck.analyse` (also
   folds the paper's own Crossref record into `meta`) and `history.check`.
6. Reporting and record (`reporting.record`, timeline, statements, cell lines, consistency, `reporting.trials`).
7. `_finish` adds `report["screening"]` (`screening.paper`): one score and level per paper from the evidence
   classes of its strong image findings, for ranking many papers (batch command, batch queue, batch CSV).

Each optional step is wrapped so a failure becomes an `*.unchecked` info finding instead of losing the scan. A cancel
raises `models.Cancelled`, a `BaseException`, so those wrappers cannot swallow it; `fetch.Cancelled` is a subclass of
it. A scan that does not finish removes its own half-written run folder.

## Where things live (engine)

| File | What it does |
| --- | --- |
| `inputs.py` | Reads pasted identifiers offline (`parse_input`, `parse_batch`) and resolves them (`resolve`, `resolve_batch`) |
| `fetch.py` | Fetches the paper bundle; retries with backoff; per-source status; `summary()`; `user_agent()` |
| `sources.py` | Turns the bundle or an upload into a `Paper`, tables and source files |
| `pdfdoc.py`, `panels.py` | PDF reading, figure and panel segmentation; `image_refs` per figure placement |
| `imgdup.py`, `clone.py`, `lookalike.py`, `plotrepeat.py`, `forensics.py`, `blotrows.py`, `imgchecks.py`, `evidence.py` | Image checks and evidence images |
| `tables.py`, `datacheck.py` | Reading spreadsheets, CSV, Word and PDF tables; data checks |
| `stats.py`, `textcheck.py` | Statistics recompute and consistency; text checks |
| `refs.py`, `refcheck.py`, `history.py`, `reporting.py` | References, retractions, the publication record, reporting statements and trials |
| `models.py` | Data classes, `INTEGRITY`, score, `Cancelled`, rulings and fingerprint helpers |
| `catalog.py` | Plain explanation of every check (label, meaning, false alarms, what to look at, question for authors) |
| `rulings.py`, `library.py`, `batchqueue.py`, `exports.py`, `letters.py`, `report.py` | Reviewer rulings, search and tags, batch queue, exports, letters, HTML report and PubPeer draft |
| `server.py`, `cli.py`, `settings.py`, `agent.py` | HTTP API, command line, settings, optional AI investigator |
| `synth.py` | Synthetic images and the demo paper used by tests and the benchmark |

The HTTP API is documented in the docstrings of `server.py`. Every POST and DELETE needs the header
`X-Paper-Inspector: 1`, and the server answers only loopback hosts. New in this round: `POST /api/resolve`
`{text}` returns `inputs.resolve()` plus a `label`; `POST /api/doi` now also accepts identifiers that resolve to one
DOI (422 when several papers match, 503 when the lookup service is offline); job and queue scans pass a cancel flag
into the fetch; `report.json` gains `fetch` (what was found, missing or unreachable) and `meta.special_issue`.

## Adding a check

1. Emit `Finding("<category>.<name>", severity, title, detail, confidence, locations, data=...)` from the module of
   its area, behind that module's existing entry function, so the pipeline needs no change.
2. Keep it precise: a conservative threshold, plain words in the title and detail (what was measured, the common
   innocent causes), and tests with a positive case and a clean negative case.
3. Add a catalogue entry in `catalog._C` (a test fails if an emitted id has none) and a short label in
   `web/src/api.ts` `CHECK_NAMES` and `mac/Sources/PaperInspector/Models.swift` `checkNames`.
4. Only add it to `models.INTEGRITY` if it is as specific as the checks already there; run `tools/bench.py` and
   the whole suite before and after.

## House rules

- Precision over recall: real papers must not get new false alarms.
- No new third-party dependencies (engine: PyMuPDF, OpenCV, NumPy, SciPy, FastAPI, httpx, openpyxl, python-docx).
- Network calls: timeouts, one at a time, graceful offline. No email address is sent unless the user set one in
  Settings. API keys are never logged or stored in reports.
- The repo is meant to go public: no personal names, home paths, host names or institution names in code, tests,
  comments or docs. File metadata checks never read or show person names.
- Plain English in all UI strings and finding text.

## State of the work

Last full check: 1205 Python tests pass, the web app builds, the Mac package builds (`swift build -c release`, with `pi-textfind`), and
the held-out image benchmark is 196/212 = 92.5% with 0/40 clean false alarms. The 36 Swift tests (8 need a live
engine) and a click-through of both apps on the demo paper were last done before the work in `CHANGES.md`
(Unreleased): this check had no Xcode, which `swift test` needs. The
held-out real-paper halves were measured once after that work (stamp removal, fair scoring and the text re-check),
offline on each scan's saved figures with the source-matched chance level: on PLOS ONE a strong flag on a named figure
in 23 of 46 image retractions (chance 6/46), any flag in 38 of 46 (chance 15/46), and 8 of 46 controls carry a
high/critical image flag; on the eight other journals (`real_cases_more2_*`, scanned with one process) a strong flag
on a named figure in 41 of 108 (chance 26/108), 35 of 56 `within` notices (chance 18/56), and 51 of 108 controls
flagged, so false alarms there are still the main gap (see `ROADMAP.md`, Left to do). On the dev half of the eight
journals 27 strong flags are right for the reason the notice gives by eye. The held-out halves have now been
quoted once: tune only on `dev` from here, and audit held-out flags by eye only to report. The screening score
(`screening.py`) was then set on dev and measured on held-out, first with 150 of the new held-out controls and then,
unchanged, with all of them: at its `strong` level 2.9% of 664 controls (2.1% false alarms by eye: 5 of the 19 hold
real copies) and 12% of 154 image retractions. After the reviewed improvements (`CHANGES.md`, tuned on dev only):
2.6% of the 664 held-out controls (1.8% false) and 11% of the retractions; on a fresh set drawn afterwards and used
only to report (`tools/real_cases_fresh_*`: 112 image retractions, 79 other retractions, 224 controls), 3.1% of
controls (by eye 6 of the 7 hold a real copy: 0.4% false) and 12% of image retractions, all of them on a real copy.
Held-out has now been quoted three times; the fresh set once. Scan the real-paper sets
with one process at a time: parallel scans were throttled by the publishers and Europe PMC. The first 24 papers:
named figure flagged in 4 of 7, 3 of 12 controls flagged.

Scripts and agents that scan papers must set `PAPERINSPECTOR_HOME` to a scratch folder. Every scan writes a run
folder, so a benchmark run without it fills the real data folder with hundreds of synthetic runs. `tools/bench.py`
and the tests already do this; one-off scripts must too. Keep the scratch folder of a real-paper benchmark outside
the system temp folder: macOS clears old files there overnight, and an offline rescan needs every run's
`report.json` and `figures/`, so a cleared folder means hours of scanning again.

## Publishing

The public repository is https://github.com/RuntianWu/paper-inspector (branch `main`, tag `v0.1.0`). To publish
a change:

1. Re-run the checks above and fill in any numbers in `README.md` and `docs/SUBMISSION.md` that changed.
2. Check that no file holds personal names, home paths, host names, institution names or e-mail addresses:
   `git grep -nIiE "/Users/|/home/|[a-z0-9._-]+@[a-z0-9-]+\.[a-z]{2,}"` should show only generic placeholders
   and package metadata.
3. Commit and `git push`. Tag releases (`git tag v0.x.y && git push --tags`).
4. Add the screenshots from `docs/screenshots/` and the demo video to the project page.

History rules: commits keep their real timestamps (never back-date or forward-date them), and the docs make no
claim about when the project started.

## Hackathon submission (Slay Hacks 2026)

The project is being prepared for Slay Hacks 2026 (Devpost, AI theme required). The form asks for: title and
description, the problem, AI implementation details, a demo or video, screenshots, a public repository and team
information. `docs/SUBMISSION.md` has text for each field, written around the judging criteria: innovation,
technical execution, impact, AI integration and responsible use, and UX and presentation. `docs/DEMO_SCRIPT.md` is a
shot list for the video. The rules disqualify false or misleading submission information, so every number in the
write-up must come from a benchmark run in this repository, and anything not built must not be described as
built.

Still to do for the submission: record the video and fill in team information.

## Known issues and next steps

See "Left to do" in `docs/ROADMAP.md`. The most useful next pieces are: the remaining false alarms on real controls
(duplicate pairs matched through drawn templates, icons and labels; bright field beside an empty overlay; turned zoom
insets), page-image PDF segmentation and blots classed as charts (the main recall gaps on real retracted papers), the
comparator gaps (negatives, single shared rows), partial shares outside blots (see "Left to do" 3), and the PubPeer
key field.
