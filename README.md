# Paper Inspector

**Paste a DOI. Get the paper inspected.**

Paper Inspector fetches a scientific paper with its figures, data and supplementary files. It then checks what a
careful reviewer or research-integrity sleuth would look for: reused or edited images, copied or impossible
numbers, references that do not exist, and quieter problems that authors often miss. Every flag comes with its
evidence, so a person can judge it in seconds. An optional AI investigator, using a model of your choice, reviews
the flags the way an experienced sleuth would and drafts a careful comment asking for the raw data.

It runs on your own computer: a local engine with a web app and a native Mac app.

**Watch the demo (4 min):** a real retracted paper scanned in 45 seconds, the AI investigator at work, and the results.

[![Paper Inspector demo video](docs/screenshots/demo-video.jpg)](https://youtu.be/KwEpVZGkGYo)

![The findings view: integrity signals on the left, the figure stage in the middle, the evidence on the right](docs/screenshots/findings.png)

| Blink comparator | Data findings point to the exact cells |
| --- | --- |
| ![Two blot panels aligned and flickered](docs/screenshots/blink.png) | ![A copied run of values in a supplementary spreadsheet](docs/screenshots/data.png) |

## Why

Thousands of papers are retracted every year for duplicated images, fabricated data or references that do not
exist. That often happens years after other scientists, doctors and patients have relied on them. Most of these
problems are found by a few volunteers working by hand. Generative AI adds new problems: invented references,
hidden prompts aimed at AI reviewers, and chatbot text pasted into papers. Paper Inspector puts the sleuth's
toolkit one paste away for reviewers, editors, integrity officers, students, and authors checking their own work.

## What it checks

| Area | Integrity signals (set the risk score) | Quality notes (listed, not scored) |
|---|---|---|
| **Images** (main figures and every image in the supplements) | the same picture used twice, also mirrored, rotated, rescaled, stretched or cropped; overlapping fields of view; regions cloned inside one image, also mirrored or turned 180°; a blot shown again as its negative; a band row (such as a loading control) reused between blots; one embedded picture placed twice in the PDF; splice seams in blots; painted patches with no camera noise; identical charts | editing software recorded in image files; every duplicate labelled with its Bik category (I–III) |
| **Data** (tables in the article, spreadsheets, CSV, Word files, PDFs in the supplements) | runs of values copied between rows, columns, sheets or files; a run that is another run plus or times a constant; values made with `RAND()`; last digits far from uniform; precise values repeating; one SD for every group; one column typed in two fonts | gene symbols turned into dates by Excel; percentages over 100 and p-values over 1; hidden sheets, rows and columns; typed numbers inside a formula column; rows moved (Excel's calculation record); mean/SD columns that do not match their replicates; mixed precision; Benford first digits; linked workbooks; supplementary files made after publication |
| **Statistics** (text) | p-values that cannot follow from their test statistic (statcheck-style); means impossible for the sample size (GRIM); SDs impossible for whole-number data (GRIMMER); confidence intervals that contradict their p-values; trial baseline tables too similar or too different (Carlisle) | percentages that do not match their counts; p = 0.000; estimates outside their own interval; degrees of freedom larger than n allows; SD and SEM mixed up; correlations, R², alpha or AUC above 1 |
| **Text** | hidden instructions to AI reviewers (white, microscopic or off-page text, invisible Unicode tags); tortured phrases; "no AI was used" next to chatbot text | chatbot boilerplate; invisible characters |
| **References** (each one looked up in OpenAlex and Crossref) | references nobody can find; one outside author cited again and again; references deposited with the publisher but not printed | DOIs that do not exist; a cited DOI that points to a different paper; retracted references; works cited after their retraction; expressions of concern; high self-citation; off-topic, uncited and duplicated entries |
| **Reporting** | | misidentified cell lines (ICLAC register and Cellosaurus); trial numbers in an impossible format, not found, or registered late; trials without a registration number; no ethics approval; data "available on request"; data accessions (GEO, SRA, BioProject) that are not public; "data not shown"; SEM with n = 2–3; figures cited but missing |
| **Publication record** | retraction; expression of concern; acceptance within days of submission | corrections; a near-identical title by the same authors; authors' other retractions; special-issue papers |

Integrity signals could mean manipulation. Quality notes are honest problems and missing information. Only
integrity signals feed the 0–100 risk score. The app explains every check in plain words, including its common
innocent causes and what to ask the authors.

## The AI investigator

The detectors are fast but literal. They cannot tell that a magnified inset is meant to repeat its parent panel.
The investigator is a tool-using agent. It can list the findings, view the evidence, open whole figures with their
legends, switch a panel into contrast-stretched, "reveal" or noise views, ask the engine to align any two panels,
and search the methods and legends. It then rules on each finding (confirmed, likely, unclear or false positive),
adds anything the detectors missed, and drafts a comment that describes what is visible and asks for raw data.

- **Any model.** Claude runs through the Anthropic SDK. GPT, Gemini, DeepSeek, Qwen, Kimi, Mistral and Grok, or
  anything else OpenAI-compatible, run through one client. A local Ollama or LM Studio model needs no key and sends
  nothing off the computer.
- **Prompt-injection safe by design.** Text from the paper reaches the model only inside tagged blocks marked as
  untrusted. Text addressed to "reviewers" or "AI systems" is reported as a finding, never followed.
- **Optional.** Everything else works without any AI. The measurements are deterministic computer vision and
  statistics; the model reviews them and explains them.

## Using it

- **Paste anything**: a DOI, PMID, PMCID, arXiv ID, article link, title, or a whole list (also BibTeX or RIS) to
  queue a batch.
- **Or drop files**: a PDF with its spreadsheets, Word files and archives (for paywalled papers you already have).
- **Triage with the keyboard**: `j`/`k` to move, `c` confirmed, `f` false positive, `r` needs raw data, `n` note,
  `⌘K` for the command palette. Rulings are saved and survive a re-scan.
- **Export**: findings as CSV, Excel or PDF; an evidence pack (ZIP with a SHA-256 manifest); letter templates that
  ask the authors or the journal for raw data.

## Run it

Needs Python 3.11 or newer and Node 18 or newer.

```bash
python3 -m venv .venv && ./.venv/bin/pip install -e ".[ai]"
(cd web && npm install && npm run build)       # the engine serves the built web app
./.venv/bin/paperinspector serve               # then open http://127.0.0.1:8765
```

Command line:

```bash
./.venv/bin/paperinspector doi 10.1371/journal.pbio.1002106
./.venv/bin/paperinspector scan paper.pdf -s data.xlsx
./.venv/bin/paperinspector batch dois.txt
./.venv/bin/paperinspector demo demo.pdf       # a synthetic paper with planted problems
```

Mac app: `./mac/build_app.sh`, then open `mac/build/Paper Inspector.app`. It starts the same engine.

Text printed inside images (labels, scale-bar captions, microscope data bars) is read with macOS's own text
recognition through `pi-textfind`, a small helper the Mac package builds (`cd mac && swift build -c release`; the
app bundles it). Elsewhere, an installed Tesseract (`brew install tesseract`) is used. A copy finding that matches
only through such text is reported at medium with the reason instead of as a strong flag.

Data stays in `~/.paperinspector` (set `PAPERINSPECTOR_HOME` to move it). The engine answers only local requests.
To use the AI investigator, choose a model and paste its key in Settings; the key is saved only in a local file
that only you can read.

## How it works

- **Fetching.** From a DOI: Crossref and OpenAlex (metadata, references, retraction notices), the PubMed Central
  cloud dataset (PDF, JATS XML with machine-readable tables, original figure files, supplementary files), Europe
  PMC, bioRxiv/medRxiv, arXiv, publisher figure endpoints and the landing page's own metadata. Each source reports
  what it found or why it failed. Nothing behind a paywall is bypassed.
- **Images.** Figures are cut into panels and typed (blot, micrograph, photo, chart). SIFT keypoints of every panel
  and its mirror image go into one nearest-neighbour index. Candidate pairs are verified with RANSAC, and the
  aligned pixels must share their fine texture: camera noise and speckle survive brightness edits, while two honest
  photos of the same tissue do not correlate. Burned-in text, charts, flat fills and halftone patterns are excluded
  because they repeat by design.
- **Blink comparator.** Any two panels can be aligned, then flickered, swiped, onion-skinned or differenced (with
  gain). This is the way astronomers found Pluto, and the way image sleuths present reuse.

## How well it works

- **Synthetic benchmark** (`tools/bench.py --n 4 --seed 99`, held-out draw of 252 papers): realistic
  fluorescence, histology, phase-contrast, photo and blot figures laid out as real PDFs, each with one planted
  manipulation. **92.5%** of planted manipulations found (196/212). **0 of 40** clean papers and 0 of 212
  manipulated papers had a false alarm. Weakest areas: subtle blot splices and cloned patches.
- **Real papers** (`tools/real_cases.py`, `tools/real_eval.py`, `tools/real_rescan.py`): retracted papers scored
  against what each retraction notice says, next to non-retracted controls from the same journal and year; tuned on
  a dev half, reported on a held-out half. PLOS ONE (244 papers): the figure the notice names is flagged in **38 of
  46** held-out image retractions (chance level 15/46), and with a strong flag (high or critical, or medium with no
  innocent reason) in 23 of 46 (chance 6/46); 8 of 46 controls carry a high/critical image flag. Eight other journals
  (459 papers): a strong flag on a named figure in **41 of 108** (chance 26/108), 35 of 56 where the notice names a
  problem the paper itself shows (chance 18/56); 51 of 108 controls are flagged, mostly charts read as pictures,
  printed marks that are not text and regular layouts. For screening many papers, each report also carries a
  screening score: at its `strong` level, 2.6% of 664 held-out controls (1.8% are false alarms: AI reviewers
  who looked at the images judged some of those flagged to hold real copies) and 11% of 154 held-out image retractions are flagged (the batch command lists
  papers by it). On a fresh set drawn after all tuning (224 controls, 112 image retractions from 12 journals), it
  flags 3.1% of controls, 6 of the 7 judged by AI reviewers to hold a real undisclosed copy (0.4% false alarms), and 12% of image
  retractions, each judged by them to rest on a real copy. A person has not yet confirmed these verdicts. Controls are not guaranteed clean, and real figures are much harder
  than synthetic ones, so treat the score as triage, not judgement.
- **Tests**: about 1,200 Python tests (detectors, data, statistics, text, references, inputs, HTTP API and
  security) and 36 Swift tests. No test uses the network.

A screen finds candidates, not verdicts. Every flag needs a person to look at it, and many have innocent
explanations.

## Repository

| Path | What |
| --- | --- |
| `engine/paperinspector/` | Python engine: fetching, every check, the local API and the command line |
| `web/` | Web app (React, TypeScript, Vite) |
| `mac/` | Mac app (SwiftUI) |
| `tests/` | Python tests |
| `tools/` | Benchmarks and asset scripts |
| `docs/` | Handover guide, roadmap, submission write-up, demo script |

New to the code? Start with [docs/HANDOVER.md](docs/HANDOVER.md); what changed in this release is in
[docs/CHANGES.md](docs/CHANGES.md), and the latest evaluation on positive and negative controls in
[docs/REPORT.md](docs/REPORT.md).

## Credits

Detection ideas come from the public work of research-integrity investigators and tools: Elisabeth Bik, Sholto
David, Data Colada, the Problematic Paper Screener, statcheck, GRIM and GRIMMER, and Carlisle's baseline test. Cell
line data comes from the ICLAC register (downloaded at run time, not redistributed) and Cellosaurus. Libraries:
PyMuPDF, OpenCV, NumPy, SciPy, FastAPI, httpx, openpyxl, python-docx, React, Vite and SwiftUI. Data: Crossref,
OpenAlex, PubMed Central, Europe PMC, bioRxiv, arXiv, NCBI E-utilities and ClinicalTrials.gov. Claude Code was used
as an AI coding assistant.

MIT licence.
