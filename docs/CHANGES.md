# Changes

What changed in this release, newest first. The full record, with every measurement and what was tried and not
shipped, is in `docs/ROADMAP.md`; how to run, test and extend the project is in `docs/HANDOVER.md`.

## Unreleased - screening score, retraction stamps, text inside images, repeated files, fairer real-paper scoring

### Reviewed improvements (1,000 ideas, 44 approved)

Five writers proposed 1,000 ideas (200 each: image false alarms, image recall, unattended screening, the other
checks, evaluation and output). Five independent reviewers checked every idea against the code, measured the
promising ones offline on the dev halves, and approved 44; the rest were kept for later (813) or rejected (143, often
because the idea's claim about the code was wrong or a dev measurement lost real copies). Four implementers applied the
approved ones with tests, measured them again on dev, and dropped any that failed. Shipped:

- **Screening score** (`screening.py`; dev controls at `strong` 20 to 15 of 679, false ones 9 to 4, no real-copy
  control and no retraction lost):
  - one piece of evidence per connected group of matches: matches that share a panel or a set of figures count once,
    so one template, ruler or logo matched across three figures is no longer three independent pieces;
  - a mirrored copy turned a quarter turn (a transpose: well plates, symmetric heatmaps and grids) weighs as a copy
    inside one figure; the finding itself is unchanged;
  - a paper whose figures were not examined (coverage not full, or no panel) gets level `unchecked`, never `none`.
- **Raw-image supplements** (`pipeline._mark_raw_supplement`): a match between a figure and the paper's own
  supplementary figure labelled raw, uncropped, original, full-length or unprocessed is reported at medium with the
  reason `raw-image supplement`, never removed.
- **Unattended batches** (`cli.py`, `fetch.py`, `batchqueue.py`, `exports.py`):
  - each finished paper is one line in `<data folder>/batches/<name>/results.jsonl`, saved at once; the CSV and the
    summary are built from it, and `--resume` skips the finished papers after a crash, a stop or a reboot;
  - the whole list is read (the queue's 300-paper cap no longer cuts a command-line list silently; when a cap applies,
    what it cut is named);
  - a paper for which nothing could be fetched while Crossref and OpenAlex were both unreachable is an outage
    (`fetch.Offline`), not a result: the batch waits and probes the network (2, 4, 8, then every 15 minutes, up to
    `--offline-wait` hours, default 12) and scans the same paper again; the batch queue does the same;
  - on macOS the batch keeps the computer from idle sleep (`caffeinate -w`; `--allow-sleep` turns it off; a closed
    lid still sleeps it); Ctrl-C and SIGTERM write the CSV and summary before stopping; a lock stops two runners on one
    batch; a warning when the data folder is inside the system temp folder;
  - the printed list reads flagged papers first, then the papers that could not be checked (with the reason), then the
    clean ones; the batch CSV gains `coverage`, `verdict`, `figures`, `panels` and `unreachable` at the end;
  - the batch queue's file is synced to disk before it replaces the old one.
- **Other checks** (measured on the 1,031 saved clean-control scans; papers flagged before and after):
  - hidden text: a publisher's white "Vol.:(0123456789)" marker is not hidden text (65 to 5 controls; injected
    instructions are still read in every span);
  - cell lines: names that are also surnames or 2-4 letter words (Yamada, McCoy, Parks, Grey, OF, SC, MS) need "cells"
    or "cell line" next to them outside the reference list (249 to 67 controls; every retraction hit removed was a
    collision such as an author name or "McCoy's 5A medium");
  - trial registration: trial wording is looked for outside the reference list and "RCT" only in capitals (97 to 30);
  - ethics: more approval phrases ("institutional animal care and use committee", "Institution Review Board"), and
    subject words counted outside the reference list (196 to 154);
  - references: books, editions, ISBNs, software versions, organisations and pre-1970 works are not Crossref misses
    (107 to 94 at medium);
  - data: p-value, q, FDR, FWER and NES columns are left out of the last-digit and repeated-value tests; an offset copy
    whose constant is an ion or adduct mass (the proton mass) is not reported.
- **What could not run is said**: a failed extra image check (`image.unchecked`) or data check (`data.unchecked`)
  becomes an info finding instead of vanishing.
- **Web app**: the screening level and its evidence are shown on each run and in the queue (in plain words: "Review
  first", "Review if time allows", "No priority flags", "Not screened"); the headline score is the detector score,
  with the score after the AI review on a second line, so text injected into a paper cannot move the main number;
  panels read as charts or text are outlined as "not compared as a picture"; the library search shows the true total.
- **AI investigator**: the findings list comes in pages of whole findings (it used to be cut mid-text at 30,000
  characters); an OpenAI-compatible model is told when images were not sent.
- **Reports**: the PubPeer draft leaves out flags that carry the engine's own innocent reason unless a person confirmed
  them; figure legends are kept up to 5,000 characters (600 before).
- **Benchmark tools**: `tools/real_screen.py` names labelled papers missing from a rescan; a test checks that every
  catalogue check has a short name in both apps.

Measured and not shipped from the approved list: within-figure copies with strong numbers weighing double (it lifted
5 dev retractions but also a clean control whose "copy" was two different network plots in a schematic); a band-row
test before the text rule in panel typing (the 10 dev panels it moved were labels and plots, no blot strip).

### Screening many papers

- **A screening score per paper** (`engine/paperinspector/screening.py`, `report["screening"]`). The finding
  severities are written for someone reading one paper; screened over many papers, most strong image findings are
  honest repeats, and some kinds of evidence are far more telling than others. Each strong image finding gets an
  evidence class (one picture in two figures; a copy rotated, flipped, rescaled or stretched; two panels of one figure;
  a repeat inside one picture; a blot row shown twice; pixel-identical panels), weighted by how often that class was a
  real copy when judged by eye on the dev halves: a transformed copy counts fully only when it rests on 25 or more
  matching keypoints, a repeat inside one picture only when it spans 13 or more keypoint blocks. Findings with an
  innocent reason give no evidence. A paper's score adds its three strongest independent pieces (1, 0.5, 0.25), and
  its level is `strong` (4 or more), `some` (2 or more) or `none`. The batch command lists papers strongest first, and
  the batch queue rows and the batch CSV carry the score and level. The finding-level report is unchanged.
- `tools/real_screen.py` (new) measures it on the real-paper benchmark: for every cut-off, the share of control
  papers flagged (with a 95% interval) against the share of image retractions flagged anywhere and on a figure their
  notice names; `--known-real` counts controls found by eye to hold a real copy as image problems.
- `tools/real_cases_screen_dois.json` and `real_cases_screen_truth.json` (new): 1,032 more non-retracted controls,
  drawn like the first ones (same journal and year as a retraction of the two sets, PLOS ONE also the same field) and
  split with the retraction they were drawn for, so the false-alarm rate of a screen can be measured.

### Image checks

- **Text inside images** (`imgutil.ocr_mask`, `pipeline._text_only_clones` and `_text_only_pair`,
  `mac/Sources/TextFind`). Text printed inside a picture (labels, scale-bar captions, microscope data bars, numbers)
  is read with macOS's own text recognition (Vision) through `pi-textfind`, a small helper the Mac package builds and
  the app bundles, or with Tesseract where installed. A repeat inside a panel, or a match of two panels (also across
  the papers of a case scan), that disappears once that text is left out is reported at medium with the reason
  `text`: it may be one label printed over two different pictures, or a copy of a picture too featureless to match
  without its labels. A panel is read upright and turned a quarter either way (axis titles, colour-bar labels). Text
  is read only for the panels a finding rests on, and nothing is masked before the comparisons any more (text Tesseract read used
  to be, which removed such findings outright and retyped text-heavy panels as charts). The blink comparator and the
  AI investigator's compare tool leave the read text out as well.
- **Retraction stamps are taken off before figures are cut** (`engine/paperinspector/pdfdoc.py`). Many publishers
  print a large diagonal "RETRACTED" stamp across every page of a retracted article's PDF. Figures cut from such a
  PDF carried the stamp's letters across their panels, so a copied field no longer matched its copy, and retracted
  papers were checked on dirtier figures than their controls. A stamp is a run of at least four large turned letters
  (28 pt or more, at least 10 degrees off both page axes, reaching across a fifth of the page diagonal; stamps seen
  are 30-115 pt at 35-45 degrees, turned figure labels 4-9 pt). It is removed by switching off an optional-content
  layer that holds only the stamp, or else by dropping the stamp's glyphs from the page content; the page must then
  render as before away from the stamp's letters, or the original page is kept. A stamp that changes size or font
  along its line (small capitals, two fonts) is one stamp; a stamp drawn in two lines is found as two runs, both are
  taken off, and it is named by the line that says retracted. The status line says a
  retraction stamp was removed, or quotes any other large watermark that was.
- **Word supplements** (`tables.read_docx`): Word stores a drawing's picture twice, the second copy for older versions
  (`mc:Fallback`), shown nowhere. Only pictures the document shows are read now; the two copies were reported as one
  picture used twice (10 findings in one dev control).
- **Identical figure files under two numbers** (`sources.repeated_files`, `pipeline._repeat_findings`): the picture
  is examined once, and one finding names the two numbers: high when the article PDF prints the picture under both,
  otherwise medium with the reason (an archive serving one figure's file twice looks exactly like a paper printing
  one picture twice). When the PDF clearly prints another picture under the copy's number, that cut is used instead,
  only if it shows no other figure's file.
- **Panels stacked on one spot** (`panels.distinct`): two panel boxes that share 80% of the larger one's area are one
  panel. A picture placed over its own copy was compared with itself as "pixel-identical".
- **Supplements that are the article again** (`fetch._drop_article_copies`): a supplementary PDF or Word file holding
  30% or more of the article's word 8-grams, from all through it (a quarter or more of the 8-grams of at least 7 of
  its 10 stretches), is the publisher's copy or a
  manuscript draft and is skipped; a file that reprints one section, such as the methods, is kept.

### Data checks

- **Long decimals on large values** (`datacheck._resolution`): a table column exported with many decimals on values in
  the hundred thousands put the grid the repeated-values check works on beyond what an integer holds; the cast
  overflowed (a warning, then a made-up grid). Such a column now keeps its printed precision. Seen on 5 papers of the
  screening scan.

### Real-paper benchmark

- `tools/real_score.py` (new) holds the counting rules shared by `real_eval.py` and `real_rescan.py`: **strict**
  (critical or high, plus medium with no innocent reason that is not a splice or flat patch), **medium+** (the rule
  used so far) and **high+**. Each prints by subset: the truth files' new `visible` field, read from each notice by
  two readers blind to each other and to every scan (`within`: a problem a scan of the article alone can see;
  `cross`: reuse from other papers only; `none`; `unclear`), and how the main figures were read (PDF-cut or files).
  The headline is strict on `within`.
- `tools/real_rescan.py --main-from-pdf never|if-cut|matched|always` cuts the main figures again from each run's saved
  PDF. `matched` is the fair chance level: the controls of retractions whose figures were cut from their PDF are cut
  from their own PDF too, so both sides are read the same way. `--scored` rescores an earlier `--out` file.

### Measured

Tuned and judged on the dev halves; the held-out halves were measured once, after the text work (last group).

- Eight other journals, dev (102 image retractions, 101 controls), each scan's saved figures re-checked with
  `--retype`. The first shared release against this version:
  - strict: 34 to **51** of 102 (chance 18/101); `within` notices 25 to **33** of 52 (chance 11/52);
  - controls with a high/critical image flag: 43 to 42 of 101 (118 to 116 findings);
  - one hit lost, a chart compared with itself (the stacked panels above), which an earlier audit had judged a
    false alarm.
- The stamp removal alone, on the fair chance level: strict 33 to 51 of 102 (chance 18/101); `within` 24 to 33 of 52
  (chance 13/52); `cross` 6 to 13 of 44 (chance 5/43). No retraction lost a hit and no control changed.
- **By eye**: 8 judges looked at every flag on a named figure, and 5 skeptics re-measured every claimed copy. A real
  copy of the kind the notice names is on a named figure in **27 of the 66 flagged retractions**, against 18 with
  the stamps left on (an audit of the release found 17 of 45). 25 of the 27 are `within` notices. Six more (four of
  them on findings that count under strict) show a real copy of another problem than the notice names. No flag sits
  on the leftovers of a removed stamp.
- The cost: retractions for reasons other than images with a high/critical image flag rose from 7 to 13 of 22 (9 to
  28 findings). By eye, 10 of the 11 papers that gained flags are false alarms: 13 of their 19 false findings are
  printed text and scale bars (microscope data bars, words burned into video frames, legend text) and 3 two channels
  of one field (one of them a channel beside its merge); one is a real, undisclosed copy. They are the same false
  alarms the controls already show; these measurements read no text inside images (see the text entries below).
- PLOS ONE dev, stamp work: unchanged (strict 45 of 56, chance 13/56; 20 of 56 controls flagged).
- Synthetic benchmark unchanged: 196/212 found, 0 of 40 clean papers with a false alarm (`--n 4 --seed 99`);
  149/159, 0 of 30 (default draw).
- **Text inside images**, dev, against this version without it (`PAPERINSPECTOR_TEXTFIND=off`, no Tesseract):
  - eight other journals: controls with a high/critical image flag 48 to **37** of 101 (187 to 120 findings);
    retractions for other reasons 13 to 7 of 22 (28 to 12 findings); strict 51 to 44 of 102 (chance 18 to 12/101);
    `within` 33 to 29 of 52 (chance 13 to 9/52); medium+ unchanged (66). All 27 right-reason hits still count under
    strict. Of the 7 papers whose strict hit moved to medium, 6 were false alarms by eye; the seventh, judged partly
    right, had its only strong flag on its own "nm" labels. The non-image retraction with a real undisclosed copy
    stays flagged;
  - PLOS ONE: controls 20 to **15** of 56 (50 to 33 findings); strict 45 to 44 (chance 13 to 9/56), the one hit that
    moved being a labelled table-text false alarm; medium+ unchanged;
  - labelled dev findings that the lab matches again from their saved panels: once their text is left out, 251 of
    549 false alarms and 7 of 229 real copies no longer match. The 7 are copies of nearly featureless pictures
    matched through their labels (an empty gel, smooth blot bands, a heatmap, sparse flow plots, a tissue section
    labelled on the tissue); such copies are now reported at medium;
  - synthetic benchmark unchanged (196/212 and 0/40; 149/159 and 0/30).
- **Held-out halves**, measured once, this version without and with the text re-check:
  - eight other journals (108 image retractions, 108 controls): strict 48 to 41 (chance 35 to 26); `within` 39 to 35
    of 56 (chance 22 to 18); medium+ 61 against chance 47 in both; controls with a strong image flag 62 to **51** of
    108 (469 to 298 findings); retractions for other reasons 8 to 6 of 18;
  - PLOS ONE (46 and 46): strict 28 to 23 (chance 9 to 6); `within` 23 to 21 of 35 (chance 7 to 5); medium+ 38
    against chance 15 in both; controls with a strong image flag 13 to **8** of 46 (44 to 27 findings); retractions
    for other reasons 8 to 6 of 21;
  - by eye, to report only: on the 12 held-out retractions whose strong flag moved to medium, the 27 findings moved
    are labels, legends, axis numbers and scale-bar captions over different pictures, two channels of one field, or
    panels that are only text, except one pair of saturated GAPDH strips under the same label that cannot be told
    apart either way. None is a clear real copy;
  - for reference, the first shared release measured these halves under the old rule (medium+, controls read from
    their saved figures): 38 of 108 against chance 44, 62 controls flagged; PLOS ONE 38 of 46 against 15, 13.
- **What a screen of controls flags, by eye** (dev, after the text re-check): the 63 dev controls with a strong image
  flag carry 215 strong findings other than pixel-identical panels. 13 are real, undisclosed copies, in 7 papers (7
  of the 157 dev controls); 2 are unclear; 200 are false: two channels or views of one field 45, blot look-alikes 41,
  text the reader missed 27, one field shown twice on purpose 21, charts compared as pictures 16, printed marks 15,
  drawings and icons 12, Word's hidden picture copies 10, regular textures 6, flow-plot templates 4. No single cause
  clears more than 7 of the 56 controls flagged only falsely. By class, judged on dev retractions and controls
  together, a strong finding was a real copy in 78% of cross-figure copies, 63% of transformed copies (82% of those on
  25 or more keypoints), 31% of copies within one figure and 21% of repeats inside one picture.
- **Turned text**: on the eight journals' dev half, 37 to 35 of 101 controls keep a strong image flag (120 to 112
  findings), and one retraction's strong flag, judged wrong for its reason, moved to medium; PLOS ONE unchanged. On
  the labelled dev findings it lowers 7 more false alarms and 1 more real copy (a featureless gel matched through its
  turned lane labels).
- **Screening score** (paper level, a flag anywhere in the paper). The levels were set on dev with the first
  controls and 145 of the new ones (158 image retractions, 302 controls: at `strong` 10 controls, 3.3%, and 25
  retractions, 16%), and the held-out half was measured once with 150 new controls (304 controls: `strong` 12, 3.9%,
  95% 2.3-6.8%; by eye 4 of them hold a real copy, so 8 false alarms, 2.6%). The rest of the 1,032 new controls were
  then scanned (all 1,032, 40 with no figures to read) and both halves measured again with nothing changed; the
  held-out figures below are that second, report-only look (154 image retractions, 664 controls):
  - `strong`: **19 controls (2.9%, 95% 1.8-4.4%)** and 18 image retractions (12%), 12 of them on a named figure;
  - `some`: 49 controls (7.4%) and 29 image retractions (19%);
  - eight journals: `strong` 17 of 484 controls (3.5%), 11 of 108 retractions (10%); PLOS ONE: 2 of 180 controls
    (1.1%), 7 of 46 retractions (15%);
  - for comparison, a strong image flag of the finding-level report (high or critical) sits on 218 of these 664
    held-out controls (33%);
  - by eye: 5 of the 19 controls at `strong` hold a real, undisclosed copy (an image shown under conflicting labels or
    another stain, group and day, or re-shown under the same label without saying so). The other 14 rest on drawings
    (construct diagrams, sequence logos), hatched bar fills, flow-plot frames and scatter plots, symmetric heatmaps,
    gels with one layout, scans of one patient at two visits, frames of one video, a summary figure re-showing two of
    the paper's panels, and a channel beside its own merge. Counted that way, **14 of 664 controls (2.1%, 95%
    1.3-3.5%)** are false alarms at `strong`;
  - dev with all its new controls (679 controls): `strong` 20 (2.9%); by eye 11 of the 20 hold a real copy (7 of the
    15 new ones: a field flipped or rotated under another condition, a control field reused inside a disease group,
    two days of a culture shown by one photograph), so 9 false alarms (1.3%): brain-template maps, a ruler strip,
    clip-art, a synthetic test glyph, one model photographed at successive stages, a well-plate grid, simulation
    renderings, a blot matched to the paper's own raw-image supplement, and Word's hidden picture copies in a scan
    saved before that fix (scanned again, the paper falls to `some`);
- **After the reviewed improvements** (nothing tuned on held-out or on the fresh set):
  - dev: `strong` 20 to **15 of 679 controls (2.2%)**, false ones 9 to 4 (0.6%); image retractions unchanged (25 of
    158, 23 on a named figure);
  - held-out, a third report-only look: `strong` 19 to **17 of 664 controls (2.6%)**, false ones (by the earlier
    by-eye verdicts) 14 to **12 (1.8%, 95% 1.0-3.1%)**; image retractions 18 to 17 of 154 (11%). The one lost is a
    real case: one picture shown in four figures, which the grouping rule now counts once (3.5, `some`);
  - a **fresh set** drawn and labelled after all tuning, never used for any decision: 191 retracted papers from 12
    journals (3 of them new to the benchmark), labelled from their notices by two independent readers (agreeing on 187;
    the other 4 settled by reading them), 112 of them image retractions, and 224 controls (two per image case, same
    journal and year). Figures read as a screen reads them: `strong` on **7 of 224 controls (3.1%)** and 13 of 112 image
    retractions (12%; 10 of the 56 whose notice names a problem inside the paper), against 8 and 13 before the
    improvements. By eye, 6 of the 7 controls hold a real undisclosed copy and 1 is a false alarm (a one-page
    supplement read both as a figure and as its embedded image, matching itself), so **1 of 224 controls (0.4%)** is a
    false alarm; all 13 retractions rest on a real copy, on a named figure where the notice names one; the 4 non-image
    retractions at `strong` are false alarms (a plot template, a schematic re-showing a picture under its own label, a
    text label, an oncoprint grid). With the controls cut from their PDFs like their retractions, `strong` sits on 12
    of 224 controls before and after;
  - synthetic benchmark unchanged: 196 of 212 planted manipulations found (92.5%), 0 of 40 clean papers flagged
    (held-out draw); 149 of 159 (93.7%), 0 of 30 (development draw);
- 1205 Python tests pass.

### Measured and not shipped

- **Four more look-alike rules** (printed matter judged on the picture left once rules, glyphs and scale bars are
  masked; the printed-matter test extended to white type on black, grey pages and duplicates; "a copy matches at
  one place, a look-alike also elsewhere"; band outlines of blot look-alikes). On the labelled dev findings they
  recognised 142 more of the 590 false alarms and none of the 231 real or 952 synthetic copies. Five attackers then
  planted real copies on real dev panels, and the rules called 868 of them innocent: a field shown three times, or a
  channel reused while the merges are shown, looks like a regular layout to the uniqueness test; blot bands, plot
  dots and bright nuclei look like print; a pasted band with its contrast changed, or downscaled, looks like a
  different band. Repaired until none of those is marked, the four kept 31 of the 142, partly through thresholds
  fitted to the attacks.
- **A camera-texture test for drawn shapes**: transformed matches of icons, analysis rings and charts were most of
  the strong screening evidence on dev controls, so the share of unclipped pixels with camera noise in the matched
  regions was measured. JPEG ringing and anti-aliasing give drawn content as much "noise" (0.80-1.00) as real copies
  (0.40-1.00); the keypoint count separates them instead (see the screening score).
- **Masking text before the comparisons** (what the engine did with Tesseract's text): on dev it left fewer controls
  flagged (32 of 101 and 12 of 56) but removed findings outright, among them 2 of the 27 right-reason hits and a real
  PLOS ONE duplicate, and it retyped text-heavy panels as charts, which takes them out of every image check.

## 2026-11-16 - first shared release

### Image checks

- **Flow-cytometry plots drawn on one template** (`engine/paperinspector/plotrepeat.py`, new). Two plots of different
  samples share axes, gates and labels, so the panel comparison used to report them as the same picture (critical or
  high). A pair of single plots is now judged by its scattered events: the events of one plot are mapped onto the
  other and their coincidences counted around the match. A re-used plot keeps its events where they were; two samples
  on one template coincide only at chance. Such pairs are reported at medium with a sentence saying why.
  - Each event counts once whatever its marker (dots, square markers, larger anti-aliased markers, dots a PDF renderer
    enlarged), and a lone dot is placed both on its brightest pixel and at its centroid; a pair is lowered only when
    both placements call it a template repeat.
  - An independent review found that the first version lowered exact copies drawn with 3-5 px square markers; three
    further adversarial rounds re-rendered real and synthetic plots the ways a re-used plot reaches a page. Real copies
    wrongly lowered, first version against this release: 58 of 1,138 against 0 of 1,422 (flat-topped markers); 348 of
    5,257 against 0 of 5,589 (larger markers at another size); 1,117 of 3,919 against 6 of 4,083 (markers at their
    limits); 120 of 4,716 against 33 of 4,712 (real dev panels shown 107 ways).
  - Dev halves: 10 of the 11 audited flow-plot false alarms and all 143 same-paper template pairs recognised; none of
    the 159 labelled real copies.
- **Look-alike repeats** (`lookalike.py`): printed matter, regular layouts (lanes, wells, tiles) and a fluorescence
  channel beside its merge are reported at medium with the reason, never removed. Together with the plot rule they
  recognise 127 of 399 audited false alarms and none of 159 real or 952 synthetic copies.
- **Charts and labels typed as pictures** (`panels._drawn`): JPEG'd plots, tables and labels no longer reach the
  picture checks; flow-cytometry plots stay pictures.
- **Supplement copies, strip borders and clipping levels** (`fetch.py`, `forensics.py`): an article's own PDF or
  figure images are no longer taken as its supplement, and a seam or flat patch at a strip border or clipping level is
  no longer a splice or paint.
- A magnified view that is also a look-alike repeat now says why it may be innocent.

### Privacy

- A check that fails now shows the user's home folder as `~` in its message, so a report or evidence pack sent to a
  journal does not carry the account name.
- Supplementary workbooks: the author and last-saved-by names are no longer read at all (they were never reported).

### Measured

- Real papers (`tools/real_cases*.json`, dev/held-out split, held-out never used for tuning). PLOS ONE held-out: the
  figure a notice names is flagged in 38 of 46 image retractions (chance 15/46); 13 of 46 controls carry a high or
  critical image flag. Eight other journals held-out: 38 of 108 (chance 44/108), 62 of 108 controls flagged - the
  image checks do not yet separate retracted papers from controls there (see "Left to do" in `docs/ROADMAP.md`).
- Synthetic benchmark (`tools/bench.py --n 4 --seed 99`): 196 of 212 planted manipulations found, 0 of 40 clean
  papers with a false image alarm.
- 980 Python tests pass (`.venv/bin/python -m pytest -q`); 36 Swift tests (8 need a live engine).

### Measured and not shipped

- A veto giving flow-plot repeats inside one panel back their full severity: no cost on the benches, but it gave back
  39 of 3,909 planted copies and fired on none of the 267 real dev cases.
- A rule for flow-plot repeats inside one panel (2 of 399 false alarms, thin margins); a fourth look-alike rule for
  blot strips under identical lane labels (it also lowered a tenth of planted reused loading controls); an OCR-free
  text finder.
