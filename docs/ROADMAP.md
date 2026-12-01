# Improvement plan and status

A full audit (design, engine bugs, security, tests, and ~290 feature ideas) was run first (notes in
`docs/audit/*.json`). Work is done in waves; each wave's agents own separate files. For a guide to picking the work
up, read `docs/HANDOVER.md`.

## Done

- **Wave 1 — bugs and security** (commit "Wave 1: …"): every verified engine and server finding fixed, with ~150
  new regression tests. The local server requires the `X-Paper-Inspector: 1` header on POST and DELETE and only
  answers localhost hosts.
- **Mac redesign** merged into `main` (three-column layout, Settings scene, menus and shortcuts, queue, exporter).
- **Wave 2 — new checks** (all wired into the pipeline):
  - Statistics: one extractor for t, F, r, chi-square and z in all common layouts; GRIMMER; confidence interval
    against p-value; estimate outside its interval; df against stated n; SD/SEM mix-ups; out-of-range r, R², alpha
    and AUC; Carlisle baseline balance on trial tables. More chatbot and tortured phrases.
  - Images: mirrored and 180° clones inside one image; reused band rows (loading controls) between blots;
    copies shown as a negative; one embedded PDF image placed twice; Bik categories I–III on every duplicate.
  - Data: copied-and-shifted runs (plus or times a constant); one finding for a table supplied twice; typed values
    over a formula column; Excel calculation-chain order; linked workbooks; mean/SD columns recomputed from
    replicates; mixed precision; repeated decimals; Benford (strict); supplementary-file timeline from the files'
    own metadata (no person names read).
  - References and record: cited DOI pointing to an unrelated paper; works cited after their retraction;
    expressions of concern; batched Crossref/Retraction Watch lookups; the paper's own Crossref record; named
    sneaked references; special-issue flag; trial IDs (format offline, ClinicalTrials.gov online); Cellosaurus.
  - Scored (integrity) additions: `data.offset_copy`, `stats.grimmer`, `stats.ci_p`, `stats.carlisle`. The rest
    are quality notes.
- **Wave 2 — back end**: saved rulings per finding with stable fingerprints, notes and history; cancel for scans
  (also inside a download); persistent batch queue; CSV, XLSX and PDF exports; evidence pack with SHA-256 manifest;
  letter templates; run search and tags; check catalogue for every emitted check; smart input (DOI, PMID, PMCID,
  arXiv, links, titles, BibTeX/RIS) with `POST /api/resolve`; retries with backoff; per-source fetch status in the
  report; optional contact email (sent only when the user sets one).
- **Wave 3 — web redesign**: dark figure stage with zoom, pan and loupe; full-stage blink comparator (blink,
  swipe, onion, difference with gain, side by side); visible panel outlines; keyboard triage with rulings; command
  palette; deep links; resizable panes; export menu and letters; batch dashboard; catalogue popovers;
  accessibility pass; no third-party fonts loaded.
- **Mac app, wave 2**: rulings in the inspector with menu shortcuts, catalogue section, export menu, letters,
  batch queue in the sidebar, cancel through the engine, contact email in Settings.
- **Verification**: 501 Python tests, 36 Swift tests (8 need a live engine), web build clean. Image
  benchmark held out (`--n 4 --seed 99`): 195/212 = 92.0% recall, 0/40 clean false alarms; development draw
  (default): 149/159 = 93.7%, 0/30. Real papers (12 retracted, 12 controls): named figure flagged in 4/7 image
  retractions, median score 44 vs 0. That run found a data false alarm on a theoretical m/z table, now fixed (exact
  relations to the last printed digit; theoretical m/z and isotope columns skipped by the copy, repeat and digit checks).

- **Demo paper, wave 2 plants**: Figure 5 (a mirrored clone in F5.c, one loading-control strip under two blots in
  F5.a/F5.e), GRIMMER and CI/p sentences in the Results, and an offset copy (+0.5) on a new "Fig 4 source data"
  sheet. Figures 1-4 and the other sheets are unchanged. The longer text also turns on the reporting-statement
  notes (no ethics, data, funding or conflict-of-interest statement), which are correct for this paper.
- **Shared strips are no longer "the same image"**: two blots that match as whole panels only through one shared
  strip of bands (the demo's F5.a/F5.e) are now reported as "share the same row of bands", with the strip boxed and
  a sentence on how little the rest agrees (`pipeline._duplicate_finding`, `imgchecks.strip_finding`,
  `blotrows.shared_strip`). Whole copies stay whole: also when a row was saturated, re-compressed, pasted over or
  painted out (the background around the differing row is then still the copy's), and when the band-row search
  confirms a second copied row. When the band-row search cannot confirm the strip, the strip is reported from the
  panel match only if the old finding was a warning, never more severe, and not when the strip's own background
  noise differs (the same bands imaged twice). The case scan uses the same path, keeping the cross-paper severity
  and the paper names. Bik sentences for every band-row finding now say "strip of bands" instead of "image". Rulings
  saved on an old "same image" finding for such a pair do not carry over (the finding's relation changed). Checked
  with 16 new tests (each guard has one that fails without it), both image benchmarks (unchanged), the 24 real
  papers (no finding changed) and about 600 targeted synthetic cases (only shared-strip pairs changed).
- **Blink comparator fixed** (`GET /api/runs/{rid}/compare`, the frames, the AI investigator's `compare_panels`):
  the cause was not resolution (the comparator's panel crops are the scan's pixels) but the printed panel letters.
  The scan ignores them; the comparator did not, so the demo's F3.b/F3.e (a blot strip turned 180°, a critical
  finding) came back unaligned and F1.a/F1.e scored a texture match of 0.47 instead of 0.98. Each scan now keeps its
  panels' masks (`runs/<id>/masks/<panel>.png`, also in the case scan; left out of the evidence pack), and both tools
  use them through `imgchecks.compare_panels`. A blot pair that shares only one strip of bands is reported as that
  strip (31% instead of 98% for F5.a/F5.e). The web and Mac apps now ask the engine before calling a finding's pair
  "aligned", start side by side when it is not, and never reuse one pair's answer for the next. The Mac app's menu
  block was also wrapped so it builds with newer Swift toolchains (a block takes at most ten items).

- **A larger real-paper benchmark** (244 more papers): 142 retracted PLOS ONE papers (102 retracted for an image
  problem in a named figure, 40 for other reasons) and 102 non-retracted controls from the same year and field, drawn
  with `tools/collect_cases.py` and labelled from the retraction notices by two independent readers
  (`tools/real_cases_more_*.json`). The papers are split into a `dev` half for tuning and a `held-out` half for
  reporting. `tools/real_eval.py` now also prints a chance level (each control scored against the figures its matched
  retraction names: a paper with many figures is "hit" by luck about a third of the time) and the score medians;
  `tools/real_rescan.py` re-runs the image checks offline on finished runs, all papers in about three minutes.
- **Audit of the strong image flags, by eye**: 113 of the 115 high/critical image flags on dev controls were false
  alarms: printed text and tables read as cloned regions (44), plots (12), a merged image containing its single
  channel or bright field (12), naturally repeating patterns (11), drawn templates and icons (9), zoom insets (5) and
  others. All 47 mirrored-clone flags on real papers were false alarms. Of the 228 clone and duplicate flags on the
  figures that dev retraction notices name, 120 are real copies; 35 of the 46 papers with such a flag have a real
  copy matching the notice.
- **Printed matter and symmetric layouts are no longer clones** (`clone._typeset_repeat`, `clone._judge_mirror`). A
  same-orientation repeat is left out when both regions look printed: hard edges (measured after a median filter, so
  pixel noise does not count), a light page tone or a noise-free dark one, and lined up along a row or column or mostly
  page. A mirrored repeat on the same rows or columns as its twin (what a symmetric object, a row of similar bands or a
  symmetric plot also produces) is judged by the camera noise in its calm parts, with the two crops registered on the
  mirror axis: dropped when that noise is clearly independent, reported at medium severity with a sentence saying so
  when it cannot confirm a copy, and as before when it does. Both run before the clone list is de-duplicated, so a
  dropped layout cannot hide a real copy. Checked on a table of 3,083 synthetic copies (micrographs, photos, nuclear
  stains, noisy EM-like images, blots with pushed contrast; several sizes and JPEG qualities) and the audited real
  copies: none is lost; 486 flipped copies placed in line with their source are now medium instead of high or critical.
  An adversarial review of a first version found that it lost real copies (nuclear stains, noisy images, flipped lanes
  a pixel out of register); the rules were redesigned and re-measured, and 47 tests pin each rule (each fails when its
  rule is removed).
- **The same answer on every scan**: the panel comparison's candidate search (FLANN's randomised k-d trees) drew on
  OpenCV's shared random generator, so one paper could get different findings on two scans. It is now seeded.
- **A plain crop is no longer reported as a mirrored copy**: on the mirrored pass, a free affine fit could reflect the
  image back and win over the plain match.
- **Splices under a label row**: the splice check counted rows hidden as printed text as disagreeing with a seam, so a
  label row across almost half a blot hid the splice. It now measures only the rows it can see (8 more splice
  findings on dev retractions, 2 on controls).
- **Blots and micrographs the chart rules skipped**: of 600 panels the scan had typed "chart" (labelled by eye, both
  halves), about 19% of those in the figures retraction notices name were blots or micrographs, which no image check
  looks at. `panels.classify_detail` now keeps such a panel as a picture ("rescued") when it has almost no exactly
  white pixels (rendered charts sit on a pure white page; scans and fluorescence fields do not) and is not a piece of
  a plot: mostly flat fills, a tall sliver, a small or noise-free coloured fragment, a third of it exactly flat, or a
  repeating hatch. On the labelled samples it moves 30 of 60 (dev) and 11 of 30 (held-out) camera images and none of
  the 510 charts and labels. What these panels newly produced on the dev half was 11 real copies (wound-healing frames
  built on earlier frames, an invasion field reused across figures, a blot pair a notice names) and 24 look-alikes, so
  findings that rest on a rescued panel are kept at medium severity (`pipeline._cap_rescued`) and say why; the exact
  copy check also covers rescued panels, which can be too smooth for the keypoint comparison. An adversarial review
  found and fixed: exact copies of rescued panels being lost, the flag surviving a later re-label, the sentence on
  findings it did not lower, and about 9% plot pieces among the moved panels (the flatness test). Synthetic benchmark
  (held-out draw): 196/212, one more blot copy found, still 0/40 false alarms.
- **Figures from Europe PMC**: when a paper's open-access package holds only its text and the publisher refuses
  automated readers (Oncotarget, for example), the figure images now come from Europe PMC's package, matched to the
  figures the XML lists; the full image is used, not its thumbnail, and figure images there are never taken for
  supplementary files (before, they could be scanned again as "supplementary figures").
- **Result** (all 244 papers re-measured with the final engine on the scan's saved figures, `tools/real_rescan.py`;
  held-out half, never used for tuning): the named figure is flagged in 38 of 46 image retractions (37 before; chance
  level 15/46); controls with a high/critical image flag fell from 18 to 16 of 46 (81 to 62 such findings), and strong
  image flags on papers retracted for other reasons from 37 to 21. Dev half: 46 of 56 hits as before, controls 27 to
  25 of 56 (98 to 75 findings). Synthetic benchmark (held-out draw) 196/212, 0/40 false alarms.

- **A validation set from other journals** (459 papers, `tools/real_cases_more2_*.json`): 210 image retractions,
  40 other retractions and 209 matched controls from Scientific Reports, Oncotarget, Molecular Medicine Reports,
  Oncology Letters, Experimental and Therapeutic Medicine, Cell Death & Disease, Journal of Cellular and Molecular
  Medicine and Frontiers in Oncology, drawn through Europe PMC and labelled from the notices like the PLOS set, with
  the same dev/held-out split. The first clean run of the engine (tuned only on PLOS ONE) was no better than chance
  on the held-out half, and about 60% of its controls carried a strong image flag. An audit by eye of 148 strong
  flags on dev controls found 142 false alarms: printed labels and text (54), charts typed as pictures (29), a
  channel beside its merge (26), then layouts, icons, flat backgrounds and look-alike pictures. About a third of
  these notices name reuse from other papers only, which a one-paper scan cannot see.
- **Supplement copies** (`fetch.py`): the run also found that the article's own PDF (a nature.com "Download PDF"
  link: the `s41598-...` in its path read as a supplement number), the publisher's figure images and the same
  supplement offered by a second source were taken as supplementary files, so every figure "matched" its own copy.
  The article's own PDF, its figure images, a file with the same bytes as anything already taken, and a second copy
  of one supplement label are now skipped (`fetch._add_supp`).
- **Strip borders and clipping levels** (`forensics.py`): a seam with blank page beside it is where a blot strip
  begins, not two blots butted together (16 audited splice flags on dev); a flat patch at the panel's own black or
  white point, or one that is part of a blank background, is not paint (9 audited flat flags). The synthetic
  splices and painted strokes are found as before.
- **Look-alike repeats** (`lookalike.py`): a same-orientation repeat that is printed matter (the camera noise around
  a label does not repeat; a line of thin, achromatic glyphs on a white page), a regular layout (lanes, wells, ticks
  and tiles agree at every whole period, and the copy agrees no better with its twin than with its neighbours), or
  a fluorescence channel beside its merge (one side predicts the other but not the reverse, and what is missing is an
  added colour), and a pair of panels matched through printed marks or a channel and its merge, is reported at
  medium severity with that reason. Designed on the dev halves (399 audited false alarms, 159 real copies, 952
  synthetic planted copies): the rules recognise 117 of the false alarms and none of the real or synthetic copies
  (127 with the plot rule below).
  Two rounds of adversarial review planted real copies against them. The first found holes that were closed (a
  copy confined to part of its box, down-scaled nuclear stains, coloured marks on a grey tile, tile grids). The
  second found real copies the rules cannot tell from an honest repeat: a lane group pasted along a blot strip on a
  clipped white page (about half are taken for the layout), a field used in three tiles of a row (about a fifth), a
  single-colour tile reused with an arrow of another colour. So these repeats are never removed, only lowered to
  medium with a sentence saying why they may be innocent. A fourth rule (different blot strips matched through
  identical lane labels) recognised 18 more false alarms but also a tenth of planted reused loading-control strips
  in labelled stacks, and was not shipped. 156 new tests; every protection fails a test when it is switched off.
- **Flow-cytometry plots drawn on one template** (`plotrepeat.py`): two plots of different samples share axes, gates
  and labels, so the panel comparison matched them as the same picture (critical or high). A pair of single plots is
  now judged by its scattered events: the isolated events (away from lines and printed marks) of one plot are mapped
  onto the other, and coincidences are counted at every offset up to 24 px from the match. A re-used plot - retyped,
  re-gated, recoloured, thinned, resampled - keeps its events where they were; two samples on one template coincide
  only at chance. Each event counts once: the maxima on one flat top merge (square markers, and dots a PDF renderer
  enlarged by nearest neighbour), a compact mark up to 31 px that holds one top is one event (a marker drawn larger
  than a dot) rather than print, and a lone dot is placed both on its brightest pixel and at its centroid - the pair
  is lowered only when both placements call it a template repeat. Recognised pairs are reported at medium with that
  reason. Dev: 10 of the 11 audited flow-plot duplicate false alarms (z 3.4 or less) and all 143 same-paper template
  pairs (3.9 or less), none of the 159 real copies (real flow copies 7.6 or more); panels with fewer than 50 isolated
  events, several plots in one panel, or mirrored or rotated pairs get no verdict. An adversarial round planted 2,901
  copies of 60 synthetic flow plots made the ways real plots are re-used: the rule lowers 41 of the 1,415 judged
  (events rescaled 3-7% or moved 10-20% of the axis against an unchanged frame, and copies thinned to a tenth to a
  half of their events) and 125 of 126 judged template pairs. An independent review then found that the first
  shipped version lowered exact copies drawn with 3-5 px square markers (several maxima per marker, chosen by the
  JPEG noise). Three more adversarial rounds re-rendered real and synthetic plots the ways a re-used plot reaches a
  page (another size, nearest-neighbour enlargement, JPEG again on another grid, cut out of a figure, half-pixel
  shifts, relabelled, thinned) with 13 marker shapes up to 24 px. Real copies lowered, first version against now:
  flat-topped markers 58 of 1,138 against 0 of 1,422; larger markers at another size 348 of 5,257 against 0 of
  5,589; markers at their limits 1,117 of 3,919 against 6 of 4,083; the 82 dev flow panels and the real copies on
  the dev halves, each shown 107 ways, 120 of 4,716 against 33 of 4,712 (all from three already-edited copies with
  few coinciding events, made worse again). Template pairs lowered fall a little in the same sweeps (the acceptable
  direction). A panel full of markers is counted on 20,000 of its events at most (6 s and 4.8 GB before, 2.6 s and
  1.5 GB now). A rule for flow-plot repeats inside one panel (clone findings) was designed and attacked too but
  recognised only 2 of 399 dev false alarms, with thin margins, and was not shipped. The reverse was tried as well:
  a veto that gives a flow-plot clone back its full severity when the existing look-alike reasons mark it, if its
  plotted events (with all print removed) repeat at the clone's shift. After one adversarial round it kept all 92
  marked dev clone false alarms and every one of about 9,000 marked honest repeats planted against it, but gave back
  only 39 of 3,909 planted flow copies (most marked copies show only titles, ticks and quadrant labels in the found
  region, which an honest repeat shares) and fired on none of the 267 look-alike clone findings in the dev rescans.
  It was not shipped: no measured effect on real papers, and coloured print is not fully handled. 89 new tests.
- **Charts and labels typed as pictures** (`panels._drawn`): on the new journals a quarter of the picture-typed
  panels in clone and duplicate findings were not pictures (1,336 dev panels labelled by eye): grey-ink plots, tables
  and labels saved as JPEG lose the flat fills and black strokes the chart rules look for and read as "a blot on a
  white background". A panel the rules would call a picture is now typed chart when it is a rendered page (mostly
  exact white, three tones, no noise, strokes rather than dots, and an axis, baseline or rule) and text when it is a
  small label of separate glyphs with crisp edges and no thick, textured marks; rows of blot bands stay blots. Dev:
  53 of 171 labelled charts, diagrams and labels move, and none of the 1,042 labelled pictures, 82 flow-cytometry
  plots or 231 panels holding a real copy. An adversarial review planted realistic pictures on white pages (dot
  blots, transwell membranes, small gels, tilted strips): the first version moved 141 of 825 of them; with the
  straight-line, crisp-edge, textured-core and band-row conditions it moves 3 (and 36 of 3,638 in a broad sweep of 18
  kinds of picture, 1%: adipose tissue, lumens, kymographs, narrow strips). Flow-cytometry plots stay pictures: nine
  real-copy panels on the bench are flow plots. `tools/real_rescan.py --retype` measures a typing change offline.
- **Result** (both sets re-measured with the final engine on each scan's saved figures, `tools/real_rescan.py
  --retype`; held-out halves, never used for tuning). PLOS ONE: the named figure is flagged in 38 of 46 image
  retractions as before (chance 15/46); controls with a high/critical image flag fell from 16 to 13 of 46 (62 to 44
  findings). New journals: the named figure is flagged in 38 of 108 (chance 44/108) - still no better than chance,
  also when only the 69 notices that describe reuse inside the article are counted (25 against a chance of 31; the
  one flag lost this round was a repeat of peaks in a sequencing trace, now typed a chart); controls with a
  high/critical image flag fell from 68 to 62 of 108 (375 to 281 findings). Dev halves: PLOS ONE 46 of 56 hits,
  controls 26 to 20 (77 to 50 findings); new journals controls 51 to 44 of 101 (193 to 123 findings). The typing
  change alone removed 15% of the strong findings on dev controls of the new journals and 6% on held-out controls (12%
  on PLOS held-out). Synthetic benchmark (held-out draw) 196/212, 0/40 false alarms, unchanged.
  The plot rule, measured the same way: dev new journals, 17 duplicate findings in 6 papers lowered to medium (all
  checked by eye: different samples on one template), controls with a high/critical flag 44 to 43 of 101 (123 to 118
  findings), named-figure hits unchanged; PLOS ONE dev unchanged. Held-out: no finding changes on either set. There,
  27 strong duplicate findings join two panels that pass for plots: 20 hold fewer than 50 isolated events (small
  panels with dense clouds - honest template repeats among them stay high), and the 7 judged show coinciding events
  (confocal panels whose inset frames pass for plot frames; their bright spots coincide). Synthetic benchmark
  unchanged. The one-event-per-marker fix after the review, measured the same way: no finding changes on the dev or
  held-out halves of either set, and the synthetic benchmark is unchanged (196/212 held-out, 149/159 dev, no false
  alarms) - the real papers hold no flow plot it decides differently; its gain is the re-used plots of the sweeps above.
- **Fair scoring and retraction stamps** (after the first shared release). Why the eight other journals sat at chance,
  from the dev audit: many hits were false alarms that happened to land on a named figure (17 of 45 dev hits were
  right for the reason the notice gives), many notices name reuse from other papers that one paper cannot show, and
  70 of the 102 retracted papers were checked on figures cut from their PDF, through the publisher's diagonal
  "RETRACTED" stamp, while all 101 controls were read from clean figure files. Done:
  - Scoring (`tools/real_score.py`): a strict rule that leaves out medium findings with an innocent reason, subsets by
    what the notice says a one-paper scan could see (`visible`, labelled blind by two readers) and by figure source,
    and a source-matched chance level (`real_rescan.py --main-from-pdf matched`).
  - Stamps are found as runs of large turned letters and taken off the pages before figures are cut, by switching
    off the stamp's layer or dropping its glyphs, and kept only if the page renders as before away from them.
  - Bookkeeping: identical figure files under two numbers examined once and reported once (high only when the PDF
    prints the picture twice), stacked panel boxes merged, and supplements that are the article again skipped.
  - Dev, eight other journals (102 image retractions): strict hits 34 to 51 (chance 18/101), `within` notices 25 to
    33 of 52 (chance 11/52), controls flagged 43 to 42 of 101. The stamp removal alone on the source-matched chance
    level: strict 33 to 51 (chance 18), `within` 24 to 33 of 52 (chance 13). By eye, with skeptics re-measuring every
    claimed copy: 27 of 66 flagged retractions show a real copy of the kind the notice names on a named figure (18
    with the stamps left on), and no flag sits on stamp leftovers. Cost: 7 to 13 of 22 retractions for other reasons
    carry a strong image flag; of the 11 papers that gained a strong flag, 10 are false alarms, mostly printed text
    and scale bars. PLOS ONE dev and the synthetic benchmark are unchanged, and all 1114 Python tests passed. The
    held-out halves were measured once, after the text work (next item).
- **Text inside images** (step 2 of the precision work): text printed inside pictures (labels, scale-bar captions,
  data bars) is read with macOS's own text recognition through `pi-textfind`, built with the Mac app, or with
  Tesseract; a copy finding that no longer matches once that text is left out is reported at medium with the reason
  `text`, never removed. Dev: controls with a strong image flag 48 to 37 of 101 (eight journals) and 20 to 15 of 56
  (PLOS ONE); strict hits 51 to 44 (chance 18 to 12) and 45 to 44 (chance 13 to 9), all 27 right-reason hits kept
  under strict, medium+ unchanged. Held-out, measured once: controls 62 to 51 of 108 and 13 to 8 of 46; strict 48 to
  41 (chance 35 to 26) and 28 to 23 (chance 9 to 6). Tried first and not shipped: four look-alike rules judged inside
  the reported box (attackers planted real copies on real dev panels and the rules called 868 of them innocent;
  repaired, they kept 31 of 142 extra false alarms), and masking text before the comparisons (it removed real copies
  outright). Details in `CHANGES.md`.
- **Screening score** (towards screening many papers unattended): one score per paper from the evidence classes of
  its strong image findings, weighted by how often each class was a real copy when judged by eye on dev
  (`screening.py`), measured by `tools/real_screen.py` on 1,032 more controls (`real_cases_screen_*`, all scanned).
  Held-out, with all new controls and nothing changed since the first look: at the `strong` level 2.9% of 664 controls
  (95% 1.8-4.4%) and 12% of 154 image retractions; by eye 5 of those 19 controls hold real copies, so 14 false alarms
  (2.1%, 95% 1.3-3.5%); the finding-level report flags 33% of those controls. Also from the audit of dev control flags:
  Word's hidden picture copies are no longer read, and text turned a quarter is read.

## Left to do

0. **Screening many papers unattended** needs about 2% of clean papers flagged. After the reviewed improvements
   (`CHANGES.md`), the screening score's `strong` level sits on 2.6% of 664 held-out controls (1.8% once the real
   copies found among them by eye are set aside; 0.6% on dev) and on 3.1% of 224 controls of a fresh set never used
   for tuning, where by eye 6 of the 7 hold a real undisclosed copy (0.4% false). The false-alarm rate is at the
   target; the catch rate is not: 11-12% of image retractions on held-out and on the fresh set. Next, on dev only:
   - **chains of one picture**: the grouping rule counts matches that share a panel once, so a real picture shown in
     four figures (one held-out retraction) now scores like a template seen three times. A chain of high-quality
     matches over three or more figures needs its own weight, designed on dev and attacked with planted chains;
   - **one file read twice** (found on the fresh set, not fixed so that set stays clean): a one-page supplement read
     both as a figure and as its embedded image matches itself, and a journal figure fetched as both GIF and JPEG
     matches its own copy; main figure files were once listed as supplements. Each copy should be recognised as the
     same file (`sources`), not compared;
   - the remaining false alarms at `strong` (dev and held-out): transformed matches of drawings, charts, plot
     templates, oncoprint grids, logos, and one field shown twice on purpose (frames of one video, one sample at two
     visits or stages);
   - the catch rate: on held-out, 11 image retractions reach `some` on one cross-figure or transformed copy that is not
     critical, 70 carry only weaker evidence (repeats inside one picture, copies within one figure) and 55 none at all
     (many notices name reuse from other papers, which a scan of one paper cannot see). Counting strong copies within
     one figure double lifted 5 dev retractions but also a clean schematic; it needs a test that tells two different
     plots in one schematic from one photograph shown twice.
   The 1,000 reviewed ideas, with each reviewer's verdict and reason, are kept outside the repository; the 813 marked
   "later" are the backlog for these items. **False alarms on the new journals** in the finding-level report: after the
   text re-check 51 of 108 held-out controls carry a high/critical image flag (62 before it), and 35 of 101 on dev. With stamps removed, retracted
   papers show the same false alarms as controls: of the flags judged by eye on named figures of dev retractions (and
   the new flags on non-image retractions), the largest group of false ones was printed text and scale bars
   (microscope data bars, words burned into video frames, legend text, ruler digits; 82 of the 225 false findings
   judged), then blot look-alikes (39), noise-free dark backgrounds (27), flow-plot templates (24), channels beside
   their merge (15), regular textures (11), wound-healing edge lines (10) and charts typed as pictures (5). The text
   re-check covers printed matter that can be read as text; printed matter that cannot (bars and frames without a
   caption, drawn lines) remains, and most dev controls it leaves flagged are charts and flow plots typed as
   pictures (survival curves matched on their axes and curves). Tests judged inside the reported box failed against
   planted copies (`CHANGES.md`, Measured and not shipped): a field shown three times, a channel reused beside merges
   and a band pasted at another intensity look like honest repeats there. Next, in order of the dev audit:
   flow-cytometry plots on small panels (the plot rule needs 50 isolated events; held-out template repeats on
   panels of about 160 px with dense clouds have 10-50, so they stay high: they need an event test that also works
   on density, designed on dev), flow-plot repeats inside one panel (clone findings; see the plot rule above),
   printed labels inside picture panels (single words on a white page, white text on black, labels over grey bars),
   and look-alike pictures (different blots under the same lane labels: see the fourth look-alike rule above, which
   needs a test that keeps a reused loading control in a labelled stack). Two older typing weaknesses showed up in
   the review of the new rules and are not fixed: a JPEG-compressed blot strip on a clipped white page is typed text
   by the old label rule, and a blot with wide white margins chart by the old ink rule, so their image checks do not
   run (running the band-row test before the label rule was tried: the 10 dev panels it moved were labels, an empty
   box and plots, no blot strip, so it was not shipped). Audit the held-out flags by eye only to report, and tune on `dev` with `tools/real_rescan.py --retype`. On
   PLOS ONE, 8 of 46 held-out controls are still flagged (13 before the text re-check; an audit of those 13 found two
   panels matched through a drawn template or icon, a bright-field panel beside its empty-channel overlay, the two
   pixel-identical and told apart only by the column labels, and zoom insets that are also turned or flipped).
   Tried and not shipped: an OCR-free text finder
   (letters as thin, non-convex shapes of one height on a shared baseline, on a flat page). It covered 28% of the
   printed-text false alarms, changed no dev control's flagged status, and lost one real reuse (a blot strip the
   panel comparison had matched mostly through its printed label). Text inside images is now read with macOS's own
   text recognition or Tesseract (Done, above).
1. **Page-image PDFs and blots classed as charts**: many retracted papers are one raster per page; `panels.segment`
   does not split them. The camera rule rescues about half of the blots and micrographs typed "chart" (those on a
   page that is not pure white); the rest (blots pasted on a white canvas, panels with white labels or margins) are
   still skipped, and rescued panels are reported at medium only. Other dev misses: reuse from other papers (out of
   scope for a one-paper scan), single lanes reused inside a blot, flow-cytometry plots from one file with different
   gates.
2. **Comparator gaps**: the blink comparator and the AI investigator's compare tool line up shifted, turned,
   mirrored and rescaled copies, but not a copy shown as a negative or a single shared row of bands found only by the
   band-row check; for those findings the stage says so and points to the finding's evidence pictures. Runs scanned
   before panel masks were kept also cannot hide the printed panel letters, so a turned copy there may not line up
   (scanning again fixes it).
3. **Partial shares outside blots**: the shared-strip path covers grey blots whose shared part is whole rows of
   bands. A micrograph or photo pair that shares only part of the frame, two separate shared strips, or a strip turned
   90° still gets "the same image" with whole-panel boxes. Separately, a whole stacked blot copied, saturated and
   heavily re-compressed can escape the panel comparison altogether; the band-row check then reports only its
   loading-control row (3 of 42 synthetic cases, unchanged by the shared-strip work).
4. **PubPeer**: needs a key (no keyless API). `refcheck.pubpeer` exists but the Settings UI has no field for it,
   and its parsing has not been checked against a live keyed answer.
5. **Fonts**: the web app uses Atkinson Hyperlegible Next and Newsreader only when they are installed on the
   computer, and falls back to system fonts otherwise. Both are under the SIL Open Font License; bundle their
   `.woff2` files in `web/public/fonts/` and add `url()` sources to the `@font-face` rules if wanted.
6. **Mac app**: tag editing and the search/library view are read-only; the app was not clicked through by hand.
7. **Smaller ideas left out for precision**: Mann-Whitney/Wilcoxon recompute, SPRITE, p-curve, colour negatives,
   OCR of blot labels, authorship from file metadata (deliberately not built: false alarms and personal data),
   Cellosaurus "not found", registries other than ClinicalTrials.gov, retraction reasons.
8. **Submission**: the repository is public; the demo video and team information are still to do (see
   `docs/HANDOVER.md`).
