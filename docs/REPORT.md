# Paper Inspector: evaluation report

This report says how well Paper Inspector separates papers with image problems from clean papers. It covers the
latest round of changes, and every number comes from runs of the tools in this repository. Positive controls are
retracted papers whose retraction notice names an image problem. Negative controls are non-retracted papers from the
same journal and year, plus papers retracted for other reasons. Planted manipulations in synthetic papers are a
second kind of positive control.

## In one paragraph

Paper Inspector was tested on a fresh set drawn after all tuning and never used for any decision: 112 image
retractions, 79 other retractions and 224 matched controls from 12 journals. Its screening score flags a paper at
`strong` in 7 of 224 controls (3.1%) and 13 of 112 image retractions (12%). Checked by eye, all 13 retractions rest on
a real copied image, on a figure the notice names where it names one. Six of the 7 flagged controls also hold a real
undisclosed copy: these papers were never retracted, but they carry the same kind of problem. Only one control is a
plain false alarm, so false alarms fall on **1 of 224 controls (0.4%, 95% 0.1-2.5%)**. Adding the 4 non-image
retractions it flags gives **5 of 303 negatives (1.7%, 0.7-3.8%)**. The score is precise enough to rank thousands of
papers unattended. Its weakness is coverage: most image retractions are not flagged at `strong`. Many of their notices
name reuse from other papers, which a scan of one paper cannot see. Others show only weaker evidence.

## What changed in this round

1. Five writers proposed **1,000 ideas**, 200 in each of five areas: image false alarms, image recall, unattended
   screening, the non-image checks, and evaluation and output.
2. Five **independent reviewers**, one per area, read every idea and checked its claims against the code. They
   measured the promising ones offline on the dev halves and approved **44**. They kept 813 for later and rejected 143,
   often because the idea's claim about the code was wrong or because a dev measurement lost real copies.
3. Four implementers applied the 44 with tests, measured them again on dev, and dropped any that failed its gate. Two
   image ideas were dropped and three non-image changes were narrowed where the reviewed form lost a real finding. Full
   list: `docs/CHANGES.md`.

| Area | Approved | Shipped | Main effect |
| --- | --- | --- | --- |
| Image false alarms | 4 | 4 | Dev controls at `strong`: 20 to 15 of 679; false ones 9 to 4 |
| Image recall | 2 | 0 | Both failed their dev gates: one put a clean schematic at `strong`; the other moved only labels and plots |
| Unattended screening | 15 | 15 | Per-paper journal and `--resume`; waits out network outages instead of recording empty papers; keeps the Mac awake; `unchecked` level |
| Non-image checks | 10 | 10 | Clean controls flagged: hidden text 65 to 5, cell lines 249 to 67, trial registration 97 to 30, ethics 196 to 154 |
| Evaluation and output | 13 | 13 | Screening level shown in the web app; failed checks reported; AI findings list paged; detector score as headline |

1,205 Python tests pass, the web app builds and the Mac package builds.

## Data sets

| Set | Positive controls | Negative controls | Use |
| --- | --- | --- | --- |
| **Fresh** (`tools/real_cases_fresh_*`) | 112 image retractions (56 name a problem visible inside the paper) | 224 controls (2 per image case, same journal and year) and 79 non-image retractions | Report only, measured once before and once after this round |
| Dev halves | 158 image retractions | 679 controls, 41 other retractions | Tuning |
| Held-out halves | 154 image retractions | 664 controls, 39 other retractions | Report only; now looked at three times |
| Synthetic (`tools/bench.py`) | 212 papers, each with one planted manipulation | 40 clean papers | Regression check |

- **How the fresh set was built.** Retracted open-access articles were drawn from Europe PMC: 8 journals already in
  the benchmark, PLOS ONE, and 3 new ones (BioMed Research International, OncoTargets and Therapy, Journal of
  Experimental & Clinical Cancer Research).
- **Labels.** Each notice was read by two readers blind to each other and to every scan. They agreed on 187 of 191
  notices; the other 4 were settled by reading the notice.
- **Scanning.** Every paper was scanned from the network once, with the engine as it was before this round. The
  before and after numbers both come from those saved scans. Supplement-file fixes need a fresh scan, so they are not
  in these numbers.

## Results

### Screening score, paper level (`strong` = score 4 or more)

| Set | Controls flagged | False alarms by eye | Image retractions flagged | On a named figure |
| --- | --- | --- | --- | --- |
| Fresh, before | 8 / 224 (3.6%) | 2 / 224 (0.9%) | 13 / 112 (12%) | 6 |
| **Fresh, after** | **7 / 224 (3.1%, 1.5-6.3%)** | **1 / 224 (0.4%, 0.1-2.5%)** | **13 / 112 (12%, 6.9-18.9%)** | 6 |
| Fresh, after: notice names a problem inside the paper | | | 10 / 56 (18%) | |
| Fresh, after: other retractions | 4 / 79 flagged, all false alarms by eye | | | |
| Held-out, before | 19 / 664 (2.9%) | 14 / 664 (2.1%) | 18 / 154 (12%) | 12 |
| Held-out, after | 17 / 664 (2.6%) | 12 / 664 (1.8%, 1.0-3.1%) | 17 / 154 (11%) | 11 |
| Dev, before | 20 / 679 (2.9%) | 9 / 679 (1.3%) | 25 / 158 (16%) | 23 |
| Dev, after | 15 / 679 (2.2%) | 4 / 679 (0.6%) | 25 / 158 (16%) | 23 |

- **Fresh.** Figures are read as a screen reads them. When the controls are instead cut from their PDFs the way
  retracted papers' figures are, 12 of 224 are flagged, before and after.
- **"Before" false alarms on the fresh set.** These count the control that dropped off the list (checked by eye: no
  real copy) on top of today's one false alarm.
- **Held-out "after" false alarms.** These use the earlier by-eye verdicts.
- **The `some` level** (score 2 or more) flags 7.6% of fresh controls and 15% of fresh image retractions.

### Finding level (the full report a reviewer reads for one paper)

- **Fresh image retractions.** A strong finding on a figure the notice names appears in 40 of 112 (chance 36 of 224:
  the share of controls flagged on the same figure numbers).
- **Notices naming a problem inside the paper.** 29 of 56 (52%), against a chance level of 23 of 112 (21%).
- **Controls.** 82 of 224 carry at least one high or critical image finding.

The finding-level report is for reading one paper; the screening score is what makes many papers manageable.

### Synthetic benchmark (unchanged)

| Draw | Planted manipulations found | Clean papers with a false alarm |
| --- | --- | --- |
| Held-out (`--n 4 --seed 99`) | 196 / 212 (92.5%) | 0 / 40 |
| Development | 149 / 159 (93.7%) | 0 / 30 |

Weakest areas: blot splices (1 of 4) and cloned patches (15 of 20).

## What the by-eye checks found

**Who checked.** AI reviewers looked at the images: the matched regions, aligned crops and figure legends. A person
has not yet confirmed their verdicts.

**Fresh controls at `strong`.** Six of the 7 hold a real, undisclosed copy:
- one field shown under two conditions, turned about 152°;
- invasion and migration fields that overlap;
- one photograph shown as two time points;
- one bright-field image reused, squeezed horizontally, in another figure;
- one image shown as a different dose;
- one in-vivo imaging photograph shown as two groups.

The one false alarm is a one-page supplement read twice: once as a figure and once as its own embedded image, so it
matched itself. Another of the six reaches `strong` through false evidence (mice in the same holder and pose, matched
mirrored) while its real copy alone would score lower.

**Fresh image retractions at `strong`.** All 13 rest on a real copy: fields turned 90° or 180°, migration and
invasion images reused across cell lines, a colony plate reused. One of them reaches `strong` only because a figure was
fetched both as GIF and as JPEG and the two files matched.

**Fresh non-image retractions at `strong`.** All 4 are false alarms:
- a mirror-symmetric plot template;
- a schematic re-showing a picture under its own label;
- a white text label matched as a negative of a black one;
- an oncoprint grid read as micrographs.

**What dropped off the list.** Every paper that left `strong` on the fresh set and on dev was a false alarm:
- a brain template, a ruler, a software logo;
- a well plate matched with its own transpose;
- micro-CT skeletons;
- a denoising test image;
- matches with the paper's own raw-image supplement.

On held-out, two false alarms left (gels with one lane template, charts). So did one **real** retraction: one picture
shown in four figures, which the new grouping rule counts once. Its score went from 5.25 to 3.5, which is still
`some`.

## Limits

- **Coverage is the main gap.** At `strong`, 11-16% of image retractions are flagged (18% of those whose notice names
  a problem inside the paper). Many notices name reuse from other papers, which needs a library of panels across
  papers. Others name problems that leave weaker evidence: repeats inside one picture, copies within one figure,
  splices.
- **Small samples.** The fresh set is small, so its intervals are wide. The held-out halves have now been looked at
  three times. They were never tuned on, but they are no longer untouched.
- **"Clean" controls are not all clean.** About 1-3% of non-retracted papers hold a real copied image that the tool
  finds. A flag on a control is therefore not always a false alarm. Each flag still needs a person to look at it.
- **AI-only checks.** The by-eye verdicts in this report were made by AI reviewers.

## Known issues found, not yet fixed

Fixing these would use what the fresh set taught, so they are left for the next round. They will need a new fresh
set to measure.

1. **The same file read twice.** A one-page supplement read as a figure and as its embedded image, and a figure
   fetched as both GIF and JPEG, are compared with themselves. They should be recognised as one file.
2. **Main figure files listed as supplements.** In one run this kept a real hit from counting on its named figure.
3. **Chains of one picture.** A picture shown in three or more figures now counts as one piece of evidence. A chain of
   high-quality matches needs its own weight, designed on dev and tested with planted chains.

## How to reproduce

```
# fresh set: scan the lists in tools/real_cases_fresh_dois.json one process at a time (long; on mains power), then
.venv/bin/python tools/real_rescan.py --cases <scan rows> --home <data folder> --truth tools/real_cases_fresh_truth.json \
    --split fresh --retype --main-from-pdf never --out fresh.json
.venv/bin/python tools/real_screen.py --split fresh --set fresh.json:tools/real_cases_fresh_truth.json
.venv/bin/python tools/bench.py --n 4 --seed 99        # synthetic, held-out draw
.venv/bin/python -m pytest -q                          # 1205 tests
```
