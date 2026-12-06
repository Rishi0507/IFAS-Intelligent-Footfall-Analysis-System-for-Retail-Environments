# Research plan: from product to paper

This is the plan for turning IFAS from a system description into a research paper. All the code
it calls for is now written and tested; what is left needs people, footage or a GPU. Section 8
says which is which and how to run each step for RQ1 to RQ3, and Section 9 does the same for
RQ4 (zone occupancy), added later. The work is split evenly between two people,
**Person A** and **Person B**, with a few shared tasks. Fill in the names below before starting.

| Role | Owns | Name |
| :--- | :--- | :--- |
| Person A | Retail data and temporal pooling (RQ3) | |
| Person B | Domain gap and adaptation (RQ1, RQ2) | |

---

## 1. Why

`paper/ifas.tex` describes a system. Its contributions are a pipeline, a sensitivity study, an
age test, timings and a tracker heuristic. None of them is a question tested against a baseline,
which is what reviewers at a research venue look for. The paper also lists its own gaps
(see *Limitations* and `paper/README.md`):

- There is no held-out test result for gender, only validation accuracy.
- Every training result comes from a single run (one seed).
- The only real-footage check is one 15 s web clip, labelled by eye.
- Accuracy per person (after pooling several frames) has never been measured.

One more issue affects any number the pipeline produced before the loader fix that ships with
this plan ("Load the fine-tuned ViT encoder instead of silently skipping it"). Until that fix,
the inference loader silently skipped the fine-tuned ViT encoder, so every gender prediction
from `src/inference/` ran on ImageNet weights. That includes the field check in Section IV-G.
Training-time validation numbers (from the notebooks) are not affected. All pipeline-based
gender results must be re-run.

**B1 re-ran the field check of Section IV-G with the strict
loader and got identical results for every person** (`paper/results/b1_rebaseline.json`): the
machine that produced it has transformers 5.13.0, which uses the checkpoint's own weight names,
so the old load was complete there. Under other versions it was not: on the 97 s retail clip the
fix changed 15 of 46 people (`paper/results/b1_gender_rebaseline.json`). That is why the version
is now pinned, to 5.6.2, which both gender checkpoints load under strictly. Section IV-G stands.

Target: an **IEEE conference paper, at most 8 pages**.

## 2. Research framing

**Working title:** *From PETA to the Shop Floor: Measuring and Closing the Domain Gap in
Pedestrian Attribute Recognition for Retail CCTV*

**Central question.** Attribute models are trained on curated pedestrian crops (PETA) and
deployed on CCTV that is lower resolution, blurred, cut off by the frame edge and occluded.
How much accuracy is lost per person, why, and what recovers it?

### RQ1: How large is the gap, and what drives it?

Measure frame-level accuracy of the gender ViT and the age SVM on four domains: the PETA test
split, PETA with controlled degradations, a public video attribute dataset (MARS), and our own
labelled retail clips.

Use the **FFT** to describe the gap. The radially averaged power spectrum of the crops from each
domain shows how much high-frequency detail CCTV loses. Then test whether a crop's
high-frequency energy predicts whether the model gets it wrong.

*Hypothesis H1:* the ViT degrades less than the hand-crafted SVM when resolution drops, but
more when the person is truncated.

### RQ2: Can the gap be closed without labelling target data?

Train the gender ViT (stage 1) under five conditions, three seeds each:

| # | Condition | Labels needed from the store |
| :- | :--- | :--- |
| 1 | Baseline (current stage 1) | none |
| 2 | + degradation augmentation | none |
| 3 | + **Fourier Domain Adaptation** (FDA, Yang & Soatto, CVPR 2020) | none, only unlabelled frames |
| 4 | Stage 2, supervised fine-tuning on store data | yes |
| 5 | FDA + stage 2 | yes |

FDA swaps the low-frequency part of the FFT amplitude spectrum of each PETA training image with
that of a random unlabelled retail frame and keeps the phase. Training images then take on the
store's colour and lighting while keeping their content. For the age SVM, add one cheap
condition: train on features extracted from degraded PETA images.

*Hypothesis H2:* FDA recovers a large share of what supervised stage 2 recovers, at no
labelling cost.

### RQ3: Does pooling over a track help, and which frames should count?

Each person is classified on up to 12 frames, and the votes are pooled. Compare per-person
accuracy for:

1. one random frame (no pooling),
2. majority vote (what the pipeline does now),
3. mean probability,
4. confidence-weighted mean,
5. **quality-weighted** mean.

Quality weights come from cues measured on each crop:

- **Sharpness:** FFT high-frequency energy ratio (Laplacian variance as a sanity check).
- **Motion blur:** **Farneback** dense optical flow (`cv2.calcOpticalFlowFarneback`), the mean
  flow magnitude inside the box minus the background median.
- **Truncation:** the box touches the frame border.
- **Occlusion:** the box's largest IoU with any other box in the frame.
- **Size and detector confidence.**

A logistic regression maps the cues to P(this frame is classified correctly), and that
probability is the frame's weight. Also report accuracy against the number of frames pooled
(k = 1 … 12).

*Hypothesis H3:* quality-weighted pooling beats majority vote, with the largest gain on
truncated and occluded people.

Crowd-level "density flow" from optical flow is out of scope. It does not answer any of the
three questions. Farneback is used where it measures something testable: motion blur per crop.

### RQ4: Which seats are taken, and which frees up next?

Added on 2026-10-25 (Section 9). RQ1 to RQ3 are about *who* is in view. In a restaurant, a
library or a lecture hall the useful question is often *which places are in use*: which tables
are free, how long each has been taken, which will free up next. That needs no identity and no
attribute model. Measure, from one fixed camera:

1. how much raw seat state flickers, and how much temporal smoothing (bridge short absences,
   drop short stays) and spatial hysteresis (a leaning person stays in their seat) remove;
2. which anchor point (feet, lower body, centre, box overlap) places seated people in seats;
3. how sparsely the video can be sampled before the answer changes (detection is the cost);
4. whether seats can be found automatically from where people sat still;
5. whether a Kaplan-Meier estimate of stay length names the next seat to free up better than
   "taken longest" and chance, evaluated causally;
6. with occupancy labels: accuracy, precision, recall, F1 and kappa of the smoothed state,
   with intervals that resample whole zones, and agreement between annotators.

*Hypothesis H4:* occupancy is far more robust to identity errors than footfall, because it
never asks whether two sightings are the same person.

Method and how to run it: [zones.md](zones.md).

## 3. Shared interfaces

Agree on these formats first. Then A and B can work in parallel against fake data.

**`crops.jsonl`** (written by A1 next to `analytics.json`, one line per classified crop)

```json
{"track": 12, "frame": 431, "t": 32.9, "box": [412, 88, 501, 330], "det_conf": 0.71,
 "frame_w": 1270, "frame_h": 720, "crop": "crops/12/000431.png",
 "flow": {"box_mag": 1.8, "bg_mag": 0.3}, "overlap": 0.12,
 "cues": {"hf_ratio": 0.031, "lap_var": 0.0042, "motion": 1.5, "truncated": 0.0,
          "occlusion": 0.12, "size": 0.023, "det_conf": 0.71},
 "pred": {"gender": {"female": 0.82, "male": 0.18}, "age": {"Age16-30": 0.4, "...": 0.6}}}
```

`flow` is null for a crop with no previous frame. `overlap` is the largest IoU with another
person's box in that frame. `cues` are the A4 quality cues, measured at export time, and `pred`
holds the product's own per-crop probabilities, so RQ3 can run on the product's output without
re-running the models. The labelling page never shows `pred`.

**`labels_<annotator>.json`** (written by the labelling page, one file per annotator so
agreement can be measured)

```json
{"run": "store-cam1-2026-10-20", "annotator": "A",
 "labels": {"12": {"gender": "female", "age": "Age31-45", "note": ""}}}
```

`gender` is `female`, `male` or `unsure`. `age` is one of the four PETA groups or `unsure`.
`unsure` people are excluded from accuracy, and the number excluded is reported.

**Per-crop predictions** (`paper/results/frames_<domain>.jsonl`, written by B4)

```json
{"domain": "retail", "condition": "fda", "model": "gender-fda-seed1", "item": "store-cam1/12/000431",
 "track": 12, "frame": 431, "probs": {"female": 0.82, "male": 0.18}, "label": "female",
 "task": "gender", "group": "store-cam1/12", "truth": "female", "hf_ratio": 0.031}
```

`group` is the person (the unit confidence intervals resample), `truth` the label (null when
unsure), and `hf_ratio` the crop's high-frequency energy ratio.

**Results** (`paper/results/rq1_gap.json`, `rq2_adaptation.json`, `rq3_pooling.json`): each
file holds `{"meta": {"commit", "date", "models", "seeds"}, "rows": [...]}`.
`paper/figures/make_figures.py` reads them under a new `experiment` source tag, which keeps the
rule in `paper/README.md` that no plotted number is estimated.

## 4. Tasks

Sizes: **S** ≈ 1 day, **M** ≈ 2–3 days, **L** ≈ 4–5 days. Each person carries 13 points
(S = 1, M = 2, L = 3).

### Person A: retail data and temporal pooling (RQ3)

| ID | Task | Size | Done when |
| :- | :--- | :-: | :--- |
| A1 | **Crop export.** Add `export_crops` to `process_video` in `src/inference/pipeline.py` and `--export-crops` to the CLI and `scripts/process_folder.py`. Reuse the existing vote sampling (`vote_every_sec`, `max_votes`) so experiments see what the product sees. Compute the Farneback stats at export time, where consecutive frames are at hand. | M | On the sample clip, the number of crops equals `classified_frames` summed over tracks; the `crops.jsonl` schema matches Section 3. |
| A2 | **Labelling page.** `app/static/label.html` + `label.js` in the dashboard's style. Show one person at a time as a strip of their crops, with keyboard shortcuts for gender and age. Add `GET /api/runs/{id}/crops` and `POST /api/runs/{id}/labels` to `app/server.py`, reusing the `_run_dir` path guard. | M | A headless-Chrome test labels two people and the file appears with the right content. |
| A3 | **Retail clips.** Record 3–5 clips (different cameras or stores, about 150–300 people in total) **with written permission**. Keep them separate from the stage-2 training data on Drive. Split them: test clips for labelling, and other clips whose unlabelled frames go to B for FDA. Write down the source, consent and split in `docs/research-data.md`. | M | Clips processed with `--export-crops`; FDA frames handed to B; data note committed (footage itself stays out of git). |
| A4 | **Quality cues.** `src/research/quality.py`: FFT sharpness, Laplacian variance, Farneback motion, truncation, occlusion, size. | M | Unit tests: sharpness falls monotonically as blur grows; motion is ~0 on a static frame pair and positive on a shifted one. |
| A5 | **Pooling study.** `src/research/pooling.py` (strategies as pure functions over `[(probs, cues)]`) and `scripts/research/pooling_eval.py`. Fit the logistic quality model on MARS (from B2) or with cross-validation over retail persons. Report per-person accuracy for each strategy, accuracy vs k, and the gain on truncated/occluded subsets. Include a **learned temporal-attention baseline** (a small attention head over frozen per-frame features, trained on MARS train), because that is what video attribute papers use; reviewers will ask how hand-measured quality weights compare. | L | Writes `paper/results/rq3_pooling.json` with confidence intervals from B7; tests pass on synthetic tracks with known answers. |
| A6 | **Back into the product.** If quality weighting wins, add `pooling=` to `process_video` with the majority vote kept as an option. | S | Default changed only if A5 shows a significant gain; `pytest` stays green. |
| A7 | **Tests** for A1–A6 in `tests/test_research_pooling.py` and `tests/test_label_api.py`. | S | Full `pytest` green. |

### Person B: domain gap and adaptation (RQ1, RQ2)

| ID | Task | Size | Done when |
| :- | :--- | :-: | :--- |
| B1 | **Lock versions and re-baseline.** Pin `transformers` in `requirements.txt` and in both training notebooks, so checkpoint and loader key names cannot drift apart again. Re-run every pipeline-based gender number with the fixed loader. | S | **Done**: pinned to 5.6.2; `paper/results/b1_gender_rebaseline.json`. |
| B2 | **Public video dataset.** Use the tracklet-level MARS-Attribute labels from `github.com/yuange250/MARS-Attribute` (`mars_attributes.csv`; the IRIP link in the original paper is dead). They have no licence file, and MARS itself is for research use only, so cite both and do not redistribute. Write `scripts/research/get_mars.py`. Gender maps directly. Age is young / teenager / adult / old, so report age on MARS as adult vs old only. MARS crops come from a detector and tracker, which suits RQ3. If MARS is not usable, fall back to PETA-only for the large-scale side and say so. | M | Script downloads and verifies the data; mapping documented in `docs/research-data.md`. |
| B2b | **RAP (optional, strongly recommended).** RAP was filmed by indoor surveillance cameras in a shopping mall. Its age bands (under 16, 17–30, 31–45, 46–60, over 60) match PETA's almost exactly, and it labels gender. That makes it a labelled retail-like target domain for RQ1 and RQ2 at no labelling cost. Access needs a signed research agreement from its authors: request it in Phase 1. | S + wait | Access granted; RAP added as a domain in B4 and as an FDA target in B6. |
| B3 | **Degradation suite.** `src/research/degrade.py`: downscale (48 / 32 / 24 / 16 px wide), Gaussian and motion blur, JPEG quality, bottom truncation (25 / 50 %), synthetic occlusion. Seeded and deterministic. | S | Tests: same seed gives the same output; output size and range are valid. |
| B4 | **Gap measurement.** `scripts/research/eval_frames.py` runs `GenderModel.predict` and `AgeModel.predict` (`src/inference/models.py`, unchanged) on every domain. `src/research/spectrum.py` computes radially averaged power spectra and the per-crop high-frequency ratio. | M | Writes `frames_<domain>.jsonl` and `paper/results/rq1_gap.json`; spectrum and accuracy-vs-degradation figures render. |
| B5 | **Adaptation transforms.** `degrade_transform` and `fda_transform(target_frames, beta)` in `src/training/transforms.py`. Add a condition switch to `TrainConfig` and a notebook cell. | M | Tests: FDA keeps the shape and the phase spectrum; `beta = 0` returns the input unchanged. |
| B6 | **Training runs (Colab).** 5 conditions × 3 seeds for gender (Section 2, RQ2), plus the age SVM degraded-feature condition in `age_classifier_v3.ipynb`. Log every run to JSON. Push the best new checkpoint to a **new** Hub repo; do not overwrite `-stage1` / `-stage2`. | L | `paper/results/rq2_adaptation.json` with mean ± sd per condition; the held-out gender test result exists. |
| B7 | **Statistics helper.** `src/research/stats.py`: balanced accuracy, mA, ordinal age metrics (off-by-one accuracy, mean absolute group error), bootstrap 95 % CIs over persons, McNemar's test, Cohen's κ. | S | Unit tests against hand-computed examples. A5 and B4 both use it. |
| B8 | **Tests** for B3–B7 in `tests/test_research_gap.py`. | S | Full `pytest` green. |

### Shared

| ID | Task | Who |
| :- | :--- | :--- |
| S1 | Agree on the Section 3 formats before writing code. | Both, first day |
| S2 | Label every retail person independently (about 3–4 hours each). Report Cohen's κ; resolve disagreements together. | Both |
| S3 | **Paper rewrite**, at most 8 pages, organised by RQ. *A:* System (cut to about one column: pipeline figure + pooling definition), RQ3 experiments, Ethics (consent, CCTV privacy, binary gender labels as a dataset limitation, no children's data), Limitations. *B:* Introduction ending in RQ1–RQ3, Related Work (add FDA and video attribute recognition), RQ1 and RQ2 experiments, `make_figures.py`. *Together:* title, abstract, conclusion. The old sensitivity study, runtime section and algorithm move to an appendix or are cut. | Split as listed |
| S4 | Close the open items in `paper/README.md` that this work answers: gender test result (B6), field check (A3 + B1), stage 2 (B6), single runs (B6). | Both |

## 5. Order and dependencies

| Phase | Person A | Person B | Hand-offs |
| :- | :--- | :--- | :--- |
| 1 | S1, A1, A2, start A3 | S1, B1, B2, B3, B7 | B7 → A (stats) |
| 2 | Finish A3, S2 labelling, A4 | S2 labelling, B4 on PETA and MARS, B5 | A3 → B (unlabelled retail frames for FDA) |
| 3 | A5, A6, A7 | B4 on retail, B6 on Colab, B8 | A1 + S2 → B (retail crops and labels); B2 → A (MARS for fitting the quality model) |
| 4 | S3, S4 | S3, S4 | Results JSON → `make_figures.py` |

The long pole is A3 + S2: recording and labelling the retail clips. Start recording in Phase 1.

## 6. Before you start

- The gender loader fix, the age model loaded from the Hub with its own feature settings,
  the Flat view fix and stage 2 as the default gender model are merged (PR #1).
- Never use stage-2 training clips as test data. Results on them would be inflated.
- Footage and labels stay out of git (`outputs/` and `models/` are already ignored). Commit code,
  results JSON and figures only.

## 7. Literature check (2026-10-18)

A quick search for prior work on each claim. It is not a full survey; Related Work (S3) must
still read and cite these properly.

| Our claim | Closest prior work found | Gap we fill |
| :--- | :--- | :--- |
| RQ1: PAR models lose accuracy across domains | Cross-domain PAR is an established setting: a CD-PAR baseline with adversarial domain alignment, evaluated on transfers including PETA ([PMC12944462](https://pmc.ncbi.nlm.nih.gov/articles/PMC12944462/)); the MSP60K cross-domain benchmark ([AAAI 2025](https://dl.acm.org/doi/10.1609/aaai.v39i4.32434)) | Those works measure dataset-to-dataset transfer. We measure the gap to live retail CCTV and decompose it by cause (resolution, blur, truncation, occlusion) with controlled degradations and FFT spectra. |
| RQ2: close the gap without target labels | Adversarial alignment (CD-PAR above). FDA has been used for nighttime pedestrian *detection* ([ResearchGate](https://www.researchgate.net/publication/365334449_Fourier_domain_adaptation_for_nighttime_pedestrian_detection_using_Faster_R-CNN)). | No application of Fourier Domain Adaptation to attribute recognition found. FDA needs no extra network or adversarial training, and we compare it directly with supervised stage-2 fine-tuning. |
| RQ3: pool per-frame predictions over a track | Video PAR on MARS with learned temporal attention ([Chen et al.](https://www.researchgate.net/publication/330466115_Video-Based_Pedestrian_Attribute_Recognition)), occlusion-aware group-sparse attention ([PMC9460213](https://pmc.ncbi.nlm.nih.gov/articles/PMC9460213/)), CLIP-guided fusion ([VTF](https://arxiv.org/pdf/2304.10091)), side tuning ([2404.17929](https://arxiv.org/pdf/2404.17929)). In face and re-ID video, quality-aware aggregation exists ([C-FAN](https://arxiv.org/pdf/1902.07327), [CSA-Net](https://arxiv.org/pdf/2207.02631)). | No video PAR method found that weights frames by *measured* image quality. Ours is training-free on top of any frame classifier, interpretable, and must be compared against a learned attention baseline (A5). |

Two reviewer-facing risks to address in the paper:

1. **"Why not just train a video PAR model?"** Answer with deployment constraints: the frame
   classifier is fixed and shared with the product, the quality weights need no video labels,
   and we report the learned-attention baseline (A5) side by side.
2. **"One store is not a benchmark."** Use public data for scale and statistics (MARS, and RAP
   if access is granted) and the retail clips for realism. Report confidence intervals
   throughout (B7).

## 8. Status (2026-10-19)

Everything that can be done without new footage, labels or a GPU is done and covered by tests
(`pytest`: `tests/test_research_gap.py`, `tests/test_research_pooling.py`,
`tests/test_label_api.py`, and the crop-export and pooling cases in `tests/test_pipeline_e2e.py`).

| ID | State | Where, and how to run it |
| :- | :--- | :--- |
| S1 | Done | Section 3 formats, implemented as written (plus the extra fields noted there) |
| A1 | Done | `process_video(export_crops=True)`, `--export-crops` in the pipeline CLI and `scripts/process_folder.py`, and a switch in the dashboard's upload dialog. Checked on the shop clip: crops = summed `classified_frames`. Crops are now lossless PNG: re-read JPEG crops moved age probabilities by up to 0.06 from what the product scored, so research numbers would not have matched the product's |
| A2 | Done | `app/static/label.html`, `label.js`, `label.css`; `GET /api/runs/{id}/crops`, `GET /api/runs/{id}/labels/{annotator}`, `POST /api/runs/{id}/labels`. The dashboard shows a **Label** button for runs with crops. Headless-Chrome test in `tests/test_label_api.py` |
| A3 | Tools done, **needs people** | Recording needs the stores. Everything around it is ready: the permission letter (`docs/research-permission.md`), the step-by-step under Retail clips in `docs/research-data.md`, `scripts/research/check_data.py` (fails if a test clip is also stage-2 or FDA footage, even cut or re-encoded, or has no permission row), and `scripts/research/fda_frames.py` (the FDA hand-off to B, with a manifest) |
| A4 | Done | `src/research/quality.py` |
| A5 | Code done, **needs labels** | `src/research/pooling.py`, `scripts/research/pooling_eval.py --runs ...`. The learned temporal-attention baseline is in: `src/research/attention.py` over frozen per-frame features from `scripts/research/extract_features.py` (`GenderModel.embed`, `AgeModel.embed`), trained on the quality model's person folds or on MARS (`--attention-train`). Results also give the Spearman agreement between attention and quality weights, and how many people fell back to the mean. Dry run on real crops passed (Section 8.1) |
| A6 | Done, default unchanged | `process_video(pooling=..., quality_model=...)`, `--pooling`, `--quality-model`. Majority vote stays the default until A5 shows a significant gain |
| A7 | Done | tests above, plus the attention baseline, `fda_frames.py`, the FDA loader and `check_data.py` in `tests/test_research_pooling.py` |
| B1 | Done | `transformers==5.6.2` pinned in `requirements.txt`, `test_model.ipynb` and both training notebooks. Field check re-run: identical (`paper/results/b1_rebaseline.json`); 97 s clip before and after: `paper/results/b1_gender_rebaseline.json` |
| B2 | Code done, **needs the MARS images** | `src/research/mars.py` and `scripts/research/get_mars.py labels / index / sheet` write `data/mars/tracklets.jsonl`. The images come from the MARS authors by hand. Confirm the gender code with the contact sheet before reporting. `read_mars_index` in `src/research/data.py` feeds `eval_frames.py` and `extract_features.py` |
| B3 | Done | `src/research/degrade.py` (`SUITE`, `apply`, `iter_suite`); `eval_frames.py --domain peta-degraded` runs every cell |
| B4 | Code done, **needs a GPU for the full sweep** | `src/research/spectrum.py` (the radial spectrum and `high_freq_ratio`, plus `hf_ratio` and `mean_log_spectrum` measured at the model's input size), `scripts/research/eval_frames.py --domain peta / peta-degraded / retail / mars` |
| B5 | Done | `RandomDegrade`, `FourierStyle` and `build_transforms(condition=...)` in `src/training/transforms.py`, with `target_frames` to pick FDA frames evenly from a folder |
| B6 | Code done, **needs a GPU** | `src/research/rq2.py` and `research_rq2_training.ipynb` (the four conditions without store labels, held-out PETA test, every degradation, per-seed McNemar); the age degraded-feature cells at the end of `age_classifier_v3.ipynb`. Runs on Colab, or on a 6 GB laptop GPU with `python -m src.research.rq2 train ... --grad-accum 4` (the same 64 images per step, as four passes of 16). Stage 2 (conditions 4 and 5) waits for labelled store crops |
| B7 | Done | `src/research/stats.py`, with `ci`, `grouped_bootstrap_ci`, `accuracy`, `one_vs_rest_mA`, `ordinal_metrics` and `auc` added below the existing functions for the RQ1 and RQ3 scripts. Tests: `tests/test_research_stats.py` |
| B8 | Done | tests above, with `tests/test_research_degrade.py`, `test_research_spectrum.py` and `test_research_mars.py` |
| S2 | **Needs people** | Label in the labelling page; `scripts/research/agreement.py` for kappa; save agreed labels as `labels_final.json` |
| S3 | A's part drafted, **needs results** | `paper/sections/system.tex`, `rq3.tex`, `ethics.tex`, `limitations.tex`, built on their own by `paper/draft_personA.tex`. Every RQ3 number is a `\rqthree{task}{key}` macro that `make_figures.py` writes to `figures/rq3_numbers.tex` from `rq3_pooling.json`; missing numbers print as **??**, and the sentences that depend on the outcome are marked TODO. B's part and the joint parts are drafted in `paper/ifas.tex` (branch `paper/rq-rewrite`): Introduction, Related Work, Data, RQ1, RQ2, Conclusion, abstract; 8 pages with references, the old system and training studies in an appendix after them. RQ1's degraded-PETA numbers and RQ2's training results print as **??** until `rq1_gap.json` has the degraded rows and `rq2_adaptation.json` exists (`\rqone`, `\rqtwo` from `figures/rq1_numbers.tex`, `rq2_numbers.tex`) |
| S4 | Partly | Field check re-run (B1). Gender test result, stage 2 and seeds come with B6 |

Two additions beyond the original task list:

* `scripts/research/make_peta_split.py` builds an identity-disjoint PETA split, because the paper's
  numbers come from image-level splits that put the same people in training and test. It
  produced the overlap measurements in `docs/research-data.md` and the CUHK results; the RQ2 runs
  use `src/research/peta.py`'s identity split.
* `scripts/research/agreement.py` computes the kappa S2 asks for.
* Building the split exposed a data bug: until now, `train_stage1.ipynb`'s loader kept only PETA's
  CUHK subset (4,563 of 19,000 images), and the age notebook's kept everything except CUHK. The
  RQ2 runs do not depend on that cell. The published Stage 1 checkpoint scores 100% on the nine non-CUHK
  subsets and 92% on CUHK, so it was trained without CUHK (`paper/README.md`, item 0). CUHK is
  therefore held out for both released models, and RQ1's PETA numbers for them come from CUHK.
  B6 trains on the identity split from `src/research/peta.py`, not on an old `labels.csv`.

### 8.1 Person A, end to end

Everything Person A owns now runs from a clip to the paper's PDF. A dry run on a copy of the
field-check run (`fieldcheck-crops`: 4 people, 44 crops) went through every step: plumbing labels
(one non-human annotator on web footage without store permission, so not a result and not kept),
`extract_features.py` with the real models (768 values per crop for gender, 550 for age),
`pooling_eval.py`, the RQ3 figure, `rq3_numbers.tex` and the draft PDF with those numbers filled
in. With one class and every crop right, neither the quality model nor the attention head had
anything to learn, and the results say so (`fallback_to_mean`, `attention.skipped`). The attention
head was also trained on the real features of those crops to check it at full size.

What Person A still has to do, in order:

1. Get the permission letters signed and record the clips (A3).
2. Run `check_data.py`, process the test clips with `--export-crops`, and hand the FDA frames to B.
3. Label with Person B (S2), then `extract_features.py` and `pooling_eval.py` (A5).
4. `python paper/figures/make_figures.py`, read the numbers, and write the TODO sentences in
   `paper/sections/rq3.tex`. Change the product's default pooling only if A5 shows a significant
   gain (A6).

The order of work in Section 5 still holds. The first real step is A3: recording.

## 9. RQ4 status (2026-10-25)

The code is done and tested (`tests/test_zones.py`, `tests/test_research_zones.py`), and has
run end to end on one 9.7-minute lecture-room recording (about forty students; DJSCE, camera
2F-B-CR22). **Its permission row in `docs/research-data.md` must be filled in by the team
before any number from it is submitted.** No occupancy labels exist yet.

| Piece | Where |
| :--- | :--- |
| Zones, anchors, hysteresis, smoothing, censoring, Kaplan-Meier, next-free evaluation, automatic seats | `src/inference/zones.py`; `python -m src.inference.zones <run>` |
| Tiled detection for dense rooms | `--tiles 2x2` in the pipeline (`detect_people`, `merge_boxes`) |
| Per-track boxes for recomputing zones without a model | `track_boxes.json`, written by every run |
| Workbench | the Zones tab (overlay, board, Gantt, utilisation, survival curve, alerts, editor, method and validity cards), zones on the 3D floor, `zones-label.html` |
| Video like the restaurant demo | `scripts/render_zones.py` |
| Label-free checks and scoring against labels | `src/research/zone_eval.py`, `scripts/research/zone_study.py` -> `paper/results/rq4_zones.json` |
| Detection in a dense room | `scripts/research/detector_study.py` -> `paper/results/rq4_detection.json` |
| Paper | `paper/sections/rq4.tex`, built alone by `paper/draft_rq4.tex`; numbers from `figures/rq4_numbers.tex` |

First results (no labels, so stability and consistency only):

* Smoothing cuts seat-state flicker ten-fold, from 7.10 to 0.71 changes per zone-minute;
  hysteresis removes 37% of the raw changes without changing occupancy.
* The box centre puts 29.4% of seated people's sightings in no seat, the lower-body anchor 6.4%.
* Sampling every 0.8 s instead of 0.2 s keeps 95.9% of seat states; 3.2 s keeps 88.4%.
* 231 tracks for at most 45 people in view (5.1 per person): footfall from this recording is
  inflated five-fold, occupancy is not (37 seats taken at the end, about 38 people visible).
* Nobody left during the lecture, so the next-free rule could not be tested: every free-up was
  a detection artefact.

Still to do, in order:

1. Record the permission for the lecture-room footage (or replace it with footage that has it).
2. Two people label occupancy on the saved frames in `zones-label.html`; then
   `zone_study.py` scores the smoothed state and reports kappa.
3. Draw the seats by hand once and compare them with the automatic ones.
4. Record footage where people come and go (a canteen or library) for the next-free rule.

## 10. Labels on CCTV, and which classifier to trust (2026-10-25)

Prompted by visible mistakes on the lecture-room recording (a boy labelled female, students
labelled 46-60), every person and every seat in it was labelled, and the causes were traced.

**Labels.** An AI annotator (Claude) labelled the recording: gender and age group for all 231
tracks from contact sheets of their crops (`labels_claude-ai.json`: 121 male, 46 female, 64
unsure, 174 with an age group), and taken / free / unsure for the 50 seats on the 20 saved frames
(`zone_labels_claude-ai.json`: 860 labels). **These are not human ground truth.** They are good
enough to compare models and settings on the same people, which is how they are used here; every
number below must be confirmed by two people (S2 protocol) before it is reported. Ages in a college
lecture are almost all 16-30, so the age results only test that group.

**Why labels were wrong** (each cause measured on the recording):

| Cause | Evidence | Fix |
| :--- | :--- | :--- |
| All 12 votes came from a person's first ~5 s | e.g. track 7: followed for 274 s, every vote at 0-4 s | votes spread over the stay, the gap doubling every four votes up to 45 s, at most 24 (`vote_spread`) |
| Track numbers drifted between seated neighbours | the same person's box overlaps itself by IoU >= 0.5 between samples 98.3% of the time, against 0.1% of overlapping neighbour pairs (99th percentile 0.49), yet matching accepted 0.3 (`identity_gap.py`) | matching at IoU 0.5 in tiled (crowded) mode (`match_iou`) |
| Crops showing two people | track 171's first votes show a second student above the first | no vote on a crop overlapping another person's box by IoU > 0.3 (`max_vote_overlap`) |
| Weak classifiers on seated, top-down views | the ViT called a teal-shirted boy female at 98% | the ensemble below, and "not sure" under a confidence threshold |
| Boxes drawn with the whole stay's label | a box that changed hands kept the old label | the video shows each box's label from its latest votes (`Track.recent`); a track whose two halves disagree is reported as unsure |

A colour-histogram appearance check was also tried and dropped: overlapping neighbours share
pixels, so their histograms were closer than one person's across 0.2 s.

**Which classifier** (`scripts/research/attribute_study.py` -> `paper/results/attributes.json`):

| Gender, per person | PETA CUHK test (human labels) | Lecture room (AI labels) |
| :--- | :--- | :--- |
| Fine-tuned ViT (before) | 0.902 accuracy, 0.875 balanced | 0.820, 0.728 |
| CLIP zero-shot | 0.724, 0.765 | 0.838, 0.841 |
| **Average of the two (now the default)** | **0.902, 0.888** | **0.874, 0.805** |

| Age, per person | PETA test, 4 groups (human labels) | Lecture room (AI labels, all 16-30) |
| :--- | :--- | :--- |
| Colour/texture SVMs (before) | 0.238 balanced on CUHK (`rq1_gap.json`) | 0.529 |
| **CLIP zero-shot (now the default)** | **0.361 balanced** | **0.828** |

Heads fitted on CLIP features of PETA's training split (`scripts/research/clip_probe.py`) did worse
than zero-shot on the lecture room (gender 0.772, age 0.207 per person): PETA's small standing
pedestrians do not look like CCTV of seated people. Zero-shot CLIP is weak on PETA's tiny crops and
strong on 1080p CCTV crops; the fine-tuned ViT is the reverse; averaging keeps the best of both.

**Not sure instead of wrong.** Leaving people under a confidence threshold as unknown: gender at
0.6 keeps 82% of people at 92.7% accuracy (balanced 0.845); age at 0.4 keeps 72% at 97.6%. These
are the pipeline's defaults (`min_gender_conf`, `min_age_conf`).

**Seats against the labels** (`zone_study.py`): precision 0.96 [0.88, 1.00] (a seat reported
taken is taken), recall 0.71 [0.63, 0.79] (29% of taken seat-moments read free, because the
detector misses people in the back rows), Cohen's kappa 0.10 (the base rate is 94% taken).
Bridging gaps up to 30 s raises recall to 0.78 at the same precision. YOLOv8s with tiles finds 21.8
people per frame against 14.3 for YOLOv8n, at 2.1 s per frame. A full re-run of the recording with
YOLOv8s and every fix above has not been completed yet (about two hours on a laptop CPU); until it is,
the seat and per-person numbers here describe the earlier run (YOLOv8n with tiles, ViT and SVMs), and
the classifier comparison re-scores that run's crops.

**In the paper.** `paper/ifas.tex` reports this section in RQ1 (`paper/sections/rq1.tex`: what went
wrong, boxes that change hands) and RQ2 (`paper/sections/rq2.tex`: which classifier, "not sure"), with
every number written by `make_figures.py` into `figures/attr_numbers.tex`, and includes the
zone-occupancy study (`sections/rq4.tex`).

**Before and after, per person.** `scripts/research/label_check.py` scores the label each person ends
up with in a run (after pooling and "not sure") against labelled people. On the earlier run, before the
fixes: gender 0.820 [0.760, 0.874] and age 0.523 [0.443, 0.592] with every person labelled
(`paper/results/label_check_before.json`). The same script scores the re-run once it exists.

