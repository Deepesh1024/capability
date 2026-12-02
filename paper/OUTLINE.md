# CPAL 2027 outline (notes, not paper text)

Tables: `paper/tables/*.tex`. Figure data: `paper/figdata/*.csv`. Both come only from `results/*.json` via
`scripts/make_cpal_tables.py`. Write the paper text yourself from these notes.

**Venue** ([call](https://cpal.cc/call_for_papers/)): Proceedings Track, 5 Dec 2026 AoE (6 Dec, 17:30 IST).
Nine pages of main text including figures and tables; references and appendices are extra. Double-blind,
CPAL 2027 template. cpal.cc lists no abstract-registration step.

## Working titles
1. What Is an Expert Needed For? Category-Level Pruning Fingerprints Beyond Routing in MoE Models
2. Beyond Routing Frequency: Predicting Which Categories an MoE Expert Serves

## The claim (one sentence)
Router statistics explain most of which categories an expert matters for. How strongly the expert responds to
each category adds a reliable part in OLMoE, Qwen1.5-MoE and DeepSeek-V2-Lite, but not in gpt-oss-20b or
Qwen3-30B-A3B.

Never write: proves; replaces routing; first pre-registered MoE study; generalises to MoEs; causes.

## Contributions
1. A per-category pruning fingerprint, scored as "beyond all routing", with cross-subject agreement (halves are different subjects, so NOT a noise bound) and expert-level
   permutation tests.
2. Pre-registered tests over 36 layers of five MoEs, with every registered outcome in the table.
3. A failure to generalise (gpt-oss, Qwen3), examined with two follow-ups (FP8, substitution).
4. Shared experts: broad damage profiles, and usually the costliest removal.

## Sections (9 pages)

| # | Section | Pages | Content |
|---|---|---|---|
| 1 | Introduction | 1.0 | Question: how much vs *which categories*. Claim, failures up front. Fig. 1 |
| 2 | Related work | 0.75 | See "Must cite". State the difference from Causal Audit explicitly |
| 3 | Method | 1.75 | Fingerprint (KL per category, one expert removed, router re-chooses); halves (different subjects in 8 of 10 categories; √split-half is not a noise bound); predictors; routing controls (usage, share, usage², log usage, log share); permutation; Holm |
| 4 | Pre-registration | 0.5 | Table `hypotheses`; timeline; deviations |
| 5 | OLMoE | 1.25 | First test, scaling correction, sweep (SW-H1..H3). Fig. 2 |
| 6 | Other models | 1.25 | M1, M2. Table `cross_model` (or appendix if over length) |
| 7 | Why the failures? | 1.0 | gpt-oss: little room. Qwen3: room but unexplained; FP8 (F1); SU1–SU3. Fig. 4 |
| 8 | Routing vs response strength; shared experts | 0.75 | Head-to-head (exploratory), S1, S2. Figs. 3, 5 |
| 9 | Limitations and conclusion | 0.75 | List below |

Appendix: `olmoe_sweep`, `fp8`, `head_to_head`, `shared`, `substitution`, all other predictors, reviewer
checks, item counts, code and manifest description, registrations not reported in the main text.

## Figures

| Fig. | Shows | Data | Status |
|---|---|---|---|
| 1 | Schematic: expert removed → category damage → compare with routing and response strength | none | to draw |
| 2 | `forced_norm` beyond routing against relative depth, five models; filled if Holm p < 0.05 | `F2_beyond_routing.csv` | data ready |
| 3 | Single predictors per layer: routing against `forced_norm` | `F3_head_to_head.csv` | data ready |
| 4 | Beyond routing: `removal_sq`, `drop_sq`, `forced_norm` per model | `F4_substitution.csv` | data ready |
| 5 | Shared expert: spread against routed median and IQR | `F5_shared.csv` | data ready |

Scales differ: Fig. 2 and Fig. 4 use halves scores (comparable with the bound); Fig. 3 uses pooled scores. Say
so in the captions and do not mix them.

## Tables
`hypotheses` (main), `cross_model` (main if it fits), `olmoe_sweep`, `head_to_head`, `shared`, `fp8`,
`substitution` (appendix).

## Must be stated in the paper
- **Routing alone beats `forced_norm` alone in 4 of 5 models** (Qwen1.5 is a tie).
- **Scaling correction.** The first pruning test compared shares with raw-scale predictors. The corrected
  analysis was exploratory there, then pre-registered for the sweep on fresh questions.
- **P-H2.** Its registered ceiling was wrong (160%). The corrected ratio at layer 8 is about 95% (raw scale)
  or 92% (row-normalised). Report the registered test and the correction together.
- **SU1–SU3** were written before the runs but committed after them.
- **F1** was designed after M2 was known. One model, three layers, on-load FP8.
- **M2 runs** needed two code changes (GPU placement, batch size), committed before those runs. A gpt-oss
  run at batch 8 ran out of memory and is not used.
- **Qwen3 is FP8; gpt-oss is MXFP4 dequantised.** FP8 alone did not remove the signal in OLMoE; MXFP4 is
  untested.
- **S1 is affected by noise:** routed experts do less damage, so their profiles are noisier, which raises their
  spread. A noise-corrected spread (exploratory) keeps the shared expert below the routed median in 9 of 10
  layers (exception: DeepSeek layer 20).
- **S2 fails in one layer per model:** Qwen1.5 layer 6 (0.97×) and DeepSeek layer 1 (0.88×).
- **Same probe items** are used in all models (seed 6); layers and models are not independent samples.
- **Registered tests outside this paper:** the layer-15 merge replication (H1 not replicated, H3 replicated),
  and the mixed-precision runs. List them in the appendix so nothing looks selectively reported.
- **Git history** was rewritten on 2026-11-24 to change commit messages; commit IDs changed, dates and contents
  did not (`COMMIT_IDS.md`). Say this if the repository is offered as the registration record.

## Pre-registration timeline (checked)

| Registration | Commit (UTC) | First run (UTC) |
|---|---|---|
| P-H1, P-H2 | `ea0297f`, 23 Nov 15:46 | 23 Nov 15:49 |
| SW-H1..H3 | `4749dc3`, 23 Nov 17:23 | 23 Nov 17:27 |
| M1, M2, S1, S2 | `d278b57`, 24 Nov 07:21 | 24 Nov 07:43 (smoke tests are separate) |
| F1 | `b61b10f`, 25 Nov 17:17 | 25 Nov 17:25 |
| SU1..SU3 | `3f320f9`, 26 Nov 13:03 | 26 Nov 11:41, **before the commit** |

The commit-to-run gaps are 3–4 minutes for the first two. That is fine, but the commit dates are our own; check
the GitHub push record before calling them public timestamps.

## Limits
One MMLU-based category set (10 categories, 640 items); KL, not task accuracy; one expert removed at a time, no
compression; OLMoE all layers but five layers per other model; correlational beyond routing; MXFP4 untested;
Qwen3's remainder is unexplained.

## Must cite (status)

| Work | Status |
|---|---|
| Causal Audit of Expert Importance, arXiv 2606.10703 | Read most of it; same three models, same layers for two of them; null for activation norm on per-token loss. Read appendices before submitting |
| Laying Off Experts, arXiv 2612.01722 | Read pp. 1–5 only; cites Causal Audit's null. Finish it |
| The Myth of Expert Specialization, arXiv 2604.09780 | Search summary only: **read** |
| Standing Committee, arXiv 2601.03425 | Search summary only: **read** |
| Super Experts, arXiv 2507.23279 | Search summary only; needed only if loud experts are mentioned (they are not here) |
| REAP, NAEE, EASY-EP | Cite for `drop_sq` and `removal_sq`; do not claim these scores as new |

**Difference from Causal Audit, one line each:** they test total per-token loss on WikiText at one position; we
test a per-category profile, after removing routing. Theirs is a null about magnitude; ours is about which
categories. They do not test incremental information beyond routing.

## Not in this paper
Merging and CARE-COM (under review at ICLR; CPAL bars substantially similar submissions), mixed-precision
quantization (one simulated model; uniform 8-bit wins).

## Days left
- **2 Dec:** register a reviewer or claim an exemption; read the three unread papers; download the template.
- **3 Dec:** sections 3, 4, 5; Figs. 2 and 4. **4 Dec:** sections 1, 6, 7; Figs. 1, 3, 5.
- **5 Dec:** sections 2, 8, 9; appendix; anonymise (also the PDF metadata and code link).
- **6 Dec, by 12:00 IST:** upload, check the compiled PDF, leave the 17:30 deadline as slack.

## Submission checks
- [ ] Reviewer registered or exemption claimed (missing this can mean a desk rejection).
- [ ] Anonymous code link; no names, no GitHub username in the PDF or supplement.
- [ ] AI use: disclose important, original or non-standard use. Write the text yourself.
- [ ] CARE-COM (under review at ICLR) overlap checked against the actual submitted PDF.
