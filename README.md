<h1 align="center">Second Look</h1>

<p align="center"><i>A video model can tell when a second look will change its mind.<br>It can't tell whether the change will be right.</i></p>

<p align="center">
<img src="assets/flips_not_fixes.png" width="760">
</p>

---

## The question

[BlackSwan](https://blackswan.cs.ubc.ca/) shows a model the start and the end of a video and hides the
moment where something unexpected happens. The Detective task asks what went on in the gap.
Usually I can only afford to show a small model four frames. Sometimes it gets the answer wrong, and a few
more frames, from just before the gap or just after it, would have fixed it.

So, when should a video model take a second look, and where should it look?

I froze a vision-language model (SmolVLM, 2.2B) and asked every question four ways:

| | frames before the gap | frames after the gap |
|---|---|---|
| **first look** | 2 | 2 |
| **look again before** | 8 | 2 |
| **look again after** | 2 | 8 |
| **look again, both sides** | 5 | 5 |

The hidden middle is never shown to anything. Every question then gets a label for each of the three
second looks: does it fix a wrong answer, break a right one, or leave things alone? Those labels are what
a router would need to learn.

## What I found

**1. The model's hesitation predicts a flip, and it predicts both directions.**
On the 195 held-out questions, how unsure the first answer is (the gap between the top two options, after
calibration) picks out the questions where a second look changes correctness, with AUROC 0.84 to 0.90.
It is just as good at picking out the ones where the second look *breaks* a right answer (0.84 to 0.91)
as the ones where it fixes a wrong one (0.80 to 0.85). Uncertainty tells you the answer is unstable.
It doesn't tell you which way it will fall.

<p align="center"><img src="assets/budget.png" width="760"></p>

**2. So spending a retry budget on the least confident questions mostly wastes it.**
If you knew which retries help, a second look on fewer than 10% of questions would lift accuracy from
0.43 to 0.50. Retrying the least confident quarter of questions gets 0.441. Retrying a random quarter gets 0.433.
Most of the headroom is still on the table.

**3. Learned routers don't find it either.** I trained small routers on the 341 training questions,
including the spatial model from the original plan. Its auxiliary heads predict the extra frames' features
and answers, so it should know *what* the extra frames would add. I also trained Bayesian, prior-regularized
and ensembled versions. On the locked split none of them beats the calibrated-entropy baseline. The
spatial model scores the same as a control trained with its Before and After targets swapped, which means
it never trained past its first epoch at this data size.

<p align="center"><img src="assets/calibration.png" width="760"></p>

**4. Answer confidence is easy to fix.** SmolVLM is badly overconfident. A single temperature per action,
fit on a separate calibration split, cuts the expected calibration error of its first answer from 0.29 to
0.06 on the locked split (the chart pools all held-out questions). The useful lesson is the contrast: answer uncertainty costs one number to
calibrate, but uncertainty about whether *more evidence* will help is a separate quantity. The model's
logits don't carry it.

<p align="center"><img src="assets/serving.png" width="760"></p>

**5. On a laptop, batching second looks is a loss.** If only some questions get a second look, the
obvious systems move is to group those requests into microbatches and share the model. I measured that on
an M4 MacBook with 16 GB. Batched answers match serial ones to within 1e-4. But a single 10-frame request
already saturates memory bandwidth, so a batch of two costs 4.8 s per request instead of 4.1 s, and a batch
of four hits swap at 13.4 s. The vision encoder is about 64% of a single request. On this class of
hardware, fewer and cheaper retries beat larger batches.

## Numbers

Locked split: 84 videos, one question each, touched once at the end. Dev was used for every decision.

| policy | accuracy |
|---|---|
| first look only | 0.440 |
| always look again before / after / both sides | 0.476 / 0.488 / 0.488 |
| best side per question (oracle) | 0.524 |
| **retry 25% of questions** | |
| random questions, random side | 0.450 |
| least confident (calibrated), random side | 0.476 |
| least confident, always after | 0.488 |
| learned routers (12 variants, 3 seeds each) | 0.440 to 0.464 |

Pooled over dev and locked (195 held-out questions), first-look uncertainty against what the second look does:

| second look | changes correctness | fixes a wrong answer | breaks a right answer |
|---|---|---|---|
| before | 0.90 [0.84, 0.95] | 0.85 [0.77, 0.93] | 0.91 [0.83, 0.98] |
| after | 0.84 [0.75, 0.92] | 0.80 [0.68, 0.90] | 0.84 [0.70, 0.96] |
| both sides | 0.86 [0.79, 0.92] | 0.83 [0.73, 0.90] | 0.88 [0.77, 0.98] |

AUROC of the calibrated top-two margin, with 95% intervals from a bootstrap over videos.

## What to be careful about

- The event counts are small, between 6 and 24 positives per cell. The split between fixes and breaks also
  differs between the two held-out halves: on dev, second looks broke about as many answers as they fixed,
  and on the locked split they mostly fixed them. The ranking result holds on both. The size of the
  retry-budget gain does not.
- The 2.2B model leans on the question text a lot. On 20 pilot questions, removing the frames entirely did
  about as well as showing them. A model that relies on vision more might behave differently.
- One question per video, Detective task only, BlackSwan validation videos (CC BY-NC-SA 4.0).
- Timings come from one laptop. During the long extraction runs, macOS pushed the model into swap, so
  per-call latencies logged there are inflated. The serving numbers above come from a separate clean run.
- Qwen2.5-VL-3B is wired in and passes the same checks, but it didn't fit in memory at full precision
  alongside everything else, so it isn't in the results.

## Running it

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -e ".[vlm,dev]"
.venv/bin/python -m pytest -q

# data: accept the BlackSwanSuite-MCQ terms on Hugging Face, download the validation JSONL
# and the A/C segments into data/blackswan/, then:
.venv/bin/python -m secondlook.blackswan data/blackswan/BlackSwanSuite_MCQ_Val.jsonl data/blackswan/detective_val.jsonl

M="--model HuggingFaceTB/SmolVLM-Instruct --revision bb436dc36521da6d8cf80a8fdeb12e6b2e323f81"
D=data/blackswan/detective_val.jsonl
C=cache/blackswan_smolvlm2b_dense

secondlook selfcheck $M                      # token boundary, grid order, no leakage between frames
secondlook pilot   --density dense $M --data $D --cache $C --out runs/pilot
secondlook extract --density dense $M --data $D --cache $C --yes-full --one-per-video
secondlook evaluate    --data $D --cache $C --out runs/dev                 # dev only
secondlook uncertainty --data $D --cache $C --out runs/dev_uncertainty
secondlook bench --density dense $M --data $D --out runs/bench
# once, at the very end:
secondlook extract --locked --density dense $M --data $D --cache $C --yes-full --one-per-video
secondlook evaluate --locked ... ; secondlook uncertainty --locked ...
secondlook figures --data $D --cache $C --uncertainty runs/locked_uncertainty/uncertainty.json \
                   --bench runs/bench/bench.json --out assets
```

Everything runs on a single Apple-silicon laptop. Extraction is about 15 to 25 seconds per question for
four model calls, when the machine isn't swapping.

```
secondlook/
  blackswan.py     converter (Detective only; the hidden middle segment is never referenced)
  sampling.py      frame plans for the four looks, by timestamp
  vlm.py           frozen SmolVLM / Qwen2.5-VL adapters: answer-letter scores and 2x2 visual grids
  pilot.py         cached extraction and pilot diagnostics
  heads.py         routers: pooled, spatial student, Bayesian last layer
  train.py         training, calibration, priors on corrupted context
  uncertainty.py   calibration and retry-value analysis
  experiment.py    policies at fixed retry budgets, paired video-level bootstrap
  bench.py         serial vs microbatched serving, with a queue simulation
  figures.py       the plots above
```

## Built on

- Aditya Chinchure, Sahithya Ravi, Raymond Ng, Vered Shwartz, Boyang Li, Leonid Sigal.
  [Black Swan: Abductive and Defeasible Video Reasoning in Unpredictable Events](https://arxiv.org/abs/2412.05725). CVPR 2025.
  The benchmark, and the idea of testing a model on what it cannot see.
- Stefan de Lasa, Mohammadreza Mofayezi, Gennady Pekhimenko, Nandita Vijaykumar.
  [Analysis of Multi-Client Inference Techniques for Vision-Language-Action Models](https://arxiv.org/abs/2611.26944). 2026.
  The per-stage profiling and batching analysis that the serving experiment follows.
- Tim G. J. Rudner, Xiang Pan, Yucen Lily Li, Ravid Shwartz-Ziv, Andrew Gordon Wilson.
  [Fine-Tuning with Uncertainty-Aware Priors Makes Vision and Language Foundation Models More Reliable](https://proceedings.mlr.press/v258/rudner25a.html). AISTATS 2025.
  The prior toward high uncertainty on corrupted inputs.
- Tim G. J. Rudner, Zonghao Chen, Yee Whye Teh, Yarin Gal.
  [Tractable Function-Space Variational Inference in Bayesian Neural Networks](https://arxiv.org/abs/2312.17199). NeurIPS 2022.
  The function-space KL at context points, here on a Bayesian last layer.
- Tom A. Lamb, Desi R. Ivanova, Philip H. S. Torr, Tim G. J. Rudner.
  [Improving Semantic Uncertainty Quantification in Language Model Question-Answering via Token-Level Temperature Scaling](https://proceedings.mlr.press/v300/lamb26a.html). AISTATS 2026.
  Temperature scaling on answer tokens, and separating calibration from discrimination.
- Andrés Marafioti et al. [SmolVLM: Redefining Small and Efficient Multimodal Models](https://arxiv.org/abs/2504.05299). 2025.
  The frozen model.
