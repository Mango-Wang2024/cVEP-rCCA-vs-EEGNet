# cvep-rcca-vs-deep

Fair comparison of reconvolution CCA (rCCA, urCCA) and a small deep network (EEGNet)
on public c-VEP EEG data. The CCA decoders are built exactly as in the live game BCI
([cVEP-Unity](https://github.com/Mango-Wang2024/cVEP-Unity)).

**Status:** all three experiments are done (lean settings, see Limits).

| Experiment | Question | Result |
|---|---|---|
| [1. Replicate](#experiment-1-does-our-pipeline-reproduce-the-published-numbers) | Does our rCCA match the published numbers? | Yes, 84.2 % vs 85.2 % published |
| [2. Same person](#experiment-2-same-person-more-and-more-calibration-data) | rCCA vs EEGNet with growing calibration data | rCCA wins at every point |
| [3. New people](#experiment-3-new-people) | rCCA vs EEGNet on people not seen in training | rCCA wins |

## Main result (Experiments 2 and 3)

![Final comparison](results/figures/final_comparison.png)

**rCCA beats EEGNet at every amount of calibration data, within a person and for new people.**
All differences are significant (paired Wilcoxon over 30 people, p <= 0.001).

## Experiment 2: same person, more and more calibration data

Trial accuracy, mean +- SE over 30 people, chance 5.3 %. Calibration from blocks 1-4, test on block 5.

| Calibration | rCCA @2.1 s | EEGNet @2.1 s | rCCA @4.2 s | EEGNet @4.2 s |
|---|---|---|---|---|
| 5 trials (21 s)        | 78.2 +- 4.7 | 42.5 +- 4.3 | 86.8 +- 4.1 | 53.0 +- 5.0 |
| 20 trials (1.4 min)    | 86.7 +- 3.7 | 63.7 +- 3.9 | 92.6 +- 2.7 | 77.4 +- 3.5 |
| 40 trials (2.8 min)    | 87.2 +- 3.8 | 68.4 +- 4.0 | 93.3 +- 2.5 | 83.9 +- 3.0 |
| 76 trials (5.3 min)    | 88.8 +- 3.5 | 74.9 +- 3.2 | 94.4 +- 2.1 | 86.5 +- 2.4 |
| 76 trials x 16.8 s (21 min) | 87.7 +- 3.5 | 74.2 +- 3.0 | 94.4 +- 2.0 | 86.7 +- 2.4 |

## Experiment 3: new people

5 folds, 24 people for training, 6 for testing.

| Own data of new person | rCCA @2.1 s | EEGNet @2.1 s | urCCA @2.1 s | rCCA @4.2 s | EEGNet @4.2 s | urCCA @4.2 s |
|---|---|---|---|---|---|---|
| 0 trials        | 65.4 +- 5.2 | 33.2 +- 4.7 | 26.8 +- 3.7 | 74.7 +- 4.8 | 43.7 +- 5.3 | 57.0 +- 5.7 |
| 5 trials (21 s) | 78.2 +- 4.7 | 51.2 +- 4.5 | | 86.8 +- 4.1 | 66.8 +- 3.6 | |
| 20 trials (84 s)| 86.7 +- 3.7 | 60.7 +- 4.3 | | 92.6 +- 2.7 | 75.6 +- 3.7 | |

With 0 trials, rCCA and EEGNet are trained on the 24 other people; urCCA uses no training at all.
With 5 or 20 trials, rCCA is fitted on the new person only and EEGNet is the pooled model fine-tuned.

## What the numbers say

- rCCA needs very little data: 21 s of calibration already gives 78 % at 2.1 s.
- EEGNet keeps improving with data and gets within 8 points at 4.2 s, but never catches up.
- An rCCA model trained on other people works without any calibration (75 % at 4.2 s) and beats zero-training urCCA (57 %).
- Pre-training EEGNet on other people helps with 5 trials (67 % vs 53 % from scratch at 4.2 s), not with 20.

How EEGNet is used (Option B): a 0.3 s window (8 channels) predicts the code bit of that video frame;
the predicted bit sequence is correlated with all 19 codes and the best match is the decision.

## Limits

- Lean protocol: one fixed test block (block 5), calibration trials taken in recording order, one random seed.
- EEGNet settings (3000 steps, lr 1e-3) were chosen on 4 people using blocks 1-4 only; fine-tuning settings were not tuned.
- Experiments 2 and 3 use only the first 4.2 s of each trial (except the 21 min point).
- Paper preprocessing (2-30 Hz, 120 Hz) for all decoders.

## Data

Thielen et al. 2021, 30 people, 8 EEG channels, 512 Hz, 20 Gold codes, 5 blocks x 20 trials of 31.5 s, CC0.
<https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3/>
Data were provided (in part) by the Radboud University, Nijmegen, The Netherlands.

## Experiment 1: does our pipeline reproduce the published numbers?

![Experiment 1](results/figures/exp1_replication.png)

rCCA, trial accuracy at 2.1 s, 19 targets, leave one block out, mean over 30 people:

| Calibration data | Published (Thielen 2021) | Ours, paper settings | Ours, live settings without delay | Ours, live settings with 0.15 s delay |
|---|---|---|---|---|
| 39.9 s   | 85.2 % | 84.2 % | 83.9 % | 56.6 % |
| 126 s    | 87.3 % | 86.8 % | 85.6 % | 60.9 % |
| 39.9 min | 88.0 % | 86.9 % | 86.9 % | 64.3 % |

urCCA (zero training), paper settings, compared with CCA e1 / ec of Thielen 2024 (arXiv 2403.15521, different filter and sampling rate):

| EEG per trial | urCCA ours | e1 published | urCCA cumulative ours | ec published |
|---|---|---|---|---|
| 2.1 s  | 26.6 % | 29 % | 37.3 % | 52 % |
| 4.2 s  | 57.8 % | 59 % | 71.3 % | 86 % |
| 10.5 s | 82.6 % | 85 % | 96.8 % | 96 % |
| 31.5 s | 95.3 % | 96 % | 97.6 % | 97 % |

Findings:
- rCCA is within 1.1 percentage points of the published numbers (pass criterion was 3).
- The live band and rate (6-40 Hz, 60 Hz, contrast events) work as well as the paper settings.
- The 0.15 s marker delay of the live game must not be applied to this dataset. It compensates
  a hardware lag of the game setup; here it shifts the response window and costs about 25 points.
- Our cumulative urCCA always learns from its own guess; it is below the published "ec" at short trials.

## Reproduce

```
pip install -r requirements.txt
python data/download.py                       # 1.8 GB, verified with SHA256
python experiments/exp1_replicate.py --config configs/paper.toml
python experiments/exp1_replicate.py --config configs/live_no_delay.toml
python experiments/exp1_replicate.py --config configs/live.toml
python experiments/plot_exp1.py
python experiments/exp2_within.py             # about 35 min on 4 CPU cores
python experiments/exp3_cross.py              # about 15 min
python experiments/plot_final.py
```

Each run writes a folder in `results/`: `trials.csv` (every prediction), `per_subject.csv`,
`summary.csv` and `run.json` (settings, package versions, commit, run time).

## Layout

```
data/         download.py, checksums.sha256 (raw data is not in git)
configs/      paper.toml, live.toml, live_no_delay.toml, eegnet.toml
cvep/         load_thielen.py (loader + preprocessing), decoders.py (rCCA, urCCA), eegnet.py
experiments/  exp1_replicate.py, exp2_within.py, exp3_cross.py, plot_exp1.py, plot_final.py
results/      saved predictions, summaries and figures
```
