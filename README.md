# cvep-rcca-vs-deep

Fair comparison of reconvolution CCA (rCCA, urCCA) and a small deep network (EEGNet)
on public c-VEP EEG data. The CCA decoders are built exactly as in the live game BCI
([cVEP-Unity](https://github.com/Mango-Wang2024/cVEP-Unity)).

**Status:** Experiment 1 (replication) is done. Experiments 2 and 3 (EEGNet) are not started.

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
```

Each run writes `results/exp1_<config>/`: `trials.csv` (every prediction), `per_subject.csv`,
`summary.csv` and `run.json` (settings, package versions, commit, run time).

## Layout

```
data/         download.py, checksums.sha256 (raw data is not in git)
configs/      paper.toml, live.toml, live_no_delay.toml
cvep/         load_thielen.py (loader + preprocessing), decoders.py (rCCA, urCCA)
experiments/  exp1_replicate.py, plot_exp1.py
results/      saved predictions, summaries and figures
```
