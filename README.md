# Reconvolution CCA versus EEGNet for c-VEP decoding

## What this repository does

A c-VEP brain-computer interface lets a person select a target on a screen just by looking at it.
Each target flickers with its own binary code, and a **decoder** reads the electroencephalography (EEG)
signal to work out which target the person is looking at. (c-VEP = code-modulated visual evoked potential.)

Two kinds of decoder exist. The classical one, reconvolution canonical correlation analysis (rCCA),
is told the flicker codes in advance. A deep neural network such as EEGNet has to learn everything from data.

The decoders studied here are the ones behind a live c-VEP game BCI ([Game-BCI](https://github.com/Mango-Wang2024/Game-BCI)).
**This repository tests which of the two decoder types works better, and how much calibration data each one needs.**
Both decoders get the same public dataset of 30 people, the same calibration data and the same test trials,
so the comparison is fair. It consists of three experiments: first we check that our rCCA reproduces
published results, then we compare the decoders for the same person, and finally for new people.

| Abbreviation | Full name | Role here |
|---|---|---|
| rCCA | reconvolution canonical correlation analysis | classical decoder, needs calibration data |
| urCCA | unsupervised (zero-training) rCCA | classical decoder, no calibration |
| EEGNet | compact convolutional neural network for EEG (Lawhern et al. 2018) | deep-learning decoder |

## Summary

**Question.** Given the same data and the same amount of calibration, does a small deep network decode c-VEP better than rCCA?

**Answer.** No. rCCA is more accurate at every calibration amount, for the same person and for new people
(paired Wilcoxon signed-rank test over 30 people, p ≤ 0.001 in every condition).

| | Experiment | Question | Outcome |
|---|---|---|---|
| 1 | [Replication](#experiment-1-replication) | Does our pipeline reproduce the published rCCA accuracy? | Yes: 84.2 % vs 85.2 % published |
| 2 | [Same person](#experiment-2-same-person-increasing-calibration-data) | How does accuracy grow with calibration data? | rCCA ahead at every point |
| 3 | [New people](#experiment-3-new-people) | How well do the decoders transfer to unseen people? | rCCA ahead, also with zero calibration |

## Method

![Method overview](results/figures/method_overview.png)

**Figure 1. Method overview, drawn from real data of one person.**
**a**, Paradigm. Each of the 19 targets flickers with its own binary Gold code (126 bits at 60 Hz, one cycle = 2.1 s).
In every trial the person is told which target to look at; this cued target is the label.
**b**, rCCA knows the codes. It learns one spatial filter and one short brain response per flash type, predicts the
response to every candidate code, and selects the code with the highest correlation.
**c**, EEGNet receives a 0.3 s window at every video frame and predicts the code bit shown at that frame.
The predicted bit sequence is correlated with all 19 codes and the best match is selected.
**d**, Design of the three experiments. All decoders are scored by trial accuracy (chance 5.3 %).

Both decoders receive exactly the same calibration trials and are scored on exactly the same test trials.
The rCCA and urCCA models are configured as in the live c-VEP game BCI
([Game-BCI](https://github.com/Mango-Wang2024/Game-BCI)), using the `pyntbci` library.

**Data.** Thielen et al. 2021: 30 people, 8 EEG channels at 512 Hz, 5 blocks of 20 trials, 31.5 s per trial, licence CC0.
One code is excluded as in the original paper, leaving 19 targets and 95 trials per person.
Source: <https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3/>

## Experiment 1: replication

**Purpose.** Check that our loading, preprocessing and rCCA reproduce published results before comparing anything.

**Design.** Leave-one-block-out cross-validation, three calibration amounts, decision after 2.1 s, as in the original paper.

![Experiment 1](results/figures/exp1_replication.png)

**Findings.**
- rCCA reproduces the published accuracy within 1.1 percentage points (84.2 / 86.8 / 86.9 % versus 85.2 / 87.3 / 88.0 %).
- urCCA follows the published zero-training curve (Thielen et al. 2024).
- The filter settings of our live system (6-40 Hz, 60 Hz sampling) perform as well as the original settings of Thielen et al. 2021 (2-30 Hz, 120 Hz sampling).
  The 0.15 s marker delay of the live system is specific to its hardware and must not be applied to this dataset.

## Experiment 2: same person, increasing calibration data

**Purpose.** Compare how quickly each decoder learns from one person's calibration data.

**Design.** Calibration on the first N trials of blocks 1-4, test on block 5. Five calibration amounts from 21 s to 21 min.

![Experiment 2](results/figures/exp2_within_person.png)

**Findings.**
- rCCA reaches 78 % with only 21 s of calibration and saturates after about 1.4 min.
- EEGNet improves steadily with more data and comes within 8 points at 4.2 s, but does not catch up.
- Four times more data per trial (21 min point) does not improve either decoder further.

## Experiment 3: new people

**Purpose.** Test transfer to people who were not part of the training data.

**Design.** 5-fold cross-validation over people (24 for training, 6 for testing). The new person contributes
0, 5 or 20 own trials. With 0 trials, rCCA and EEGNet are trained on the 24 other people and urCCA uses no training.
With 5 or 20 trials, rCCA is fitted on the new person only and EEGNet is the pooled model fine-tuned on these trials.

![Experiment 3](results/figures/exp3_new_people.png)

**Findings.**
- An rCCA model trained on other people works without any calibration: 75 % at 4.2 s, above urCCA (57 %) and EEGNet (44 %).
- With 5 or 20 own trials, rCCA stays 17 to 27 points ahead of the fine-tuned EEGNet.
- Pre-training on other people helps EEGNet when very little own data exists (67 % versus 53 % from scratch with 5 trials at 4.2 s).

## Conclusion

rCCA is given the stimulus codes and only has to learn one short brain response and one spatial filter,
so a few seconds of data are enough. EEGNet has to discover this structure from data and stays behind at
every calibration amount tested. For c-VEP with limited calibration data, rCCA remains the stronger choice;
a network that is given the code structure is the natural next step.

## Limitations

- Reduced protocol for Experiments 2 and 3: one fixed test block, calibration trials in recording order, one random seed.
- EEGNet training settings were selected on 4 people using blocks 1-4 only; fine-tuning settings were not tuned.
- Experiments 2 and 3 use the first 4.2 s of each trial (16.8 s for the 21 min point).

## Reproducibility

Every single prediction is stored, together with settings, package versions and run time.

| Folder | Content |
|---|---|
| `results/exp1_*`, `results/exp2_within`, `results/exp3_cross` | `trials.csv` (all predictions), `per_subject.csv`, `summary.csv`, `run.json` |
| `results/table_exp2.csv`, `results/table_exp3.csv` | mean, standard error and p-values per condition |
| `results/figures` | the figures above |

```
pip install -r requirements.txt
python data/download.py                                              # 1.8 GB, verified with SHA256
python experiments/exp1_replicate.py --config configs/paper.toml     # about 8 min
python experiments/exp1_replicate.py --config configs/live_no_delay.toml
python experiments/exp1_replicate.py --config configs/live.toml
python experiments/plot_exp1.py
python experiments/exp2_within.py                                    # about 35 min on 4 CPU cores
python experiments/exp3_cross.py                                     # about 15 min
python experiments/plot_final.py
python experiments/plot_method.py                                   # Figure 1
```

```
data/         download.py, checksums.sha256 (raw data is not stored in git)
configs/      paper.toml, live.toml, live_no_delay.toml, eegnet.toml
cvep/         load_thielen.py, decoders.py (rCCA, urCCA), eegnet.py, common.py
experiments/  exp1_replicate.py, exp2_within.py, exp3_cross.py, plot_exp1.py, plot_final.py, plot_method.py
results/      predictions, summaries, tables and figures
```

## Related repositories

This comparison grew out of a working c-VEP game BCI, in which a player steers a game by looking at flickering tiles.

| Repository | Content |
|---|---|
| [Game-BCI](https://github.com/Mango-Wang2024/Game-BCI) | the game: Unity front end with 16 flickering targets |
| [cVEP-Unity](https://github.com/Mango-Wang2024/cVEP-Unity) | the real-time decoder (rCCA / urCCA) and the EEG streaming pipeline used by the game |

## References

- Thielen J., Marsman P., Farquhar J., Desain P. (2021). From full calibration to zero training for a code-modulated visual evoked potentials for brain-computer interface. *Journal of Neural Engineering* 18, 056007. <https://doi.org/10.1088/1741-2552/abecef>
- Thielen J., Sosulski J., Tangermann M. (2024). Exploring new territory: calibration-free decoding for c-VEP BCI. arXiv:2403.15521. <https://arxiv.org/abs/2403.15521>
- Lawhern V. et al. (2018). EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering* 15, 056013. <https://doi.org/10.1088/1741-2552/aace8c>

Data were provided (in part) by the Radboud University, Nijmegen, The Netherlands.
