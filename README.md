# DACS

Standalone implementation of discriminative autocorrelation structure profiling
for domain-generalized time-series classification. The package includes the
network, source-only profiling, training, checkpoint evaluation, result
aggregation, and eight evaluation configurations.

During inference, DACS uses the full prediction head to produce the final
classification result. There is no validation-based prediction-head selection
and no ensemble of separately trained models.

## Installation

Use Python 3.10 and install the dependencies in a separate environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
Install a CUDA-enabled PyTorch distribution compatible with your GPU when using
CUDA. A requested CUDA device is never silently replaced with the CPU.

## Data

Download the processed arrays from the repository Releases and extract them under `data/`. Supported configurations:

| Setting | Dataset | Configuration | Targets |
| --- | --- | --- | --- |
| Cross-People | DSADS | `dsads_people` | 0--3 |
| Cross-People | PAMAP2 | `pamap_people` | 0--3 |
| Cross-People | USC-HAD | `usc_people` | 0--3 |
| Cross-People | WESAD | `wesad_people` | 0--3 |
| Cross-Position | DSADS | `dsads_position` | 0--4 |
| Cross-Position | PAMAP2 | `pamap_position` | 0--2 |
| Cross-Temporal | PAMAP2 | `xtime_pamap` | 0--3 |
| Cross-Temporal | WESAD | `xtime_wesad` | 0--3 |

There are 32 held-out targets and 96 target--seed runs for seeds 0, 1, and 2.
People and position configurations share the same stored arrays. Temporal
configurations use their supplied temporal-domain arrays. No raw dataset
download or external project checkout is needed to run this package.
See `DATASETS.md` for the precise partition and data-use notes.

## Train One Target

Run from this directory:

```bash
python -B train.py --setting dsads_people --target 0 --seed 0 --device cuda:0
```

CPU execution is also supported with `--device cpu`. Relative default data,
configuration, and output locations are resolved from this package directory.
Use `--data-root /path/to/data` or `--output-root /path/to/results` to override
them. The data root must contain the same subdirectory layout as `data/`.

The training defaults in `configs/training.json` are Adam with learning rate
0.001 and weight decay 0.0001, 30 epochs, and 100 optimizer steps per epoch.
The batch size is 128 **per source-training domain**, not the concatenated
minibatch size. Each source domain is sampled with replacement and contributes
one minibatch per optimizer step. Source validation is evaluated every epoch;
the full-head source-validation Accuracy selects the checkpoint, with the
latest epoch winning an exact tie. There is no early stopping. Target labels
are used only for the final evaluation after checkpoint selection.

The objective is

```text
loss = full_cross_entropy
       + lambda_s * structural_cross_entropy
       + lambda_r * temporal_cross_entropy
```

Both auxiliary coefficients default to 0.3. They can be explicitly configured:

```bash
python -B train.py --setting pamap_people --target 0 --device cuda:0 --lambda-s 0.3 --lambda-r 0.3
```

The network uses local patches of length `floor(T/2)`, stride
`floor(patch_length/2)`, and no padding. Source-training observations determine
fixed lag profiles before optimization. The structural branch combines ACF,
DiffACF, and zero-lag cross-channel correlations with a calibrated, bounded
nonlinear autocorrelation residual. A separate temporal branch encodes and
aggregates the local patches. Structural, temporal, and concatenated full
representations have their own linear prediction heads. The auxiliary heads
supervise training; target predictions always come from the full head.

The selected checkpoint stores model parameters, the fixed profiles, input
shape, class count, and the effective training configuration. Inference does
not refit the profiles or require the training samples.

The structural and temporal representations are each 128-dimensional, and
their concatenation is 256-dimensional. The temporal encoder has two
kernel-3 Conv1d--GELU blocks with 128 hidden channels, temporal mean pooling,
and a linear patch projection. Independent learned scalar patch scorers
aggregate structural and temporal patch features. The nonlinear structural
operator shares a kernel-5, 8-channel Conv1d--GELU layer and a 1x1 convolution
across input channels, producing two nonlinear response heads. Its residual
scale is 0.25; a bounded learned fusion coefficient starts at 0.02 and is
capped at 0.15. Both ACF and DiffACF use 25 absolute lag slots for the included
sequence lengths; coordinates without sufficient pairs are closed. There is
no dropout or learning-rate schedule in the default configuration.

## Evaluate a Checkpoint

```bash
python -B evaluate.py --checkpoint results/dsads_people/target_0/seed_0/best_model.pt --setting dsads_people --target 0 --seed 0 --device cuda:0 --output evaluation.json
```

The evaluation entry point and the training entry point both use `full_logits`.
No argument switches target evaluation to an auxiliary head.

## Run All Configurations

```bash
python -B run_experiments.py --device cuda:0 --seeds 0 1 2 --dry-run
python -B run_experiments.py --device cuda:0 --seeds 0 1 2
python -B summarize.py
```

This runner executes one training job at a time, covers every target, and
reports completed, reused, and failed task counts, elapsed time, and a coarse
ETA. It completes the requested configurations for one seed before proceeding
to the next seed. Completed full-head runs are skipped only if the training
configuration, dataset-file checksums, and output-artifact checksums match.
Relative command-line paths are resolved before launching workers. Interrupted or failed
runs are retrained from the beginning; they are not reported as successful
checkpoint resumes. A `.running` file prevents a duplicate process for the
same run. After an abrupt process kill, verify that no worker is active before
removing that run's stale `.running` file.

Select configurations with `--settings dsads_people pamap_people`. To use a
short training budget for a local execution check, create a separate training
JSON or call `train.py --epochs 1 --steps-per-epoch 2 --batch-size 8` with a
separate output root. Do not mix short-budget execution checks with formal
results.

## Outputs

Each run records the effective configuration, exact train/validation/target
indices, a split audit, fixed lag profiles, epoch history, the selected
checkpoint, target probabilities, and metrics. Source-training, validation,
and target stored-sample indices must be disjoint. The target set is not used
for profiling, gradient updates, or checkpoint selection.

`summarize.py` writes `target_summary.csv` and `setting_summary.csv`. Available
seeds are averaged within each target first; target means are then averaged
with equal weight. Values are percentages, and seed standard deviations use
the sample standard deviation when at least two seeds are available. Missing
targets are reported explicitly, never filled with zeros. A partial setting
mean is not a completed all-target result.

Macro-F1 uses the union of observed and predicted classes. BACC averages recall
over observed target classes. Macro-AUPRC averages one-vs-rest average precision
over all configured classes; an absent positive class contributes zero. AUROC
is reported as unavailable when a configured class has no positive or negative
examples. These conventions are implemented in `dacs/metrics.py`.

