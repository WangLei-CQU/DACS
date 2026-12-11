# DACS

**D**iscriminative **A**uto**C**orrelation **S**tructures (DACS), a cross-domain representation learning framework grounded in autocorrelation structures with explicit lag semantics.

## Environment

We recommend Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate`.

For GPU execution, install a CUDA-enabled PyTorch version compatible with your system.

## Data

Download the processed arrays from the repository Releases and extract them under `data/`. 
Please refer to the [HAROOD repository](https://github.com/AIFrontierLab/HAROOD) for dataset access and preparation.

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


## Training

Train a single target:

```bash
python -B train.py --setting dsads_people --target 0 --seed 0 --device cuda:0 --lambda-s 0.3 --lambda-r 0.3
```

To evaluate all configurations with three random seeds:

```bash
python -B run_experiments.py --device cuda:0 --seeds 0 1 2 --dry-run
python -B run_experiments.py --device cuda:0 --seeds 0 1 2
```

## Evaluation

Evaluate a trained checkpoint:

```bash
python -B evaluate.py --checkpoint results/dsads_people/target_0/seed_0/best_model.pt --setting dsads_people --target 0 --seed 0 --device cuda:0 --output evaluation.json
```

## Results

Aggregate experimental results:

```bash
python -B summarize.py
```

## Supplementary Material

The supplementary appendix is provided [Supplementary Appendix](Appendix.pdf).

## License

This project is released under the [MIT License](LICENSE).

