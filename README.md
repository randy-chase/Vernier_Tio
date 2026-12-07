<div align="center">
  <img src="assets/Vernier-logo.png" alt="Vernier Logo" width="428"/>
  <br>
  <br>
</div>
<p align="center">
  <a href="LICENSE">
    <img alt="License" src="https://img.shields.io/badge/license-OlmoEarth-green">
  </a>
  <a href="https://arxiv.org/abs/2611.39922">
    <img alt="Paper" src="https://img.shields.io/badge/Vernier-arxiv-blue">
  </a>
  <a href="https://vernier.allen.ai">
    <img alt="Demo" src="https://img.shields.io/badge/Vernier-demo-orange">
  </a>
  <a href="https://huggingface.co/allenai/vernier">
    <img alt="Model Checkpoints" src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-yellow">
  </a>
  <a href="https://huggingface.co/datasets/allenai/vernier-training">
    <img alt="Training Data" src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Dataset-yellow">
  </a>
</p>

Learning to resolve subkilometer surface weather from observations.

Vernier corrects HRRR forecasts of 10 m wind, 2 m temperature and dew point to a 100 m grid over the HRRR domain (the
continental US and adjacent parts of Canada and Mexico), trained on weather-station observations. Vernier-Det gives one
field; Vernier-Prob gives an ensemble.

This repository trains and evaluates the models of the paper from one released dataset: Vernier-Det, Vernier-Prob, the
ablation rows and the trained baselines (U-Net, CorrDiff). Searchlight then forecasts a whole region with a trained
model.

## Install

```bash
uv sync            # or: pip install -e .
```

Linux with NVIDIA GPUs is the tested platform. On macOS 14 or older, `uv sync` needs GDAL first (`brew install gdal`), because
`rasterio` has no prebuilt package there.

`uv sync` uses Python 3.12 and fetches it when the machine has none. On Linux it installs the PyTorch CUDA 12.8 wheels.

## Settings

Three settings depend on your machine. Each can be given as an argument or as an environment variable; the argument
wins.

| Setting | Argument | Variable | Needed by |
|---|---|---|---|
| The training data (the folder `vernier-training_v1.1.zarr`) | `--data` | `VERNIER_RELEASE` | training, evaluation |
| Where run folders are written | `--out` | `VERNIER_RUNS` | training |
| Where the dataset is downloaded from | `--url` | `VERNIER_RELEASE_URL` | the download command |

Training stops at once, with a message, when the first two are missing: neither has a default.

Set the variables in one of these ways:

```bash
# 1. In the shell or the job script
export VERNIER_RELEASE=/data/vernier-training_v1.1.zarr
export VERNIER_RUNS=/scratch/vernier-runs

# 2. In a .env file in the directory you start training from (read by vernier.train and vernier.validate)
cp .env.example .env      # then edit it; .env is ignored by git
```

Optional variables:

| Variable | What it does |
|---|---|
| `WANDB_API_KEY` | Weights & Biases key, used only with `--wandb-project`. Running `wandb login` once does the same. Never pass the key as an argument. |
| `WANDB_ENTITY` | Your W&B team, when it is not your default. |
| `VERNIER_RUN_TS` | Replaces the timestamp in the run folder name, so that a restarted job resumes in the same folder (see [docs/running.md](docs/running.md)). |

The commands below assume `VERNIER_RELEASE` and `VERNIER_RUNS` are set.

## Data

Everything is read from one store, `vernier-training_v1.1.zarr` (about 525 GB), hosted on Hugging Face at
[allenai/vernier-training](https://huggingface.co/datasets/allenai/vernier-training): the samples the models were trained,
validated and tested on. Download it, or one dataset or split of it:

```bash
python -m vernier.data.release.download $VERNIER_RELEASE --url https://huggingface.co/datasets/allenai/vernier-training/resolve/main
```

The command checks every file against the store's manifest and reads a few samples back.
[docs/data.md](docs/data.md) covers partial downloads, checks and reading the store as a dataset;
[vernier/data/release/README.md](vernier/data/release/README.md) describes what the store holds and how it was made.

## Model weights

The released models are on Hugging Face at [allenai/vernier](https://huggingface.co/allenai/vernier). Download them with

```bash
hf download allenai/vernier --local-dir /models     # pip install huggingface_hub, for the hf command
```

They are trained on all stations in the HRRR domain (the `operational` dataset), one folder per checkpoint:
`final.pt` (the weights, the EMA weights and the run config) and `cfg.yaml` (the same config, readable). They load as
they are; no conversion is needed.

Vernier-Det is deterministic: it gives one forecast. Vernier-Prob is probabilistic: it gives an ensemble of
forecasts, and is fine-tuned from Vernier-Det.

There are two sets. They differ only in the spectral-loss threshold τ (`phys_head.spec_tau`), which limits fine-scale
wind detail: τ = 3.5 allows more detail and is the set used in our demo.

**τ = 2.5**

| Name | Model | Config |
|---|---|---|
| `vernier-det-ops` | Vernier-Det | `vernier_det_operational` |
| `vernier-prob-hrrr-ops` | Vernier-Prob, weather-conditioned noise injection | `vernier_prob_weather_operational` |
| `vernier-prob-global-ops` | Vernier-Prob, global noise injection | `vernier_prob_global_operational` |

**τ = 3.5**

| Name | Model | Config |
|---|---|---|
| `vernier-det-ops-tau35` | Vernier-Det | `vernier_det_operational phys_head.spec_tau=3.5` |
| `vernier-prob-hrrr-ops-tau35` | Vernier-Prob, weather-conditioned noise injection | `vernier_prob_weather_operational phys_head.spec_tau=3.5` |
| `vernier-prob-global-ops-tau35` | Vernier-Prob, global noise injection | `vernier_prob_global_operational phys_head.spec_tau=3.5` |

In each set, Vernier-Prob's 64-member ensemble is the two Vernier-Prob checkpoints together, 32 members each.

Check that downloaded checkpoints are complete and load:

```bash
python -m vernier.weights check /models          # SHA-256 of each final.pt, then a strict load of every tensor
```

Use a checkpoint folder wherever a run folder or checkpoint is expected: `vernier.validate`, `vernier.searchlight`
(give both Vernier-Prob folders for the full ensemble), or `init_weights=/models/vernier-det-ops/final.pt` to start
Vernier-Prob training. In Python:

```python
from vernier.weights import load

predictor = load("/models/vernier-det-ops", device="cuda")   # model, physics prior and config, EMA weights
```

## Train

```bash
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_det run_name=my_det
torchrun --standalone --nproc_per_node=8 -m vernier.train vernier_prob_weather run_name=my_prob \
    init_weights=$VERNIER_RUNS/<my_det run>/final.pt
```

| Config | Model |
|---|---|
| `vernier_det` | Vernier-Det with the spectral loss (`ablations/det_no_spectral` is the model without it) |
| `vernier_prob_weather`, `vernier_prob_global` | Vernier-Prob with weather-conditioned or global noise injection, started from a Vernier-Det run |
| `*_operational` | the same three models trained on all stations in the HRRR domain |
| `ablations/*`, `baselines/*` | one config per row of the ablation table and per trained baseline: [docs/ablations.md](docs/ablations.md) |

Any config value can be changed on the command line as `key=value`. Metrics are printed and written to the run folder.
To also log to Weights & Biases, add `--wandb-project <name>`.

[docs/running.md](docs/running.md) covers other GPU counts and sizes, resuming, preemption, shared memory and a Slurm
example.

## Evaluate

Score a checkpoint of a finished run on the validation set:

```bash
python -m vernier.validate $VERNIER_RUNS/<run> val.rescore=final.pt val.n_samples=50000
```

A checkpoint written by the code the paper was run with stores its config under older names. Convert it once, naming
the config it corresponds to; the weights are copied unchanged:

```bash
python -m vernier.convert_checkpoint old/final.pt $VERNIER_RUNS/vernier_det/final.pt vernier_det
```

The folder of the new file is then a run folder for `vernier.validate`, and the file is a valid `init_weights`.

## Forecast a region

Searchlight runs a trained model over a region of any size, one forward pass per forecast hour. It downloads the
HRRR forecast itself and reads terrain and embedding from the data release:

```bash
pip install 'vernier[hrrr]'      # once: the GRIB decoder for the HRRR download
python -m vernier.searchlight /models/vernier-prob-hrrr-ops /models/vernier-prob-global-ops --region region.geojson \
    --init 2025-01-07T00 --valid 2025-01-07T15 --members 32 --out /scratch/forecast
```

For an operational Vernier-Det run against the newest HRRR cycle:

```bash
python -m vernier.searchlight /models/vernier-det-ops \
    --lat 34.09 --lon -118.60 --size-km 40 \
    --latest --leads 1:18 --wait 5400 \
    --out /scratch/forecasts/{init} --skip-existing
```

[docs/searchlight.md](docs/searchlight.md) describes the inputs and outputs, ensembles of two checkpoints and
`--noise-key`, which keeps each member coherent across the lead times of a forecast.

## Tests

```bash
pytest
```

## License

The code, model weights and training data are released under the [OlmoEarth Artifact License](LICENSE).

## Citation

Vernier is currently under review. If you use the methodology, code, model weights or training data, please cite the preprint:

```bibtex
@article{shah2026vernier,
  title={Vernier: Learning to Resolve Subkilometer Surface Weather from Observations},
  author={Shah, Ando and Zhang, Yawen and Bastani, Favyen and Sablon, Hadrien and Wolters, Piper and Redmon, Joseph and Hess, Philipp and Arcomano, Troy and Chuang, John and Wang, Sherrie and others},
  journal={arXiv preprint arXiv:2611.39922},
  year={2026}
}

```
