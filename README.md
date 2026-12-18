# Cadense

<p align="center">
  <img src="docs/assets/cadense-overview.gif" width="500" alt="Cadense animation showing antibody conformations, H3 loop matches to crystal structures, flexibility, biophysical properties and docking results.">
</p>

Cadense generates ensembles of all-atom antibody structures from a heavy-chain sequence or paired heavy- and light-chain sequences. No template structure is required.

[Preprint](https://doi.org/10.64898/2026.11.06.764889) · [Model weights](https://doi.org/10.5281/zenodo.25108010) · [Example input](examples/pertuzumab.csv)

The [Apache 2.0 license](LICENSE) covers the Cadense code. Both sets of model weights have separate terms under the [Genentech Academic Software License Agreement for Cadense](https://zenodo.org/records/25108010/files/LICENSE.pdf). Bundled third-party components retain their [upstream licenses](THIRD_PARTY_NOTICES.md).

## Install

Use Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The inference example requires a CUDA GPU.

```sh
git clone https://github.com/prescient-design/cadense.git
cd cadense
uv sync --locked --no-dev
```

## Generate a 75/25 ensemble

We recommend starting with **75% Cadense and 25% Cadense-dist**. In our benchmarks, adding Cadense-dist improved agreement with molecular dynamics simulations of antibody flexibility. The mix and Cadense alone gave similar coverage of bound and unbound H3 loop structures. [How we chose the split](#why-7525)

This example generates **20 structures** of [pertuzumab](https://www.rcsb.org/structure/1S78). Both runs use the same input sequences. Cadense (`stage3`) generates 15 structures and Cadense-dist generates 5. Each structure comes from a single model.

```sh
uv run --no-sync cadense_prepare_sequences \
  --csv examples/pertuzumab.csv --out-parquet inputs.parquet

uv run --no-sync cadense_generate --config-name=sequence_only \
  datamodule.index_path=inputs.parquet estimator=stage3 \
  num_generate_epochs=3 num_samples_per_batch=5 \
  seed=42 output_path=ensemble/cadense

uv run --no-sync cadense_generate --config-name=sequence_only \
  datamodule.index_path=inputs.parquet estimator=cadense-dist \
  num_generate_epochs=1 num_samples_per_batch=5 \
  seed=43 output_path=ensemble/cadense-dist
```

On first use, Cadense downloads each checkpoint from Zenodo, verifies its SHA-256 and caches it. It also downloads the [ESM-2 650M model and tokenizer](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) from Hugging Face once for both runs.

### Find and pool the structures

Treat the PDB files in `ensemble/cadense/structures/` and `ensemble/cadense-dist/structures/` as one ensemble per antibody. Each PDB is a separate conformation. Residue numbering starts at one in each chain.

To make a single index and check the counts, run this from the repository root. The CSV keeps the antibody ID, source model and path to each PDB.

```sh
uv run --no-sync python - <<'PY'
import pandas as pd

runs = []
for model in ("cadense", "cadense-dist"):
    samples = pd.read_parquet(f"ensemble/{model}/metrics/output_rank0.parquet")
    runs.append(samples[["id", "s3_path_generated"]].assign(model=model))

ensemble = pd.concat(runs, ignore_index=True).rename(columns={"s3_path_generated": "pdb"})
ensemble.to_csv("ensemble/samples.csv", index=False)
print(ensemble.groupby(["id", "model"]).size().unstack(fill_value=0))
PY
```

For `md_pertuzumab`, expect 15 Cadense rows and 5 Cadense-dist rows in `ensemble/samples.csv`. The split counts samples **before structural quality filtering**. The commands save all samples. Filtering can change both the total and the proportions.

### Adjust the run

Each model generates `num_generate_epochs × num_samples_per_batch` structures per antibody. With `num_samples_per_batch=5`, set `num_generate_epochs` in the two commands as follows.

| Structures per antibody | Cadense epochs | Cadense-dist epochs | Structures from each model |
| ---: | ---: | ---: | ---: |
| 20 | 3 | 1 | 15 + 5 |
| 100 | 15 | 5 | 75 + 25 |
| 500 | 75 | 25 | 375 + 125 |

- If GPU memory is limited, use `num_samples_per_batch=1` and set the epoch counts to 15 and 5 for the same 20-structure example.
- To use one model, run only its generation command. The `sequence_only` profile uses Cadense (`estimator=stage3`) if you omit `estimator`.
- For a quick installation check, use `num_generate_epochs=1 num_samples_per_batch=1 sampler.num_predictor_steps=1` in one run. Keep the default 200 steps for inference.
- Choose a fresh `output_path` for each run. Each `run.json` records the seed, checkpoint digest, ESM revision, configuration, device and software version. Change the seed to draw new samples.

## Use your own sequences

Copy [examples/pertuzumab.csv](examples/pertuzumab.csv) and replace its rows. Give each antibody a unique `name` and enter the variable-domain sequences in `heavy` and `light` using one-letter amino acid codes. Leave `light` empty for a single heavy chain. For custom chain IDs, use a `chain_sequences` column containing a JSON object keyed by single-character PDB chain IDs.

Replace `examples/pertuzumab.csv` in the preparation command with your CSV path, then run both models on the resulting `inputs.parquet`. Group the results by `id` when analyzing each ensemble. The `sequence_only` profile starts from full noise. Partial noising and template guidance require reference coordinates.

## Why 75/25?

Moving from Cadense alone to 75/25 increased the median correlation with molecular dynamics (MD) flexibility profiles from 0.647 to 0.747. The median minimum H3 backbone RMSD increased by 0.055 Å for the bound state and stayed the same for the unbound state.

<p align="center">
  <img src="docs/assets/cadense-75-25-tradeoff.png" width="640" alt="Five Cadense and Cadense-dist mixtures. The 75/25 mix improves agreement with MD flexibility profiles while keeping bound H3 RMSD close to Cadense alone.">
</p>

The purple diamond marks **75% Cadense and 25% Cadense-dist**. Points farther left have a closer match to the bound H3 loop (7 systems). Points higher up agree better with MD flexibility profiles (22 systems). Whiskers show the middle 95% of results across resamples.

| Metric | Cadense | 75/25 mix | Cadense-dist |
| --- | ---: | ---: | ---: |
| Pearson correlation with MD per-residue Cα RMSF (22 systems) | 0.647 | 0.747 | 0.835 |
| Minimum unbound H3 backbone RMSD in Å (7 systems) | 1.131 | 1.131 | 1.472 |
| Minimum bound H3 backbone RMSD in Å (7 systems) | 1.174 | 1.229 | 2.117 |

We compared five ratios using 100 resamples from fixed pools of model outputs. Each resample included 500 structures per antibody before quality filtering. We took the median across systems within each resample, then the median across resamples.

We chose 75/25 on these systems. The best ratio for a new antibody may differ. Estimating state populations, kinetics or binding affinities requires separate data and validation.

## Models and weights

Cadense uses the checkpoint from the final stage of the training curriculum (Stage-3). Cadense-dist uses its own fixed-sequence architecture. Both checkpoints are available in the [versioned Zenodo record](https://doi.org/10.5281/zenodo.25108010).

| Model setting | Weight file | SHA-256 |
| --- | --- | --- |
| `estimator=stage3` | `cadense.safetensors` | `5cff0504194405ecb1efd06584b15db15b11b252a78969789aa8409eca742dfc` |
| `estimator=cadense-dist` | `cadense_dist.safetensors` | `5e6642a149bc6578e6eebc9dd5951d0f4663369c110cfaf9ae6899a97a214c74` |

By default, Cadense stores verified checkpoints in `cadense_checkpoints/` under the Torch Hub cache. Set `CADENSE_CACHE_DIR` to choose another directory.

For manual downloads, add `estimator.checkpoint_path=weights/cadense.safetensors` to the Cadense command and `estimator.checkpoint_path=weights/cadense_dist.safetensors` to the Cadense-dist command. Alternatively, set `CADENSE_WEIGHTS` separately for each run. For offline use, also populate the Hugging Face cache with the pinned ESM-2 model and tokenizer.

To retrieve the same verified weights from another Zenodo version, set `CADENSE_ZENODO_RECORD` to its numeric record ID. You can also pass an HTTPS file URL as `estimator.checkpoint_path`.

## Development

```sh
uv sync --locked
uv run --no-sync pytest -q tests/cadense tests/test_checkpoints.py
```

The package includes the model, losses, training driver and two structure-test fixtures. To reproduce training or the paper benchmarks, supply the corresponding datasets and splits. Use the trusted-checkpoint configuration for historical Lightning checkpoints from a trusted training run. The public inference profiles load tensor-only weights.
