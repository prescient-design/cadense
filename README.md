# Cadense

<p align="center">
  <img src="docs/assets/cadense-overview.gif" width="500" alt="Cadense animation showing antibody conformations, H3 loop matches to crystal structures, flexibility, biophysical properties and docking results.">
</p>

Cadense generates ensembles of all-atom antibody structures from a heavy-chain sequence or paired heavy- and light-chain sequences. No template structure is required.

[Preprint](https://doi.org/10.64898/2026.11.06.764889) · [Model weights](https://doi.org/10.5281/zenodo.25108010) · [CSV example](examples/pertuzumab.csv) · [FASTA example](examples/pertuzumab.fasta)

The [Apache 2.0 license](LICENSE) covers the Cadense code. Both sets of model weights have separate terms under the [Genentech Academic Software License Agreement for Cadense](https://zenodo.org/records/25108010/files/LICENSE.pdf). Bundled third-party components retain their [upstream licenses](THIRD_PARTY_NOTICES.md).

## Install

Use Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The inference example requires a CUDA GPU.

```sh
git clone https://github.com/prescient-design/cadense.git
cd cadense
uv sync --locked --no-dev
```

## Generate an ensemble

Run either command to generate **20 structures** of [pertuzumab](https://www.rcsb.org/structure/1S78) from the same heavy- and light-chain sequences.

**CSV**

```sh
uv run --no-sync cadense_generate \
  --csv examples/pertuzumab.csv \
  --output ensemble --seed 42
```

**FASTA**

```sh
uv run --no-sync cadense_generate \
  --fasta examples/pertuzumab.fasta \
  --output ensemble-fasta --seed 42
```

The default [75/25 mixture](#mixing-cadense-and-cadense-dist) gives you **15 structures from Cadense and 5 from Cadense-dist** per antibody. Each model generates complete structures independently.

The first run downloads the checkpoints from Zenodo, verifies their SHA-256 hashes and caches them. Both models share the [ESM-2 650M model and tokenizer](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) from Hugging Face.

### Use your own sequences

Replace the example path after `--csv` or `--fasta` with your file. Use canonical one-letter amino acid codes and a unique name for each antibody.

- **[CSV](examples/pertuzumab.csv)** uses one row per antibody with columns `name,heavy,light`. Leave `light` empty for a heavy chain alone. For custom chain IDs, supply a `chain_sequences` column containing a JSON object keyed by single-character PDB chain IDs.
- **[FASTA](examples/pertuzumab.fasta)** uses matching headers such as `>pertuzumab:H` and `>pertuzumab:L` for a pair. Cadense matches chains by name, even if the records are out of order. A single `>name` record can contain a heavy chain alone or a heavy and light sequence separated by `:`. The first word of each header is the identifier.

### Choose the model and ensemble size

`--num-samples` sets the total **per antibody**. The default `--model mixed` runs both models. Select `--model cadense` or `--model cadense-dist` to run just one. This example generates 100 structures from Cadense alone.

```sh
uv run --no-sync cadense_generate \
  --csv examples/pertuzumab.csv \
  --model cadense --num-samples 100 \
  --output cadense-only
```

| Mixed ensemble size | Cadense | Cadense-dist |
| ---: | ---: | ---: |
| 20 | 15 | 5 |
| 100 | 75 | 25 |
| 500 | 375 | 125 |

Use a multiple of four for an exact 75/25 mixture. Otherwise, Cadense-dist gets the nearest whole number to one quarter of the total, rounding ties up. By default, Cadense counts every generated structure.

- Use `--batch-size 1` if GPU memory is limited. The default is 5 samples per batch.
- Set `--seed` to repeat a run. The mixed example uses seed 42 for Cadense and 43 for Cadense-dist.
- For a quick installation check, use `--model cadense --num-samples 1 --steps 1`. Keep the default 200 diffusion steps for inference.

### Request an ensemble that passes structural QC

For paired heavy and light chains, use `--num-accepted` in place of `--num-samples`. This example generates **15 passing structures from Cadense and 5 from Cadense-dist**. Each model replaces its own rejected structures. The progress bar counts only passing structures.

```sh
uv run --no-sync cadense_generate \
  --csv examples/pertuzumab.csv \
  --num-accepted 20 --output ensemble-qc --seed 42
```

The same option works with paired FASTA records and single-model runs. ANARCI identifies the variable domains and maps CDR-H3 using AHo numbering. Cadense checks heavy–light chain proximity and compactness, inter-residue clashes, CDR-H3 Ramachandran outliers and peptide-bond planarity. For a heavy chain alone, use `--num-samples`.

Open `ensemble-qc/samples.csv` for the passing ensemble. Add `--verbose` (`-v`) to see model setup, total attempts and rejections in the terminal. Omit it or use `--no-verbose` for the default display. Either way, `ensemble-qc/attempts.csv` records every draw, its scores and any rejection reasons locally. Each model keeps rejected PDBs in its `rejected/` directory.

The default limit is five times the requested count per antibody, shared across models. Set `--max-attempts` to change it. If any antibody falls short, the command exits with an error and writes the passing subset to `samples.partial.csv`. The benchmark below used fixed numbers of attempts without replacing rejected structures.

### Find the results

Choose a new or empty output directory for each run. For the CSV example, open `ensemble/samples.csv` to find every structure. Each row gives the antibody ID, PDB path relative to `ensemble/`, and model. Group by `id` to analyze one antibody at a time.

The PDBs are in `ensemble/cadense/structures/` and `ensemble/cadense-dist/structures/`. Residue numbering starts at one in each chain. Each model's `run.json` records its seed, checkpoint digest, ESM revision, configuration, device and software version.

## Mixing Cadense and Cadense-dist

With the 75/25 mixture, the median correlation with molecular dynamics (MD) flexibility profiles rose from 0.647 for Cadense alone to 0.747. The median minimum H3 backbone RMSD increased by 0.055 Å for the bound state and stayed the same for the unbound state.

<p align="center">
  <img src="docs/assets/cadense-75-25-tradeoff.png" width="640" alt="Five Cadense and Cadense-dist mixtures. The 75/25 mixture improves agreement with MD flexibility profiles while keeping bound H3 RMSD close to Cadense alone.">
</p>

The purple diamond marks **75% Cadense and 25% Cadense-dist**. Points farther left have a closer match to the bound H3 loop (7 systems). Points higher up agree better with MD flexibility profiles (22 systems). Whiskers show the middle 95% of results across resamples.

| Metric | Cadense | 75/25 mixture | Cadense-dist |
| --- | ---: | ---: | ---: |
| Pearson correlation with MD per-residue Cα RMSF (22 systems) | 0.647 | 0.747 | 0.835 |
| Minimum unbound H3 backbone RMSD in Å (7 systems) | 1.131 | 1.131 | 1.472 |
| Minimum bound H3 backbone RMSD in Å (7 systems) | 1.174 | 1.229 | 2.117 |

We compared five ratios using 100 resamples from fixed pools of model outputs. Each resample included 500 structures per antibody before quality filtering. We took the median across systems within each resample, then the median across resamples.

We chose the 75/25 mixture based on these systems. The best ratio for a new antibody may differ.

## Models and weights

Cadense uses the checkpoint from the final stage of the training curriculum. Cadense-dist uses its own fixed-sequence architecture. Both checkpoints are available in the [versioned Zenodo record](https://doi.org/10.5281/zenodo.25108010).

| Model setting | Weight file | SHA-256 |
| --- | --- | --- |
| `--model cadense` | `cadense.safetensors` | `5cff0504194405ecb1efd06584b15db15b11b252a78969789aa8409eca742dfc` |
| `--model cadense-dist` | `cadense_dist.safetensors` | `5e6642a149bc6578e6eebc9dd5951d0f4663369c110cfaf9ae6899a97a214c74` |

By default, Cadense stores verified checkpoints in `cadense_checkpoints/` under the Torch Hub cache. Set `CADENSE_CACHE_DIR` to choose another directory.

For manual downloads, place the files in a directory using the names above and pass `--weights-dir weights/`. A single-model run needs only its own file. For offline use, also populate the Hugging Face cache with the pinned ESM-2 model and tokenizer. Set `CADENSE_ZENODO_RECORD` to a numeric Zenodo version ID to retrieve the same verified weights from a different record.

### Advanced inference

Existing Parquet workflows can still use `cadense_prepare_sequences` and `cadense_generate --config-name=sequence_only datamodule.index_path=inputs.parquet`. This profile runs one model at a time, defaults to `estimator=cadense` and also accepts `estimator=cadense-dist`. To select a local file or HTTPS URL, use `estimator.checkpoint_path` or set `CADENSE_WEIGHTS` for a single model. Sequence-only inference starts from full noise. Partial noising and template guidance require reference coordinates.

## Development

```sh
uv sync --locked
uv run --no-sync pytest -q tests/cadense tests/test_checkpoints.py
```

The package includes the model, losses, training driver and two structure-test fixtures. To reproduce training or the paper benchmarks, supply the corresponding datasets and splits. Use the trusted-checkpoint configuration for historical Lightning checkpoints from a trusted training run. The public inference profiles load tensor-only weights.
