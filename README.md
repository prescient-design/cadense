# Cadense

<p align="center">
  <img src="docs/assets/cadense-overview.gif" width="500" alt="Cadense ensembles, H3 loop matches to crystal structures, flexibility, biophysical properties and docking results.">
</p>

Cadense is a diffusion model for generating all-atom conformational ensembles of antibodies from sequence.

[Preprint](https://doi.org/10.64898/2026.11.06.764889) · [Model weights](https://doi.org/10.5281/zenodo.25108010) · [Example CSV](examples/pertuzumab.csv) · [Example FASTA](examples/pertuzumab.fasta)

[Apache 2.0](LICENSE) applies to the code. The weights have a separate [Genentech Academic Software License Agreement for Cadense](https://zenodo.org/records/25108010/files/LICENSE.pdf). See [third-party notices](THIRD_PARTY_NOTICES.md) for other licenses.

## Install

You’ll need Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and a CUDA GPU for inference.

```sh
git clone https://github.com/prescient-design/cadense.git
cd cadense
uv sync --locked --no-dev
```

## Generate an ensemble

By default, Cadense samples until 20 structures per antibody pass structural quality control (QC). This [pertuzumab](https://www.rcsb.org/structure/1S78) example uses the [75/25 mixture](#mixing-cadense-and-cadense-dist) of Cadense and Cadense-dist.

```sh
uv run --no-sync cadense_generate \
  --csv examples/pertuzumab.csv \
  --output ensemble --seed 42
```

The first run downloads and verifies the weights from Zenodo and fetches [ESM-2 650M and its tokenizer](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) from Hugging Face.

Open `ensemble/samples.csv` for the antibody ID, model and relative path to each PDB. Use a new or empty output directory for each run.

For 100 passing structures per antibody from Cadense alone, add `--model cadense --num-accepted 100`. For Cadense-dist, use `--model cadense-dist`. If you run out of GPU memory, try `--batch-size 1` (default 5).

### Use your own sequences

Give each antibody a unique name and supply its heavy- and light-chain variable domains in standard one-letter amino acid codes.

- In a [CSV file](examples/pertuzumab.csv) (`--csv`), use one row per antibody with columns `name,heavy,light`.
- In a [FASTA file](examples/pertuzumab.fasta) (`--fasta`), use matching headers like `>pertuzumab:H` and `>pertuzumab:L` in either order.

### Structural quality control

Use `--num-accepted` to set the target per antibody. This FASTA example requests the same 20 passing structures as the CSV example above.

```sh
uv run --no-sync cadense_generate \
  --fasta examples/pertuzumab.fasta \
  --num-accepted 20 \
  --output ensemble-qc --seed 42
```

We needed **21 attempts for 20 passing structures** in this example. The chains were too far apart in one Cadense sample. Each model replaces its own rejected samples, so we still got 15 structures from Cadense and 5 from Cadense-dist.

The progress bar counts passing structures. Add `--verbose` (`-v`) for attempt and rejection counts, or `--no-verbose` to hide them. In `ensemble-qc/`, see `samples.csv` for the ensemble and `attempts.csv` for scores and rejection reasons.

Both models share a limit of five times the requested count per antibody (100 attempts here). Override it with `--max-attempts`. If any antibody falls short, the command exits with an error and saves the passing subset in `samples.partial.csv`.

For a fixed number of unfiltered structures per antibody, use `--num-samples N`. This skips QC for the entire input file.

<details>
<summary>What does QC check?</summary>

We use ANARCI with AHo numbering to locate CDR-H3. The [filters](src/cadense/structural_qc.py) check heavy–light separation and compactness, inter-residue clashes, CDR-H3 Ramachandran outliers and peptide-bond planarity.

</details>

## Mixing Cadense and Cadense-dist

Across seven systems, Cadense gave us closer matches to the H3 loops in crystal structures. In a separate comparison across 22 systems, Cadense-dist better reproduced the flexibility profiles from molecular dynamics (MD) simulations.

Taking one structure in four from Cadense-dist raised the median correlation with MD from 0.647 to 0.747 compared with Cadense alone. The median minimum H3 backbone RMSD increased by 0.055 Å for the bound state and stayed the same for the unbound state.

<p align="center">
  <img src="docs/assets/cadense-75-25-tradeoff.png" width="640" alt="The purple diamond marks the 75/25 mixture. Left is closer to the bound H3 loop and up is better agreement with MD flexibility.">
</p>

| Ensemble | MD *r* | Unbound H3 (Å) | Bound H3 (Å) |
| --- | ---: | ---: | ---: |
| Cadense | 0.647 | 1.131 | 1.174 |
| 75/25 | 0.747 | 1.131 | 1.229 |
| Cadense-dist | 0.835 | 1.472 | 2.117 |

We used these benchmarks to choose the **75/25 mixture** (purple diamond). The best ratio for a new antibody may differ.

<details>
<summary>How we compared the mixtures</summary>

MD *r* is the Pearson correlation between predicted and simulated per-residue Cα RMSF profiles. For H3, we measured the minimum backbone RMSD to each unbound and bound reference.

We tested five ratios. For each, we drew 100 resamples of 500 structures per antibody from fixed pools, then applied QC without replacing failures. The table reports medians across systems, then across resamples. Whiskers span the middle 95% of resamples.

</details>

## Inference details

<details>
<summary>Sampling, chain IDs and output files</summary>

- In mixed runs (`--model mixed`), Cadense-dist gets one quarter of the total, rounded to the nearest integer with ties up. With `--seed 42`, Cadense uses 42 and Cadense-dist uses 43.
- For a quick installation check, use `--model cadense --num-samples 1 --steps 1`. Keep 200 steps for inference.
- For custom CSV chain IDs, supply `chain_sequences` as a JSON object keyed by single-character PDB chain IDs. FASTA also accepts `heavy:light` under a single `>name` header. Only the first word of a header counts.
- Each model writes PDBs to `structures/` and keeps QC failures in `rejected/`. Residue numbering starts at 1 per chain. See `run.json` for the seed, weight checksum, ESM revision, settings, device and software version.

**Single heavy chains.** The model was primarily trained with full Fvs, so performance on single chains is not guaranteed. The QC filters require both chains. To try a heavy chain alone, use `--num-samples N` and leave `light` blank in CSV or use a single `>name` record in FASTA.

</details>

<details>
<summary>Models, weights and offline use</summary>

Cadense uses the final checkpoint from our training curriculum. Cadense-dist has its own fixed-sequence architecture.

For manual downloads, put `cadense.safetensors` and `cadense_dist.safetensors` from [Zenodo](https://doi.org/10.5281/zenodo.25108010) in `weights/` and pass `--weights-dir weights/`. Each model needs only its own file. Cadense verifies [SHA-256 checksums](src/cadense/estimator/_checkpoints.py) for local files and downloads.

The default cache is `cadense_checkpoints/` under Torch Hub. Set `CADENSE_CACHE_DIR` to change it or `CADENSE_ZENODO_RECORD` to use another numeric record ID with the same weights. For offline use, cache ESM-2 and its tokenizer too.

</details>

<details>
<summary>Parquet and Hydra</summary>

```sh
uv run --no-sync cadense_prepare_sequences \
  --fasta examples/pertuzumab.fasta \
  --out-parquet inputs.parquet
uv run --no-sync cadense_generate \
  --config-name=sequence_only \
  datamodule.index_path=inputs.parquet
```

This profile runs one model at a time. Use `estimator=cadense` (default) or `estimator=cadense-dist`. Set `estimator.checkpoint_path` or `CADENSE_WEIGHTS` to a local file or HTTPS URL. Sequence-only inference starts from full noise. Partial noising and template guidance require reference coordinates.

</details>

## Development

```sh
uv sync --locked
uv run --no-sync pytest -q \
  tests/cadense tests/test_checkpoints.py
```

We include the models, losses, training driver and two test structures. To reproduce training or the benchmarks, supply the datasets and splits. Public inference loads tensor-only weights. Use the trusted-checkpoint configuration only for Lightning checkpoints from trusted sources.
