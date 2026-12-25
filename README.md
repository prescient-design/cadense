# Cadense

<p align="center">
  <img src="docs/assets/cadense-overview.gif" width="500" alt="Cadense ensembles, H3 loop matches to crystal structures, flexibility, biophysical properties and docking results.">
</p>

Cadense samples all-atom antibody structures from sequence alone. You can generate an ensemble for a heavy-chain variable domain or a heavy–light pair without a template.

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

The default run gives you 20 structures of [pertuzumab](https://www.rcsb.org/structure/1S78) in a [75/25 mixture](#mixing-cadense-and-cadense-dist) of Cadense and Cadense-dist.

```sh
uv run --no-sync cadense_generate \
  --csv examples/pertuzumab.csv \
  --output ensemble --seed 42
```

The first run downloads and verifies the weights from Zenodo and fetches [ESM-2 650M and its tokenizer](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) from Hugging Face.

Open `ensemble/samples.csv` for the antibody ID, model and relative path to each PDB. Use a new or empty output directory for each run.

For 100 structures per antibody from Cadense alone, add `--model cadense --num-samples 100`. For Cadense-dist, use `--model cadense-dist`. If you run out of GPU memory, try `--batch-size 1` (default 5).

### Use your own sequences

Give each antibody a unique name and use standard one-letter amino acid codes.

- In a [CSV file](examples/pertuzumab.csv) (`--csv`), use one row per antibody with columns `name,heavy,light`. Leave `light` blank for a heavy chain alone.
- In a [FASTA file](examples/pertuzumab.fasta) (`--fasta`), use matching headers like `>pertuzumab:H` and `>pertuzumab:L` in either order. For a heavy chain alone, use `>name`.

### Count structures after QC

`--num-samples` counts every structure. For paired antibodies, switch to `--num-accepted` to count only structures that pass structural quality control (QC). Both options work with CSV and FASTA.

```sh
uv run --no-sync cadense_generate \
  --fasta examples/pertuzumab.fasta \
  --num-accepted 20 \
  --output ensemble-qc --seed 42
```

We needed **21 attempts for 20 passing structures** in this example. The chains were too far apart in one Cadense sample. Each model replaces its own rejected samples, so we still got 15 structures from Cadense and 5 from Cadense-dist.

The progress bar counts passing structures. Add `--verbose` (`-v`) for attempt and rejection counts, or `--no-verbose` to hide them. In `ensemble-qc/`, see `samples.csv` for the ensemble and `attempts.csv` for scores and rejection reasons.

Both models share a limit of five times the requested count per antibody (100 attempts here). Override it with `--max-attempts`. If any antibody falls short, the command exits with an error and saves the passing subset in `samples.partial.csv`.

<details>
<summary>What does QC check?</summary>

We use ANARCI with AHo numbering to locate CDR-H3. The [filters](src/cadense/structural_qc.py) check heavy–light separation and compactness, inter-residue clashes, CDR-H3 Ramachandran outliers and peptide-bond planarity.

</details>

## Mixing Cadense and Cadense-dist

In our benchmarks, Cadense gave us closer matches to the H3 loops in crystal structures. Cadense-dist better reproduced the per-residue flexibility profiles from molecular dynamics (MD) simulations.

Taking one structure in four from Cadense-dist raised the median correlation with MD from 0.647 to 0.747 compared with Cadense alone. The median minimum H3 backbone RMSD increased by 0.055 Å for the bound state and stayed the same for the unbound state.

<p align="center">
  <img src="docs/assets/cadense-75-25-tradeoff.png" width="640" alt="The purple diamond marks the 75/25 mixture. Left is closer to the bound H3 loop and up is better agreement with MD flexibility.">
</p>

| Median across systems | Cadense | 75/25 mixture | Cadense-dist |
| --- | ---: | ---: | ---: |
| Pearson correlation with MD per-residue Cα RMSF (22 systems) | 0.647 | 0.747 | 0.835 |
| Minimum unbound H3 backbone RMSD in Å (7 systems) | 1.131 | 1.131 | 1.472 |
| Minimum bound H3 backbone RMSD in Å (7 systems) | 1.174 | 1.229 | 2.117 |

We used these systems to choose the **75/25 mixture** (purple diamond). Other antibodies may favor a different ratio.

<details>
<summary>How we compared the mixtures</summary>

For each of five ratios, we drew 100 resamples from fixed pools of model outputs. Each resample contained 500 structures per antibody before QC. We discarded failures without replacement and took the median across systems, then across resamples. Whiskers span the middle 95% of resamples.

</details>

## Inference details

<details>
<summary>Sampling, chain IDs and output files</summary>

- In mixed runs (`--model mixed`), Cadense-dist gets one quarter of the total, rounded to the nearest integer with ties up. With `--seed 42`, Cadense uses 42 and Cadense-dist uses 43.
- For a quick installation check, use `--model cadense --num-samples 1 --steps 1`. Keep 200 steps for inference.
- For custom CSV chain IDs, supply `chain_sequences` as a JSON object keyed by single-character PDB chain IDs. FASTA also accepts `heavy:light` under a single `>name` header. Only the first word of a header counts.
- Each model writes PDBs to `structures/` and keeps QC failures in `rejected/`. Residue numbering starts at 1 per chain. See `run.json` for the seed, weight checksum, ESM revision, settings, device and software version.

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
