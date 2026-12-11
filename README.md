# Cadense

Cadense samples antibody conformations from a fixed amino acid sequence. Give it a heavy chain, or a heavy and light chain, to generate all-atom PDB files. The Stage-3 and Cadense-dist checkpoints have different architectures. Select the model that matches your downloaded weights. [Cadense preprint](https://doi.org/10.64898/2026.11.06.764889)

## Install

Use Python 3.12 on Linux. Clone Cadense and install the versions in its public PyPI lockfile.

```sh
git clone https://github.com/prescient-design/cadense.git
cd cadense
uv sync --locked --no-dev
```

The example uses one device. A CUDA GPU is recommended for the 200-step sampling configuration. The first run also downloads the frozen ESM-2 650M model and tokenizer. Subsequent runs can use the Hugging Face cache offline. [Pinned ESM-2 revision](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c)

## Generate an ensemble

Place `cadense.safetensors` (Stage-3), `cadense_dist.safetensors` (Cadense-dist), and the accompanying license in a local `weights/` directory. The loader verifies each file's SHA-256 and uses the matching architecture shipped with this package.

The example contains the heavy- and light-chain variable domains of pertuzumab. [PDB 1S78](https://www.rcsb.org/structure/1S78)

```sh
uv run --no-sync cadense_prepare_sequences --csv examples/pertuzumab.csv --out-parquet inputs.parquet
uv run --no-sync cadense_generate --config-name=sequence_only \
  datamodule.index_path=inputs.parquet estimator=stage3 \
  estimator.checkpoint_path=weights/cadense.safetensors \
  num_generate_epochs=2 seed=42 output_path=ensemble
```

This writes two generated PDBs per input under `ensemble/structures/`, an index under `ensemble/metrics/`, and the model digest, ESM revision, resolved configuration, seed, device and software version in `ensemble/run.json`. Use a fresh output directory for each run. Residues are numbered from one within each supplied chain.

For Cadense-dist, set `estimator=cadense-dist` and `estimator.checkpoint_path=weights/cadense_dist.safetensors`. For a short installation check, set `sampler.num_predictor_steps=1 num_generate_epochs=1`. Use the default 200 steps for the example ensemble. A one-step output checks execution and file integrity.

The CSV accepts `name,heavy,light`. Leave `light` empty for a single-chain input. An alternative `chain_sequences` column holds a JSON object keyed by one-character PDB chain IDs. Use canonical one-letter amino acid codes. The sequence-only profile starts reverse diffusion from full noise. Partial noising and template guidance require measured or predicted reference coordinates.

## Models and weights

| Configuration | Checkpoint | SHA-256 |
| --- | --- | --- |
| `stage3` | Final stage of the Cadense training curriculum | `5cff0504194405ecb1efd06584b15db15b11b252a78969789aa8409eca742dfc` |
| `cadense-dist` | Cadense-dist with its fixed-sequence compatibility architecture | `5e6642a149bc6578e6eebc9dd5951d0f4663369c110cfaf9ae6899a97a214c74` |

To use a versioned Zenodo deposit, set `CADENSE_ZENODO_RECORD` to the numeric record ID that contains these files and omit `estimator.checkpoint_path`. The downloader also supports the earlier filenames `stage3.safetensors` and `cadense-dist.safetensors`. You can also supply an HTTPS file URL or set `CADENSE_WEIGHTS` to a local file. Downloads are verified before they enter `CADENSE_CACHE_DIR`, which defaults to the Cadense checkpoint directory in the Torch Hub cache. Consult the noncommercial license file accompanying the weights for their terms.

Cadense generates samples from a learned distribution. Estimating kinetics, binding affinities or state populations requires separate data and validation. The example contains only the antibody sequences. The source package includes the two structure-test fixtures and the example sequences. Reproducing the training and paper benchmarks also requires the corresponding datasets and splits.

## Development

```sh
uv sync --locked
uv run --no-sync pytest -q tests/cadense tests/test_checkpoints.py
```

The package also includes the model, losses and training driver. Historical Lightning training checkpoints can be loaded with the trusted-checkpoint configuration. Only use that configuration with checkpoints from a trusted training run. The public inference profiles load tensor-only weights. See the source notices for third-party components. [Third-party notices](THIRD_PARTY_NOTICES.md)
