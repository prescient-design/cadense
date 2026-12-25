"""Generate antibody ensembles directly from sequence files."""

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

import hydra
import pandas as pd
from lightning.pytorch.utilities import rank_zero_only
from tqdm.auto import tqdm

from cadense.estimator._checkpoints import WEIGHT_FILENAMES
from cadense.structural_qc import number_antibodies, rama_reference

from ._acceptance import Acceptance
from .generate import generate
from .generate import main as hydra_main
from .prepare_sequences import sequence_index

_DEFAULT_NUM_ACCEPTED = 20


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cadense_generate",
        description=__doc__,
        epilog="For advanced Hydra options, use cadense_generate --config-name=sequence_only --help.",
        allow_abbrev=False,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="CSV with name,heavy,light columns")
    source.add_argument("--fasta", type=Path, help="FASTA with matching >NAME:H and >NAME:L records")
    parser.add_argument(
        "--output", type=Path, default=Path("cadense-output"), help="Fresh output directory (cadense-output)"
    )
    parser.add_argument(
        "--model",
        choices=["mixed", *WEIGHT_FILENAMES],
        default="mixed",
        help="Default: 75%% Cadense and 25%% Cadense-dist, rounded to whole structures",
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--num-accepted",
        type=_positive,
        help=f"Structures per antibody that pass structural QC (default {_DEFAULT_NUM_ACCEPTED})",
    )
    size.add_argument("--num-samples", type=_positive, help="Skip QC and generate this many structures per antibody")
    parser.add_argument(
        "--max-attempts", type=_positive, help="Total draws per antibody across models (default 5 times --num-accepted)"
    )
    parser.add_argument("--batch-size", type=_positive, default=5, help="Maximum samples per forward pass (5)")
    parser.add_argument("--seed", type=int, help="Starting seed for reproducibility (random if omitted)")
    parser.add_argument("--steps", type=_positive, help="Diffusion steps per structure (200)")
    parser.add_argument(
        "-v",
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show model setup and QC attempt and rejection counts",
    )
    parser.add_argument(
        "--weights-dir", type=Path, help="Directory of local Zenodo files instead of automatic downloads"
    )
    return parser


def _allocation(model: str, total: int) -> dict[str, int]:
    if model != "mixed":
        return {model: total}
    dist = (total + 2) // 4  # Round one quarter to the nearest integer, with ties up.
    counts = {"cadense": total - dist, "cadense-dist": dist}
    return {name: count for name, count in counts.items() if count}


def _run(args: argparse.Namespace, inputs: pd.DataFrame, counts: dict[str, int], acceptance: Acceptance | None) -> None:
    # Preserve the exact validated input and let both models read it through the
    # existing sequence-only datamodule. No user-managed preprocessing step.
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    index = output / "inputs.parquet"
    with index.open("xb") as handle:
        inputs.to_parquet(handle, index=False)

    seed = args.seed if args.seed is not None else secrets.randbits(32)
    runs = []
    with (
        hydra.initialize_config_module(config_module="cadense.hydra_config", version_base=None),
        tqdm(
            total=len(inputs) * sum(counts.values()),
            unit="structure",
            desc="Generating",
            disable=rank_zero_only.rank != 0,
            delay=0.1,
        ) as progress,
    ):
        for offset, (model, count) in enumerate(counts.items()):
            cfg = hydra.compose(config_name="sequence_only", overrides=[f"estimator={model}"])
            cfg.datamodule.index_path = str(index)
            cfg.output_path = str(output / model)
            cfg.seed = (seed + offset) % 2**32
            cfg.verbose = args.verbose
            cfg.num_samples = count if acceptance is None else None
            cfg.num_samples_per_batch = min(args.batch_size, count)
            if args.steps is not None:
                cfg.sampler.num_predictor_steps = args.steps
            if args.weights_dir is not None:
                cfg.estimator.checkpoint_path = str(args.weights_dir / WEIGHT_FILENAMES[model])
            if args.verbose:
                target = f"Targeting {count} passing" if acceptance is not None else f"Generating {count}"
                print(f"{target} structures per antibody with {model} (seed {cfg.seed})", flush=True)
            if acceptance is None:
                samples = generate(cfg, structure_progress=progress)
                if samples["id"].value_counts().to_dict() != dict.fromkeys(inputs["id"], count):
                    raise RuntimeError(f"Unexpected sample counts for {model}")
            else:
                samples = generate(cfg, structure_progress=progress, acceptance=acceptance)
                samples = samples.loc[samples["accepted"]]
            runs.append(samples[["id", "s3_path_generated"]].assign(model=model))

    ensemble = pd.concat(runs, ignore_index=True).rename(columns={"s3_path_generated": "pdb"})
    ensemble["pdb"] = [str(Path(path).relative_to(output)) for path in ensemble["pdb"]]
    if not ensemble["pdb"].is_unique or not all((output / path).is_file() for path in ensemble["pdb"]):
        raise RuntimeError("Missing or duplicate structure paths in the ensemble")
    if acceptance is not None:
        if args.verbose:
            print(f"QC accepted {len(ensemble)} of {acceptance.total} attempts. Rejected {acceptance.rejected}.")
        if shortfalls := acceptance.shortfalls(include_attempts=args.verbose):
            ensemble.to_csv(output / "samples.partial.csv", index=False)
            raise SystemExit(
                f"Attempt limit reached for {', '.join(shortfalls)}. "
                f"See {output / 'samples.partial.csv'} and {output / 'attempts.csv'}."
            )
    ensemble.to_csv(output / "samples.csv", index=False)
    structures = "structure" if len(ensemble) == 1 else "structures"
    inputs_label = "input" if len(inputs) == 1 else "inputs"
    print(f"Wrote {len(ensemble)} {structures} for {len(inputs)} {inputs_label}. See {output / 'samples.csv'}")


def main() -> None:
    argv = sys.argv[1:]
    # Leave Hydra's own options and key=value overrides intact for existing scripts.
    if (
        argv
        and argv not in (["-h"], ["--help"])
        and not any(arg.split("=", 1)[0] in {"--csv", "--fasta"} for arg in argv)
    ):
        hydra_main()
        return

    parser = _parser()
    args = parser.parse_args(argv)
    if args.num_accepted is None and args.num_samples is None:
        args.num_accepted = _DEFAULT_NUM_ACCEPTED
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.max_attempts is not None:
        if args.num_samples is not None:
            parser.error("--max-attempts cannot be used with --num-samples")
        if args.max_attempts < args.num_accepted:
            parser.error(f"--max-attempts must be at least {args.num_accepted} to reach the requested QC target")
    counts = _allocation(args.model, args.num_accepted or args.num_samples)
    if args.weights_dir is not None:
        for model in counts:
            path = args.weights_dir / WEIGHT_FILENAMES[model]
            if not path.is_file():
                parser.error(f"Missing weights file: {path}")
    elif len(counts) > 1 and os.getenv("CADENSE_WEIGHTS") is not None:
        parser.error("CADENSE_WEIGHTS selects one file. Unset it for automatic downloads or use --weights-dir.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose a new or empty output directory: {args.output}")
    acceptance = None
    try:
        inputs = sequence_index(csv=args.csv, fasta=args.fasta)
        if args.num_accepted is not None:
            pairs = {row.id: json.loads(row.chain_sequences) for row in inputs.itertuples()}
            antibodies = number_antibodies(pairs)
            rama_reference()
            acceptance = Acceptance(antibodies, counts, args.max_attempts or 5 * args.num_accepted, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    _run(args, inputs, counts, acceptance)


if __name__ == "__main__":
    main()
