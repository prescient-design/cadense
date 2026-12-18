#!/usr/bin/env python3
"""Build a Cadense sequence-only inference parquet (no PDB required).

Emits the minimal schema the MD datamodule needs for the sequence-only path:
  id (``md_``-prefixed), split="test", binder_chains (list[str]),
  chain_sequences (JSON dict chain_id -> sequence), target_chains=None.

Inputs (combine as needed):
  --sequences NAME:H=EVQ...,L=DIQ...   (repeatable)
  --csv PATH   CSV with a name/id column plus either a `chain_sequences` JSON
               column, or `heavy`/`light` columns (light optional -> VHH).
  --fasta PATH FASTA with >NAME:H and >NAME:L records, or >NAME for a heavy chain.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import pandas as pd
from Bio.SeqIO.FastaIO import SimpleFastaParser


def safe_stem(alias: str) -> str:
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(alias))


def parse_sequences_arg(spec: str) -> tuple[str, dict[str, str]]:
    """Parse 'NAME:H=EVQ...,L=DIQ...' -> (name, {'H': 'EVQ...', 'L': 'DIQ...'})."""
    if ":" not in spec:
        raise ValueError(f"--sequences entry must be 'NAME:CHAIN=SEQ,...': {spec!r}")
    name, chains_spec = spec.split(":", 1)
    chain_sequences: dict[str, str] = {}
    for part in chains_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"chain spec must be 'CHAIN=SEQ': {part!r}")
        chain_id, seq = part.split("=", 1)
        chain_id = chain_id.strip()
        if chain_id in chain_sequences:
            raise ValueError(f"Duplicate chain {chain_id!r}")
        chain_sequences[chain_id] = seq.strip().upper()
    if not chain_sequences:
        raise ValueError(f"no chains parsed from {spec!r}")
    return name.strip(), chain_sequences


def row_from_chain_sequences(name: str, chain_sequences: dict[str, str]) -> dict:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Each input needs a name")
    if not isinstance(chain_sequences, dict) or not chain_sequences:
        raise ValueError(f"{name} needs a mapping of chain IDs to sequences")
    cleaned = {}
    for chain, seq in chain_sequences.items():
        if not isinstance(chain, str) or not re.fullmatch(r"[A-Za-z0-9]", chain):
            raise ValueError(f"{name} needs single-character PDB chain IDs")
        if not isinstance(seq, str) or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", seq.strip().upper()):
            raise ValueError(f"{name} chain {chain} must contain canonical amino acids")
        cleaned[chain] = seq.strip().upper()
    return {
        "id": f"md_{safe_stem(name)}",
        "split": "test",
        "binder_chains": list(cleaned),
        "target_chains": None,
        "chain_sequences": json.dumps(cleaned),
    }


def rows_from_csv(path: Path) -> list[dict]:
    # Preserve identifiers such as 001 and NA, including when every name is numeric.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    name_col = "name" if "name" in df.columns else "id"
    if name_col not in df.columns:
        raise ValueError("CSV needs a 'name' or 'id' column")

    rows: list[dict] = []
    for row in df.to_dict("records"):
        name = row[name_col].strip()
        if not name:
            raise ValueError("Missing input name")
        if row.get("chain_sequences", "").strip():
            chain_sequences = json.loads(row["chain_sequences"])
        else:
            if not row.get("heavy", "").strip():
                raise ValueError(f"Missing heavy chain for {name!r}")
            chain_sequences = {"H": row["heavy"]}
            if row.get("light", "").strip():
                chain_sequences["L"] = row["light"]
        rows.append(row_from_chain_sequences(name, chain_sequences))
    return rows


def rows_from_fasta(path: Path) -> list[dict]:
    """Pair explicit H/L records by ID, never by their position in the file."""
    antibodies: dict[str, dict[str, str]] = {}
    standalone = set()
    with path.open(encoding="utf-8-sig") as handle:
        first = next((line for line in handle if line.strip()), "")
        if not first.startswith(">"):
            raise ValueError("FASTA must start with a >NAME header")
        for title, sequence in SimpleFastaParser(itertools.chain([first], handle)):
            if not title.strip():
                raise ValueError("Missing FASTA identifier")
            identifier = title.split()[0]
            name, sep, tag = identifier.partition(":")
            if name in standalone or (not sep and name in antibodies):
                raise ValueError(f"Duplicate FASTA identifier {name!r}")
            if sep:
                tag = tag.upper()
                if tag not in {"H", "L"}:
                    raise ValueError(f"Use >NAME:H or >NAME:L for paired FASTA records, got {identifier!r}")
                chains = antibodies.setdefault(name, {})
                if tag in chains:
                    raise ValueError(f"Duplicate FASTA chain {name}:{tag}")
                chains[tag] = sequence
            else:
                standalone.add(name)
                heavy, paired, light = sequence.partition(":")
                antibodies[name] = {"H": heavy}
                if paired:
                    antibodies[name]["L"] = light

    rows = []
    for name, chains in antibodies.items():
        if "H" not in chains:
            raise ValueError(f"Missing heavy chain for {name!r}")
        ordered = {key: chains[key] for key in ("H", "L") if key in chains}
        rows.append(row_from_chain_sequences(name, ordered))
    return rows


def sequence_index(*, csv: Path | None = None, fasta: Path | None = None, sequences=()) -> pd.DataFrame:
    rows = [row_from_chain_sequences(*parse_sequences_arg(spec)) for spec in sequences]
    if csv is not None:
        rows.extend(rows_from_csv(csv))
    if fasta is not None:
        rows.extend(rows_from_fasta(fasta))
    if not rows:
        raise ValueError("No sequences found. Provide --csv, --fasta or --sequences.")
    df = pd.DataFrame(rows)
    duplicates = df.loc[df["id"].duplicated(), "id"]
    if not duplicates.empty:
        raise ValueError(f"Duplicate input IDs after filename normalization: {duplicates.tolist()[:5]}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-parquet", required=True)
    parser.add_argument("--sequences", action="append", default=[], help="NAME:H=SEQ,L=SEQ (repeatable)")
    parser.add_argument("--csv", type=Path, help="CSV with name/id + chain_sequences|heavy|light")
    parser.add_argument("--fasta", type=Path, help="FASTA with >NAME or paired >NAME:H and >NAME:L records")
    args = parser.parse_args()

    try:
        df = sequence_index(csv=args.csv, fasta=args.fasta, sequences=args.sequences)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    out = Path(args.out_parquet)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"Wrote {out} ({len(df)} rows)")
    chains = df["binder_chains"].apply(lambda c: "".join(c))
    print("chains distribution:\n", chains.value_counts().to_string())


if __name__ == "__main__":
    main()
