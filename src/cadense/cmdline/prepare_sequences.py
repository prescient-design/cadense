#!/usr/bin/env python3
"""Build a Cadense sequence-only inference parquet (no PDB required).

Emits the minimal schema the MD datamodule needs for the sequence-only path:
  id (``md_``-prefixed), split="test", binder_chains (list[str]),
  chain_sequences (JSON dict chain_id -> sequence), target_chains=None.

Inputs (combine as needed):
  --sequences NAME:H=EVQ...,L=DIQ...   (repeatable)
  --csv PATH   CSV with a name/id column plus either a `chain_sequences` JSON
               column, or `heavy`/`light` columns (light optional -> VHH).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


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
    df = pd.read_csv(path)
    name_col = "name" if "name" in df.columns else "id"
    if name_col not in df.columns:
        raise ValueError("CSV needs a 'name' or 'id' column")

    rows: list[dict] = []
    for _, r in df.iterrows():
        if pd.isna(r[name_col]):
            raise ValueError("Missing input name")
        name = str(r[name_col])
        if "chain_sequences" in df.columns and pd.notna(r["chain_sequences"]):
            cs = r["chain_sequences"]
            chain_sequences = json.loads(cs) if isinstance(cs, str) else dict(cs)
        else:
            chain_sequences = {}
            if "heavy" in df.columns and pd.notna(r.get("heavy")):
                chain_sequences["H"] = str(r["heavy"]).strip().upper()
            if "light" in df.columns and pd.notna(r.get("light")):
                chain_sequences["L"] = str(r["light"]).strip().upper()
        if not chain_sequences:
            raise ValueError(f"no sequences for row {name!r}")
        rows.append(row_from_chain_sequences(name, chain_sequences))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-parquet", required=True)
    parser.add_argument("--sequences", action="append", default=[], help="NAME:H=SEQ,L=SEQ (repeatable)")
    parser.add_argument("--csv", default=None, help="CSV with name/id + chain_sequences|heavy|light")
    args = parser.parse_args()

    rows: list[dict] = []
    for spec in args.sequences:
        name, chain_sequences = parse_sequences_arg(spec)
        rows.append(row_from_chain_sequences(name, chain_sequences))
    if args.csv:
        rows.extend(rows_from_csv(Path(args.csv)))

    if not rows:
        parser.error("provide at least one --sequences entry or --csv")

    df = pd.DataFrame(rows)
    if df["id"].duplicated().any():
        dups = df["id"][df["id"].duplicated()].tolist()[:5]
        raise RuntimeError(f"duplicate ids, e.g. {dups}")

    out = Path(args.out_parquet)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"Wrote {out} ({len(df)} rows)")
    chains = df["binder_chains"].apply(lambda c: "".join(c))
    print("chains distribution:\n", chains.value_counts().to_string())


if __name__ == "__main__":
    main()
