"""Per-antibody and per-model quotas for sequence-only inference."""

import csv
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

from cadense.structural_qc import POLICY, Antibody, InvalidStructure, Scores, score_structure


class Acceptance:
    def __init__(self, antibodies: dict[str, Antibody], targets: dict[str, int], max_attempts: int, output: Path):
        self.antibodies = antibodies
        self.targets = targets
        self.max_attempts = max_attempts
        self.output = output
        self.attempts = Counter()
        self.passed = Counter()
        self.total = 0
        self.rejected = 0

        # The first model can spend the extra budget, but cannot consume the
        # second model's minimum allocation. Unused retries carry forward.
        limit = max_attempts - sum(targets.values())
        self.limits = {}
        for model, target in targets.items():
            limit += target
            self.limits[model] = limit

    def settings(self, model: str) -> dict:
        return {
            "policy": POLICY,
            "num_accepted": self.targets[model],
            "targets_per_input": self.targets,
            "max_attempts_per_input": self.max_attempts,
        }

    def batches(self, dataloader, model: str, batch_size: int):
        """Keep the estimator loaded and resample only the missing structures."""
        for idx, batch in enumerate(dataloader):
            if len(batch.annotations) != 1:
                raise ValueError("Accepted sampling requires one antibody per input batch")
            name = batch.annotations[0]["id"]
            while True:
                missing = self.targets[model] - self.passed[name, model]
                budget = self.limits[model] - self.attempts[name]
                copies = min(batch_size, missing, budget)
                if copies <= 0:
                    break
                yield idx, batch, copies

    def record_batch(self, model: str, name: str, rows: list[dict]) -> int:
        """Score newly saved structures. Keep all attempts, including rejected PDBs."""
        antibody = self.antibodies[name]
        accepted = 0
        with (self.output / "attempts.csv").open("a", newline="") as handle:
            columns = [
                "id",
                "model",
                "attempt",
                "pdb",
                "accepted",
                "reasons",
                "heavy_chain",
                "light_chain",
                "h3_start",
                "h3_end",
                *[f.name for f in fields(Scores)],
            ]
            writer = csv.DictWriter(handle, fieldnames=columns)
            if self.total == 0:
                writer.writeheader()
            for row in rows:
                if row["id"] != name:
                    raise RuntimeError("Saved structure does not match the sampled antibody")
                path = Path(row["s3_path_generated"])
                try:
                    scores = score_structure(path, antibody)
                    values = asdict(scores)
                    failures = scores.failures()
                except InvalidStructure as error:
                    values = {}
                    failures = [f"invalid_structure: {error}"]
                if failures:
                    rejected = path.parent.parent / "rejected" / path.name
                    rejected.parent.mkdir(exist_ok=True)
                    path = path.rename(rejected)
                    row["s3_path_generated"] = str(path)
                    self.rejected += 1
                else:
                    self.passed[name, model] += 1
                    accepted += 1

                self.attempts[name] += 1
                self.total += 1
                row.update(accepted=not failures, reasons="; ".join(failures), attempt=self.attempts[name])
                writer.writerow(
                    {
                        "id": name,
                        "model": model,
                        "attempt": row["attempt"],
                        "pdb": path.relative_to(self.output),
                        "accepted": row["accepted"],
                        "reasons": row["reasons"],
                        "heavy_chain": antibody.heavy,
                        "light_chain": antibody.light,
                        "h3_start": antibody.h3.start + 1,
                        "h3_end": antibody.h3.stop,
                        **values,
                    }
                )
        return accepted

    def shortfalls(self, *, include_attempts: bool = False) -> list[str]:
        result = []
        for name in self.antibodies:
            details = f", {self.attempts[name]} total attempts" if include_attempts else ""
            for model, target in self.targets.items():
                passed = self.passed[name, model]
                if passed < target:
                    result.append(f"{name} ({model} {passed}/{target} accepted{details})")
        return result
