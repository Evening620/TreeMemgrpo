"""Training-only queue of tasks whose most recent exploration had no successful leaf."""

import math
import random
from dataclasses import dataclass, field


def use_failure_pool(memory) -> bool:
    # The manual and frequency controls deliberately do not use paired outcomes.
    return (
        memory.enabled
        and memory.validation_source == "all_wrong"
        and memory.rule in ("lcb", "mean")
    )


def all_wrong(rewards: list[float]) -> bool:
    if not rewards or any(not math.isfinite(v) or v < 0 for v in rewards):
        raise ValueError("expected a nonempty set of valid terminal rewards")
    # lambda_c < 1 guarantees strictly positive reward for any correct leaf.
    return all(value == 0 for value in rewards)


@dataclass
class FailurePool:
    entries: dict[str, dict[str, int]] = field(default_factory=dict)

    def observe(self, rows, step: int, train_tasks) -> None:
        """Called once on rank zero with the complete task results across ranks."""
        seen = set()
        for row in rows:
            task = row["task"]
            if task not in train_tasks or task in seen:
                raise ValueError("unexpected or duplicate training task")
            seen.add(task)
            if not all_wrong(row["leaf_rewards"]):
                self.entries.pop(task, None)
                continue
            previous = self.entries.get(task, {})
            self.entries[task] = dict(
                failed_step=step,
                version=row["version"],
                leaves=len(row["leaf_rewards"]),
                last_sampled=previous.get("last_sampled", 0),
            )

    def sample(self, limit: int, step: int, seed: int) -> dict[str, dict[str, int]]:
        """Rotate without replacement within a batch. Break ties independently of rank order."""
        tasks = sorted(self.entries)
        random.Random(f"failures:{seed}:{step}").shuffle(tasks)
        tasks.sort(key=lambda k: self.entries[k]["last_sampled"])
        batch = {}
        for task in tasks[:limit]:
            self.entries[task]["last_sampled"] = step
            batch[task] = self.entries[task].copy()
        return batch
