"""Deterministic global batches indexed by completed optimizer rounds."""

import random


def unique_batches(tasks, seed, size, rounds):
    keys = sorted(tasks)
    if size * rounds > len(keys):
        raise ValueError(f"Need {size * rounds} unique training tasks, found {len(keys)}")
    random.Random(seed).shuffle(keys)
    return [keys[i : i + size] for i in range(0, size * rounds, size)]
