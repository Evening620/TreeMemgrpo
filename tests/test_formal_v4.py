import unittest

from experiments.formal_v4 import BATCH, GROUPS, PAPERS, PER_GROUP, REPO, ROUNDS, select_rows
from treemem.training.sampling import unique_batches


class FormalV4(unittest.TestCase):
    def test_schedule(self):
        tasks = list(range(5240))
        plan = unique_batches(tasks, 42, BATCH, ROUNDS)
        self.assertEqual([len(b) for b in plan], [10] * 500)
        self.assertEqual((GROUPS, PER_GROUP), (50, 100))
        self.assertEqual(len({k for batch in plan for k in batch}), 5000)
        self.assertEqual(plan[247:], unique_batches(reversed(tasks), 42, 10, 500)[247:])
        self.assertNotEqual(plan, unique_batches(tasks, 123, 10, 500))
        with self.assertRaises(ValueError):
            unique_batches(tasks[:4999], 42, 10, 500)

    def test_papers(self):
        rows = {
            f"{p}-{i}": dict(repo=REPO, source_split="test", split="test", subset=p, index=i)
            for p in PAPERS
            for i in range(15)
        }
        rows["train"] = dict(split="train", source_split="train", subset="math")
        rows["math"] = dict(split="test", subset="math")
        rows["other"] = dict(split="test", subset="AIME2024-I")
        self.assertEqual(set(select_rows(rows)), set(rows) - {"math", "other"})
        rows["AIME2025-I-1"]["index"] = 0
        with self.assertRaises(ValueError):
            select_rows(rows)
        del rows["AIME2025-I-1"]
        with self.assertRaises(ValueError):
            select_rows(rows)

    def test_every_group_and_resume(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.formal_v4 import schedule

        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            calls = []

            def launch(mode, step):
                calls.append((mode, step))
                if mode == "evaluate":
                    if len(calls) == 2:
                        raise InterruptedError
                    dest = output / "math" / f"D_{step * 10:04d}" / "42/test"
                    dest.mkdir(parents=True)
                    (dest / "summary.json").write_text(
                        json.dumps(dict(step=step, trained=step * 10))
                    )

            with self.assertRaises(InterruptedError):
                schedule(output, 0, launch)
            self.assertEqual(calls, [("train", 10), ("evaluate", 10)])
            schedule(output, 10, launch)
            self.assertEqual(calls[2], ("evaluate", 10))
            self.assertEqual(
                calls[3:],
                [(action, step) for step in range(20, 501, 10) for action in ("train", "evaluate")],
            )
            self.assertEqual(len((output / "aime25.jsonl").read_text().splitlines()), 50)
            schedule(output, 500, launch)
            self.assertEqual(len(calls), 101)
