from collections import Counter
from types import SimpleNamespace

import pytest

from treemem.training.progress import TrainingProgress, duration


def test_progress_resume_and_eta(monkeypatch, capsys):
    monkeypatch.setenv("TREEMEM_PROGRESS_SECONDS", "60")
    c = SimpleNamespace(
        name="pilot",
        seed=42,
        train=SimpleNamespace(rounds=12, batch=2, accumulate=1, tree_calls=64),
    )
    now = [0]
    p = TrainingProgress(c, 0, 1, 10, lambda: now[0])
    p.begin(11)
    m = Counter(calls=1, nodes=2, expanded=1)
    with p.monitor(m, "题1/2", 1):
        now[0] = 3
        m.report("生成完成")
    assert m.report is None
    assert duration(None) == "待估"
    p.finish_task(1, dict(m, seconds=3, leaf_rewards=[1]))
    assert "本轮采样ETA≈00:00:03" in p.eta(1)
    now[0] = 8
    p.finish_round(0.25)
    p.begin(12)
    now[0] = 9
    assert "当前训练ETA≈00:00:07" in p.eta(1, 1)
    now[0] = 16
    p.finish_round(0.25)
    out = capsys.readouterr().out
    assert "生成调用=1/64" in out and "轮11/12" in out
    assert "当前训练ETA≈00:00:00" in out


def test_monitor_detaches_on_failure(monkeypatch):
    monkeypatch.setenv("TREEMEM_PROGRESS_SECONDS", "60")
    c = SimpleNamespace(
        name="D", seed=42, train=SimpleNamespace(rounds=2, batch=2, accumulate=1, tree_calls=8)
    )
    p = TrainingProgress(c, 0, 2, 0)
    p.begin(1)
    m = Counter()
    with pytest.raises(ValueError):
        with p.monitor(m, "one", 1):
            raise ValueError("aborted")
    assert m.report is None and p.count == 1
