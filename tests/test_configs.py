import pytest
from omegaconf import OmegaConf

from experiments.run_matrix import plan
from treemem.config import config
from treemem.memory.failures import use_failure_pool
from treemem.training.trainer import train


@pytest.mark.parametrize("domain", ["math", "code", "alfworld"])
def test_matrix_resolves_all_profiles(domain):
    grid = OmegaConf.load("configs/experiments/matrix.yaml")
    deployment = {"multi", *grid.deployment, *grid.width_sweep}
    for variant, tag, options in plan(domain, "all", grid):
        c = config(domain, variant, options)
        assert c.name == variant
        assert bool(c.manual) == (variant == "manual")
        if variant in deployment:
            assert c.checkpoint_source == "D"
        else:
            assert "checkpoint_source" not in c
        if tag.startswith("independent_"):
            assert c.infer.independent
        if tag.startswith("shared_"):
            assert not c.infer.independent
        if variant in ("delete", "both", "shuffle"):
            assert c.memory.order == variant
    assert use_failure_pool(config(domain).memory)
    assert not use_failure_pool(config(domain, "heldout").memory)


def test_no_manual_or_deployment_training_by_accident():
    with pytest.raises(ValueError, match="exclusive"):
        config("math", overrides=["memory.rule=manual"])
    with pytest.raises(ValueError, match="exclusive"):
        config("math", overrides=["manual=[[P,N]]"])
    with pytest.raises(ValueError, match="ambiguous variant"):
        config("math", "missing")
    multi = config("math", "multi")
    assert multi.infer.width == 2 and not multi.infer.independent
    with pytest.raises(ValueError, match="evaluation-only"):
        train(multi, False)


def test_math_backend_is_domain_scoped(monkeypatch):
    monkeypatch.delenv("MATH_SANDBOX", raising=False)
    assert config("math").sandbox.backend == "seccomp"
    monkeypatch.setenv("MATH_SANDBOX", "seccomp")
    assert config("code").sandbox.backend == "docker"
    monkeypatch.setenv("MATH_SANDBOX", "docker")
    assert config("math").sandbox.backend == "docker"
    assert config("math", overrides=["sandbox.backend=seccomp"]).sandbox.backend == "seccomp"
