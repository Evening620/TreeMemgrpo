import pytest

from experiments.prepare_modelscope import aime_label, math_label


@pytest.mark.parametrize(
    "value,expected",
    [(0, "0"), ("007", "007"), (r"336^\circ", "336"), (r"336^{\circ}", "336"), (" 336° ", "336")],
)
def test_aime_label(value, expected):
    assert aime_label(value, "aime2025-II.jsonl", 4) == expected


@pytest.mark.parametrize(
    "value", [None, "", True, "-1", "1/2", "11 or 12", "1000", "2.5", r"7^\circ+1"]
)
def test_aime_malformed_label_is_rejected(value):
    with pytest.raises(ValueError, match="invalid AIME label"):
        aime_label(value, "aime2025-II.jsonl", 4)


def test_math_label_fallbacks():
    assert math_label({"solution": r"$\boxed{0}$"}, "other", b"") == ("0", None)
    assert math_label({"solution": r"$\boxed 9$."}, "other", b"") == ("9", "unbraced_box")
    assert math_label({"solution": "", "answer": 0}, "other", b"") == ("0", "answer_field")
    with pytest.raises(ValueError, match="Review missing"):
        math_label({"solution": r"$\boxed 12$."}, "other", b"")


@pytest.mark.parametrize("split", ["train", "test"])
def test_no_blanket_empty_box_repair(split):
    with pytest.raises(ValueError, match="Review missing"):
        math_label({"solution": r"$\boxed{}$"}, f"MATH/{split}/number_theory/7115.json", b"changed")
