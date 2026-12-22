"""Checks the choice of validation windows for the training scripts.   python -m pytest tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
from split import held_out  # noqa: E402


def test_validation_stays_the_same_when_files_come_and_go():
    cells = [(a, b) for a in range(-12, 12) for b in range(-40, 40)]
    held = held_out(cells, 8)
    assert 0.09 < len(held) / len(cells) < 0.16
    fewer = [c for i, c in enumerate(cells) if i % 30]
    assert held_out(fewer, 8) == held & set(fewer)
    assert held_out(cells[:1], 8) == {cells[0]}
