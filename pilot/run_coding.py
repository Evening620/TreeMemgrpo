"""Run from the repository root with python -m pilot.run_coding."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pilot.runner import main

if __name__ == "__main__":
    main("code")
