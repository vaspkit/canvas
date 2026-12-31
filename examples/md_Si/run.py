"""Run two NVE steps on the displaced silicon primitive using the shared example adapter."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import main, read_deck


if __name__ == "__main__":
    raise SystemExit(main(read_deck(HERE / "task.json"), __file__))
