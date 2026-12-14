"""Direct entry point for the underwater obstacle avoidance pipeline (mirrors sibling subprojects)."""

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
