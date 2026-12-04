"""Entry point: python recommend.py --team ... --opponent ... --venue ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ipl_toss.recommend import main  # noqa: E402

if __name__ == "__main__":
    main()
