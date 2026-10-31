"""Write a result CSV so a finished run is never lost.

On Windows a CSV that is open in Excel is locked: writing it raises PermissionError. The results
then go to a timestamped file next to it (reply_eval.csv -> reply_eval.20261031-142233.csv).
"""

from datetime import datetime
from pathlib import Path

import pandas as pd


def fallback_path(path: Path, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return path.with_name(f"{path.stem}.{stamp}{path.suffix}")


def save_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Returns the path that was actually written."""
    try:
        frame.to_csv(path, index=False, encoding="utf-8")
        return path
    except PermissionError:
        other = fallback_path(path)
        frame.to_csv(other, index=False, encoding="utf-8")
        print(
            f"\nWARNING: cannot write {path} (is it open in Excel?). "
            f"The results were saved to {other} instead."
        )
        return other
