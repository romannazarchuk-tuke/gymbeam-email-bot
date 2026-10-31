"""save_csv: a locked output file (open in Excel) never loses a finished run."""

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.csv_output import fallback_path, save_csv

ORIGINAL_TO_CSV = pd.DataFrame.to_csv


def lock(monkeypatch, locked: Path) -> None:
    """Writing `locked` raises PermissionError, like a file open in Excel on Windows."""
    def to_csv(self, path, *args, **kwargs):
        if Path(path) == locked:
            raise PermissionError(13, "Permission denied", str(path))
        return ORIGINAL_TO_CSV(self, path, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)


def test_fallback_path_adds_a_timestamp():
    path = Path("data/reply_eval.csv")
    assert fallback_path(path, datetime(2026, 10, 31, 14, 22, 33)) == Path("data/reply_eval.20261031-142233.csv")


def test_writes_the_given_path_when_it_is_free(tmp_path):
    path = tmp_path / "out.csv"
    assert save_csv(pd.DataFrame({"id": [1]}), path) == path
    assert len(pd.read_csv(path)) == 1


def test_locked_file_goes_to_a_timestamped_file(tmp_path, monkeypatch, capsys):
    path = tmp_path / "reply_eval.csv"
    path.write_text("open in Excel", encoding="utf-8")
    lock(monkeypatch, path)

    saved = save_csv(pd.DataFrame({"id": [1, 2]}), path)

    assert saved != path and saved.parent == tmp_path
    assert saved.name.startswith("reply_eval.") and saved.suffix == ".csv"
    assert len(pd.read_csv(saved)) == 2
    assert path.read_text(encoding="utf-8") == "open in Excel"
    assert str(saved) in capsys.readouterr().out
