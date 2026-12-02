"""Load a dataset from a location (SPEC L-2).

Small local files are read into pandas (in-memory tier). Cloud URIs, folders of
Parquet files, globs, or files bigger than the memory limit are returned as a
path so training takes the distributed tier.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd

READERS = {
    ".csv": lambda p: pd.read_csv(p),
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".txt": lambda p: pd.read_csv(p, sep=None, engine="python"),
    ".parquet": lambda p: pd.read_parquet(p),
    ".pq": lambda p: pd.read_parquet(p),
    ".json": lambda p: _read_json(p),
    ".jsonl": lambda p: pd.read_json(p, lines=True),
    ".ndjson": lambda p: pd.read_json(p, lines=True),
    ".xlsx": lambda p: pd.read_excel(p),
    ".xls": lambda p: pd.read_excel(p),
    ".feather": lambda p: pd.read_feather(p),
}
SUPPORTED = tuple(sorted(READERS))


def _read_json(path: str) -> pd.DataFrame:
    try:
        return pd.read_json(path)
    except ValueError:
        return pd.read_json(path, lines=True)


def _suffix(path: str) -> str:
    name = path.lower()
    for comp in (".gz", ".bz2", ".zip", ".xz", ".zst"):
        if name.endswith(comp):
            name = name[: -len(comp)]
    return os.path.splitext(name)[1]


def is_remote(location: str) -> bool:
    return "://" in location and not location.startswith("file://")


def _local_files(location: str) -> list[str]:
    local = location[len("file://"):] if location.startswith("file://") else location
    if any(c in local for c in "*?["):
        return sorted(glob.glob(local))
    if Path(local).is_dir():
        return sorted(str(p) for p in Path(local).rglob("*") if p.is_file()
                      and _suffix(str(p)) in READERS and not p.name.startswith((".", "_")))
    if not Path(local).exists():
        raise FileNotFoundError(f"No dataset at {location}")
    return [local]


TEXT_FORMATS = {".csv": ",", ".tsv": "\t", ".txt": None}


def read_raw_text_columns(location: str, columns: list[str]) -> Optional[pd.DataFrame]:
    """Re-read columns as the exact text in the file (SPEC D-4).

    pandas turns TRUE/true/True into one bool and 1 into 1.0 when a column has gaps;
    labels must come back spelled exactly as in the training file. Returns None when
    the dataset is not plain text (Parquet etc. already store types exactly).
    """
    if is_remote(str(location)):
        return None
    files = _local_files(str(location))
    if not files or any(_suffix(f) not in TEXT_FORMATS for f in files):
        return None
    frames = []
    for f in files:
        sep = TEXT_FORMATS[_suffix(f)]
        frames.append(pd.read_csv(f, sep=sep, engine="python" if sep is None else "c",
                                  usecols=lambda c: c in columns, dtype=str))
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)


def load_dataset(location: str, *, memory_limit_bytes: int, distributed: Optional[bool] = None) -> Any:
    """Return a DataFrame (in-memory tier) or the location string (distributed tier)."""
    location = str(location)
    if distributed:
        return location
    if is_remote(location):
        if distributed is False:
            raise ValueError("Remote datasets are read with Ray Data (distributed tier); "
                             "download the file to read it in memory")
        return location
    files = _local_files(location)
    if not files:
        raise FileNotFoundError(f"No supported files ({', '.join(SUPPORTED)}) at {location}")
    suffixes = {_suffix(f) for f in files}
    unknown = suffixes - set(READERS)
    if unknown:
        raise ValueError(f"Unsupported file type {sorted(unknown)}; supported: {', '.join(SUPPORTED)}")
    size = sum(os.path.getsize(f) for f in files)
    # Parquet expands several times in memory; text formats roughly 1-2x.
    factor = 4 if suffixes & {".parquet", ".pq", ".feather"} else 2
    if distributed is None and size * factor > memory_limit_bytes:
        if suffixes - {".parquet", ".pq", ".csv", ".json", ".jsonl"}:
            raise ValueError("Dataset is too large for memory and its format is not streamable; "
                             "convert it to Parquet or CSV")
        return files if len(files) > 1 else files[0]
    frames = [READERS[_suffix(f)](f) for f in files]
    return frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
