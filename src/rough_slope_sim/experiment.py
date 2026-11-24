
"""Everything that reads experimental data: folder-name parsing, trajectory .txt files,
and the alignment.txt written by the alignment check. (Moved unchanged from run_comparison.py.)"""
 
from __future__ import annotations
 
import glob
import os
import re
from dataclasses import dataclass
from pathlib import Path
 
import numpy as np
import pandas as pd
 
# 1 px = 0.01185 cm. This is a fixed calibration constant for the camera setup
# used to record experiments; it is NOT a general unit-detection mechanism.
PX_TO_CM = 0.01185
 
ALIGNMENT_FILENAME = "alignment.txt"
 
 
@dataclass
class SurfaceConfig:
    """Parameters recovered from an experiment's file (or folder) name."""
 
    folder_name: str
    grit_left: float
    grit_right: float
    start_y: float
    is_dual: bool
    slope_angle: float | None = None  # deg, from "ang30"
    ball_diameter_mm: float | None = None  # from "grain25" -> 2.5 mm (ASSUMPTION, see below)
    material: str = ""  # "com" / "iso"
    extra: str = ""  # free-text "additional info"
 
 
# <mat>_<sandpaper>_ang<angle>_grain<size>_<additional>_<YYYY-MM-DD_HH-MM-SS>_trajectories.txt
_NAME_RE = re.compile(
    r"^(?P<mat>com|iso)_(?P<sand>[^_]+)_ang(?P<ang>[\d.]+)_grain(?P<grain>[\d.]+)_(?P<extra>.*)_"
    r"(?P<ts>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})_trajectories\.txt$",
    re.IGNORECASE,
)
 
 
def is_new_style_name(name: str) -> bool:
    return _NAME_RE.match(name) is not None
 
 
def parse_sandpaper(text: str) -> tuple[float, float]:
    """"400-80" -> (400, 80); "400--" / "1000" -> (400, 400) / (1000, 1000).
 
    ASSUMPTION: first number = left half (Y < width/2), second = right half;
    a missing second number means the whole board has the first grit.
    """
    parts = text.split("-")
    left = float(parts[0])
    right = float(parts[1]) if len(parts) > 1 and parts[1] else left
    return left, right
 
 
def parse_experiment_name(name: str, y_mid: float = 11.5) -> SurfaceConfig:
    """Parses a trajectory file name (new style) or, as fallback, a folder name (old style)."""
    m = _NAME_RE.match(name)
    if not m:
        return parse_folder(name, y_mid)
    g_l, g_r = parse_sandpaper(m.group("sand"))
    return SurfaceConfig(
        folder_name=name,
        grit_left=g_l,
        grit_right=g_r,
        start_y=y_mid,
        is_dual=(g_l != g_r),
        slope_angle=float(m.group("ang")),
        ball_diameter_mm=float(m.group("grain")) / 10.0,  # ASSUMPTION: grain25 = 2.5 mm ball
        material=m.group("mat").lower(),
        extra=m.group("extra").strip("_"),
    )
 
 
def find_experiments(root: Path) -> list[Path]:
    """New style: every matching *_trajectories.txt file is one experiment.
    Old style: every folder holding .txt files but no new-style file is one experiment."""
    root = Path(root)
    txts = [p for p in sorted(root.rglob("*.txt")) if p.name != ALIGNMENT_FILENAME]
    found = [p for p in txts if is_new_style_name(p.name)]
    legacy_dirs = {p.parent for p in txts if not is_new_style_name(p.name)}
    new_dirs = {p.parent for p in found}
    found += sorted(d for d in legacy_dirs - new_dirs if d != root)
    return sorted(found)
 
 
def parse_folder(folder_name: str, y_mid: float = 11.5) -> SurfaceConfig:
    """Parses folder naming conventions to identify surface grit parameters and layout."""
    dual_match = re.search(r"(\d+)[\\/](\d+)P_(mid|tilted(\d*))", folder_name, re.IGNORECASE)
    if dual_match:
        g_l, g_r = float(dual_match.group(1)), float(dual_match.group(2))
        pos_type, tilt_str = dual_match.group(3).lower(), dual_match.group(4)
        if pos_type == "mid":
            start_y = y_mid
        else:
            tilt = int(tilt_str) if tilt_str else 1
            shift = -1.0 if g_l < g_r else 1.0
            start_y = y_mid + (shift * tilt * 1.0)
        return SurfaceConfig(folder_name, g_l, g_r, start_y, is_dual=(g_l != g_r))
 
    single_match = re.search(r"(\d+)P", folder_name, re.IGNORECASE)
    if single_match:
        g = float(single_match.group(1))
        return SurfaceConfig(folder_name, g, g, y_mid, is_dual=False)
 
    return SurfaceConfig(folder_name, 2000.0, 2000.0, y_mid, is_dual=False)
 
 
def _guess_scale(max_v: float) -> float:
    """Heuristic unit guess based on the magnitude of raw track coordinates.
 
    NOTE: this is a magnitude threshold, not a real unit check -- it assumes
    trajectories always span roughly the same physical range. If a future
    dataset has a different camera FOV or ramp size, these thresholds (290,
    29) may misclassify units silently. Worth replacing with an explicit
    per-folder unit tag if this ever bites you.
    """
    if max_v > 290.0:
        return PX_TO_CM
    if max_v > 29.0:
        return 0.1
    return 1.0
 
 
def load_trajectories(
    folder: Path, ramp_length_proj_cm: float, target_x_start: float = 0.1
) -> list[np.ndarray]:
    """Loads experimental trajectories and aligns release point to X ~ target_x_start cm."""
    trajs = []
    folder = Path(folder)  # a folder (all *.txt inside) or a single trajectory file
    files = [folder] if folder.is_file() else [Path(p) for p in glob.glob(os.path.join(folder, "*.txt"))]
    column_renames = {"particle": "ball_id", "track_id": "ball_id", "pos_x": "x", "pos_y": "y"}
 
    for txt in files:
        try:
            df = pd.read_csv(txt, sep=r"\s+|,|;", engine="python")
            df.columns = [column_renames.get(c.lower().strip(), c.lower().strip()) for c in df.columns]
 
            if not all(c in df.columns for c in ["ball_id", "frame", "x", "y"]):
                continue
 
            max_v = max(df["x"].max(), df["y"].max())
            scale = _guess_scale(max_v)
 
            for _, group in df.groupby("ball_id"):
                group = group.sort_values("frame")
                t = group[["frame", "x", "y"]].to_numpy(dtype=np.float64)
                if len(t) > 0:
                    t[:, 1] *= scale
                    t[:, 2] *= scale
                    trajs.append(t)
        except Exception:
            continue
 
    if not trajs:
        return []
    start_x_mean = float(np.mean([t[0, 1] for t in trajs]))
    end_x_mean = float(np.mean([t[-1, 1] for t in trajs]))
 
    # Orient trajectory direction so downslope is positive X
    if start_x_mean > end_x_mean or start_x_mean > (ramp_length_proj_cm / 2.0):
        for t in trajs:
            t[:, 1] = ramp_length_proj_cm - t[:, 1]
 
    # Shift each trajectory so its initial release point starts at target_x_start (0.1 cm)
    for t in trajs:
        t[:, 1] = (t[:, 1] - t[0, 1]) + target_x_start
 
    return trajs
 
 
def read_alignment_file(path: Path) -> dict[str, float]:
    """Reads the `key = value` lines of an alignment.txt; returns {} if the file is missing."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, float] = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            try:
                out[key.strip()] = float(val)
            except ValueError:
                pass
    return out
 