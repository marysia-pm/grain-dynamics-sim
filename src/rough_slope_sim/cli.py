
"""Command line entry point.
 
  python -m rough_slope_sim compare  --exp-root ../grain-dynamics-analysis/processing_results
  python -m rough_slope_sim simulate --grit-left 80 --grit-right 180 --start-y 11.5
  python -m rough_slope_sim align    --root ../grain-dynamics-analysis/processing_results
 
Every flag is optional; defaults live in `RunConfig` (config.py).
"""
 
from __future__ import annotations
 
import argparse
import dataclasses
from pathlib import Path
 
from .config import RunConfig
 
 
def _add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("run settings (defaults: see RunConfig)")
    g.add_argument("--slope-angle", type=float, help="incline angle in degrees (compare: used only if the name has no angNN)")
    g.add_argument("--ball-radius", type=float, help="ball radius in cm (compare: overrides grainNN from the name)")
    g.add_argument("--ramp-length", type=float, help="physical ramp length (cm)")
    g.add_argument("--n-balls", type=int, help="ensemble size (compare: at least the number of tracks)")
    g.add_argument("--sampling", choices=["hybrid", "jitter"], help="release-Y sampling")
    g.add_argument("--seed", type=int)
    g.add_argument("--fps", type=float, help="experimental frame rate")
    g.add_argument("--t-min", type=float, help="diffusion fit window start (s)")
    g.add_argument("--t-max", type=float, help="diffusion fit window end (s)")
    g.add_argument("--x-slices", type=float, nargs="+", help="downslope slice positions (cm)")
    g.add_argument("--out-dir", type=Path, help="output directory")
    g.add_argument("--no-gpu", dest="use_gpu", action="store_const", const=False, help="force CPU")
 
 
def _cfg(args: argparse.Namespace) -> RunConfig:
    names = {f.name for f in dataclasses.fields(RunConfig)}
    return RunConfig(**{k: v for k, v in vars(args).items() if k in names and v is not None})
 
 
def main() -> None:
    parser = argparse.ArgumentParser(prog="rough_slope_sim", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
 
    a = sub.add_parser("compare", help="A) compare simulation with experiments")
    a.add_argument("--exp-root", type=Path, default=Path("../grain-dynamics-analysis/processing_results"),
                   help="directory with one subfolder per experiment")
    a.add_argument("--only", nargs="+", help="only experiments whose file/folder name contains one of these strings")
    a.add_argument("--alignment-dir", type=Path, help="where alignment.txt files live (default: sibling 'annotated_alignment_results')")
    a.add_argument("--start-y-source", choices=["trajectories", "alignment"], default="trajectories",
                   help="centre the release-Y range on the tracked starts (default) or on the alignment result")
    _add_common(a)
 
    b = sub.add_parser("simulate", help="B) simulation only")
    b.add_argument("--grit-left", type=float)
    b.add_argument("--grit-right", type=float)
    b.add_argument("--start-x", type=float)
    b.add_argument("--start-y", type=float, help="centre of release range (cm)")
    b.add_argument("--y-spread", type=float, help="release range is start-y +/- y-spread")
    _add_common(b)
 
    c = sub.add_parser("align", help="run the alignment check on screenshots")
    c.add_argument("--root", type=Path, default=Path("../grain-dynamics-analysis/processing_results"))
 
    args = parser.parse_args()
 
    if args.mode == "compare":
        from .workflow import run_comparison_batch
        run_comparison_batch(args.exp_root, _cfg(args), args.alignment_dir, args.start_y_source, args.only)
    elif args.mode == "simulate":
        from .workflow import run_simulation
        run_simulation(_cfg(args))
    else:
        from .alignment import process_dataset_directory  # needs opencv
        process_dataset_directory(args.root)
 
 
if __name__ == "__main__":
    main()
 