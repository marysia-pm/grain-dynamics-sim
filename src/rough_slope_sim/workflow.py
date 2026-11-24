
"""High-level workflows.
 
A) run_comparison_batch / run_comparison : simulate every experiment folder and compare.
B) run_simulation                        : simulate from RunConfig values only.
 
Both share `_simulate_and_report`, so the physics, analysis and plots are identical.
"""
 
from __future__ import annotations
 
from dataclasses import replace
from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
 
from . import analysis, plotting
from .config import BallConfig, EnsembleConfig, RunConfig
from .experiment import (
    ALIGNMENT_FILENAME, find_experiments, load_trajectories, parse_experiment_name, read_alignment_file,
)
from .simulation import run_ensemble_parallel
from .terrain import Terrain, generate_terrain_gpu
 
 
# ----------------------------------------------------------------- building blocks
def sample_hybrid_y0(
    y_min: float,
    y_max: float,
    num_samples: int,
    seed: int = 42,
    blend_factor: float = 0.5,
) -> np.ndarray:
    """Samples Y0 using a hybrid distribution (50% Uniform + 50% Truncated Gaussian)."""
    rng = np.random.default_rng(seed)
 
    u_samples = rng.uniform(y_min, y_max, size=num_samples)
 
    y_mid = (y_min + y_max) / 2.0
    y_std = (y_max - y_min) / 4.0
    g_samples = rng.normal(y_mid, y_std, size=num_samples)
    g_samples = np.clip(g_samples, y_min, y_max)
 
    return blend_factor * u_samples + (1.0 - blend_factor) * g_samples
 
 
def build_terrain(cfg: RunConfig) -> Terrain:
    device = "cuda" if cfg.use_gpu and torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)  # makes the roughness reproducible
    X, Y, Z, dz_dx, dz_dy = generate_terrain_gpu(
        x_min=0.0,
        x_max=cfg.length_x,
        y_min=0.0,
        y_max=cfg.width_y,
        dx=0.02,
        dy=0.02,
        slope_angle_deg=cfg.slope_angle,
        p_value_left=cfg.grit_left,
        p_value_right=cfg.grit_right,
        is_dual=cfg.is_dual,
        device=device,
    )
    return Terrain(
        x=X, y=Y, z=Z, dz_dx=dz_dx, dz_dy=dz_dy,
        slope_angle=cfg.slope_angle,
        p_value_rough=cfg.grit_left,
        p_value_smooth=cfg.grit_right,
    )
 
 
def run_ensemble(cfg: RunConfig, terrain: Terrain, y_min: float, y_max: float, n_balls: int):
    ball, physics = cfg.ball(), cfg.physics()
    if cfg.sampling == "hybrid":
        y0 = sample_hybrid_y0(y_min, y_max, num_samples=n_balls, seed=cfg.seed)
        states = [(cfg.start_x, float(y), 0.0, 0.0) for y in y0]
        ens = EnsembleConfig(k_max=n_balls, seed=cfg.seed)
    else:  # "jitter": original EnsembleConfig sampling around start_y
        states = None
        ens = EnsembleConfig(
            k_max=n_balls, start_x=cfg.start_x, start_y=(y_min + y_max) / 2.0,
            y_jitter_max=(y_max - y_min) / 2.0, seed=cfg.seed,
        )
    return run_ensemble_parallel(
        terrain=terrain, ball=ball, physics=physics, ensemble=ens,
        initial_states=states, show_progress=True, use_gpu=cfg.use_gpu,
    )
 
 
def _save(fig, path: Path, dpi: int = 300) -> None:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
 
 
# ----------------------------------------------------------------- shared pipeline
def _simulate_and_report(
    cfg: RunConfig,
    out: Path,
    y_min: float,
    y_max: float,
    exp_trajs: list[np.ndarray],
    label: str,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    n_balls = max(len(exp_trajs), cfg.n_balls)
 
    tqdm.write(f"  ├── Release        : X0 = {cfg.start_x} cm, V0 = 0 | Y0 in [{y_min:.2f}, {y_max:.2f}] cm ({cfg.sampling})")
    terrain = build_terrain(cfg)
    sim_trajs = run_ensemble(cfg, terrain, y_min, y_max, n_balls)
 
    # --- diffusion
    sim_diff = analysis.calculate_diffusion_coefficients(sim_trajs, cfg.fps, cfg.t_min, cfg.t_max)
    tqdm.write("  ├── Diffusion Coefficients (Dy):")
    exp_diff = None
    if exp_trajs:
        exp_diff = analysis.calculate_diffusion_coefficients(exp_trajs, cfg.fps, cfg.t_min, cfg.t_max)
        tqdm.write(f"  │   ├── Exp Dy = {exp_diff['D_y']:.4f} cm²/s (Ds = {exp_diff['D_s']:.4f} cm²/cm, R² = {exp_diff['r_squared']:.3f})")
    tqdm.write(f"  │   └── Sim Dy = {sim_diff['D_y']:.4f} cm²/s (Ds = {sim_diff['D_s']:.4f} cm²/cm, R² = {sim_diff['r_squared']:.3f})")
 
    # --- plots (full-domain, softmatter style)
    _save(plotting.plot_trajectories_and_three_slices(
        exp_trajs=exp_trajs, sim_trajs=sim_trajs, x_slices=list(cfg.x_slices),
        is_dual=cfg.is_dual, interface_y=cfg.interface_y), out / "trajectories_comparison.png")
    _save(plotting.plot_terrain_3d(terrain), out / "terrain_3d.png")
    _save(plotting.plot_trajectories_3d(terrain, sim_trajs), out / "trajectories_3d.png")
    _save(plotting.plot_ball_surface_closeup(
        terrain=terrain, ball_radius=cfg.ball().radius,
        ball_x=10.0, ball_y=11.5 if cfg.is_dual else 10.0), out / "ball_surface_closeup.png")
    _save(plotting.plot_variance_over_time(sim_diff["t_grid"], sim_diff["var_y_t"]), out / "variance_over_time.png")
 
    var_full = analysis.variance_over_time(sim_trajs, attr="y")
    _save(plotting.plot_variance_over_time(cfg.physics().dt * np.arange(len(var_full)), var_full),
          out / "variance_full_time.png", dpi=150)
 
    # --- per-slice statistics (+ distribution plots when experiment exists)
    record = {
        "label": label, "grit_left": cfg.grit_left, "grit_right": cfg.grit_right,
        "is_dual": cfg.is_dual, "n_sim": len(sim_trajs), "n_exp": len(exp_trajs),
        "sim_D_y": sim_diff["D_y"], "sim_D_s": sim_diff["D_s"], "sim_r_squared": sim_diff["r_squared"],
    }
    if exp_diff is not None:
        record.update({"exp_D_y": exp_diff["D_y"], "exp_D_s": exp_diff["D_s"], "exp_r_squared": exp_diff["r_squared"]})
    for x_s in cfg.x_slices:
        y_sim = analysis.trajectories_at_x_slice(sim_trajs, x_s)
        record[f"sim_std_y_x{x_s:g}"] = float(np.std(y_sim)) if len(y_sim) else np.nan
        if exp_trajs:
            y_exp = analysis.trajectories_at_x_slice(exp_trajs, x_s)
            for k, v in analysis.compare_distributions(y_exp, y_sim).items():
                record[f"x{x_s:g}_{k}"] = v
            _save(plotting.plot_experiment_vs_sim_distribution(y_exp, y_sim, x_s),
                  out / f"distribution_x{x_s:g}.png", dpi=200)
 
    pd.DataFrame([record]).to_csv(out / "metrics.csv", index=False)
    tqdm.write("  └── [✓] Analysis & figures generated successfully.")
    return record
 
 
# ----------------------------------------------------------------- mode B
def run_simulation(cfg: RunConfig) -> dict:
    """B) Simulation without experimental data, using RunConfig values."""
    tqdm.write("\n[+] Simulation only")
    tqdm.write(f"  ├── Surface        : {cfg.grit_left:.0f}P / {cfg.grit_right:.0f}P | slope {cfg.slope_angle}° | X_max = {cfg.length_x:.2f} cm")
    y_min, y_max = cfg.y_range
    return _simulate_and_report(cfg, cfg.out_dir / "simulation", y_min, y_max, [], "simulation")
 
 
# ----------------------------------------------------------------- mode A
def run_comparison(
    source: Path,
    cfg: RunConfig,
    alignment_dir: Path | None = None,
    start_y_source: str = "trajectories",
) -> dict | None:
    """A) Compare one experiment (a *_trajectories.txt file, or an old-style folder)
    with a simulation configured from its name."""
    source = Path(source)
    info = parse_experiment_name(source.name)
    name = source.stem if source.is_file() else source.name
 
    cfg = replace(
        cfg,
        grit_left=info.grit_left,
        grit_right=info.grit_right,
        slope_angle=info.slope_angle if info.slope_angle is not None else cfg.slope_angle,
        ball_radius=cfg.ball_radius if cfg.ball_radius is not None
        else (info.ball_diameter_mm / 20.0 if info.ball_diameter_mm else None),  # mm diameter -> cm radius
    )
    kind = (f"Dual Grit ({info.grit_left:.0f}P / {info.grit_right:.0f}P)" if info.is_dual
            else f"Single Grit ({info.grit_left:.0f}P)")
    tqdm.write(f"\n[+] Processing : {name}")
    tqdm.write(f"  ├── Surface Config : {kind}" + (f" | {info.material}" if info.material else "")
               + (f" | {info.extra}" if info.extra else ""))
    tqdm.write(f"  ├── Slope / Ball   : {cfg.slope_angle}° (X_max = {cfg.length_x:.2f} cm) | R = {cfg.ball().radius:.3f} cm")
 
    exp_trajs = [t for t in load_trajectories(source, cfg.length_x, cfg.start_x) if len(t) > 0]
    if not exp_trajs:
        tqdm.write("  └── [!] No valid trajectories found. Skipping.")
        return None
    tqdm.write(f"  ├── Loaded Tracks  : {len(exp_trajs)} experimental trajectories")
 
    y_starts = [t[0, 2] for t in exp_trajs]
    y_min, y_max = float(np.min(y_starts)), float(np.max(y_starts))
 
    if alignment_dir is not None:
        align_folder = source.parent.name if source.is_file() else source.name
        align = read_alignment_file(Path(alignment_dir) / align_folder / ALIGNMENT_FILENAME)
        if "mean_start_y_cm" in align:
            tqdm.write(f"  ├── Alignment      : mean start Y = {align['mean_start_y_cm']:.2f} cm "
                       f"(trajectories: {np.mean(y_starts):.2f} cm)")
            if start_y_source == "alignment":
                half = (y_max - y_min) / 2.0
                y_min, y_max = align["mean_start_y_cm"] - half, align["mean_start_y_cm"] + half
        elif start_y_source == "alignment":
            tqdm.write("  ├── [!] alignment.txt not found; using trajectory start range.")
 
    out = cfg.out_dir / name.replace("\\", "_").replace("/", "_")
    record = _simulate_and_report(cfg, out, y_min, y_max, exp_trajs, name)
    record.update({"experiment": name, "material": info.material, "extra": info.extra,
                   "slope_angle": cfg.slope_angle, "ball_radius": cfg.ball().radius})
    return record
 
 
def run_comparison_batch(
    exp_root: Path,
    cfg: RunConfig,
    alignment_dir: Path | None = None,
    start_y_source: str = "trajectories",
    only: list[str] | None = None,
) -> pd.DataFrame | None:
    exp_root = Path(exp_root)
    if not exp_root.exists():
        print(f"[X] Error: Directory '{exp_root}' not found.")
        return None
    if alignment_dir is None:
        alignment_dir = exp_root.parent / "annotated_alignment_results"
 
    sources = [p for p in find_experiments(exp_root) if not only or any(o in p.name for o in only)]
    print("\n==================================================")
    print(f" Processing {len(sources)} experiments under {exp_root}")
    print("==================================================\n")
 
    records = []
    for src in tqdm(sources, desc="Processing Experiments"):
        rec = run_comparison(src, cfg, alignment_dir, start_y_source)
        if rec is not None:
            records.append(rec)
 
    if not records:
        return None
    df = pd.DataFrame(records)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = cfg.out_dir / "batch_summary_metrics.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[✓] Complete! Results exported to: {out_csv}\n")
    return df
 