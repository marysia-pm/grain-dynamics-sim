
"""Configuration dataclasses for terrain, ball, physics, ensemble execution and whole runs.
 
`RunConfig` is the single place with user-facing defaults. Both workflows
(A: compare with experiment, B: simulation only) and every CLI flag map onto it.
"""
 
from __future__ import annotations
 
from dataclasses import dataclass
from pathlib import Path
 
import numpy as np
 
 
@dataclass
class TerrainConfig:
    """Geometry and roughness parameters for the inclined sandpaper surface.
 
    NOTE: `slope_angle` here and `PhysicsConfig.slope_angle` are two separate
    fields that must be kept equal by the caller -- see OPEN_QUESTIONS.md for
    why merging them isn't a safe drop-in change yet.
    """
 
    ramp_length: float = 29.0  # Physical ramp length (cm)
    slope_angle: float = 30.0  # Incline angle in degrees
    length_y: float = 23.0  # Ramp width (cm)
    resolution: int = 2000  # Grid resolution for surface sampling
    correlation_length: float = 1.0  # Spatial correlation length
    roughness_amplitude_rough: float = 0.01  # d50 particle diameter, rough side (cm)
    roughness_amplitude_smooth: float = 0.001  # d50 particle diameter, smooth side (cm)
    roughness_transition_y: float = 11.5
    seed: int = 42
 
    @property
    def length_x(self) -> float:
        """Horizontal projected length: length_x = ramp_length * cos(slope_angle)."""
        return float(self.ramp_length * np.cos(np.radians(self.slope_angle)))
 
    @property
    def x_range(self) -> tuple[float, float]:
        return (0.0, self.length_x)
 
    @property
    def y_range(self) -> tuple[float, float]:
        return (0.0, self.length_y)
 
 
@dataclass
class BallConfig:
    radius: float = 0.125  # cm
    mass: float = 1.0  # g
 
 
@dataclass
class PhysicsConfig:
    dt: float = 0.001
    total_time: float = 3.0
    gravity: float = 981.0  # cm/s^2
    slope_angle: float = 30.0  # degrees -- keep in sync with TerrainConfig.slope_angle
    friction: float = 0.0
 
 
@dataclass
class EnsembleConfig:
    k_max: int = 150
    start_x: float = 0.1
    start_y: float = 11.5
    x_jitter_std: float = 0.05
    y_jitter_max: float = 2.0
    seed: int = 42
 
 
@dataclass
class RunConfig:
    """Everything needed for one run. Mode B uses these values directly;
    mode A overrides the grits (and start-Y range) from the experiment folder."""
 
    # geometry
    slope_angle: float = 30.0  # deg
    ramp_length: float = 29.0  # cm
    width_y: float = 23.0  # cm
    # surfaces (P-grit); left = Y < width_y/2, right = the other half
    grit_left: float = 80.0
    grit_right: float = 180.0
    # release point
    start_x: float = 0.1  # cm
    start_y: float = 11.5  # cm, centre of the release range
    y_spread: float = 2.0  # cm, release range is start_y +/- y_spread
    # ensemble
    ball_radius: float | None = None  # cm; None = BallConfig default (mode A: taken from "grainNN" in the name)
    n_balls: int = 150  # in mode A: max(n_experimental_tracks, n_balls)
    sampling: str = "hybrid"  # "hybrid" (50% uniform + 50% gaussian) or "jitter" (EnsembleConfig)
    seed: int = 42
    use_gpu: bool = True
    # analysis / plots
    fps: float = 60.0  # experimental frame rate (diffusion fit)
    t_min: float = 0.05
    t_max: float = 0.70
    x_slices: tuple[float, ...] = (5.0, 15.0, 25.0)
    interface_y: float = 11.5
    out_dir: Path = Path("output")
 
    def __post_init__(self) -> None:
        self.x_slices = tuple(float(v) for v in self.x_slices)
        self.out_dir = Path(self.out_dir)
        if self.sampling not in ("hybrid", "jitter"):
            raise ValueError("sampling must be 'hybrid' or 'jitter'")
 
    @property
    def is_dual(self) -> bool:
        return self.grit_left != self.grit_right
 
    @property
    def length_x(self) -> float:
        return TerrainConfig(ramp_length=self.ramp_length, slope_angle=self.slope_angle).length_x
 
    @property
    def y_range(self) -> tuple[float, float]:
        return (self.start_y - self.y_spread, self.start_y + self.y_spread)
 
    def ball(self) -> BallConfig:
        return BallConfig() if self.ball_radius is None else BallConfig(radius=self.ball_radius)
 
    def physics(self) -> PhysicsConfig:
        return PhysicsConfig(slope_angle=self.slope_angle)
 