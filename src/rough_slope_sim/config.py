<<<<<<< HEAD
=======
"""Configuration dataclasses for terrain, ball, physics, and simulation execution."""
>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0

"""Configuration dataclasses for terrain, ball, physics, ensemble execution and whole runs.
 
`RunConfig` is the single place with user-facing defaults. Both workflows
(A: compare with experiment, B: simulation only) and every CLI flag map onto it.
"""
 
from __future__ import annotations
 
from dataclasses import dataclass
<<<<<<< HEAD
from pathlib import Path
 
=======
>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0
import numpy as np
 
 
@dataclass
class TerrainConfig:
<<<<<<< HEAD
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
=======
    """Geometry, roughness, and peg parameters for slope terrains."""

    surface_type: str = "sandpaper"  # "sandpaper" or "galton"
    ramp_length: float = 29.0  # physical ramp length (cm)
    slope_angle: float = 30.0  # incline angle in degrees
    length_y: float = 23.0  # ramp width (cm)
    resolution_x: int = 2500  # grid points along X (downslope)
    resolution_y: int = 2500  # grid points along Y (lateral)
    z_offset: float | None = None  # baseline plane height (cm); None = auto-scaled to ramp_length

    # Sandpaper parameters
    roughness_amplitude_rough: float = 0.02  # d50 particle diameter, rough side (cm)
>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0
    roughness_amplitude_smooth: float = 0.001  # d50 particle diameter, smooth side (cm)
    grit_rough: float | None = None
    grit_smooth: float | None = None
    roughness_transition_y: float = 11.5
    max_grains: int = 1_500_000
    tile_size_cm: float = 0.20

    # Galton board peg parameters
    peg_radius: float = 0.30
    peg_height: float = 0.20
    peg_dx: float = 2.0
    peg_dy: float = 1.5
    peg_staggered: bool = True
    peg_x_start: float = 5.0
    peg_x_end: float | None = None
    peg_shape: str = "cylinder"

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
    """Configuration for the rolling/bouncing sphere."""

    x0: float = 0.1
    y0: float = 11.5
    z0: float | None = None
    vx0: float = 0.0
    vy0: float = 0.0
    vz0: float = 0.0
    radius: float = 0.125  # cm
<<<<<<< HEAD
    mass: float = 1.0  # g
 
 
=======
    mass: float = 0.02  # g
    restitution: float = 0.8
    friction_mu: float = 0.0


>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0
@dataclass
class PhysicsConfig:
    """Global physical constants. Gravity always points along -z."""

    gravity: float = 981.0  # cm/s^2
<<<<<<< HEAD
    slope_angle: float = 30.0  # degrees -- keep in sync with TerrainConfig.slope_angle
    friction: float = 0.0
 
 
=======

    @property
    def g(self) -> float:
        return self.gravity


@dataclass
class SimConfig:
    """Simulation time-stepping and execution options."""

    dt: float = 5e-4
    t_max: float = 2.0
    save_interval: int = 10
    num_workers: int = 4
    seed: int | None = 42


>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0
@dataclass
class EnsembleConfig:
    """Ensemble sizing and initial conditions generator."""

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
 