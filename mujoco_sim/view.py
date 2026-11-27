"""Looking at a grasp: offscreen frames and the interactive viewer.

Both classes are `on_step` callbacks for mujoco_sim.grasp.run_grasp.
Offscreen rendering needs an OpenGL context; if the default backend fails set
the environment variable MUJOCO_GL to egl or osmesa before starting Python.
"""
from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

# Named views of the gripper: (azimuth [deg], elevation [deg], distance [m]), looking at the origin.
VIEWS = {"front": (90.0, -10.0, 0.26), "top": (90.0, -89.0, 0.24), "oblique": (135.0, -25.0, 0.28),
         "back": (-60.0, -20.0, 0.28), "close": (105.0, -15.0, 0.11)}


def camera(view: str = "oblique") -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = VIEWS[view]
    cam.lookat[:] = 0.0
    return cam


class FrameRecorder:
    """Saves PNG frames of chosen views at chosen simulation times."""

    def __init__(self, out_dir: str | Path, times_s, views=("oblique",), size=(960, 720), prefix: str = "frame"):
        self.out_dir, self.times, self.views = Path(out_dir), sorted(times_s), tuple(views)
        self.size, self.prefix = size, prefix
        self.renderer = None
        self.saved: list[Path] = []

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if not self.times or data.time < self.times[0]:
            return
        self.times.pop(0)
        self.snapshot(model, data, f"{self.prefix}_t{data.time:05.2f}s")

    def snapshot(self, model: mujoco.MjModel, data: mujoco.MjData, stem: str) -> None:
        import matplotlib.image

        if self.renderer is None:
            self.renderer = mujoco.Renderer(model, height=self.size[1], width=self.size[0])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for view in self.views:
            self.renderer.update_scene(data, camera(view))
            path = self.out_dir / f"{stem}_{view}.png"
            matplotlib.image.imsave(path, np.ascontiguousarray(self.renderer.render()))
            self.saved.append(path)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class LiveViewer:
    """Shows the grasp in MuJoCo's interactive viewer, slowed down to real time."""

    def __init__(self, speed: float = 1.0, max_s: float | None = None):
        self.speed, self.max_s = speed, max_s
        self.handle = None
        self.start = 0.0

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        import mujoco.viewer

        if self.handle is None:
            self.handle = mujoco.viewer.launch_passive(model, data)
            view = camera("oblique")
            self.handle.cam.azimuth, self.handle.cam.elevation = view.azimuth, view.elevation
            self.handle.cam.distance, self.handle.cam.lookat[:] = view.distance, view.lookat
            self.start = time.time() - data.time / self.speed
        if not self.handle.is_running():
            return
        if self.max_s is not None and time.time() - self.start > self.max_s:
            self.close()
            return
        self.handle.sync()
        ahead = data.time / self.speed - (time.time() - self.start)
        if ahead > 0:
            time.sleep(ahead)

    def wait_until_closed(self) -> None:
        """Keep the window open on the final state until the user closes it (not when max_s is set)."""
        if self.handle is None or self.max_s is not None:
            return
        while self.handle.is_running():
            self.handle.sync()
            time.sleep(0.05)

    def close(self) -> None:
        if self.handle is not None and self.handle.is_running():
            self.handle.close()
