"""Offscreen frames and the interactive viewer, both on_step callbacks of run_grasp (frames need
OpenGL: set MUJOCO_GL=egl or osmesa if the default fails)."""
from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

# (azimuth [deg], elevation [deg], distance [m]), looking at the origin
VIEWS = {"front": (90.0, -10.0, 0.26), "oblique": (135.0, -25.0, 0.28), "close": (105.0, -15.0, 0.11)}


def camera(view: str) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = VIEWS[view]
    cam.lookat[:] = 0.0
    return cam


class FrameRecorder:
    """Saves PNG frames of the given views at the given simulation times."""

    def __init__(self, out_dir: Path, times_s, views, prefix: str):
        self.out_dir, self.times, self.views, self.prefix = Path(out_dir), sorted(times_s), views, prefix
        self.renderer, self.saved = None, []

    def __call__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        import matplotlib.image

        if not self.times or data.time < self.times[0]:
            return
        self.times.pop(0)
        self.renderer = self.renderer or mujoco.Renderer(model, height=720, width=960)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for view in self.views:
            self.renderer.update_scene(data, camera(view))
            self.saved.append(self.out_dir / f"{self.prefix}_t{data.time:05.2f}s_{view}.png")
            matplotlib.image.imsave(self.saved[-1], np.ascontiguousarray(self.renderer.render()))

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()


class LiveViewer:
    """MuJoCo's interactive viewer at `speed` times real time, closed after max_s if given."""

    def __init__(self, speed: float = 1.0, max_s: float | None = None):
        self.speed, self.max_s, self.handle, self.start = speed, max_s, None, 0.0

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
            return self.close()
        self.handle.sync()
        time.sleep(max(data.time / self.speed - (time.time() - self.start), 0.0))

    def wait_until_closed(self) -> None:
        """Keep the window open on the final state until the user closes it (not when max_s is set)."""
        while self.handle is not None and self.max_s is None and self.handle.is_running():
            self.handle.sync()
            time.sleep(0.05)

    def close(self) -> None:
        if self.handle is not None and self.handle.is_running():
            self.handle.close()
