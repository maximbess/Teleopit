"""Two fixed MuJoCo cameras. Both stand on the climb side of the A-frame."""

from __future__ import annotations

import io

import imageio.v2 as imageio
import mujoco
import numpy as np

# Azimuth 0 looks straight at the climb face. ±60° are the left and right
# sides. The look-at point is the middle of the A-frame; distance is fitted
# per frame so the ladder and the robot fill the image, then the frame is
# cropped to that content.
_LOOK_AT = np.array([0.0, 0.0, 1.4])
_ELEVATION = -8.0
_FOVY = 48.0
_LEFT = {"azimuth": -60.0}
_RIGHT = {"azimuth": 60.0}
_RED = np.array([1.0, 0.15, 0.1, 0.95])
_BLUE = np.array([0.15, 0.35, 1.0, 0.95])


class PoseViewer:
    def __init__(self, model: mujoco.MjModel, *, port: int, width: int, height: int) -> None:
        del port
        self._width = width
        self._height = height
        self._model = model
        self._model.vis.global_.fovy = _FOVY
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._camera = mujoco.MjvCamera()

    def capture(
        self,
        data: mujoco.MjData,
        latched: tuple[bool, bool],
    ) -> tuple[bytes, bytes]:
        left = self._grab(data, latched, _LEFT["azimuth"])
        right = self._grab(data, latched, _RIGHT["azimuth"])
        return left, right

    def close(self) -> None:
        renderer = getattr(self, "_renderer", None)
        if renderer is not None:
            renderer.close()

    def _grab(
        self,
        data: mujoco.MjData,
        latched: tuple[bool, bool],
        azimuth: float,
    ) -> bytes:
        points = _content_points(self._model, data)
        distance = _fit_distance(
            points,
            azimuth=azimuth,
            width=self._width,
            height=self._height,
        )
        mujoco.mjv_defaultFreeCamera(self._model, self._camera)
        self._camera.lookat[:] = _LOOK_AT
        self._camera.distance = distance
        self._camera.azimuth = azimuth
        self._camera.elevation = _ELEVATION
        self._renderer.update_scene(data, camera=self._camera)
        self._mark_hands(data, latched)
        image = np.asarray(self._renderer.render())
        image = _crop_to_points(image, points, azimuth=azimuth, distance=distance)
        buffer = io.BytesIO()
        imageio.imwrite(buffer, image, format="jpeg")
        return buffer.getvalue()

    def _mark_hands(self, data: mujoco.MjData, latched: tuple[bool, bool]) -> None:
        scene = self._renderer.scene
        for hand, closed in zip(("left", "right"), latched, strict=True):
            if scene.ngeom >= scene.maxgeom:
                return
            site_id = mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_SITE, f"{hand}_grip_site"
            )
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.04, 0.0, 0.0]),
                np.array(data.site_xpos[site_id]),
                np.eye(3).flatten(),
                _RED if closed else _BLUE,
            )
            scene.ngeom += 1


def _content_points(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Corners of every geom except the ground plane."""

    points: list[np.ndarray] = []
    for geom_id in range(model.ngeom):
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if "terrain" in name or "floor" in name:
            continue
        center_local = np.asarray(model.geom_aabb[geom_id, :3], dtype=float)
        half = np.asarray(model.geom_aabb[geom_id, 3:], dtype=float)
        if float(np.max(half)) <= 1e-8:
            half = np.full(3, float(model.geom_rbound[geom_id]))
        rotation = np.asarray(data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
        center = np.asarray(data.geom_xpos[geom_id], dtype=float) + rotation @ center_local
        for corner in np.stack(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]), -1).reshape(-1, 3):
            points.append(center + rotation @ (corner * half))
    return np.stack(points)


def _camera_axes(azimuth: float, distance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    azimuth_rad = np.deg2rad(azimuth)
    elevation_rad = np.deg2rad(_ELEVATION)
    forward = np.array(
        [
            np.cos(elevation_rad) * np.cos(azimuth_rad),
            np.cos(elevation_rad) * np.sin(azimuth_rad),
            np.sin(elevation_rad),
        ]
    )
    position = _LOOK_AT - distance * forward
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, right, up, forward


def _project(
    points: np.ndarray,
    *,
    azimuth: float,
    distance: float,
    width: int,
    height: int,
) -> np.ndarray:
    position, right, up, forward = _camera_axes(azimuth, distance)
    relative = points - position
    depth = relative @ forward
    tan_half_fovy = np.tan(np.deg2rad(_FOVY) / 2.0)
    tan_half_fovx = tan_half_fovy * width / height
    pixels = np.empty((len(points), 2))
    pixels[:, 0] = (0.5 + 0.5 * (relative @ right) / depth / tan_half_fovx) * width
    pixels[:, 1] = (0.5 - 0.5 * (relative @ up) / depth / tan_half_fovy) * height
    return pixels


def _fit_distance(points: np.ndarray, *, azimuth: float, width: int, height: int) -> float:
    """Closest camera that still keeps every content point inside the frame."""

    margin_x = 0.03 * width
    margin_y = 0.03 * height
    near, far = 1.6, 9.0
    for _ in range(16):
        distance = 0.5 * (near + far)
        pixels = _project(points, azimuth=azimuth, distance=distance, width=width, height=height)
        inside = (
            np.all(pixels[:, 0] >= margin_x)
            and np.all(pixels[:, 0] <= width - margin_x)
            and np.all(pixels[:, 1] >= margin_y)
            and np.all(pixels[:, 1] <= height - margin_y)
        )
        if inside:
            far = distance
        else:
            near = distance
    return far


def _crop_to_points(
    image: np.ndarray,
    points: np.ndarray,
    *,
    azimuth: float,
    distance: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    pixels = _project(points, azimuth=azimuth, distance=distance, width=width, height=height)
    pad_x = max(8, int(0.015 * (pixels[:, 0].max() - pixels[:, 0].min())))
    pad_y = max(8, int(0.015 * (pixels[:, 1].max() - pixels[:, 1].min())))
    x0 = max(0, int(np.floor(pixels[:, 0].min())) - pad_x)
    x1 = min(width, int(np.ceil(pixels[:, 0].max())) + pad_x)
    y0 = max(0, int(np.floor(pixels[:, 1].min())) - pad_y)
    y1 = min(height, int(np.ceil(pixels[:, 1].max())) + pad_y)
    return image[y0:y1, x0:x1]
