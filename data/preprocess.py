from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import trimesh

IMG_SIZE = 224


@dataclass
class ViewRender:
    silhouette: np.ndarray
    depth: np.ndarray

    def two_channel(self) -> np.ndarray:
        stacked = np.stack([self.silhouette, self.depth], axis=0)
        return stacked.astype(np.float32)


def load_image(path: str | Path, color: bool = True) -> np.ndarray:
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(str(path), flag)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return img


def resize_channel(channel: np.ndarray, image_size: int = IMG_SIZE) -> np.ndarray:
    return cv2.resize(channel, (image_size, image_size), interpolation=cv2.INTER_AREA)


def normalize_01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def to_silhouette(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - mask
    if np.sum(inv > 0) < np.sum(mask > 0):
        mask = inv
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return (mask.astype(np.float32) / 255.0).clip(0.0, 1.0)


def silhouette_to_pseudo_depth(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0.5).astype(np.uint8)
    if binary.max() == 0:
        return np.zeros_like(mask, dtype=np.float32)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist = normalize_01(dist)
    return (dist * binary).astype(np.float32)


def make_two_channel_input(mask: np.ndarray, depth: np.ndarray) -> np.ndarray:
    mask = resize_channel(mask)
    depth = resize_channel(depth)
    mask = (mask > 0.5).astype(np.float32)
    depth = normalize_01(depth) * mask
    return np.stack([mask, depth], axis=0).astype(np.float32)


def preprocess_single_image(path: str | Path) -> np.ndarray:
    img = load_image(path, color=True)
    sil = to_silhouette(img)
    depth = silhouette_to_pseudo_depth(sil)
    return make_two_channel_input(sil, depth)


def preprocess_bodym_silhouette(path: str | Path) -> np.ndarray:
    img = load_image(path, color=False)
    sil = normalize_01(img)
    sil = (sil > 0.5).astype(np.float32)
    sil = resize_channel(sil)
    depth = silhouette_to_pseudo_depth(sil)
    return make_two_channel_input(sil, depth)


def _normalize_vertices(vertices: np.ndarray) -> np.ndarray:
    verts = vertices.astype(np.float32).copy()
    verts -= verts.mean(axis=0, keepdims=True)
    max_extent = np.max(np.ptp(verts, axis=0))
    if max_extent < 1e-8:
        max_extent = 1.0
    verts /= max_extent
    return verts


def _rotate_vertices(verts: np.ndarray, view: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    view = view.lower()
    if view == "front":
        x = verts[:, 0]
        y = -verts[:, 1]
        d = verts[:, 2]
    elif view == "side":
        x = verts[:, 2]
        y = -verts[:, 1]
        d = verts[:, 0]
    else:
        raise ValueError("view must be 'front' or 'side'")
    return x, y, d


def _project_to_image(x: np.ndarray, y: np.ndarray, image_size: int) -> Tuple[np.ndarray, np.ndarray]:
    x = normalize_01(x)
    y = normalize_01(y)
    px = np.clip((x * (image_size - 1)).round().astype(np.int32), 0, image_size - 1)
    py = np.clip((y * (image_size - 1)).round().astype(np.int32), 0, image_size - 1)
    return px, py


def render_view_from_vertices(vertices: np.ndarray, view: str, image_size: int = IMG_SIZE, point_radius: int = 1) -> ViewRender:
    verts = _normalize_vertices(vertices)
    x, y, d = _rotate_vertices(verts, view=view)
    px, py = _project_to_image(x, y, image_size)
    d = normalize_01(d)

    sil = np.zeros((image_size, image_size), dtype=np.uint8)
    depth = np.zeros((image_size, image_size), dtype=np.float32)

    for xi, yi, di in zip(px.tolist(), py.tolist(), d.tolist()):
        if point_radius <= 0:
            sil[yi, xi] = 255
            depth[yi, xi] = max(depth[yi, xi], di)
        else:
            cv2.circle(sil, (xi, yi), point_radius, 255, -1)
            yy0 = max(0, yi - point_radius)
            yy1 = min(image_size, yi + point_radius + 1)
            xx0 = max(0, xi - point_radius)
            xx1 = min(image_size, xi + point_radius + 1)
            patch = depth[yy0:yy1, xx0:xx1]
            np.maximum(patch, di, out=patch)

    kernel = np.ones((3, 3), np.uint8)
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, kernel, iterations=2)
    sil = cv2.dilate(sil, kernel, iterations=1)
    mask = (sil > 0).astype(np.uint8)

    depth = cv2.GaussianBlur(depth, (5, 5), 0)
    depth *= mask
    depth = normalize_01(depth) * mask

    return ViewRender(silhouette=mask.astype(np.float32), depth=depth.astype(np.float32))


def load_vertices_from_3d_file(path: str | Path) -> np.ndarray:
    scene_or_mesh = trimesh.load(str(path), force="scene")
    if isinstance(scene_or_mesh, trimesh.Scene):
        vertices_list: List[np.ndarray] = []
        for geometry in scene_or_mesh.geometry.values():
            if hasattr(geometry, "vertices") and geometry.vertices is not None:
                vertices_list.append(np.asarray(geometry.vertices))
        if not vertices_list:
            raise ValueError(f"No vertices found in 3D asset: {path}")
        vertices = np.concatenate(vertices_list, axis=0)
    else:
        vertices = np.asarray(scene_or_mesh.vertices)
    if vertices.size == 0:
        raise ValueError(f"Empty vertex set in: {path}")
    return vertices.astype(np.float32)


def render_mesh_two_views(path: str | Path, image_size: int = IMG_SIZE) -> Dict[str, np.ndarray]:
    vertices = load_vertices_from_3d_file(path)
    front = render_view_from_vertices(vertices, view="front", image_size=image_size)
    side = render_view_from_vertices(vertices, view="side", image_size=image_size)
    return {"front": front.two_channel(), "side": side.two_channel()}


def load_cached_two_channel(path: str | Path) -> np.ndarray:
    arr = np.load(path)
    if arr.shape != (2, IMG_SIZE, IMG_SIZE):
        raise ValueError(f"Expected (2, {IMG_SIZE}, {IMG_SIZE}) at {path}, got {arr.shape}")
    return arr.astype(np.float32)
