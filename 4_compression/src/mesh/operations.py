"""Trimesh-based mesh operations: decimation, sampling, and file/metric helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from src.mesh.geometry import roughness


def decimate_mesh(
    input_path: Path | str,
    output_path: Path | str,
    ratio: float = 0.10,
    normalize: bool = True,
) -> trimesh.Trimesh:
    mesh = trimesh.load(input_path, force="mesh")

    # 1. Clean mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    # 2. Compute the target face count
    current_faces = len(mesh.faces)
    target_faces = int(current_faces * ratio)
    if target_faces < 4:
        raise ValueError(f"Mesh is too small to decimate further (currently {current_faces} faces).")

    # 3.  Quadric Error Metrics (QEM) decimation
    simplified = mesh.simplify_quadric_decimation(face_count=target_faces)

    # 4.  Optional normalization to [-1, 1]^3 bounding box
    if normalize:
        simplified.vertices -= simplified.bounding_box.centroid
        max_extent = simplified.extents.max()
        if max_extent > 0:
            simplified.vertices /= max_extent / 2.0

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    simplified.export(output_path)
    return simplified


def sample_with_normals(
    mesh: trimesh.Trimesh,
    n: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Samples points uniformly on the surface together with their face normals."""
    points, face_indices = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(points), np.asarray(mesh.face_normals[face_indices])


def make_mesh(V: np.ndarray, F: np.ndarray) -> trimesh.Trimesh:
    """Builds a trimesh mesh without recomputing/merging the topology."""
    return trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)


def ply_size(mesh: trimesh.Trimesh) -> int:
    """Returns the size in bytes of a binary PLY export (vertices and faces only)."""
    return len(
        trimesh.exchange.ply.export_ply(
            mesh,
            encoding="binary",
            vertex_normal=False,
            include_attributes=False,
        )
    )


def metrics(
    orig: trimesh.Trimesh,
    comp: trimesh.Trimesh,
    points: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    samples: int = 20000,
) -> dict[str, float | int]:
    """Compression ratio, symmetric Chamfer, angular RMSE, and roughness.

    When ``points``/``normals`` are given they are used for the original-to-result
    error, so the reported numbers match the guard that accepts vertex updates.
    """
    pa = sample_with_normals(orig, samples, seed=1)[0] if points is None else np.asarray(points)
    pb = sample_with_normals(comp, samples, seed=2)[0]
    chamfer = np.mean(cKDTree(pb).query(pa)[0] ** 2) + np.mean(cKDTree(pa).query(pb)[0] ** 2)

    if points is None:
        sample_points, faces = trimesh.sample.sample_surface(orig, 10000, seed=3)
        n_orig = orig.face_normals[faces]
    else:
        sample_points, n_orig = np.asarray(points), np.asarray(normals)
    _, _, closest = trimesh.proximity.closest_point(comp, sample_points)
    n_comp = comp.face_normals[closest]
    valid = (np.linalg.norm(n_orig, axis=1) > 1e-6) & (np.linalg.norm(n_comp, axis=1) > 1e-6)
    dots = np.clip(np.sum(n_orig[valid] * n_comp[valid], axis=1), -1.0, 1.0)
    rmse = np.sqrt(np.mean(np.degrees(np.arccos(dots)) ** 2))

    return {
        "vertices": len(comp.vertices),
        "faces": len(comp.faces),
        "ratio": ply_size(orig) / ply_size(comp),
        "chamfer": float(chamfer),
        "normal_rmse_deg": float(rmse),
        "roughness_deg": roughness(np.asarray(comp.vertices), np.asarray(comp.faces)),
    }


def main() -> None:
    """CLI wrapper for standalone decimation: python -m src.mesh.operations in.ply out.ply."""
    parser = argparse.ArgumentParser(description="Decimate a mesh with QEM.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--ratio", type=float, default=0.10)
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    decimate_mesh(
        args.input_path,
        args.output_path,
        ratio=args.ratio,
        normalize=not args.no_normalize,
    )


if __name__ == "__main__":
    main()
