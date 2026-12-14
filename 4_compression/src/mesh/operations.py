"""Trimesh-based mesh operations: decimation, sampling, and file/metric helpers."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm

from src.mesh.geometry import roughness

logger = logging.getLogger(__name__)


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


def compute_normal_error(
    mesh_orig: trimesh.Trimesh,
    mesh_comp: trimesh.Trimesh,
    num_samples: int = 10000,
    points: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    seed: int | None = None,
) -> dict[str, float]:
    if points is None or normals is None:
        # Sample strictly inside faces (avoiding edges/vertices where face assignment is ambiguous)
        sample_points, face_indices = trimesh.sample.sample_surface(mesh_orig, num_samples, seed=seed)
        normals_orig = mesh_orig.face_normals[face_indices]
    else:
        sample_points = np.asarray(points)
        normals_orig = np.asarray(normals)

    # Find closest points on the compressed mesh
    _, _, closest_faces = trimesh.proximity.closest_point(mesh_comp, sample_points)
    normals_comp = mesh_comp.face_normals[closest_faces]

    # Filter out zero-length normals
    valid = (np.linalg.norm(normals_orig, axis=1) > 1e-6) & (np.linalg.norm(normals_comp, axis=1) > 1e-6)
    normals_orig = normals_orig[valid]
    normals_comp = normals_comp[valid]

    dot_products = np.sum(normals_orig * normals_comp, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dot_products))

    return {
        "mean_angle_deg": float(np.mean(angles_deg)),
        "max_angle_deg": float(np.max(angles_deg)),
        "rmse_angle_deg": float(np.sqrt(np.mean(angles_deg**2))),
    }


def metrics(
    orig: trimesh.Trimesh,
    comp: trimesh.Trimesh,
    points: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    samples: int = 20000,
) -> dict[str, float | int]:
    """Compression ratio, symmetric Chamfer, normal errors, and roughness.

    When ``points``/``normals`` are given they are used for the original-to-result
    error, so the reported numbers match the guard that accepts vertex updates.
    """
    pa = sample_with_normals(orig, samples, seed=1)[0] if points is None else np.asarray(points)
    pb = sample_with_normals(comp, samples, seed=2)[0]
    chamfer = np.mean(cKDTree(pb).query(pa)[0] ** 2) + np.mean(cKDTree(pa).query(pb)[0] ** 2)

    normal_err = compute_normal_error(orig, comp, num_samples=10000, points=points, normals=normals, seed=3)

    return {
        "vertices": len(comp.vertices),
        "faces": len(comp.faces),
        "ratio": ply_size(orig) / ply_size(comp),
        "chamfer": float(chamfer),
        "normal_mean_deg": normal_err["mean_angle_deg"],
        "normal_max_deg": normal_err["max_angle_deg"],
        "normal_rmse_deg": normal_err["rmse_angle_deg"],
        "roughness_deg": roughness(np.asarray(comp.vertices), np.asarray(comp.faces)),
    }


def _mesh_sort_key(path: Path) -> tuple[int, str]:
    """Extracts the trailing numeric ID from a mesh filename (e.g. chair_0984 -> 984)."""
    matches = re.findall(r"\d+", path.stem)
    return (int(matches[-1]) if matches else -1, path.name)


def _load_and_clean(path: Path) -> trimesh.Trimesh:
    """Loads a mesh and applies the same cleanup steps as ``decimate_mesh``."""
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def prepare_dataset(
    raw_dir: Path | str,
    processed_dir: Path | str,
    ratio: float = 0.10,
    normalize: bool = True,
    num_samples: int = 30000,
    seed: int = 0,
) -> None:
    raw_path = Path(raw_dir)
    out_root = Path(processed_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_path}")

    categories = sorted(
        path
        for path in raw_path.iterdir()
        if path.is_dir() and not path.name.startswith(".") and any(path.glob("*.off"))
    )
    if not categories:
        raise FileNotFoundError(f"No category folders with .off files found in {raw_path}")

    tasks: list[tuple[str, Path]] = []
    n_train = n_test = 0
    for category in categories:
        files = sorted(category.glob("*.off"), key=_mesh_sort_key)
        if len(files) < 2:
            raise ValueError(f"Category {category.name} needs at least 2 meshes, found {len(files)}.")
        tasks.extend(("train", file) for file in files[:-1])
        tasks.append(("test", files[-1]))
        n_train += len(files) - 1
        n_test += 1

    for split, mesh_path in tqdm(tasks, desc="Preparing meshes"):
        mesh_dir = out_root / split / mesh_path.stem
        mesh_dir.mkdir(parents=True, exist_ok=True)

        orig = _load_and_clean(mesh_path)
        centroid = np.asarray(orig.bounding_box.centroid, dtype=np.float64)
        max_extent = float(orig.extents.max())

        dec_path = mesh_dir / "dec.ply"
        dec = decimate_mesh(mesh_path, dec_path, ratio=ratio, normalize=False)

        if normalize:
            orig.vertices = np.asarray(orig.vertices, dtype=np.float64) - centroid
            dec.vertices = np.asarray(dec.vertices, dtype=np.float64) - centroid
            if max_extent > 0:
                scale = max_extent / 2.0
                orig.vertices /= scale
                dec.vertices /= scale
            dec.export(dec_path)

        orig.export(mesh_dir / "orig.ply")

        points, normals = sample_with_normals(orig, num_samples, seed=seed)
        np.savez(
            mesh_dir / "samples.npz",
            points=np.asarray(points, dtype=np.float32),
            normals=np.asarray(normals, dtype=np.float32),
        )

    logger.info("Prepared %d train and %d test meshes in %s", n_train, n_test, out_root)


def main() -> None:
    """CLI wrapper for single-mesh decimation or full dataset preparation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Decimate a mesh or prepare a raw dataset directory.")
    parser.add_argument("input_path", type=Path, nargs="?", default=Path("data/raw"))
    parser.add_argument("output_path", type=Path, nargs="?", default=Path("data/processed"))
    parser.add_argument("--ratio", type=float, default=0.10)
    parser.add_argument("--num-samples", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    if args.input_path.is_dir():
        prepare_dataset(
            args.input_path,
            args.output_path,
            ratio=args.ratio,
            normalize=not args.no_normalize,
            num_samples=args.num_samples,
            seed=args.seed,
        )
    else:
        decimate_mesh(
            args.input_path,
            args.output_path,
            ratio=args.ratio,
            normalize=not args.no_normalize,
        )


if __name__ == "__main__":
    main()
