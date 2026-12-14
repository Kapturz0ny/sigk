"""Prepared mesh records, item builders, and LightningDataModules."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import lightning as L
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.mesh.geometry import (
    edge_labels,
    edge_topology,
    graph_features,
    simplify,
    target_face_count,
    vertex_quadrics,
)
from src.mesh.operations import sample_with_normals
from src.utils import to_tensor


@dataclass
class PreparedMesh:
    """Prepared mesh pair together with pre-sampled original surface points."""

    name: str
    orig_mesh: trimesh.Trimesh
    dec_mesh: trimesh.Trimesh
    points: np.ndarray
    normals: np.ndarray

    @property
    def orig_vertices(self) -> np.ndarray:
        return np.asarray(self.orig_mesh.vertices, dtype=np.float64)

    @property
    def orig_faces(self) -> np.ndarray:
        return np.asarray(self.orig_mesh.faces, dtype=np.int64)

    @property
    def dec_vertices(self) -> np.ndarray:
        return np.asarray(self.dec_mesh.vertices, dtype=np.float64)

    @property
    def dec_faces(self) -> np.ndarray:
        return np.asarray(self.dec_mesh.faces, dtype=np.int64)


def load_records(split_dir: Path | str) -> list[PreparedMesh]:
    """Loads all prepared meshes from ``train`` or ``test`` split directory."""
    split_path = Path(split_dir)
    if not split_path.exists():
        raise FileNotFoundError(f"Prepared split directory not found: {split_path}")

    mesh_dirs = sorted(
        p for p in split_path.iterdir() if p.is_dir() and (p / "orig.ply").exists() and (p / "dec.ply").exists()
    )
    if not mesh_dirs:
        raise FileNotFoundError(
            f"No prepared meshes in {split_path}. Run `python -m src.mesh.operations data/raw data/processed`."
        )

    records: list[PreparedMesh] = []
    for mesh_dir in mesh_dirs:
        orig = trimesh.load(mesh_dir / "orig.ply", force="mesh", process=False)
        dec = trimesh.load(mesh_dir / "dec.ply", force="mesh", process=False)
        samples_path = mesh_dir / "samples.npz"
        if samples_path.exists():
            with np.load(samples_path) as data:
                pts, nrm = np.asarray(data["points"], dtype=np.float32), np.asarray(data["normals"], dtype=np.float32)
        else:
            pts, nrm = sample_with_normals(orig, 30000, seed=0)
            pts, nrm = np.asarray(pts, dtype=np.float32), np.asarray(nrm, dtype=np.float32)
        records.append(PreparedMesh(mesh_dir.name, orig, dec, pts, nrm))
    return records


def refine_item(record: PreparedMesh, V: np.ndarray, F: np.ndarray, ref_radius: float) -> dict[str, torch.Tensor]:
    """Builds the tensor dictionary consumed by ``RefineNetLitModule``."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
    graph = graph_features(V, F, vertex_quadrics(V, F))
    E, inv, _, hf, ff = edge_topology(F)

    edge_len = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    elen = np.maximum(edge_len, 1e-6)[:, None]

    sum_len = np.zeros(len(V))
    deg = np.zeros(len(V))
    min_len = np.full(len(V), np.inf)
    for col in (0, 1):
        np.add.at(sum_len, E[:, col], edge_len)
        np.add.at(deg, E[:, col], 1.0)
        np.minimum.at(min_len, E[:, col], edge_len)
    mean_len = sum_len / np.maximum(deg, 1.0)
    min_len = np.where(np.isfinite(min_len), min_len, mean_len)
    radius = np.maximum(np.minimum(ref_radius * mean_len, 0.35 * min_len), 1e-6)[:, None]

    other = hf != ff[inv]
    adj = np.column_stack([hf[other], ff[inv[other]]]) if other.any() else np.zeros((0, 2), dtype=np.int64)

    pts_orig = np.asarray(record.points, dtype=np.float64)
    nrm_orig = np.asarray(record.normals, dtype=np.float64)
    scale = np.maximum(mean_len, 1e-6)[:, None]

    closest_pts, dist_near, closest_faces = trimesh.proximity.closest_point(record.orig_mesh, V)
    vec_near = np.asarray(closest_pts, dtype=np.float64) - V
    nrm_near = np.asarray(record.orig_mesh.face_normals[closest_faces], dtype=np.float64)

    owner = cKDTree(V).query(pts_orig)[1]
    cnt = np.bincount(owner, minlength=len(V)).astype(np.float64)
    sum_pts, sum_nrm = np.zeros((len(V), 3)), np.zeros((len(V), 3))
    np.add.at(sum_pts, owner, pts_orig)
    np.add.at(sum_nrm, owner, nrm_orig)

    mean_offset = vec_near.copy()
    has_pts = cnt > 0
    mean_offset[has_pts] = sum_pts[has_pts] / cnt[has_pts, None] - V[has_pts]

    mean_nrm = nrm_near.copy()
    nrm_len = np.linalg.norm(sum_nrm, axis=1)
    good_nrm = nrm_len > 1e-6
    mean_nrm[good_nrm] = sum_nrm[good_nrm] / nrm_len[good_nrm, None]

    target_feats = np.column_stack(
        [
            np.clip(vec_near / scale, -2.0, 2.0),
            np.clip(mean_offset / scale, -2.0, 2.0),
            mean_nrm,
            np.clip(dist_near[:, None] / scale, 0.0, 2.0),
        ]
    ).astype(np.float32)
    X = np.concatenate([np.asarray(graph["X"], dtype=np.float32), target_feats], axis=1)

    return {
        "X": to_tensor(X),
        "E": to_tensor(E, dtype=torch.long),
        "V": to_tensor(V),
        "F": to_tensor(F, dtype=torch.long),
        "pts": to_tensor(record.points),
        "nrm": to_tensor(record.normals),
        "elen": to_tensor(elen),
        "radius": to_tensor(radius),
        "adj": to_tensor(adj, dtype=torch.long),
    }


def _unwrap_single(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return batch[0]


def _edge_tensors(X, E, Xe, logq, ids, y) -> dict[str, torch.Tensor]:
    return {
        "X": to_tensor(X),
        "E": to_tensor(E, dtype=torch.long),
        "Xe": to_tensor(Xe),
        "logq": to_tensor(logq),
        "ids": to_tensor(ids, dtype=torch.long),
        "y": to_tensor(y),
    }


class _ListDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, items: list[dict[str, torch.Tensor]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.items[index]


class _GraphDataModule(L.LightningDataModule):
    """Shared DataLoader boilerplate for single-graph Lightning DataModules."""

    def __init__(self, num_workers: int = 0) -> None:
        super().__init__()
        self.num_workers = int(num_workers)
        self.train_dataset: _ListDataset | None = None
        self.val_dataset: _ListDataset | None = None

    def _loader(self, dataset: _ListDataset | None, shuffle: bool) -> DataLoader[dict[str, torch.Tensor]]:
        assert dataset is not None
        return DataLoader(
            dataset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=_unwrap_single,
        )

    def train_dataloader(self) -> DataLoader[dict[str, torch.Tensor]]:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[dict[str, torch.Tensor]]:
        return self._loader(self.val_dataset, shuffle=False)


class MeshDataModule(L.LightningDataModule):
    """Loads prepared train meshes and creates a stratified train/val split."""

    def __init__(self, processed_dir: Path | str, val_split: float = 0.1, num_workers: int = 0, seed: int = 0) -> None:
        super().__init__()
        self.processed_dir = Path(processed_dir)
        self.val_split = float(val_split)
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.train_items: list[PreparedMesh] = []
        self.val_items: list[PreparedMesh] = []

    def setup(self, stage: str | None = None) -> None:
        del stage
        if self.train_items:
            return

        records = load_records(self.processed_dir / "train")
        if self.val_split <= 0 or len(records) <= 1:
            self.train_items, self.val_items = list(records), []
            return

        rng = np.random.default_rng(self.seed)
        n_val = min(len(records) - 1, max(1, int(round(len(records) * self.val_split))))

        by_cat: dict[str, list[int]] = {}
        for idx, rec in enumerate(records):
            by_cat.setdefault(rec.name.rsplit("_", 1)[0], []).append(idx)

        buckets = [list(by_cat[cat]) for cat in sorted(by_cat)]
        for bucket in buckets:
            rng.shuffle(bucket)
        rng.shuffle(buckets)

        val_idx: set[int] = set()
        while len(val_idx) < n_val:
            picked = [bucket.pop() for bucket in buckets if len(bucket) > 1]
            if not picked:
                picked = [idx for bucket in buckets for idx in bucket]
            val_idx.update(picked[: n_val - len(val_idx)])

        self.train_items = [rec for idx, rec in enumerate(records) if idx not in val_idx]
        self.val_items = [rec for idx, rec in enumerate(records) if idx in val_idx]


class EdgeGraphDataModule(_GraphDataModule):
    """Generates and caches labeled edge-collapse graphs for ``EdgeNet``."""

    def __init__(
        self,
        train_items: list[PreparedMesh],
        val_items: list[PreparedMesh],
        labels_per_graph: int = 3000,
        keeps: tuple[float, ...] = (1.0, 0.5, 0.25),
        cache_dir: Path | str | None = None,
        num_workers: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__(num_workers)
        self.train_items = train_items
        self.val_items = val_items
        self.labels_per_graph = int(labels_per_graph)
        self.keeps = tuple(float(k) for k in keeps)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.seed = int(seed)

    def _cache_path(self, name: str, keep: float) -> Path | None:
        if self.cache_dir is None:
            return None
        tag = f"{int(round(keep * 1000)):04d}"
        return self.cache_dir / f"{name}_v2_k{tag}_n{self.labels_per_graph}_s{self.seed}.npz"

    def _load_or_build(
        self,
        record: PreparedMesh,
        keep: float,
        tree: cKDTree | None,
    ) -> tuple[dict[str, torch.Tensor] | None, cKDTree | None]:
        cache_path = self._cache_path(record.name, keep)
        if cache_path is not None and cache_path.exists():
            with np.load(cache_path) as d:
                if len(d["ids"]) == 0:
                    return None, tree
                return _edge_tensors(d["X"], d["E"], d["Xe"], d["logq"], d["ids"], d["y"]), tree

        if keep >= 1.0:
            V, F = record.orig_vertices, record.orig_faces
        else:
            V, F = simplify(record.orig_vertices, record.orig_faces, target_face_count(len(record.orig_faces), keep))

        graph = graph_features(V, F, vertex_quadrics(V, F))
        if tree is None:
            tree = cKDTree(record.points)

        tag = f"{record.name}_{int(round(keep * 1000)):04d}".encode()
        sample_seed = (self.seed + zlib.crc32(tag)) & 0xFFFFFFFF
        ids, y = edge_labels(V, F, graph, record.points, record.normals, tree, self.labels_per_graph, seed=sample_seed)
        if len(ids) == 0:
            return None, tree

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp.npz")
            with open(tmp, "wb") as f:
                np.savez(
                    f,
                    X=np.asarray(graph["X"], dtype=np.float32),
                    E=np.asarray(graph["E"], dtype=np.int64),
                    Xe=np.asarray(graph["Xe"], dtype=np.float32),
                    logq=np.asarray(graph["logq"], dtype=np.float32),
                    ids=np.asarray(ids, dtype=np.int64),
                    y=np.asarray(y, dtype=np.float32),
                )
            tmp.replace(cache_path)

        return _edge_tensors(graph["X"], graph["E"], graph["Xe"], graph["logq"], ids, y), tree

    def _build(self, records: list[PreparedMesh], desc: str) -> _ListDataset:
        items: list[dict[str, torch.Tensor]] = []
        for record in tqdm(records, desc=desc, disable=not records):
            tree: cKDTree | None = None
            for keep in self.keeps:
                item, tree = self._load_or_build(record, keep, tree)
                if item is not None:
                    items.append(item)
        return _ListDataset(items)

    def setup(self, stage: str | None = None) -> None:
        del stage
        if self.train_dataset is not None:
            return
        self.train_dataset = self._build(self.train_items, "Building EdgeNet train graphs")
        self.val_dataset = self._build(self.val_items, "Building EdgeNet val graphs")


class RefineDataModule(_GraphDataModule):
    """Builds EdgeNet-simplified meshes and refinement items for ``RefineNet``."""

    def __init__(
        self,
        train_items: list[PreparedMesh],
        val_items: list[PreparedMesh],
        score_fn: Callable[[dict[str, np.ndarray | object]], np.ndarray],
        keeps: tuple[float, ...] = (0.06, 0.10, 0.14),
        val_keeps: tuple[float, ...] = (0.10,),
        min_faces: int = 4,
        ref_radius: float = 0.15,
        num_workers: int = 0,
    ) -> None:
        super().__init__(num_workers)
        self.train_items = train_items
        self.val_items = val_items
        self.score_fn = score_fn
        self.keeps = tuple(float(k) for k in keeps)
        self.val_keeps = tuple(float(k) for k in val_keeps)
        self.min_faces = int(min_faces)
        self.ref_radius = float(ref_radius)

    def _build(self, records: list[PreparedMesh], keeps: tuple[float, ...], desc: str) -> _ListDataset:
        items: list[dict[str, torch.Tensor]] = []
        for record in tqdm(records, desc=desc, disable=not records):
            pts, nrm = to_tensor(record.points), to_tensor(record.normals)
            for keep in keeps:
                target = target_face_count(len(record.orig_faces), keep, min_faces=self.min_faces)
                V, F = simplify(record.orig_vertices, record.orig_faces, target, score_fn=self.score_fn)
                item = refine_item(record, V, F, self.ref_radius)
                item["pts"], item["nrm"] = pts, nrm
                items.append(item)
        return _ListDataset(items)

    def setup(self, stage: str | None = None) -> None:
        del stage
        if self.train_dataset is not None:
            return
        self.train_dataset = self._build(self.train_items, self.keeps, "Simplifying RefineNet train meshes")
        self.val_dataset = self._build(self.val_items, self.val_keeps, "Simplifying RefineNet val meshes")
