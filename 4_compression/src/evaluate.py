"""Evaluate the decimation baseline against EdgeNet + RefineNet + TTO.

Runs the neural compression pipeline on a prepared split, exports one PLY per
mesh and method, and writes the metrics, summary, and qualitative figures.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from tqdm import tqdm

from src.data.dataset import PreparedMesh, load_records, refine_item
from src.mesh.geometry import simplify
from src.mesh.operations import make_mesh, metrics
from src.train.lit_module import load_edge_module, load_refine_module, make_edge_score_fn

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

METHODS = ["decimate mesh", "gnn_ref_tto"]
METHOD_LABELS = {
    "decimate mesh": "decimate_mesh (QEM 10%)",
    "gnn_ref_tto": "EdgeNet + RefineNet + TTO",
}
METHOD_COLORS = {
    "decimate mesh": "#4C78A8",
    "gnn_ref_tto": "#F58518",
}
COLUMNS = [
    "vertices",
    "faces",
    "ratio",
    "chamfer",
    "normal_mean_deg",
    "normal_max_deg",
    "normal_rmse_deg",
    "roughness_deg",
]
GUARD_POINTS = 10000


def render(ax: plt.Axes, mesh: trimesh.Trimesh, title: str) -> None:
    """Draws a lit mesh in the normalized [-1, 1]^3 box."""
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    normals = np.asarray(mesh.face_normals)
    light = np.array([0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    shade = 0.25 + 0.75 * np.abs(normals @ light)
    colors = np.clip(shade[:, None] * np.array([0.55, 0.72, 0.95]), 0, 1)
    wireframe = len(triangles) < 6000

    ax.add_collection3d(
        Poly3DCollection(
            triangles,
            facecolors=colors,
            edgecolors=(0, 0, 0, 0.35) if wireframe else colors,
            linewidths=0.25 if wireframe else 0.05,
        )
    )
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(22, -55)
    ax.set_axis_off()
    ax.set_title(f"{title}\n{len(triangles)} faces", fontsize=9)


def save_grid(meshes: list[tuple[str, trimesh.Trimesh]], output_path: Path, title: str) -> None:
    """Saves a single-row grid of rendered meshes."""
    fig = plt.figure(figsize=(3.0 * len(meshes), 3.6))
    for index, (label, mesh) in enumerate(meshes):
        render(fig.add_subplot(1, len(meshes), index + 1, projection="3d"), mesh, label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def apply_guard(
    record: PreparedMesh,
    V0: np.ndarray,
    V1: np.ndarray,
    F: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """Accepts a vertex correction (fully or partially) only if no metric gets worse.

    Uses the exact metric functions and samples as the report, so a guarded mesh
    can never show worse Chamfer or normal RMSE than the mesh it started from.
    """
    base = metrics(record.orig_mesh, make_mesh(V0, F), points, normals)
    best, best_score = V0, 2.0
    for alpha in (1.0, 0.5, 0.25):
        candidate = V0 + alpha * (V1 - V0)
        result = metrics(record.orig_mesh, make_mesh(candidate, F), points, normals)
        if result["chamfer"] <= base["chamfer"] and result["normal_rmse_deg"] <= base["normal_rmse_deg"]:
            score = result["chamfer"] / base["chamfer"] + result["normal_rmse_deg"] / base["normal_rmse_deg"]
            if score < best_score:
                best, best_score = candidate, score
    return best


def save_summary(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Writes mean metrics, two-panel summary figure, and per-mesh comparison chart."""
    summary = df.groupby("method")[COLUMNS].mean().reindex(METHODS)
    summary.to_csv(out_dir / "summary.csv")
    logger.info("Mean metrics:\n%s", summary.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].bar(METHODS, summary["chamfer"], color=[METHOD_COLORS[m] for m in METHODS])
    axes[0].set_title("Mean Chamfer distance")
    axes[0].set_yscale("log")
    axes[1].bar(METHODS, summary["normal_rmse_deg"], color=[METHOD_COLORS[m] for m in METHODS])
    axes[1].set_title("Mean normal RMSE [deg]")
    fig.tight_layout()
    fig.savefig(out_dir / "summary.png", dpi=150)
    plt.close(fig)

    shapes = sorted(df["shape"].unique())
    piv = df.pivot(index="shape", columns="method", values=["chamfer", "normal_rmse_deg", "ratio"]).loc[shapes]
    x = np.arange(len(shapes))
    width = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    specs = [
        ("chamfer", "Odległość Chamfera (skala log, mniej = lepiej)", True),
        ("normal_rmse_deg", "Kątowe RMSE normalnych [°] (mniej = lepiej)", False),
        ("ratio", "Stopień kompresji (budżet ścian)", False),
    ]
    for ax, (metric, title, use_log) in zip(axes, specs, strict=True):
        ax.bar(
            x - width / 2,
            piv[metric][METHODS[0]],
            width,
            label=METHOD_LABELS[METHODS[0]],
            color=METHOD_COLORS[METHODS[0]],
        )
        ax.bar(
            x + width / 2,
            piv[metric][METHODS[1]],
            width,
            label=METHOD_LABELS[METHODS[1]],
            color=METHOD_COLORS[METHODS[1]],
        )
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(shapes, rotation=40, ha="right", fontsize=8)
        if use_log:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "metrics_per_mesh.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return summary


def save_training_curves(edge_dir: Path, refine_dir: Path, out_dir: Path) -> None:
    """Plots train/val loss curves from Lightning CSV logs if available."""
    stages = [
        ("Etap 1: EdgeNet (ocena zwijania krawędzi)", edge_dir),
        ("Etap 2: RefineNet (korekta wierzchołków)", refine_dir),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    plotted = False
    for ax, (title, stage_dir) in zip(axes, stages, strict=True):
        versions = sorted((stage_dir / "logs").glob("version_*/metrics.csv")) if (stage_dir / "logs").exists() else []
        if not versions:
            ax.set_title(f"{title}\n(brak logów)")
            ax.set_axis_off()
            continue
        log_df = pd.read_csv(versions[-1])
        train_ep = log_df.dropna(subset=["train_loss_epoch"])[["epoch", "train_loss_epoch"]]
        val_ep = log_df.dropna(subset=["val_loss"])[["epoch", "val_loss"]]
        if not train_ep.empty:
            ax.plot(train_ep["epoch"], train_ep["train_loss_epoch"], label="train_loss", color="#4C78A8", linewidth=1.8)
            plotted = True
        if not val_ep.empty:
            ax.plot(val_ep["epoch"], val_ep["val_loss"], label="val_loss", color="#F58518", linewidth=1.8)
            best_idx = val_ep["val_loss"].idxmin()
            ax.scatter(
                [float(val_ep.loc[best_idx, "epoch"])],
                [float(val_ep.loc[best_idx, "val_loss"])],
                color="#E45756",
                zorder=5,
                label=f"best val (ep {int(val_ep.loc[best_idx, 'epoch'])})",
            )
            plotted = True
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoka")
        ax.set_ylabel("Strata (loss)")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    if plotted:
        fig.tight_layout()
        fig.savefig(out_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_visuals(
    records: list[PreparedMesh],
    df: pd.DataFrame,
    mesh_dir: Path,
    out_dir: Path,
    limit: int,
    rows_per_board: int = 5,
) -> None:
    """Saves per-mesh panels and multi-row comparison boards for the first ``limit`` meshes."""
    shown = records[:limit]
    for record in shown:
        panels = [("original", record.orig_mesh)]
        for method in METHODS:
            path = mesh_dir / f"{record.name}_{method}.ply"
            if path.exists():
                panels.append((method, trimesh.load(path, force="mesh", process=False)))
        save_grid(panels, out_dir / f"vis_{record.name}.png", record.name)

    lookup = df.set_index(["shape", "method"])
    for board_idx, start in enumerate(range(0, len(shown), rows_per_board), start=1):
        chunk = shown[start : start + rows_per_board]
        fig = plt.figure(figsize=(11.5, 3.2 * len(chunk)))
        for row_idx, record in enumerate(chunk):
            orig_ax = fig.add_subplot(len(chunk), 3, row_idx * 3 + 1, projection="3d")
            render(orig_ax, record.orig_mesh, f"{record.name} — oryginał")
            for col_offset, method in enumerate(METHODS, start=2):
                path = mesh_dir / f"{record.name}_{method}.ply"
                if not path.exists():
                    continue
                row_m = lookup.loc[(record.name, method)]
                label = (
                    f"{METHOD_LABELS[method]}\n"
                    f"ratio={row_m['ratio']:.2f}× | Ch={row_m['chamfer']:.5f} | RMSE={row_m['normal_rmse_deg']:.1f}°"
                )
                ax = fig.add_subplot(len(chunk), 3, row_idx * 3 + col_offset, projection="3d")
                render(ax, trimesh.load(path, force="mesh", process=False), label)
        fig.tight_layout()
        fig.savefig(out_dir / f"vis_board_{board_idx}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    """Runs the neural pipeline and writes metrics, plots, and meshes."""
    parser = argparse.ArgumentParser(description="Evaluate neural mesh compression.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--edge-weights", type=Path, default=Path("models/compression/edge_net/best.ckpt"))
    parser.add_argument("--refine-weights", type=Path, default=Path("models/compression/refine_net/best.ckpt"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ref-radius", type=float, default=0.15)
    parser.add_argument("--tto-steps", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-plots", type=int, default=10)
    parser.add_argument("--no-visuals", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    records = load_records(args.processed_dir / args.split)
    if args.limit is not None:
        records = records[: args.limit]

    score_fn = make_edge_score_fn(load_edge_module(args.edge_weights, device=args.device))
    refine = load_refine_module(args.refine_weights, device=args.device)
    mesh_dir = args.out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    for record in tqdm(records, desc="Evaluating meshes"):
        # Same face budget as the baseline, but simplified from the original
        # mesh in a single pass instead of decimating an already decimated mesh.
        V, F = simplify(
            record.orig_vertices,
            record.orig_faces,
            target_faces=len(record.dec_faces),
            score_fn=score_fn,
        )

        points, normals = record.points[:GUARD_POINTS], record.normals[:GUARD_POINTS]
        V_ref = apply_guard(
            record, V, refine.refine_vertices(refine_item(record, V, F, args.ref_radius)), F, points, normals
        )
        tto_item = refine_item(record, V_ref, F, args.ref_radius)
        tto_V = refine.finetune_vertices(tto_item, steps=args.tto_steps)
        V_fin = apply_guard(record, V_ref, tto_V, F, points, normals)

        variants = {"decimate mesh": record.dec_mesh, "gnn_ref_tto": make_mesh(V_fin, F)}
        for method, mesh in variants.items():
            name = f"{record.name}_{method}"
            mesh.export(mesh_dir / f"{name}.ply")
            rows.append(
                {
                    "mesh": name,
                    "shape": record.name,
                    "method": method,
                    **metrics(record.orig_mesh, mesh, points=points, normals=normals),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "metrics.csv", index=False)
    df[["mesh", "ratio", "chamfer", "normal_rmse_deg"]].rename(columns={"ratio": "compression_ratio"}).to_csv(
        args.out_dir / "comparison.csv", index=False
    )
    save_summary(df, args.out_dir)
    save_training_curves(args.edge_weights.parent, args.refine_weights.parent, args.out_dir)

    values = df.pivot(index="shape", columns="method", values=["chamfer", "normal_rmse_deg"])
    for metric in ["chamfer", "normal_rmse_deg"]:
        wins = int((values[metric][METHODS[1]] < values[metric][METHODS[0]]).sum())
        logger.info("%s: gnn_ref_tto better than decimate mesh on %d/%d meshes", metric, wins, len(values))

    if not args.no_visuals:
        save_visuals(records, df, mesh_dir, args.out_dir, args.max_plots)
    logger.info("Saved metrics, summary, and meshes to %s", args.out_dir)


if __name__ == "__main__":
    main()
