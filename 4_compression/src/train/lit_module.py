"""LightningModules for EdgeNet and RefineNet."""

from __future__ import annotations

import copy
from pathlib import Path

import lightning as L
import numpy as np
import torch
import torch.nn.functional as TF
from scipy.spatial import cKDTree

from src.mesh.geometry import surface_error
from src.train.model import EdgeNet, RefineNet, augment
from src.utils import get_device, to_tensor


def sample_torch(V: torch.Tensor, F: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples ``n`` surface points and face normals from a differentiable mesh."""
    triangles = V[F]
    cross = torch.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
        dim=1,
    )
    area = cross.norm(dim=1)
    face_ids = torch.multinomial(area.detach() + 1e-12, n, replacement=True)
    r1 = torch.rand(n, 1, device=V.device).sqrt()
    r2 = torch.rand(n, 1, device=V.device)
    tri = triangles[face_ids]
    points = (1 - r1) * tri[:, 0] + r1 * (1 - r2) * tri[:, 1] + r1 * r2 * tri[:, 2]
    return points, TF.normalize(cross[face_ids], dim=1)


def nearest(a: torch.Tensor, b: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Returns nearest-neighbour indices from every point in ``a`` to ``b``."""
    with torch.no_grad():
        return torch.cat([torch.cdist(part, b).argmin(1) for part in a.split(chunk)])


class EdgeNetLitModule(L.LightningModule):
    """Trains EdgeNet with regression and pairwise ranking losses."""

    def __init__(
        self,
        hidden: int = 64,
        layers: int = 4,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 60,
        rank_margin: float = 0.1,
        rank_samples: int = 4096,
        use_augmentation: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = EdgeNet(hidden=hidden, layers=layers)

    def forward(
        self,
        X: torch.Tensor,
        E: torch.Tensor,
        Xe: torch.Tensor,
        logq: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(X, E, Xe, logq)

    def _loss(
        self,
        batch: dict[str, torch.Tensor],
        use_augmentation: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        X = batch["X"]
        if use_augmentation:
            X, _ = augment(X)

        predictions = self.model(X, batch["E"], batch["Xe"], batch["logq"])[batch["ids"]]
        targets = batch["y"]
        regression = TF.smooth_l1_loss(predictions, targets)

        count = min(self.hparams.rank_samples, len(predictions))
        i = torch.randint(len(predictions), (count,), device=predictions.device)
        j = torch.randint(len(predictions), (count,), device=predictions.device)
        difference = targets[i] - targets[j]
        sign = torch.sign(difference) * (difference.abs() > self.hparams.rank_margin)
        rank = (TF.softplus(-sign * (predictions[i] - predictions[j])) * sign.abs()).sum() / sign.abs().sum().clamp(
            min=1
        )
        return regression + rank, regression, rank

    def training_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        loss, regression, rank = self._loss(batch, use_augmentation=True)
        self.log("train_loss", loss, on_epoch=True, prog_bar=True, batch_size=1)
        self.log("train_reg", regression, on_epoch=True, batch_size=1)
        self.log("train_rank", rank, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        loss, regression, rank = self._loss(batch, use_augmentation=False)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=1)
        self.log("val_reg", regression, on_epoch=True, batch_size=1)
        self.log("val_rank", rank, on_epoch=True, batch_size=1)
        return loss

    def configure_optimizers(self) -> dict[str, object]:
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_epochs,
            eta_min=1e-6,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class RefineNetLitModule(L.LightningModule):
    """Trains RefineNet with Chamfer, normal, smoothness, and folding losses."""

    def __init__(
        self,
        hidden: int = 64,
        layers: int = 4,
        in_dim: int = 23,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 40,
        num_samples: int = 5000,
        knn_chunk: int = 2048,
        lambda_chamfer: float = 10.0,
        lambda_normal: float = 0.25,
        lambda_smooth: float = 0.2,
        lambda_flip: float = 1.0,
        lambda_crease: float = 0.5,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = RefineNet(hidden=hidden, layers=layers, in_dim=in_dim)

    def forward(self, X: torch.Tensor, E: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        return self.model(X, E, radius)

    def _compute_loss(
        self,
        net: RefineNet,
        item: dict[str, torch.Tensor],
        use_augmentation: bool,
    ) -> torch.Tensor:
        if use_augmentation:
            X, rotation = augment(item["X"])
        else:
            X = item["X"]
            rotation = torch.eye(3, device=X.device)

        displacement = net(X, item["E"], item["radius"]) @ rotation
        V = item["V"] + displacement

        sample_count = self.hparams.num_samples
        points, point_normals = sample_torch(V, item["F"], sample_count)
        idx = torch.randint(len(item["pts"]), (sample_count,), device=V.device)
        query, query_normals = item["pts"][idx], item["nrm"][idx]

        i = nearest(points, query, self.hparams.knn_chunk)
        j = nearest(query, points, self.hparams.knn_chunk)
        chamfer = ((points - query[i]) ** 2).sum(1).mean() + ((query - points[j]) ** 2).sum(1).mean()
        normal = (1 - (query_normals * point_normals[j]).sum(1)).mean() + (
            1 - (point_normals * query_normals[i]).sum(1)
        ).mean()

        E = item["E"]
        smooth = (((displacement[E[:, 0]] - displacement[E[:, 1]]) / item["elen"]) ** 2).sum(1).mean()

        def face_normals_areas(vertices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tri = vertices[item["F"]]
            cross = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
            area = cross.norm(dim=1)
            return cross / area.clamp(min=1e-12)[:, None], area

        normals_new, _ = face_normals_areas(V)
        normals_old, area_old = face_normals_areas(item["V"])
        weights = area_old / area_old.sum().clamp(min=1e-12)
        cos_flip = (normals_new * normals_old).sum(1)
        flip = TF.relu(0.95 - cos_flip).mean() + (weights * (1.0 - cos_flip)).sum()

        a, b = item["adj"][:, 0], item["adj"][:, 1]
        if len(a):
            crease = TF.relu((normals_old[a] * normals_old[b]).sum(1) - (normals_new[a] * normals_new[b]).sum(1)).mean()
        else:
            crease = flip * 0

        return (
            self.hparams.lambda_chamfer * chamfer
            + self.hparams.lambda_normal * normal
            + self.hparams.lambda_smooth * smooth
            + self.hparams.lambda_flip * flip
            + self.hparams.lambda_crease * crease
        )

    def training_step(self, item: dict[str, torch.Tensor]) -> torch.Tensor:
        loss = self._compute_loss(self.model, item, use_augmentation=True)
        self.log("train_loss", loss, on_epoch=True, prog_bar=True, batch_size=1)
        return loss

    def validation_step(self, item: dict[str, torch.Tensor]) -> torch.Tensor:
        loss = self._compute_loss(self.model, item, use_augmentation=False)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=1)
        return loss

    def configure_optimizers(self) -> dict[str, object]:
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_epochs,
            eta_min=1e-7,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    @torch.no_grad()
    def refine_vertices(self, item: dict[str, torch.Tensor]) -> np.ndarray:
        """Applies a single forward pass and returns the refined vertices on CPU."""
        self.eval()
        item = {key: value.to(self.device) for key, value in item.items()}
        displacement = self.model(item["X"], item["E"], item["radius"])
        return (item["V"] + displacement).cpu().numpy()

    def finetune_vertices(self, item: dict[str, torch.Tensor], steps: int = 200, lr: float = 5e-4) -> np.ndarray:
        """Test-time adaptation of a copy of RefineNet to a single mesh.

        Keeps the snapshot with the best guard score (Chamfer + normal error on the
        original surface samples), so TTO can only improve on its starting mesh.
        """
        item = {key: value.to(self.device) for key, value in item.items()}
        net = copy.deepcopy(self.model).train()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1), eta_min=lr / 10)

        pts, nrm = item["pts"][:10000].cpu().numpy(), item["nrm"][:10000].cpu().numpy()
        V0, F = item["V"].cpu().numpy(), item["F"].cpu().numpy()
        tree = cKDTree(pts)
        chamfer0, angle0 = surface_error(V0, F, pts, nrm, tree)
        best, best_score = V0, 2.0

        for step in range(steps):
            loss = self._compute_loss(net, item, use_augmentation=False)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % 25 != 0 and step != steps - 1:
                continue
            with torch.no_grad():
                V = (item["V"] + net(item["X"], item["E"], item["radius"])).cpu().numpy()
            chamfer, angle = surface_error(V, F, pts, nrm, tree)
            score = chamfer / max(chamfer0, 1e-12) + angle / max(angle0, 1e-12)
            if score < best_score:
                best, best_score = V, score
        return best


def make_edge_score_fn(module: EdgeNetLitModule, quantile: float = 0.25, penalty: float = 100.0):
    """Wraps EdgeNet into a numpy scorer; only the best QEM edges may be reordered."""
    device = next(module.parameters()).device

    def score_fn(graph: dict[str, np.ndarray | object]) -> np.ndarray:
        module.eval()
        with torch.no_grad():
            scores = module(
                to_tensor(graph["X"], device=device),
                to_tensor(graph["E"], dtype=torch.long, device=device),
                to_tensor(graph["Xe"], device=device),
                to_tensor(graph["logq"], device=device),
            )
        scores = scores.cpu().numpy().copy()
        scores[graph["logq"] > np.quantile(graph["logq"], quantile)] += penalty
        return scores

    return score_fn


def load_edge_module(weights_path: Path | str, device: str | None = None) -> EdgeNetLitModule:
    """Loads a trained EdgeNet Lightning checkpoint."""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"EdgeNet checkpoint not found: {weights_path}")
    module = EdgeNetLitModule.load_from_checkpoint(weights_path, map_location=get_device(device))
    return module.to(get_device(device)).eval()


def load_refine_module(weights_path: Path | str, device: str | None = None) -> RefineNetLitModule:
    """Loads a trained RefineNet Lightning checkpoint."""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"RefineNet checkpoint not found: {weights_path}")
    module = RefineNetLitModule.load_from_checkpoint(weights_path, map_location=get_device(device))
    return module.to(get_device(device)).eval()
