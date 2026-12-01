import math

import torch
import torch.nn.functional as F
from torch import nn

from common.scene_params import (
    CAMERA_POSITION,
    CAMERA_TARGET,
    CAMERA_UP,
    FOV,
    NEAR,
    POSITION_RANGE,
    SPHERE_RADIUS,
)

TAN_HALF_FOV = math.tan(math.radians(FOV / 2.0))


def weights_init(m: nn.Module):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class ParamEmbedding(nn.Module):
    def __init__(self, param_dim: int, hidden: int, out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(param_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, out),
        )

    def forward(self, params):
        return self.net(params)


def _camera_rays(size: int, device=None, dtype=torch.float32):
    """Prekomputuje siatkę współrzędnych [-1, 1] oraz znormalizowane promienie kamery."""
    coords = (torch.arange(size, device=device, dtype=dtype) + 0.5) / size * 2 - 1
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")

    cam_pos = torch.tensor(CAMERA_POSITION, device=device, dtype=dtype)
    cam_tgt = torch.tensor(CAMERA_TARGET, device=device, dtype=dtype)
    cam_up = torch.tensor(CAMERA_UP, device=device, dtype=dtype)

    forward = F.normalize(cam_tgt - cam_pos, dim=0)
    right = F.normalize(torch.linalg.cross(forward, cam_up), dim=0)
    up = torch.linalg.cross(right, forward)

    # W OpenGL NDC oś Y rośnie w górę, a w obrazie w dół (stąd -grid_y)
    ray_dirs = (
        forward[None, None, :]
        + (grid_x[:, :, None] * TAN_HALF_FOV) * right[None, None, :]
        + (-grid_y[:, :, None] * TAN_HALF_FOV) * up[None, None, :]
    )
    ray_dirs = F.normalize(ray_dirs, dim=-1)
    return grid_x, grid_y, ray_dirs, cam_pos


def _ray_sphere_mask(
    params: torch.Tensor,
    ray_dirs: torch.Tensor,
    cam_pos: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Dokładna perspektywiczna maska sylwetki kuli (przecięcie promieni kamery ze sferą)."""
    obj = params[:, 0:3] * POSITION_RANGE  # [B, 3]
    oc = (obj - cam_pos[None, :])[:, None, None, :]  # [B, 1, 1, 3]
    t_closest = (oc * ray_dirs[None, :, :, :]).sum(dim=-1)  # [B, H, W]
    oc2 = (oc**2).sum(dim=-1)
    perp_dist = torch.sqrt((oc2 - t_closest**2).clamp_min(0.0))

    pixel_world_size = (2.0 * TAN_HALF_FOV / size) * t_closest.clamp_min(NEAR)
    signed_px = (SPHERE_RADIUS - perp_dist) / pixel_world_size
    mask = torch.sigmoid(signed_px / 0.8) * (t_closest > NEAR).to(params.dtype)
    return mask


def scene_geometry(params: torch.Tensor, size: int):
    """Dokładna mapa geometrii kuli (ray-sphere) z pozycji obiektu i stałej kamery.

    Zwraca (grid_x, grid_y, maska) o kształcie [B, size, size]:
      - grid_x/grid_y w [-1, 1],
      - maska ~1 wewnątrz perspektywicznego rzutu kuli, ~0 poza nią (miękka krawędź 0.8 px).
    """
    b = params.shape[0]
    grid_x, grid_y, ray_dirs, cam_pos = _camera_rays(
        size, device=params.device, dtype=params.dtype
    )
    mask = _ray_sphere_mask(params, ray_dirs, cam_pos, size)
    gx = grid_x[None].expand(b, -1, -1)
    gy = grid_y[None].expand(b, -1, -1)
    return gx, gy, mask


class DoubleConv(nn.Module):
    """2x (Conv 3x3 + GroupNorm + SiLU) - blok U-Neta."""

    def __init__(self, ch_in: int, ch_out: int, groups: int = 8):
        super().__init__()
        gn = min(groups, ch_out)
        self.net = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, 3, padding=1, bias=False),
            nn.GroupNorm(gn, ch_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, 3, padding=1, bias=False),
            nn.GroupNorm(gn, ch_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNetGenerator(nn.Module):
    def __init__(
        self,
        param_dim: int,
        z_dim: int,
        image_size: int = 128,
        base: int = 40,
        groups: int = 8,
    ):
        super().__init__()
        assert image_size % 16 == 0, "image_size musi być podzielne przez 16"
        self.param_dim = param_dim
        self.z_dim = z_dim
        self.image_size = image_size

        in_ch = param_dim + z_dim + 2 + 1  # parametry, z, x/y, maska
        self.inc = DoubleConv(in_ch, base, groups)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2, groups))
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base * 2, base * 4, groups)
        )
        self.down3 = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base * 4, base * 8, groups)
        )
        self.down4 = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(base * 8, base * 12, groups)
        )

        self.up4 = nn.Conv2d(base * 12, base * 8, 3, padding=1)
        self.conv4 = DoubleConv(base * 16, base * 8, groups)
        self.up3 = nn.Conv2d(base * 8, base * 4, 3, padding=1)
        self.conv3 = DoubleConv(base * 8, base * 4, groups)
        self.up2 = nn.Conv2d(base * 4, base * 2, 3, padding=1)
        self.conv2 = DoubleConv(base * 4, base * 2, groups)
        self.up1 = nn.Conv2d(base * 2, base, 3, padding=1)
        self.conv1 = DoubleConv(base * 2, base, groups)
        self.out = nn.Conv2d(base, 3, 1)

        grid_x, grid_y, ray_dirs, cam_pos = _camera_rays(image_size)
        self.register_buffer("_grid_x", grid_x, persistent=False)
        self.register_buffer("_grid_y", grid_y, persistent=False)
        self.register_buffer("_ray_dirs", ray_dirs, persistent=False)
        self.register_buffer("_cam_pos", cam_pos, persistent=False)

    def forward(self, z, params):
        b, size = params.shape[0], self.image_size
        mask = _ray_sphere_mask(
            params,
            self._ray_dirs.to(dtype=params.dtype),
            self._cam_pos.to(dtype=params.dtype),
            size,
        )
        gx = self._grid_x.to(dtype=params.dtype)[None].expand(b, -1, -1)
        gy = self._grid_y.to(dtype=params.dtype)[None].expand(b, -1, -1)
        pmap = params[:, :, None, None].expand(b, -1, size, size)
        if self.z_dim > 0:
            zmap = z[:, :, None, None].expand(b, -1, size, size)
            x = torch.cat([pmap, zmap, gx[:, None], gy[:, None], mask[:, None]], dim=1)
        else:
            x = torch.cat([pmap, gx[:, None], gy[:, None], mask[:, None]], dim=1)

        h1 = self.inc(x)
        h2 = self.down1(h1)
        h3 = self.down2(h2)
        h4 = self.down3(h3)
        h5 = self.down4(h4)

        u4 = F.interpolate(h5, scale_factor=2, mode="bilinear", align_corners=False)
        u4 = self.conv4(torch.cat([self.up4(u4), h4], dim=1))
        u3 = F.interpolate(u4, scale_factor=2, mode="bilinear", align_corners=False)
        u3 = self.conv3(torch.cat([self.up3(u3), h3], dim=1))
        u2 = F.interpolate(u3, scale_factor=2, mode="bilinear", align_corners=False)
        u2 = self.conv2(torch.cat([self.up2(u2), h2], dim=1))
        u1 = F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False)
        u1 = self.conv1(torch.cat([self.up1(u1), h1], dim=1))
        return torch.tanh(self.out(u1))


class Discriminator(nn.Module):
    """Krytyk WGAN: (obraz, parametry) -> skalar. Bez BatchNorm (WGAN-GP)."""

    def __init__(
        self,
        param_dim: int,
        image_size: int,
        channels: list,
        fc_dim: int,
        embed_hidden: int,
        embed_out: int,
    ):
        super().__init__()
        layers = [nn.Conv2d(3, channels[0], 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        for ch, ch2 in zip(channels, channels[1:]):
            layers += [
                nn.Conv2d(ch, ch2, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.features = nn.Sequential(*layers)
        feat_res = image_size // 2 ** len(channels)
        self.classifier = nn.Sequential(
            nn.Linear(channels[-1] * feat_res**2, fc_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.embed = ParamEmbedding(param_dim, embed_hidden, embed_out)
        assert fc_dim == embed_out, "fc_dim musi być równy embed_out (fuzja przez sumę)"
        self.out = nn.Linear(fc_dim, 1)

    def forward(self, img, params):
        feat = self.classifier(self.features(img).flatten(1))
        cond = self.embed(params)
        return self.out(feat) + (feat * cond).sum(dim=1, keepdim=True)
