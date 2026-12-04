"""
Định nghĩa tập trung các kiến trúc mạng nơ-ron PyTorch của PtosisCheck v2.0.0:
1. EyeCropSeedLocalizer (eye_crop_seed.pt - Tiny U-Net Eye V3, 192x192)
2. IrisCoordNet (iris_convnextv2_v2.pt - ConvNeXtV2-Atto Spatial Soft-Argmax 4-Extrema, 256x256)
3. EyelidCurveUNet (eyelid_convnextv2_v2.pt - ConvNeXtV2-Atto + SCSE UNet + Sub-pixel Margin, 256x256)
4. LocalizerFCN (reflex_localizer.pt & pupil_direct.pt - Spatial Heatmap FCN, 256x256)
5. IrisFour & EyelidUNet (kiến trúc v1 lưu giữ tương thích script benchmark ngoại tuyến)

Tuân thủ G2: Không đọc/ghi đĩa.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_relu_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Khối tích chập kép 2 tầng Conv2d + ReLU chuẩn."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(),
    )


def _conv_groupnorm_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Khối tích chập kép 2 tầng Conv2d + GroupNorm(4) + ReLU cho EyelidUNet."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(),
    )


def _append_normalized_coord_channels(x: torch.Tensor) -> torch.Tensor:
    """Ghép thêm 2 kênh tọa độ không gian chuẩn hóa [-1, 1] (xx, yy) vào tensor đầu vào."""
    height, width = x.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
        torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    coordinates = torch.stack((xx, yy))[None].expand(x.shape[0], -1, -1, -1)
    return torch.cat((x, coordinates), dim=1)


class EyeCropSeedLocalizer(nn.Module):
    """
    Mạng Tiny U-Net Eye V3 (eye_crop_seed.pt) định vị tâm vùng mắt để chuẩn hóa hộp bao ROI.
    Đầu vào ngoài: (B, 3, 192, 192) RGB [0, 1] -> nội bộ ghép 2 kênh tọa độ = 5 kênh.
    Đầu ra: (heat [B, 2, 192, 192], visible_logits [B, 2, 3]).
    """

    def __init__(self, targets: int = 2):
        super().__init__()
        self.spatial_logits = True
        self.targets = targets
        self.e1 = _conv_relu_block(5, 16)
        self.e2 = _conv_relu_block(16, 32)
        self.e3 = _conv_relu_block(32, 64)
        self.d2 = _conv_relu_block(96, 32)
        self.d1 = _conv_relu_block(48, 16)
        self.heat = nn.Conv2d(16, targets, 1)
        self.visible = nn.Linear(64, targets * 3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _append_normalized_coord_channels(x)
        a = self.e1(x)
        b = self.e2(nn.functional.max_pool2d(a, 2))
        c = self.e3(nn.functional.max_pool2d(b, 2))

        d = self.d2(torch.cat((
            nn.functional.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False),
            b,
        ), dim=1))
        d = self.d1(torch.cat((
            nn.functional.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False),
            a,
        ), dim=1))

        heat = self.heat(d)
        visible_logits = self.visible(c.mean(dim=(2, 3))).reshape(-1, self.targets, 3)
        return heat, visible_logits


class IrisFour(nn.Module):
    """
    Mạng nơ-ron hồi quy 4 điểm cực mống mắt (iris_four.pt).
    Đầu vào ngoài: (B, 3, 192, 192) RGB [0, 1] -> nội bộ ghép 2 kênh tọa độ = 5 kênh.
    Đầu ra: (B, 8) tọa độ chuẩn hóa [0, 1] theo thứ tự (x_left, y_left, x_right, y_right, x_top, y_top, x_bottom, y_bottom).
    """

    def __init__(self):
        super().__init__()
        self.e1 = _conv_relu_block(5, 16)
        self.e2 = _conv_relu_block(16, 32)
        self.e3 = _conv_relu_block(32, 64)
        self.head = nn.Sequential(
            nn.GroupNorm(8, 64),
            nn.AvgPool2d(8),
            nn.Flatten(),
            nn.Linear(64 * 36, 128),
            nn.ReLU(),
            nn.Linear(128, 8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _append_normalized_coord_channels(x)
        a = self.e1(x)
        b = self.e2(nn.functional.max_pool2d(a, 2))
        c = self.e3(nn.functional.max_pool2d(b, 2))

        raw = self.head(c)
        cx, cy = raw[:, 0].sigmoid(), raw[:, 1].sigmoid()
        rx = raw[:, 2].sigmoid() * torch.minimum(cx, 1.0 - cx)
        dy = raw[:, 3].tanh() * torch.minimum(cy, 1.0 - cy)
        vx, vy = raw[:, 4].sigmoid(), raw[:, 5].sigmoid()
        ry = raw[:, 6].sigmoid() * torch.minimum(vy, 1.0 - vy)
        dx = raw[:, 7].tanh() * torch.minimum(vx, 1.0 - vx)

        return torch.stack((
            cx - rx, cy - dy,  # P_left
            cx + rx, cy + dy,  # P_right
            vx - dx, vy - ry,  # P_top
            vx + dx, vy + ry,  # P_bottom
        ), dim=1)


class EyelidUNet(nn.Module):
    """
    Mạng U-Net thu nhỏ phân đoạn nhị phân khe mở mi (eyelid_unet.pt).
    Đầu vào: (B, 3, 192, 192) RGB [0, 1].
    Đầu ra: (B, 1, 192, 192) logits mặt nạ khe mi.
    """

    def __init__(self):
        super().__init__()
        self.e1 = _conv_groupnorm_block(3, 16)
        self.e2 = _conv_groupnorm_block(16, 32)
        self.e3 = _conv_groupnorm_block(32, 64)
        self.d2 = _conv_groupnorm_block(96, 32)
        self.d1 = _conv_groupnorm_block(48, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.e1(x)
        b = self.e2(nn.functional.max_pool2d(a, 2))
        c = self.e3(nn.functional.max_pool2d(b, 2))

        d = self.d2(torch.cat((
            nn.functional.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False),
            b,
        ), dim=1))
        d = self.d1(torch.cat((
            nn.functional.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False),
            a,
        ), dim=1))

        return self.head(d)


class LocalizerFCN(nn.Module):
    """
    Mạng FCN bản đồ nhiệt không gian 256x256 dùng cho:
    - reflex_localizer.pt: in_channels=5 (3 RGB + 2 kênh tọa độ nội bộ)
    - pupil_direct.pt: in_channels=6 (3 RGB + 1 Gaussian iris soft_prior + 2 kênh tọa độ nội bộ)
    Đầu ra: (heat [B, targets, 256, 256], visible_logits [B, targets, 3]).
    """

    def __init__(self, in_channels: int = 5, targets: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.targets = targets
        self.e1 = _conv_relu_block(in_channels, 16)
        self.e2 = _conv_relu_block(16, 32)
        self.e3 = _conv_relu_block(32, 64)
        self.d2 = _conv_relu_block(96, 32)
        self.d1 = _conv_relu_block(48, 16)
        self.heat = nn.Conv2d(16, targets, 1)
        self.visible = nn.Linear(64, targets * 3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _append_normalized_coord_channels(x)
        a = self.e1(x)
        b = self.e2(nn.functional.max_pool2d(a, 2))
        c = self.e3(nn.functional.max_pool2d(b, 2))

        d = self.d2(torch.cat((
            nn.functional.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False),
            b,
        ), dim=1))
        d = self.d1(torch.cat((
            nn.functional.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False),
            a,
        ), dim=1))

        heat = self.heat(d)
        visible_logits = self.visible(c.mean(dim=(2, 3))).reshape(-1, self.targets, 3)
        return heat, visible_logits


def _conv_gn_gelu_block(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
    groups: int = 4,
) -> nn.Sequential:
    """Khối tích chập 2 tầng kèm GroupNorm và kích hoạt GELU mượt cho giải mã không gian."""
    gn_groups = min(groups, out_channels)
    while out_channels % gn_groups != 0 and gn_groups > 1:
        gn_groups -= 1
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(gn_groups, out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(gn_groups, out_channels),
        nn.GELU(),
    )


class LayerNorm2d(nn.Module):
    """Chuẩn hóa lớp theo kênh cho tensor NCHW chạy thuần trên PyTorch."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_perm = x.permute(0, 2, 3, 1)
        out = F.layer_norm(x_perm, (x.shape[1],), self.weight, self.bias, self.eps)
        return out.permute(0, 3, 1, 2)


class GlobalResponseNorm(nn.Module):
    """Lớp Global Response Normalization (GRN) dạng NCHW tăng cường cạnh tranh đặc trưng kênh."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        gx = torch.norm(x_f, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        w = self.weight.view(1, -1, 1, 1)
        b = self.bias.view(1, -1, 1, 1)
        out = w * (x_f * nx) + b + x_f
        return out.to(x.dtype)


class ConvNeXtV2Block(nn.Module):
    """Khối cơ bản ConvNeXtV2 thuần NCHW với tích chập sâu 7x7, LayerNorm2d, GELU và GRN."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(4 * dim)
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv_dw(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return residual + x


class _ConvNeXtV2Stage(nn.Module):
    """Một tầng đa tỷ lệ của ConvNeXtV2 gồm downsample (nếu có) và chuỗi block."""

    def __init__(self, in_dim: int, out_dim: int, depth: int, downsample: bool):
        super().__init__()
        if downsample:
            self.downsample: nn.Module = nn.Sequential(
                LayerNorm2d(in_dim),
                nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(*[ConvNeXtV2Block(out_dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        return self.blocks(x)


class ConvNeXtV2AttoBackbone(nn.Module):
    """
    Khung xương ConvNeXtV2-Atto thuần PyTorch (không phụ thuộc timm khi chạy production).
    Nhận đầu vào (B, 3, H, W) RGB [0, 1] và trả về 4 tầng đặc trưng đa tỷ lệ.
    """

    DEPTHS = (2, 2, 6, 2)
    DIMS = (40, 80, 160, 320)

    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("rgb_mean", mean, persistent=False)
        self.register_buffer("rgb_std", std, persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.DIMS[0], kernel_size=4, stride=4),
            LayerNorm2d(self.DIMS[0]),
        )
        stages = []
        for idx, (depth, dim) in enumerate(zip(self.DEPTHS, self.DIMS)):
            in_dim = self.DIMS[idx - 1] if idx > 0 else dim
            stages.append(_ConvNeXtV2Stage(in_dim, dim, depth, downsample=(idx > 0)))
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = (x - self.rgb_mean.to(dtype=x.dtype, device=x.device)) / self.rgb_std.to(
            dtype=x.dtype, device=x.device
        )
        feat = self.stem(normed)
        outputs = []
        for stage in self.stages:
            feat = stage(feat)
            outputs.append(feat)
        return outputs[0], outputs[1], outputs[2], outputs[3]


class SCSEBlock(nn.Module):
    """Khối chú ý không gian và kênh đồng thời (Concurrent Spatial & Channel SE)."""

    def __init__(self, channels: int):
        super().__init__()
        reduced = max(4, channels // 4)
        self.channel_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1),
            nn.ReLU(),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_se = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.channel_se(x) + x * self.spatial_se(x)


class IrisCoordNet(nn.Module):
    """
    Mạng hiện đại định vị 4 điểm cực và tâm mống mắt ở độ phân giải 256x256:
    ConvNeXtV2-Atto Backbone + CoordFPN + Soft-Argmax Sub-pixel Head + Nhánh phụ mặt nạ tròn.
    Đầu vào: (B, 3, 256, 256) RGB [0, 1].
    Đầu ra suy luận: (B, 8) chuẩn hóa [0, 1] giống chuẩn IrisFour.
    """

    INPUT_SIZE = 256

    def __init__(self) -> None:
        super().__init__()
        self.detail_stem = nn.Sequential(
            nn.Conv2d(5, 24, 3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.backbone = ConvNeXtV2AttoBackbone()

        self.lat4 = nn.Conv2d(320, 64, 1)
        self.lat3 = nn.Conv2d(160, 64, 1)
        self.lat2 = nn.Conv2d(80, 64, 1)
        self.lat1 = nn.Conv2d(40, 64, 1)

        self.smooth3 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.smooth2 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.fuse = _conv_gn_gelu_block(64 + 32 + 2, 64, stride=1, groups=8)

        self.heat_head = nn.Conv2d(64, 5, 1)
        self.offset_head = nn.Conv2d(64, 10, 1)
        self.aux_mask_head = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def _extract_feat64(self, x: torch.Tensor) -> torch.Tensor:
        x_coord = _append_normalized_coord_channels(x)
        detail_64 = self.detail_stem(x_coord)
        c1, c2, c3, c4 = self.backbone(x)

        p4 = self.lat4(c4)
        p3 = self.smooth3(F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False) + self.lat3(c3))
        p2 = self.smooth2(F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(c2))
        up1 = F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False) + self.lat1(c1)
        fused_in = _append_normalized_coord_channels(torch.cat((up1, detail_64), dim=1))
        return self.fuse(fused_in)

    @staticmethod
    def decode_keypoints(heat_logits: torch.Tensor, offset_logits: torch.Tensor) -> torch.Tensor:
        """Giải mã tọa độ sub-pixel chuẩn hóa [0, 1] cho 5 mốc (left, right, top, bottom, center)."""
        b, _, h, w = heat_logits.shape
        probs = torch.softmax(heat_logits.float().flatten(2), dim=-1).view(b, 5, h, w)
        gx = ((torch.arange(w, device=heat_logits.device, dtype=torch.float32) + 0.5) / float(w)).view(1, 1, 1, w)
        gy = ((torch.arange(h, device=heat_logits.device, dtype=torch.float32) + 0.5) / float(h)).view(1, 1, h, 1)

        exp_x = (probs * gx).sum(dim=(2, 3))
        exp_y = (probs * gy).sum(dim=(2, 3))
        offsets = torch.tanh(offset_logits.float()).view(b, 5, 2, h, w) * (3.0 / 256.0)
        off_xy = (probs.unsqueeze(2) * offsets).sum(dim=(3, 4))

        coords = torch.stack((exp_x + off_xy[:, :, 0], exp_y + off_xy[:, :, 1]), dim=-1)
        return coords.clamp(0.0, 1.0)

    def forward_train(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Chạy suy luận đầy đủ kèm bản đồ nhiệt và mặt nạ mống mắt phụ phục vụ huấn luyện."""
        feat64 = self._extract_feat64(x)
        heat_logits = self.heat_head(feat64)
        offset_logits = self.offset_head(feat64)
        coords_5 = self.decode_keypoints(heat_logits, offset_logits)
        iris_mask_64 = self.aux_mask_head(feat64)
        iris_mask_128 = F.interpolate(iris_mask_64, size=(128, 128), mode="bilinear", align_corners=False)
        return {
            "coords_8": coords_5[:, :4, :].reshape(x.shape[0], 8),
            "coords_10": coords_5.reshape(x.shape[0], 10),
            "heat_logits": heat_logits,
            "iris_mask_logits": iris_mask_128,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat64 = self._extract_feat64(x)
        heat_logits = self.heat_head(feat64)
        offset_logits = self.offset_head(feat64)
        coords_5 = self.decode_keypoints(heat_logits, offset_logits)
        return coords_5[:, :4, :].reshape(x.shape[0], 8)


class EyelidCurveUNet(nn.Module):
    """
    Mạng lai ConvNeXtV2-Atto + SCSE U-Net ở độ phân giải 256x256:
    Dự đoán đồng thời mặt nạ khe mở mi (mask_logits) và phân phối 2 đường bờ mi trên/dưới
    theo từng cột dọc X (margin_logits) để giải mã tọa độ sub-pixel liên tục.
    Đầu vào: (B, 3, 256, 256) RGB [0, 1].
    Đầu ra: (mask_logits [B, 1, 256, 256], margin_logits [B, 2, 256, 256]).
    """

    INPUT_SIZE = 256

    def __init__(self) -> None:
        super().__init__()
        self.s0 = _conv_gn_gelu_block(5, 24, stride=1, groups=4)
        self.s1 = _conv_gn_gelu_block(24, 32, stride=2, groups=4)
        self.backbone = ConvNeXtV2AttoBackbone()

        self.dec3 = _conv_gn_gelu_block(320 + 160, 96, stride=1, groups=8)
        self.scse3 = SCSEBlock(96)

        self.dec2 = _conv_gn_gelu_block(96 + 80, 64, stride=1, groups=8)
        self.scse2 = SCSEBlock(64)

        self.dec1 = _conv_gn_gelu_block(64 + 40, 48, stride=1, groups=8)
        self.scse1 = SCSEBlock(48)

        self.dec0_half = _conv_gn_gelu_block(48 + 32, 32, stride=1, groups=4)
        self.scse0_half = SCSEBlock(32)

        self.dec0_full = _conv_gn_gelu_block(32 + 24 + 2, 24, stride=1, groups=4)
        self.scse0_full = SCSEBlock(24)

        self.mask_head = nn.Conv2d(24, 1, 1)
        self.margin_head = nn.Conv2d(24, 2, 1)

    @staticmethod
    def decode_margin_curves_px(margin_logits: torch.Tensor) -> torch.Tensor:
        """Giải mã tung độ sub-pixel liên tục của bờ mi trên [0] và bờ mi dưới [1] theo từng cột X."""
        h = margin_logits.shape[-2]
        probs_y = torch.softmax(margin_logits.float(), dim=-2)
        ys = torch.arange(h, device=margin_logits.device, dtype=torch.float32).view(1, 1, h, 1)
        return (probs_y * ys).sum(dim=-2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s0 = self.s0(_append_normalized_coord_channels(x))
        s1 = self.s1(s0)
        c1, c2, c3, c4 = self.backbone(x)

        d3 = self.scse3(self.dec3(torch.cat((F.interpolate(c4, size=c3.shape[-2:], mode="bilinear", align_corners=False), c3), dim=1)))
        d2 = self.scse2(self.dec2(torch.cat((F.interpolate(d3, size=c2.shape[-2:], mode="bilinear", align_corners=False), c2), dim=1)))
        d1 = self.scse1(self.dec1(torch.cat((F.interpolate(d2, size=c1.shape[-2:], mode="bilinear", align_corners=False), c1), dim=1)))
        d0_half = self.scse0_half(
            self.dec0_half(torch.cat((F.interpolate(d1, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1), dim=1))
        )
        d0_in = _append_normalized_coord_channels(
            torch.cat((F.interpolate(d0_half, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0), dim=1)
        )
        d0_full = self.scse0_full(self.dec0_full(d0_in))

        return self.mask_head(d0_full), self.margin_head(d0_full)
