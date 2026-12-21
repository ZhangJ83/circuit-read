# SPDX-License-Identifier: Apache-2.0
"""RGB uint8 in, full-resolution geometry probabilities out."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = ("wire", "symbol", "pin", "junction", "crossing")


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class UniversalGeomUNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [32, 64, 128, 256, 512]
        self.encoder = nn.ModuleList(block(i, j) for i, j in zip([3] + widths, widths))
        self.proj = nn.ModuleList(
            nn.Conv2d(2 * c, c, 3, padding=1, groups=2 if c >= 128 else 4, bias=False)
            for c in widths[-2::-1]
        )
        self.decoder = nn.ModuleList(block(2 * c, c) for c in widths[-2::-1])
        self.head = nn.Conv2d(32, len(CHANNELS), 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.encoder):
            x = layer(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for proj, layer, skip in zip(self.proj, self.decoder, skips[-2::-1]):
            x = F.interpolate(proj(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([skip, x], dim=1))
        return self.head(x)


@torch.inference_mode()
def infer_geom_maps(image, model, tile=512, stride=384, device="cpu"):
    """Accept HWC RGB uint8 (or PIL RGB). Return CHW float32 on CPU."""
    im = np.asarray(image)
    if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3:
        raise ValueError("expected RGB uint8")
    if not 0 < stride <= tile or tile < 16:
        raise ValueError("invalid stride/tile")
    h, w = im.shape[:2]
    if min(h, w) == 0:
        raise ValueError("empty input")

    def offsets(n):
        last = max(0, n - tile)
        return [*range(0, last, stride), last]

    out = np.zeros((5, h, w), np.float32)
    weights = np.zeros((h, w), np.float32)
    window = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 0.02).astype("f")
    training = model.training
    model.to(device).eval()
    try:
        for y in offsets(h):
            for x in offsets(w):
                sl = np.s_[y : y + tile, x : x + tile]
                patch = im[sl]
                a, b = patch.shape[:2]
                patch = np.pad(patch, ((0, tile - a), (0, tile - b), (0, 0)), mode="edge")
                inp = torch.from_numpy(patch).permute(2, 0, 1)[None].to(device)
                with torch.autocast("cuda", enabled=inp.is_cuda, dtype=torch.float16):
                    pred = model(inp.float() / 127.5 - 1).float().sigmoid()[0].cpu().numpy()
                out[:, y : y + a, x : x + b] += pred[:, :a, :b] * window[:a, :b]
                weights[sl] += window[:a, :b]
                del inp, pred
        out /= weights
        return out
    finally:
        model.train(training)
