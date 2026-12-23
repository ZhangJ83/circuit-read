import torch, random, json, argparse, numpy as np
from torch import nn
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

CHANNELS = "wire symbol text junction crossing pin_tip pin_to_body_dx pin_to_body_dy body_center_dx body_center_dy".split()


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.mix = nn.Sequential(
            nn.LayerNorm(c), nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c)
        )
        self.gamma = nn.Parameter(torch.ones(1, c, 1, 1) * 1e-4)

    def forward(self, x):
        return x + self.gamma * self.mix(self.conv(x).permute(0, 2, 3, 1)).permute(
            0, 3, 1, 2
        )


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [96, 192, 384, 768]
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for i, (c, n) in enumerate(zip(dims, [2, 2, 6, 4])):
            self.down.append(
                nn.Sequential(
                    nn.Conv2d(dims[i - 1] if i else 3, c, 2, 2),
                    *[Block(c) for _ in range(n)],
                )
            )
        for c in dims[-2::-1]:
            self.up.append(nn.Sequential(nn.Conv2d(c * 3, c, 1), Block(c)))
        self.head = nn.Sequential(nn.Conv2d(96, 40, 1), nn.PixelShuffle(2))

    def forward(self, x):
        skips = []
        for m in self.down:
            x = m(x)
            skips.append(x)
        for m, s in zip(self.up, skips[-2::-1]):
            x = m(torch.cat([F.interpolate(x, scale_factor=2), s], 1))
        return self.head(x)



@torch.inference_mode()
def infer_instances(image, model, device, tile=1024, stride=768):
    """Blend native tiles and a training-scale view. Vectors stay signed."""
    import cv2
    if not 0 < stride <= tile or tile % 16:
        raise ValueError("Tile must be divisible by 16 and stride must cover the image")
    im=np.asarray(image.convert("RGB"))
    h,w=im.shape[:2]
    def predict(arr):
        x=torch.from_numpy(np.ascontiguousarray(arr)).permute(2,0,1)[None].to(device)
        with torch.autocast("cuda",enabled=x.is_cuda,dtype=torch.bfloat16):
            p=model(x.float()/127.5-1)[0].float()
        return torch.cat([p[:6].sigmoid(),p[6:]*32]).cpu().numpy()
    def starts(n):
        end=max(0,n-tile)
        return [*range(0,end,stride),end]
    win=np.maximum(.03,np.outer(np.hanning(tile),np.hanning(tile))).astype("f")
    import tempfile,os
    # Large sheets can exceed the process commit budget on Windows. Keep
    # their backing file, but use RAM on ordinary sheets when available.
    use_file = os.name == "nt"
    if use_file and h*w <= 16_000_000:
        try:
            import psutil
            use_file = psutil.virtual_memory().available < 120*h*w + (512 << 20)
        except ImportError:
            pass
    if use_file:
        with tempfile.TemporaryFile() as scratch:
            out=np.memmap(scratch,shape=(10,h,w),dtype=np.float32,mode="w+")
    else:
        out=np.zeros((10,h,w),np.float32)
    mass=np.zeros((h,w),np.float32)
    # Accumulate all vector fields in native pixels, including overlap.
    fields = 10
    for i in starts(h):
        for j in starts(w):
            s=np.s_[i:i+tile,j:j+tile]
            a,b=im[s].shape[:2]
            patch=np.pad(im[s],((0,tile-a),(0,tile-b),(0,0)),mode="edge")
            out[:fields,i:i+a,j:j+b]+=predict(patch)[:fields,:a,:b]*win[:a,:b]
            mass[s]+=win[:a,:b]
    out[:fields]/=mass
    if max(w,h)>tile:
        scale=tile/max(w,h)
        small=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        a,b=small.shape[:2]
        lo=predict(np.pad(small,((0,tile-a),(0,tile-b),(0,0)),mode="edge"))[:,:a,:b]
        for i in range(10):
            low=cv2.resize(lo[i],(w,h))
            # Map thumbnail vectors back to raster pixels per axis before
            # blending. Fine localization is dominated by native evidence.
            if i>=6:
                low *= (w/b if i%2==0 else h/a)
            native = .8 if i in (0,3,4,5) else .7
            out[i] *= native
            low *= 1-native
            out[i] += low
    return out
