"""
Sweep over configurations that could explain the mosaic/grid artifacts.

Axes swept:
  1. weight_permute  — whether to transpose (in,out) -> (out,in) when loading CSV weights
  2. shuffle_variant  — channel ordering inside PixelShuffle (4 variants for r=2)
  3. padding_mode    — Conv2d padding mode (zeros | reflect | replicate)

Each combination writes one output image of '00.png' to images/sweep/<config_name>/
"""

import os
import itertools
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from inference import load_csv_weights
from model import Model


# ---------------------------------------------------------------------------
# PixelShuffle variants
# ---------------------------------------------------------------------------
# PyTorch PixelShuffle(2) layout:
#   input (B, C*4, H, W) -> view(B, C, 2, 2, H, W) -> permute(0,1,4,2,5,3)
#   -> reshape(B, C, 2H, 2W)
# The mosaic pattern comes from wrong ordering of the 4 sub-pixel positions.
# We enumerate all 3 distinct non-trivial permutations of the (r1,r2) sub-dims
# relative to the PyTorch default.

def pixel_shuffle_variant(x, variant: int, r: int = 2):
    B, Cr2, H, W = x.shape
    C = Cr2 // (r * r)
    if variant == 0:
        # PyTorch default: view as (B, C, r, r, H, W), spatial first within group
        return x.view(B, C, r, r, H, W).permute(0, 1, 4, 2, 5, 3).reshape(B, C, H * r, W * r)
    elif variant == 1:
        # Swap row/col sub-indices within the r×r block
        return x.view(B, C, r, r, H, W).permute(0, 1, 4, 3, 5, 2).reshape(B, C, H * r, W * r)
    elif variant == 2:
        # TF depth_to_space: channels grouped last  (B, r, r, C, H, W)
        return x.view(B, r, r, C, H, W).permute(0, 3, 4, 1, 5, 2).reshape(B, C, H * r, W * r)
    elif variant == 3:
        # TF variant with row/col swapped
        return x.view(B, r, r, C, H, W).permute(0, 3, 4, 2, 5, 1).reshape(B, C, H * r, W * r)
    else:
        raise ValueError(f"Unknown variant {variant}")


class UpsampleBlock(nn.Module):
    def __init__(self, shuffle_variant: int = 0):
        super().__init__()
        self.variant = shuffle_variant
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(pixel_shuffle_variant(x, self.variant))


# ---------------------------------------------------------------------------
# Model with configurable upsample variant and padding mode
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    def __init__(self, channels, padding_mode='zeros'):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False, padding_mode=padding_mode),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False, padding_mode=padding_mode),
        )

    def forward(self, x):
        return x + self.res(x)


class PriorNet(nn.Module):
    def __init__(self, shuffle_variant=0, padding_mode='zeros'):
        super().__init__()
        pm = padding_mode
        self.m_head = nn.Conv2d(3, 32, 3, 1, 1, bias=False, padding_mode=pm)
        self.m_down1 = nn.Sequential(
            ResBlock(32, pm), ResBlock(32, pm), nn.Conv2d(32, 64, 2, 2, bias=False),
        )
        self.m_down2 = nn.Sequential(
            ResBlock(64, pm), ResBlock(64, pm), nn.Conv2d(64, 128, 2, 2, bias=False),
        )
        self.m_down3 = nn.Sequential(
            ResBlock(128, pm), ResBlock(128, pm), nn.Conv2d(128, 256, 2, 2, bias=False),
        )
        self.m_body = nn.Sequential(ResBlock(256, pm), ResBlock(256, pm))
        # CSV names up-blocks from output to bottleneck: m_up1=last stage, m_up3=first stage
        self.m_up1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1, bias=False, padding_mode=pm),
            UpsampleBlock(shuffle_variant),
            ResBlock(32, pm), ResBlock(32, pm),
        )
        self.m_up2 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1, bias=False, padding_mode=pm),
            UpsampleBlock(shuffle_variant),
            ResBlock(64, pm), ResBlock(64, pm),
        )
        self.m_up3 = nn.Sequential(
            nn.Conv2d(256, 512, 3, 1, 1, bias=False, padding_mode=pm),
            UpsampleBlock(shuffle_variant),
            ResBlock(128, pm), ResBlock(128, pm),
        )
        self.m_tail = nn.Conv2d(32, 3, 3, 1, 1, bias=False, padding_mode=pm)

    def forward(self, x):
        head = self.m_head(x)
        d1 = self.m_down1(head)
        d2 = self.m_down2(d1)
        d3 = self.m_down3(d2)
        body = self.m_body(d3)
        u1 = self.m_up3(body) + d2
        u2 = self.m_up2(u1) + d1
        u3 = self.m_up1(u2) + head
        return self.m_tail(u3) + x


class SweepModel(nn.Module):
    def __init__(self, shuffle_variant=0, padding_mode='zeros'):
        super().__init__()
        self.prior_net = PriorNet(shuffle_variant, padding_mode)

    def forward(self, x):
        return self.prior_net(x)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def build_model(csv_path, weight_permute: bool, shuffle_variant: int, padding_mode: str):
    model = SweepModel(shuffle_variant=shuffle_variant, padding_mode=padding_mode)
    state_dict = model.state_dict()
    csv_layers = load_csv_weights(csv_path)

    new_state_dict = {}
    for key in state_dict:
        values = csv_layers[key]
        shape = state_dict[key].shape
        tensor = torch.tensor(values, dtype=torch.float32)
        if weight_permute:
            in_ch, out_ch, kH, kW = shape[1], shape[0], shape[2], shape[3]
            tensor = tensor.reshape(in_ch, out_ch, kH, kW).permute(1, 0, 2, 3).contiguous()
        else:
            tensor = tensor.reshape(shape)
        new_state_dict[key] = tensor

    model.load_state_dict(new_state_dict)
    return model


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

PROBE_IMAGE = "images/noisy/00.png"
OUTPUT_ROOT = "images/sweep"
CSV_PATH = "weights.csv"

weight_permute_opts = [True, False]
shuffle_variant_opts = [0, 1, 2, 3]
padding_mode_opts = ["zeros", "reflect", "replicate"]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    to_tensor = transforms.ToTensor()
    img = Image.open(PROBE_IMAGE).convert("RGB")
    x = to_tensor(img).unsqueeze(0).to(device)

    combos = list(itertools.product(weight_permute_opts, shuffle_variant_opts, padding_mode_opts))
    print(f"Running {len(combos)} configurations...")

    for wp, sv, pm in combos:
        name = f"wp{int(wp)}_shuf{sv}_pad{pm}"
        out_dir = os.path.join(OUTPUT_ROOT, name)
        os.makedirs(out_dir, exist_ok=True)
        try:
            model = build_model(CSV_PATH, weight_permute=wp, shuffle_variant=sv, padding_mode=pm)
            model = model.to(device).eval()
            with torch.no_grad():
                out = model(x).clamp(0.0, 1.0)
            save_image(out, os.path.join(out_dir, "00.png"))
            print(f"  OK   {name}")
        except Exception as e:
            print(f"  FAIL {name}: {e}")

    print(f"\nOutputs written to {OUTPUT_ROOT}/")
    print("Compare subdirectories visually to find the artifact-free result.")
