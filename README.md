# mr_bled_unet

Image denoising with a residual U-Net. Weights are loaded from a CSV exported from a separate training framework.

---

## Architecture — `model.py`

The network is a U-Net variant with global residual learning: the model predicts the noise (residual), which is added back to the noisy input to produce the clean output. All convolutions have no bias term.

### Building blocks

**ResBlock**
```
x → Conv2d(C, C, 3×3) → ReLU → Conv2d(C, C, 3×3) → + x
```
An identity-skip residual block with no batch norm. Both convolutions keep spatial size and channel count unchanged.

**UpsampleBlock**
```
x → Conv2d(C, 4C, 3×3) → PixelShuffle(2) → ReLU
```
Doubles spatial resolution using sub-pixel convolution (PixelShuffle). The preceding Conv2d expands channels by 4× to feed PixelShuffle's required `C × r²` channels, producing `C` output channels at `2H × 2W`.

### Full network (`PriorNet`)

```
Input (3, H, W)
       │
    [Head] Conv2d 3→32, 3×3                          → head  (32, H,   W  )
       │
  [Down 1] ResBlock×2, Conv2d 32→64 stride 2         →  d1   (64, H/2, W/2)
  [Down 2] ResBlock×2, Conv2d 64→128 stride 2        →  d2  (128, H/4, W/4)
  [Down 3] ResBlock×2, Conv2d 128→256 stride 2       →  d3  (256, H/8, W/8)
       │
   [Body]  ResBlock×2                                (256, H/8, W/8)
       │
   [Up 3]  Conv2d 256→512, UpsampleBlock, ResBlock×2
           + d2 (skip)                               (128, H/4, W/4)
   [Up 2]  Conv2d 128→256, UpsampleBlock, ResBlock×2
           + d1 (skip)                               ( 64, H/2, W/2)
   [Up 1]  Conv2d 64→128,  UpsampleBlock, ResBlock×2
           + head (skip)                             ( 32, H,   W  )
       │
    [Tail] Conv2d 32→3, 3×3
           + input (global residual)                 (  3, H,   W  )
```

Skip connections add encoder feature maps to their spatially matched decoder stage (standard U-Net pattern). The global residual at the tail adds the original noisy input, so the network only needs to learn the noise component.

### Parameter count

| Component | Parameters |
|---|---|
| Head | 864 |
| Encoder (Down 1–3) | 721,920 |
| Bottleneck (Body) | 2,359,296 |
| Decoder (Up 1–3) | 2,547,648 |
| Tail | 864 |
| **Total** | **5,629,632** |

---

## Sample Output

> **Note:** These results are from a short training run on a small dataset — intended as a sanity check, not a production model.

| Noisy input | Denoised output |
|:-----------:|:---------------:|
| ![noisy](images/noisy/07.png) | ![denoised](images/output/07.png) |

---

## Other files

**`inference.py`** — Loads weights from a `weights.csv` file (flattened in `(in, out, kH, kW)` order) into the model, then runs forward passes over all images in `images/noisy/` and writes results to `images/output/`. Includes a key-swap fix for `m_up1`/`m_up3` names that are inverted in the CSV relative to the model definition.

**`evaluate.py`** — Computes full-reference metrics (PSNR, SSIM, MS-SSIM, LPIPS) and the no-reference NIQE score for both the noisy input and denoised output against ground truth. Prints per-image values and a delta summary.

**`psnr.py`** — Lightweight PSNR-only evaluation. Also scans `images/sweep/` and ranks all sweep configs by PSNR if that directory exists.

**`sweep.py`** — Diagnostic tool that sweeps 24 configurations (2 weight permutation modes × 4 PixelShuffle variants × 3 padding modes) to identify which combination eliminates checkerboard/mosaic artifacts from incorrect weight layout or sub-pixel ordering. Writes one output image per config to `images/sweep/<config_name>/`.

**`results.md`** — Evaluation results on 8 test images. The model improves average PSNR by +4.6 dB (28.2 → 32.8 dB) and SSIM by +0.28 over the noisy baseline.
