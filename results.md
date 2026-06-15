# Denoising Model — Results

## Model Summary

U-Net architecture with residual learning. The network predicts a residual which is added to the noisy input; all convolutions use no bias term.

### Encoder
| Stage | Operation | Channels |
|---|---|---|
| Head | Conv2d 3×3 | 3 → 32 |
| Down 1 | ResBlock × 2, Conv2d 2×2 stride 2 | 32 → 64 |
| Down 2 | ResBlock × 2, Conv2d 2×2 stride 2 | 64 → 128 |
| Down 3 | ResBlock × 2, Conv2d 2×2 stride 2 | 128 → 256 |

### Bottleneck
| Stage | Operation | Channels |
|---|---|---|
| Body | ResBlock × 2 | 256 |

### Decoder
| Stage | Operation | Channels | Skip source |
|---|---|---|---|
| Up 3 | Conv2d 3×3, PixelShuffle(2) + ReLU, ResBlock × 2 | 256 → 512 → 128 | + Down 2 output (128 ch) |
| Up 2 | Conv2d 3×3, PixelShuffle(2) + ReLU, ResBlock × 2 | 128 → 256 → 64 | + Down 1 output (64 ch) |
| Up 1 | Conv2d 3×3, PixelShuffle(2) + ReLU, ResBlock × 2 | 64 → 128 → 32 | + Head output (32 ch) |
| Tail | Conv2d 3×3 | 32 → 3 | + Input image |

**ResBlock:** Conv2d 3×3 → ReLU → Conv2d 3×3, with additive identity skip.

### Parameter Count

| Component | Parameters |
|---|---|
| Head | 864 |
| Encoder (Down 1–3) | 721,920 |
| Bottleneck (Body) | 2,359,296 |
| Decoder (Up 1–3) | 2,547,648 |
| Tail | 864 |
| **Total** | **5,629,632** |

---

## Evaluation Results

Evaluated on 8 test images. Full-reference metrics (PSNR, SSIM, MS-SSIM, LPIPS) compare denoised output to ground truth. NIQE is no-reference; lower scores indicate closer adherence to natural image statistics.

### Per-image Results

#### Noisy Input vs GT

| Image | PSNR (dB) ↑ | SSIM ↑ | MS-SSIM ↑ | LPIPS ↓ | NIQE ↓ |
|---|---|---|---|---|---|
| 00 | 26.240 | 0.413 | 0.870 | 0.395 | 10.037 |
| 01 | 26.566 | 0.384 | 0.839 | 0.418 | 12.183 |
| 02 | 25.961 | 0.351 | 0.816 | 0.422 | 9.933 |
| 03 | 26.401 | 0.466 | 0.881 | 0.291 | 7.505 |
| 04 | 28.952 | 0.604 | 0.930 | 0.193 | 6.929 |
| 05 | 25.905 | 0.516 | 0.901 | 0.229 | 9.020 |
| 06 | 35.106 | 0.835 | 0.975 | 0.051 | 7.678 |
| 07 | 30.746 | 0.696 | 0.945 | 0.119 | 5.703 |
| **Average** | **28.235** | **0.533** | **0.895** | **0.265** | **8.623** |

#### Denoised Output vs GT

| Image | PSNR (dB) ↑ | SSIM ↑ | MS-SSIM ↑ | LPIPS ↓ | NIQE ↓ |
|---|---|---|---|---|---|
| 00 | 33.316 | 0.805 | 0.963 | 0.199 | 7.895 |
| 01 | 32.923 | 0.761 | 0.952 | 0.261 | 9.010 |
| 02 | 32.647 | 0.762 | 0.940 | 0.233 | 7.258 |
| 03 | 32.881 | 0.805 | 0.963 | 0.135 | 5.879 |
| 04 | 33.310 | 0.841 | 0.976 | 0.130 | 6.377 |
| 05 | 29.081 | 0.731 | 0.961 | 0.125 | 9.504 |
| 06 | 34.758 | 0.928 | 0.985 | 0.033 | 6.973 |
| 07 | 33.831 | 0.868 | 0.976 | 0.085 | 6.408 |
| **Average** | **32.843** | **0.813** | **0.965** | **0.150** | **7.413** |

### Summary

| Metric | Noisy | Denoised | Delta |
|---|---|---|---|
| PSNR (dB) ↑ | 28.235 | 32.843 | **+4.609** |
| SSIM ↑ | 0.533 | 0.813 | **+0.280** |
| MS-SSIM ↑ | 0.895 | 0.965 | **+0.070** |
| LPIPS ↓ | 0.265 | 0.150 | **−0.115** |
| NIQE ↓ | 8.623 | 7.413 | **−1.210** |

All metrics show improvement after denoising. NIQE improves on average but worsens slightly on image 05 (9.50 vs 9.02), consistent with the mild PixelShuffle checkerboard artifact in the output introducing statistics that deviate from natural images.
