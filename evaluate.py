"""
Image quality evaluation: PSNR, SSIM, MS-SSIM, LPIPS, NIQE
Full-reference metrics (PSNR, SSIM, MS-SSIM, LPIPS) compare predictions to GT.
No-reference metric (NIQE) scores each image independently — lower is better.
"""
import os
import math
import torch
from PIL import Image
from torchvision import transforms
from torchmetrics.image import (
    StructuralSimilarityIndexMeasure,
    MultiScaleStructuralSimilarityIndexMeasure,
    LearnedPerceptualImagePatchSimilarity,
)
import pyiqa

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
to_tensor = transforms.ToTensor()


def load_image(path: str) -> torch.Tensor:
    return to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = ((pred - gt) ** 2).mean().item()
    return float("inf") if mse == 0 else 20 * math.log10(1.0 / math.sqrt(mse))


def list_images(directory: str):
    return sorted(
        f for f in os.listdir(directory)
        if not f.startswith(".") and f.lower().endswith((".png", ".jpg", ".jpeg"))
    )


def evaluate(pred_dir: str, gt_dir: str, label: str, metrics: dict) -> dict:
    files = list_images(pred_dir)
    if not files:
        print(f"  No images found in {pred_dir}")
        return {}

    results = {name: [] for name in metrics}
    results["psnr"] = []

    for fname in files:
        pred = load_image(os.path.join(pred_dir, fname))
        gt   = load_image(os.path.join(gt_dir,   fname))

        results["psnr"].append(psnr(pred, gt))

        for name, fn in metrics.items():
            if name == "niqe":
                results[name].append(fn(pred).item())
            elif name == "lpips":
                results[name].append(fn(pred, gt).item())
            else:
                results[name].append(fn(pred, gt).item())

    return results


def evaluate_no_ref(pred_dir: str, label: str, niqe_fn) -> list:
    files = list_images(pred_dir)
    scores = []
    for fname in files:
        img = load_image(os.path.join(pred_dir, fname))
        scores.append(niqe_fn(img).item())
    return scores


def print_results(label: str, results: dict):
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    for name, values in results.items():
        avg = sum(values) / len(values)
        per = "  ".join(f"{v:.3f}" for v in values)
        unit = " dB" if name == "psnr" else ""
        direction = " (↑ better)" if name in ("psnr", "ssim", "ms_ssim") else " (↓ better)"
        print(f"  {name.upper():8s}: avg={avg:.4f}{unit}{direction}   [{per}]")


if __name__ == "__main__":
    gt_dir     = "images/gt"
    noisy_dir  = "images/noisy"
    output_dir = "images/output"

    print(f"Device: {DEVICE}")
    print("Loading metrics...")

    ssim    = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    ms_ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    lpips   = LearnedPerceptualImagePatchSimilarity(net_type="alex").to(DEVICE)
    niqe    = pyiqa.create_metric("niqe", device=DEVICE)

    metric_fns = {
        "ssim":    ssim,
        "ms_ssim": ms_ssim,
        "lpips":   lpips,
        "niqe":    niqe,
    }

    print("Evaluating...")

    noisy_results  = evaluate(noisy_dir,  gt_dir, "Noisy input",    metric_fns)
    output_results = evaluate(output_dir, gt_dir, "Denoised output", metric_fns)

    print_results("Noisy input vs GT", noisy_results)
    print_results("Denoised output vs GT", output_results)

    # Delta summary
    print(f"\n{'─'*60}")
    print("  Delta (denoised − noisy)   [positive = improvement for ↑ metrics]")
    print(f"{'─'*60}")
    for name in noisy_results:
        n_avg = sum(noisy_results[name])  / len(noisy_results[name])
        o_avg = sum(output_results[name]) / len(output_results[name])
        delta = o_avg - n_avg
        better = (delta > 0) if name in ("psnr", "ssim", "ms_ssim") else (delta < 0)
        sign = "✓" if better else "✗"
        print(f"  {name.upper():8s}: {delta:+.4f}  {sign}")
