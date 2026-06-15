"""
Compute PSNR for each image: noisy vs GT, and output vs GT.
Also checks sweep configs if images/sweep/ exists.
"""
import os
import math
import torch
from PIL import Image
from torchvision import transforms

to_tensor = transforms.ToTensor()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a - b) ** 2).mean().item()
    return float('inf') if mse == 0 else 20 * math.log10(1.0 / math.sqrt(mse))


def eval_dir(pred_dir, gt_dir, label):
    files = sorted(f for f in os.listdir(pred_dir) if not f.startswith('.') and f.endswith('.png'))
    scores = []
    for f in files:
        pred = to_tensor(Image.open(os.path.join(pred_dir, f)).convert('RGB'))
        gt   = to_tensor(Image.open(os.path.join(gt_dir,   f)).convert('RGB'))
        scores.append(psnr(pred, gt))
    avg = sum(scores) / len(scores)
    print(f"{label:45s}  avg={avg:.2f} dB   per-image: {[f'{s:.2f}' for s in scores]}")
    return avg


if __name__ == "__main__":
    gt_dir     = "images/gt"
    noisy_dir  = "images/noisy"
    output_dir = "images/output"

    print("=== Baseline ===")
    noisy_avg = eval_dir(noisy_dir,  gt_dir, "noisy input")
    eval_dir(output_dir, gt_dir, "current output (wp1, shuf0, zeros)")

    sweep_root = "images/sweep"
    if os.path.isdir(sweep_root):
        print("\n=== Sweep configs ===")
        configs = sorted(os.listdir(sweep_root))
        results = []
        for cfg in configs:
            cfg_dir = os.path.join(sweep_root, cfg)
            if not os.path.isdir(cfg_dir):
                continue
            files = [f for f in os.listdir(cfg_dir) if f.endswith('.png')]
            if not files:
                continue
            pred = to_tensor(Image.open(os.path.join(cfg_dir, files[0])).convert('RGB'))
            gt   = to_tensor(Image.open(os.path.join(gt_dir,  files[0])).convert('RGB'))
            score = psnr(pred, gt)
            results.append((score, cfg))
        results.sort(reverse=True)
        for score, cfg in results:
            marker = " <-- best" if score == results[0][0] else ""
            print(f"  {cfg:45s}  {score:.2f} dB{marker}")
        print(f"\n  noisy baseline: {noisy_avg:.2f} dB")
