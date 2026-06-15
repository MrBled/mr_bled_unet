import csv
import os
from collections import defaultdict

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from model import Model


def load_csv_weights(csv_path):
    layer_values = defaultdict(list)
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer_name = row['layer_name']
            if layer_name.startswith("model."):
                layer_name = layer_name[len("model."):]
            layer_values[layer_name].append(float(row['value']))
    return layer_values


def build_model(csv_path):
    model = Model()
    state_dict = model.state_dict()
    csv_layers = load_csv_weights(csv_path)

    # CSV has m_up1 and m_up3 names swapped relative to model definition
    swap_map = {
        'prior_net.m_up1': 'prior_net.m_up3',
        'prior_net.m_up3': 'prior_net.m_up1',
    }

    new_state_dict = {}
    for key in state_dict:
        # Try swapped key first, then original
        csv_key = key
        for prefix, replacement in swap_map.items():
            if key.startswith(prefix):
                csv_key = replacement + key[len(prefix):]
                break
        values = csv_layers[csv_key]
        shape = state_dict[key].shape          # PyTorch: (out, in, kH, kW)
        tensor = torch.tensor(values, dtype=torch.float32)
        if tensor.ndim == 0 or shape.numel() != tensor.numel():
            raise ValueError(f"Size mismatch for {key}")
        # CSV was flattened from (in, out, kH, kW) — permute to PyTorch convention
        in_ch, out_ch, kH, kW = shape[1], shape[0], shape[2], shape[3]
        tensor = tensor.reshape(in_ch, out_ch, kH, kW).permute(1, 0, 2, 3).contiguous()
        new_state_dict[key] = tensor

    model.load_state_dict(new_state_dict)
    return model


def run_inference(model, input_dir, output_dir, device):
    os.makedirs(output_dir, exist_ok=True)
    to_tensor = transforms.ToTensor()

    image_files = sorted(
        f for f in os.listdir(input_dir)
        if not f.startswith('.') and f.lower().endswith(('.png', '.jpg', '.jpeg'))
    )

    model.eval()
    with torch.no_grad():
        for fname in image_files:
            img = Image.open(os.path.join(input_dir, fname)).convert('RGB')
            x = to_tensor(img).unsqueeze(0).to(device)
            out = model(x).clamp(0.0, 1.0)
            save_image(out, os.path.join(output_dir, fname))
            print(f"  Saved: {fname}")


if __name__ == "__main__":
    csv_path = "weights.csv"
    input_dir = "images/noisy"
    output_dir = "images/output"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(csv_path).to(device)

    print("Running inference...")
    run_inference(model, input_dir, output_dir, device)
    print("Done.")
