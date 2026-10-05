import os
import json
import shutil
import argparse
import torch
from safetensors.torch import safe_open, save_file
from huggingface_hub import snapshot_download

def main():
    parser = argparse.ArgumentParser(description="Shrink pruned LLaDA model safetensors by removing pruned intermediate dims.")
    parser.add_argument(
        "--model_id_or_path",
        type=str,
        default="BashCache/Llada-2048-64-timesteps",
        help="Hugging Face repo ID or local directory containing the pruned model (default: BashCache/Llada-2048-64-timesteps)",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default="./llada_2048_64timesteps_shrunk",
        help="Output directory to save the shrunk model (default: ./llada_2048_64timesteps_shrunk)",
    )
    args = parser.parse_args()

    model_input = args.model_id_or_path
    if os.path.isdir(model_input):
        model_path = model_input
        print(f"Using local model path: {model_path}")
    else:
        print(f"Downloading model snapshot from Hugging Face: {model_input}...")
        model_path = snapshot_download(repo_id=model_input)
        print(f"Downloaded model snapshot to: {model_path}")

    out_path = args.out_path
    os.makedirs(out_path, exist_ok=True)

    print("Loading config...")
    config_file = os.path.join(model_path, "config.json")
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"config.json not found in {model_path}")
    with open(config_file, "r") as f:
        config = json.load(f)

    print("Reading and slicing tensors...")
    new_state_dict = {}

    safetensor_file = os.path.join(model_path, "model.safetensors")
    if not os.path.exists(safetensor_file):
        raise FileNotFoundError(f"model.safetensors not found in {model_path}")

    with safe_open(safetensor_file, framework="pt", device="cpu") as f:
        keys = f.keys()

        # First, find surviving indices per layer
        surviving_indices_per_layer = {}
        for key in keys:
            parts = key.split(".")
            if len(parts) >= 6 and parts[0] == "model" and parts[1] == "transformer" and parts[2] == "blocks":
                layer_idx = int(parts[3])
                proj_name = parts[4]
                if proj_name == "ff_proj":
                    gate_w = f.get_tensor(key)
                    gate_mag = gate_w.abs().sum(dim=1)
                    if layer_idx not in surviving_indices_per_layer:
                        surviving_indices_per_layer[layer_idx] = (gate_mag > 0)
                    else:
                        surviving_indices_per_layer[layer_idx] = surviving_indices_per_layer[layer_idx] | (gate_mag > 0)
                elif proj_name == "up_proj":
                    up_w = f.get_tensor(key)
                    up_mag = up_w.abs().sum(dim=1)
                    if layer_idx not in surviving_indices_per_layer:
                        surviving_indices_per_layer[layer_idx] = (up_mag > 0)
                    else:
                        surviving_indices_per_layer[layer_idx] = surviving_indices_per_layer[layer_idx] | (up_mag > 0)
                elif proj_name == "ff_out":
                    down_w = f.get_tensor(key)
                    down_mag = down_w.abs().sum(dim=0)
                    if layer_idx not in surviving_indices_per_layer:
                        surviving_indices_per_layer[layer_idx] = (down_mag > 0)
                    else:
                        surviving_indices_per_layer[layer_idx] = surviving_indices_per_layer[layer_idx] | (down_mag > 0)

        new_intermediate_size = None
        for layer_idx, mask in surviving_indices_per_layer.items():
            surv = torch.where(mask)[0]
            if new_intermediate_size is None:
                new_intermediate_size = len(surv)
            print(f"Layer {layer_idx} surviving indices: {len(surv)}")

        print(f"Updating config mlp_hidden_size to {new_intermediate_size}")
        config["mlp_hidden_size"] = new_intermediate_size

        # Now copy and slice tensors
        for key in keys:
            tensor = f.get_tensor(key)
            parts = key.split(".")
            if len(parts) >= 6 and parts[0] == "model" and parts[1] == "transformer" and parts[2] == "blocks":
                layer_idx = int(parts[3])
                proj_name = parts[4]

                if layer_idx in surviving_indices_per_layer:
                    surv_idx = torch.where(surviving_indices_per_layer[layer_idx])[0]

                    if proj_name == "ff_proj":
                        tensor = tensor[surv_idx, :]
                    elif proj_name == "up_proj":
                        tensor = tensor[surv_idx, :]
                    elif proj_name == "ff_out":
                        tensor = tensor[:, surv_idx]

            new_state_dict[key] = tensor

    print("Saving new safetensors...")
    save_file(new_state_dict, os.path.join(out_path, "model.safetensors"), metadata={"format": "pt"})

    print("Saving config...")
    with open(os.path.join(out_path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Copying remaining files...")
    for filename in os.listdir(model_path):
        if filename not in ["model.safetensors", "config.json", "pruning_results.json", ".git", ".gitattributes"]:
            src = os.path.join(model_path, filename)
            dst = os.path.join(out_path, filename)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

    print(f"Shrunk model successfully saved to {out_path}!")

if __name__ == "__main__":
    main()
