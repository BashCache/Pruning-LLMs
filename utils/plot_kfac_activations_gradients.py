"""
Utility script to analyze and visualize activations, gradients, and Kronecker-OBD scores
across diffusion timesteps from a K-FAC backup file (.pt or .pkl).

Usage:
    python utils/plot_kfac_activations_gradients.py \
        --input kfac_store_activations_gradients_backup.pt \
        --output_dir kfac_plots \
        --sample_layers 6
"""

import argparse
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for servers
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def load_kfac_store(file_path: str) -> Dict[str, Dict[int, Dict[str, Optional[torch.Tensor]]]]:
    """Load K-FAC statistics dictionary from .pt or .pkl file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Backup file not found: {file_path}")

    logger.info(f"Loading K-FAC store from {file_path} ...")
    try:
        data = torch.load(file_path, map_location="cpu")
    except Exception:
        import pickle
        with open(file_path, "rb") as f:
            data = pickle.load(f)

    logger.info(f"Successfully loaded store containing {len(data)} layers.")
    return data


def sanitize_filename(name: str) -> str:
    """Convert layer name to a safe filename."""
    return re.sub(r"[^\w\.-]", "_", name)


def to_numpy(tensor: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    """Convert a PyTorch tensor to numpy array safely."""
    if tensor is None:
        return None
    return tensor.detach().float().cpu().numpy()


def plot_per_layer_stats(
    layer_name: str,
    ts_dict: Dict[int, Dict[str, Optional[torch.Tensor]]],
    output_dir: str,
) -> None:
    """
    Generate detailed 2x2 statistics plot and heatmaps for a single layer.
    """
    timesteps = sorted(ts_dict.keys())
    if not timesteps:
        return

    # Extract statistics tensors across timesteps
    diag_A_list = []
    diag_WAW_list = []
    diag_G_list = []
    diag_WtGW_list = []

    for t in timesteps:
        stats = ts_dict[t]
        diag_A_list.append(to_numpy(stats.get("diag_A")))
        diag_WAW_list.append(to_numpy(stats.get("diag_WAW")))
        diag_G_list.append(to_numpy(stats.get("diag_G")))
        diag_WtGW_list.append(to_numpy(stats.get("diag_WtGW")))

    # Convert lists to 2D numpy arrays (shape: T x d)
    A_mat = np.array(diag_A_list) if diag_A_list[0] is not None else None
    WAW_mat = np.array(diag_WAW_list) if diag_WAW_list[0] is not None else None
    G_mat = np.array(diag_G_list) if diag_G_list[0] is not None else None
    WtGW_mat = np.array(diag_WtGW_list) if diag_WtGW_list[0] is not None else None

    # ------------------------------------------------------------------- #
    # 1. 2x2 Line Plots: Mean & Percentiles across Timesteps               #
    # ------------------------------------------------------------------- #
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Activation & Gradient Statistics across Timesteps\nLayer: {layer_name}", fontsize=14, fontweight="bold")

    stat_configs = [
        (A_mat, "diag(A): Input Activations (E[x^2])", axes[0, 0], "blue"),
        (WAW_mat, "diag(WAW^T): Output Activations (E[(Wx)^2])", axes[0, 1], "green"),
        (G_mat, "diag(G): Output Gradients (E[g_out^2])", axes[1, 0], "red"),
        (WtGW_mat, "diag(W^T G W): Input Gradients (E[g_in^2])", axes[1, 1], "purple"),
    ]

    for mat, title, ax, color in stat_configs:
        if mat is not None:
            mean_vals = np.mean(mat, axis=1)
            std_vals = np.std(mat, axis=1)
            p25 = np.percentile(mat, 25, axis=1)
            p75 = np.percentile(mat, 75, axis=1)
            max_vals = np.max(mat, axis=1)

            ax.plot(timesteps, mean_vals, label="Mean", color=color, linewidth=2)
            ax.fill_between(timesteps, p25, p75, color=color, alpha=0.2, label="25th-75th percentile")
            ax.plot(timesteps, max_vals, label="Max", color=color, linestyle="--", alpha=0.6)

            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Diffusion Timestep t")
            ax.set_ylabel("Magnitude (Raw Second Moment)")
            ax.set_yscale("log")
            ax.grid(True, which="both", linestyle="--", alpha=0.4)
            ax.legend(loc="best")
        else:
            ax.text(0.5, 0.5, "Data Not Available", horizontalalignment="center", verticalalignment="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    safe_name = sanitize_filename(layer_name)
    line_plot_path = os.path.join(output_dir, f"{safe_name}_line_stats.png")
    fig.savefig(line_plot_path, dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------- #
    # 2. Heatmaps: Timestep vs Feature Index                             #
    # ------------------------------------------------------------------- #
    if A_mat is not None or G_mat is not None:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f"Spatial Heatmaps across Timesteps\nLayer: {layer_name}", fontsize=14, fontweight="bold")

        if A_mat is not None:
            im0 = axes[0].imshow(np.log1p(A_mat), aspect="auto", cmap="viridis", origin="upper",
                                 extent=[0, A_mat.shape[1], timesteps[-1], timesteps[0]])
            axes[0].set_title("Input Activations log(1 + diag(A))\n(Y: Timestep t, X: Input Feature j)", fontsize=11)
            axes[0].set_ylabel("Timestep t")
            axes[0].set_xlabel("Input Feature Index j")
            fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        if G_mat is not None:
            im1 = axes[1].imshow(np.log1p(G_mat * 1e4), aspect="auto", cmap="magma", origin="upper",
                                 extent=[0, G_mat.shape[1], timesteps[-1], timesteps[0]])
            axes[1].set_title("Output Gradients log(1 + 10^4 * diag(G))\n(Y: Timestep t, X: Output Neuron i)", fontsize=11)
            axes[1].set_ylabel("Timestep t")
            axes[1].set_xlabel("Output Neuron Index i")
            fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        heatmap_path = os.path.join(output_dir, f"{safe_name}_heatmaps.png")
        fig.savefig(heatmap_path, dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------- #
    # 3. KFAC OBD Row Saliency Score Visualization                        #
    # ------------------------------------------------------------------- #
    if G_mat is not None and WAW_mat is not None:
        row_scores = 0.5 * G_mat * WAW_mat  # Shape: (T, d_out)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
        fig.suptitle(f"K-FAC OBD Row Saliency Scores s_row(t) = 0.5 * diag(G) * diag(WAW^T)\nLayer: {layer_name}", fontsize=13, fontweight="bold")

        # Line plot of mean row score across timesteps
        mean_row = np.mean(row_scores, axis=1)
        p25_row = np.percentile(row_scores, 25, axis=1)
        p75_row = np.percentile(row_scores, 75, axis=1)

        ax1.plot(timesteps, mean_row, color="darkred", linewidth=2, label="Mean Row Score")
        ax1.fill_between(timesteps, p25_row, p75_row, color="darkred", alpha=0.2, label="25th-75th percentile")
        ax1.set_title("Mean Saliency Score vs Timestep", fontsize=11)
        ax1.set_xlabel("Diffusion Timestep t")
        ax1.set_ylabel("Saliency Score")
        ax1.set_yscale("log")
        ax1.grid(True, which="both", linestyle="--", alpha=0.4)
        ax1.legend()

        # Heatmap of row scores over time
        im = ax2.imshow(np.log1p(row_scores * 1e6), aspect="auto", cmap="inferno", origin="upper",
                        extent=[0, row_scores.shape[1], timesteps[-1], timesteps[0]])
        ax2.set_title("Saliency Heatmap log(1 + 10^6 * s_row(t))\n(Y: Timestep t, X: Row / Neuron i)", fontsize=11)
        ax2.set_ylabel("Timestep t")
        ax2.set_xlabel("Output Neuron Index i")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        score_path = os.path.join(output_dir, f"{safe_name}_obd_scores.png")
        fig.savefig(score_path, dpi=150)
        plt.close(fig)


def plot_summary_across_layers(
    store: Dict[str, Dict[int, Dict[str, Optional[torch.Tensor]]]],
    output_dir: str,
) -> None:
    """
    Generate model-wide summary plots comparing activation and gradient dynamics across all layers.
    """
    logger.info("Generating global summary plots across all layers ...")
    layer_names = list(store.keys())
    if not layer_names:
        return

    sample_ts = sorted(store[layer_names[0]].keys())

    # Collect mean A, WAW, G per layer across timesteps
    mean_A_per_layer = []
    mean_G_per_layer = []
    layer_labels = []

    for layer_name in layer_names:
        ts_dict = store[layer_name]
        mean_A_t = []
        mean_G_t = []

        for t in sample_ts:
            stats = ts_dict.get(t, {})
            A = stats.get("diag_A")
            G = stats.get("diag_G")

            mean_A_t.append(A.mean().item() if A is not None else 0.0)
            mean_G_t.append(G.mean().item() if G is not None else 0.0)

        mean_A_per_layer.append(mean_A_t)
        mean_G_per_layer.append(mean_G_t)

        # Simplify layer label for display
        short_label = layer_name.replace("model.layers.", "L").replace(".self_attn", "").replace(".mlp", "")
        layer_labels.append(short_label)

    A_summary = np.array(mean_A_per_layer)  # (N_layers, T)
    G_summary = np.array(mean_G_per_layer)  # (N_layers, T)

    # 1. Global Heatmaps: Layer vs Timestep
    fig, axes = plt.subplots(1, 2, figsize=(18, 10))
    fig.suptitle("Global Layer-wise Dynamics across Diffusion Timesteps", fontsize=15, fontweight="bold")

    im0 = axes[0].imshow(np.log1p(A_summary), aspect="auto", cmap="Blues", origin="upper",
                         extent=[sample_ts[0], sample_ts[-1], len(layer_names), 0])
    axes[0].set_title("Mean Input Activation scale log(1 + E[diag(A)])", fontsize=12)
    axes[0].set_xlabel("Diffusion Timestep t")
    axes[0].set_ylabel("Layer Index")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(np.log1p(G_summary * 1e5), aspect="auto", cmap="Reds", origin="upper",
                         extent=[sample_ts[0], sample_ts[-1], len(layer_names), 0])
    axes[1].set_title("Mean Gradient scale log(1 + 10^5 * E[diag(G)])", fontsize=12)
    axes[1].set_xlabel("Diffusion Timestep t")
    axes[1].set_ylabel("Layer Index")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    summary_heatmap_path = os.path.join(output_dir, "global_layer_timesteps_heatmap.png")
    fig.savefig(summary_heatmap_path, dpi=150)
    plt.close(fig)

    # 2. Gradient-to-Activation Ratio Heatmap
    ratio_summary = G_summary / (A_summary + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(np.log1p(ratio_summary * 1e4), aspect="auto", cmap="plasma", origin="upper",
                   extent=[sample_ts[0], sample_ts[-1], len(layer_names), 0])
    ax.set_title("Gradient-to-Activation Ratio (Sensitivity Scale)\nlog(1 + 10^4 * E[G] / E[A])", fontsize=13, fontweight="bold")
    ax.set_xlabel("Diffusion Timestep t")
    ax.set_ylabel("Layer Index")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    ratio_path = os.path.join(output_dir, "global_sensitivity_ratio.png")
    fig.savefig(ratio_path, dpi=150)
    plt.close(fig)

    logger.info(f"Summary plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Visualize K-FAC activations and gradients across diffusion timesteps.")
    parser.add_argument("--input", type=str, default="kfac_store_activations_gradients_backup.pt",
                        help="Path to K-FAC backup file (.pt or .pkl)")
    parser.add_argument("--output_dir", type=str, default="kfac_plots",
                        help="Directory to save output visualization plots")
    parser.add_argument("--sample_layers", type=int, default=8,
                        help="Number of representative layers to plot in detail (0 for all layers)")
    parser.add_argument("--layer_names", nargs="+", default=None,
                        help="Specific layer names to plot")

    args = parser.parse_args()

    store = load_kfac_store(args.input)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Global summary plot
    plot_summary_across_layers(store, args.output_dir)

    # 2. Per-layer detailed plots
    all_layers = list(store.keys())

    if args.layer_names:
        selected_layers = [l for l in args.layer_names if l in store]
    elif args.sample_layers > 0 and args.sample_layers < len(all_layers):
        # Evenly space out layer selection across model depth
        indices = np.linspace(0, len(all_layers) - 1, args.sample_layers, dtype=int)
        selected_layers = [all_layers[i] for i in indices]
    else:
        selected_layers = all_layers

    logger.info(f"Generating detailed plots for {len(selected_layers)} layers ...")
    for layer_name in tqdm(selected_layers, desc="Plotting layer stats"):
        plot_per_layer_stats(layer_name, store[layer_name], args.output_dir)

    logger.info(f"All visualizations successfully saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
