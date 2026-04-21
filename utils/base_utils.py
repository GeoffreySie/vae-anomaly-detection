import os

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import pandas as pd

import torch
from sklearn.metrics import roc_auc_score
from torchmetrics.image import StructuralSimilarityIndexMeasure



def generate_new_images(model, device, num_samples=9):
    model.eval()
    z_dim = model.vae.z_dim
    z = torch.randn(num_samples, z_dim).to(device)
    with torch.no_grad():
        generated = model.vae.decode(z).cpu()

    plt.figure(figsize=(10, 10))
    for i in range(num_samples):
        plt.subplot(3, 3, i + 1)
        plt.imshow(generated[i].permute(1, 2, 0).clamp(0, 1))
        plt.axis("off")
    plt.suptitle("Generated Images")
    plt.show()


def evaluate_model(model, dataloader, device="cuda",
                   good_label_index=2, percentile=95):
    """
    Run a single evaluation pass over *dataloader* and return all metrics.
    """
    model.eval()
    model.to(device)

    ssim = StructuralSimilarityIndexMeasure(
        data_range=1.0, return_full_image=True
    ).to(device)

    all_labels, all_scores = [], []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            B, C, H, W = images.shape

            mu, _ = model.vae.encode(images)
            recon = model.vae.decode(mu)

            _, ssim_map = ssim(recon, images)
            anomaly_map = (1 - ssim_map).mean(dim=1, keepdim=True)

            # Top-k percentile scoring
            flat = anomaly_map.view(B, -1)
            k = max(1, int((1 - percentile / 100) * flat.size(1)))
            topk_vals, _ = torch.topk(flat, k, dim=1)
            scores = topk_vals.mean(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())

    labels_arr = np.array(all_labels)
    scores_arr = np.array(all_scores)

    binary = np.ones_like(labels_arr)
    binary[labels_arr == good_label_index] = 0
    auroc = float(roc_auc_score(binary, scores_arr))

    return {
        "labels": labels_arr,
        "scores": scores_arr,
        "auroc": auroc,
    }



def generate_box_plot(true_labels, anomaly_scores, good_label_index=2, model_name="model", class_names=None):

    if class_names is None:
        unique = sorted(set(true_labels))
        class_names = {i: str(i) for i in unique}

    df = pd.DataFrame({
        "Class": [class_names.get(l, str(l)) for l in true_labels],
        "Error": anomaly_scores,
    })

    # Sort so good label appears first
    good_name = class_names.get(good_label_index, str(good_label_index))
    order = [good_name] + sorted(
        [n for n in df["Class"].unique() if n != good_name]
    )

    plt.figure(figsize=(12, 6))
    sns.boxplot(x="Class", y="Error", data=df, order=order, palette="Set2")
    plt.ylabel("Reconstruction Error")
    plt.xlabel("Class")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()


def visualise_latent_space(model, dataloader, device="cuda", class_names=None,
                           n_neighbors=30, min_dist=0.05):
    """Project latent mu vectors to 2D with UMAP and scatter-plot by class."""
    from umap import UMAP

    model.eval()
    all_mu, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            mu, _ = model.vae.encode(images.to(device))
            all_mu.append(mu.cpu().numpy())
            all_labels.append(labels.numpy())

    mu_arr = np.concatenate(all_mu)
    labels_arr = np.concatenate(all_labels)
    coords = UMAP(n_components=2, n_neighbors=n_neighbors,
                   min_dist=min_dist, random_state=42).fit_transform(mu_arr)

    if class_names is None:
        class_names = {i: str(i) for i in sorted(set(labels_arr))}

    plt.figure(figsize=(10, 8))
    for label in sorted(set(labels_arr)):
        mask = labels_arr == label
        plt.scatter(coords[mask, 0], coords[mask, 1],
                    label=class_names.get(label, str(label)), alpha=0.6, s=20)
    plt.legend(fontsize=8, markerscale=2)
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.tight_layout()
    plt.show()


def save_model_weights(model, filepath="weights/default.pth"):
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"Saved to: {filepath}")
