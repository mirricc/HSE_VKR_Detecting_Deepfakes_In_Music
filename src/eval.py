import argparse

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import AudioDataset
from src.data.manifest import load_manifest
from src.models.baseline import get_model


def compute_eer(labels, scores):
    thresholds = np.sort(scores)
    fpr = np.zeros_like(thresholds)
    fnr = np.zeros_like(thresholds)
    pos = labels.sum()
    neg = (1 - labels).sum()
    for i, thr in enumerate(thresholds):
        pred = (scores >= thr).astype(int)
        fp = ((pred == 1) & (labels == 0)).sum()
        fn = ((pred == 0) & (labels == 1)).sum()
        fpr[i] = fp / neg if neg else 0.0
        fnr[i] = fn / pos if pos else 0.0
    idx = np.nanargmin(np.abs(fpr - fnr))
    return (fpr[idx] + fnr[idx]) / 2.0, thresholds[idx]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    scores = []
    labels = []
    for spec, label in loader:
        logits = model(spec.to(device))
        prob = torch.softmax(logits, dim=1)[:, 1]
        scores.append(prob.cpu().numpy())
        labels.append(label.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    args = parser.parse_args()

    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    manifest = load_manifest(config["data"]["manifest"])
    test_df = manifest[manifest["split"] == "test"]
    test_ds = AudioDataset(
        test_df,
        sample_rate=config["data"]["sample_rate"],
        segment_seconds=config["data"]["segment_seconds"],
        n_mels=config["features"]["n_mels"],
        n_fft=config["features"]["n_fft"],
        hop_length=config["features"]["hop_length"],
        fmin=config["features"]["fmin"],
        fmax=config["features"]["fmax"],
        train=False,
    )
    test_loader = DataLoader(test_ds, batch_size=config["training"]["batch_size"], shuffle=False)

    model = get_model(
        name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    scores, labels = predict(model, test_loader, device)
    preds = (scores >= 0.5).astype(int)

    eer, thr = compute_eer(labels, scores)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    auc = roc_auc_score(labels, scores)

    print(f"EER {eer:.4f} (thr {thr:.4f}) | AUC {auc:.4f} | Acc {acc:.4f} | F1 {f1:.4f}")


if __name__ == "__main__":
    main()
