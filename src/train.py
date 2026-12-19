import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import load_config
from src.data.dataset import AudioDataset
from src.data.manifest import load_manifest
from src.models.baseline import get_model


def build_loaders(config, manifest):
    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]

    common = {
        "sample_rate": config["data"]["sample_rate"],
        "segment_seconds": config["data"]["segment_seconds"],
        "n_mels": config["features"]["n_mels"],
        "n_fft": config["features"]["n_fft"],
        "hop_length": config["features"]["hop_length"],
        "fmin": config["features"]["fmin"],
        "fmax": config["features"]["fmax"],
    }
    train_ds = AudioDataset(train_df, train=True, **common)
    val_ds = AudioDataset(val_df, train=False, **common)

    train_loader = DataLoader(
        train_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
    )
    return train_loader, val_loader


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for spec, label in tqdm(loader, desc="train"):
        spec, label = spec.to(device), label.to(device)
        optimizer.zero_grad()
        logits = model(spec)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * spec.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    for spec, label in tqdm(loader, desc="eval"):
        spec, label = spec.to(device), label.to(device)
        logits = model(spec)
        loss = criterion(logits, label)
        total_loss += loss.item() * spec.size(0)
        correct += (logits.argmax(1) == label).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(config["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = load_manifest(config["data"]["manifest"])
    train_loader, val_loader = build_loaders(config, manifest)

    model = get_model(
        name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    best_val_loss = float("inf")
    best_epoch = -1
    patience = config["training"]["early_stopping_patience"]
    bad_epochs = 0

    Path(config["paths"]["checkpoints"]).mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(config["paths"]["checkpoints"]) / "best.pt"

    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": config}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch}")
                break

    print(f"best epoch {best_epoch} (val_loss {best_val_loss:.4f}), saved to {ckpt_path}")


if __name__ == "__main__":
    main()
