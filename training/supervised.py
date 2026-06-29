"""Supervised training loop for VGC neural network.

Trains the network to imitate human VGC players using replay data.

Usage:
  cd project_root
  .venv\\Scripts\\activate
  python model/training/supervised.py --epochs 50 --batch_size 32

The script:
  1. Builds vocabularies from the dataset
  2. Splits data into train/val
  3. Trains the VGCNetwork with:
     - Cross-entropy loss for move prediction
     - Cross-entropy loss for target prediction  
     - Optionally value loss from match result
  4. Saves checkpoints to model/checkpoints/
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root))

from model.dataset.preprocess import (
    build_vocabularies, VGCDataset, collate_fn,
)
from model.network.policy_value import VGCNetwork

CHECKPOINT_DIR = _project_root / "model" / "checkpoints"


def compute_loss(output: dict, batch: dict, value_weight: float = 0.01) -> dict:
    """Compute supervised losses.

    Args:
        output: Model output dict with move_logits, target_logits, value.
        batch: Batch dict with move_labels, target_labels.
        value_weight: Weight for value loss (default low since few replays have result).

    Returns:
        dict with 'total', 'move', 'target', 'value' losses.
    """
    B = batch["move_labels"].size(0)

    # Replace padding (0) with ignore_index
    move_labels = batch["move_labels"].clone()
    target_labels = batch["target_labels"].clone()
    # No padding for now - all labels are valid or zero

    move_loss = nn.functional.cross_entropy(
        output["move_logits"].reshape(B * 2, -1),
        move_labels.reshape(-1),
    )

    target_loss = nn.functional.cross_entropy(
        output["target_logits"].reshape(B * 2, -1),
        target_labels.reshape(-1),
    )

    # Value loss: regress to 0 (placeholder until we have win/loss labels)
    value_loss = nn.functional.mse_loss(
        output["value"],
        torch.zeros_like(output["value"]),
    )

    total = move_loss + target_loss + value_weight * value_loss

    return {
        "total": total,
        "move": move_loss,
        "target": target_loss,
        "value": value_loss,
    }


def compute_accuracy(output: dict, batch: dict) -> dict:
    """Compute top-1 accuracy for move and target predictions."""
    B = batch["move_labels"].size(0)

    move_preds = output["move_logits"].reshape(B * 2, -1).argmax(dim=-1)
    move_labels_flat = batch["move_labels"].reshape(-1)
    move_acc = (move_preds == move_labels_flat).float().mean().item()

    target_preds = output["target_logits"].reshape(B * 2, -1).argmax(dim=-1)
    target_labels_flat = batch["target_labels"].reshape(-1)
    target_acc = (target_preds == target_labels_flat).float().mean().item()

    return {"move_acc": move_acc, "target_acc": target_acc}


def train_epoch(model, loader, optimizer, device):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    total_move = 0.0
    total_target = 0.0
    n_batches = 0

    for batch in loader:
        # Move tensors to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        optimizer.zero_grad()
        output = model(batch)
        losses = compute_loss(output, batch)
        losses["total"].backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        total_loss += losses["total"].item()
        total_move += losses["move"].item()
        total_target += losses["target"].item()
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "move_loss": total_move / n_batches,
        "target_loss": total_target / n_batches,
    }


@torch.no_grad()
def validate(model, loader, device):
    """Run validation."""
    model.eval()
    total_loss = 0.0
    total_move_acc = 0.0
    total_target_acc = 0.0
    n_batches = 0

    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        output = model(batch)
        losses = compute_loss(output, batch)
        acc = compute_accuracy(output, batch)

        total_loss += losses["total"].item()
        total_move_acc += acc["move_acc"]
        total_target_acc += acc["target_acc"]
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "move_acc": total_move_acc / n_batches,
        "target_acc": total_target_acc / n_batches,
    }


def main():
    parser = argparse.ArgumentParser(description="Train VGC neural network")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Build vocabularies and dataset
    samples_dir = _project_root / "model" / "dataset" / "samples"
    if not samples_dir.exists() or not list(samples_dir.glob("*_turn*.json")):
        samples_dir = _project_root / "scraper" / "ShowdownScraper" / "data" / "dataset" / "raw"
    print(f"Building vocabularies from {samples_dir}...")
    vocabs, vocabs_list = build_vocabularies(samples_dir, min_count=2)
    print(f"  Species: {len(vocabs['species'])}  Moves: {len(vocabs['move'])}  "
          f"Items: {len(vocabs['item'])}  Abilities: {len(vocabs['ability'])}")

    dataset = VGCDataset(samples_dir, vocabs)
    n_total = len(dataset)
    n_val = max(1, int(n_total * args.val_split))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])
    print(f"  Train: {n_train}  Val: {n_val}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate_fn, drop_last=False)

    # Create model
    model = VGCNetwork(
        num_species=len(vocabs["species"]),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=4,
        max_moves=4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Save checkpoints
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save vocabs
    (CHECKPOINT_DIR / f"vocabs_{timestamp}.json").write_text(json.dumps({
        k: list(v.keys()) for k, v in vocabs.items()
    }))

    best_val_loss = float("inf")

    print(f"\n{'='*60}")
    print(f"Training {args.epochs} epochs...")
    print(f"{'='*60}")

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        val_metrics = validate(model, val_loader, device)

        scheduler.step()

        # Print metrics
        print(f"Epoch {epoch:3d} | "
              f"train: loss={train_metrics['loss']:.4f} "
              f"move={train_metrics['move_loss']:.4f} "
              f"target={train_metrics['target_loss']:.4f} | "
              f"val: loss={val_metrics['loss']:.4f} "
              f"move_acc={val_metrics['move_acc']:.3f} "
              f"target_acc={val_metrics['target_acc']:.3f}")

        # Save best model
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            ckpt_path = CHECKPOINT_DIR / f"best_{timestamp}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_metrics["loss"],
                "val_move_acc": val_metrics["move_acc"],
                "val_target_acc": val_metrics["target_acc"],
                "vocabs": vocabs,
                "args": vars(args),
            }, ckpt_path)
            print(f"  -> Saved checkpoint: {ckpt_path.name}")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
