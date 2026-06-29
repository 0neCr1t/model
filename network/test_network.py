"""Test the VGC network with a forward pass on real data."""
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root))

from model.dataset.preprocess import build_vocabularies, VGCDataset, collate_fn
from model.network.policy_value import VGCNetwork

samples_dir = _project_root / "model" / "dataset" / "samples"
if not samples_dir.exists() or not list(samples_dir.glob("*_turn*.json")):
    samples_dir = _project_root / "scraper" / "ShowdownScraper" / "data" / "dataset" / "raw"

vocabs, vocab_lists = build_vocabularies(samples_dir, min_count=2)
dataset = VGCDataset(samples_dir, vocabs, max_samples=100)

print(f"Dataset: {len(dataset)} samples")
print(f"Vocabs: species={len(vocabs['species'])} moves={len(vocabs['move'])}")

# Create network
model = VGCNetwork(
    num_species=len(vocabs["species"]),
    hidden_dim=128,
    num_layers=4,
    num_heads=4,
    max_moves=4,
)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# Test forward pass
loader = DataLoader(dataset, batch_size=8, collate_fn=collate_fn, shuffle=False)
batch = next(iter(loader))

print(f"Batch shapes:")
for k, v in batch.items():
    if isinstance(v, torch.Tensor):
        print(f"  {k}: {v.shape}")

output = model(batch)
print(f"Output shapes:")
for k, v in output.items():
    print(f"  {k}: {v.shape}")

# Verify loss compatibility
from torch.nn import CrossEntropyLoss, MSELoss

move_loss = CrossEntropyLoss()
target_loss = CrossEntropyLoss()
value_loss = MSELoss()

# Move loss: compare move_logits (B, 2, 4) with move_labels (B, 2)
m_loss = move_loss(
    output["move_logits"].reshape(-1, 4),
    batch["move_labels"].reshape(-1),
)

# Target loss: compare target_logits (B, 2, 2) with target_labels (B, 2)  
t_loss = target_loss(
    output["target_logits"].reshape(-1, 2),
    batch["target_labels"].reshape(-1),
)

# Value loss: dummy target
v_loss = value_loss(output["value"], torch.zeros_like(output["value"]))

print(f"\nLosses (untrained): move={m_loss.item():.4f} target={t_loss.item():.4f} value={v_loss.item():.4f}")

# Backward pass check
total = m_loss + t_loss + 0.1 * v_loss
total.backward()
print(f"Gradient check: OK (total grad = {sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None):.2f})")

print("\nNetwork forward + backward pass OK!")
