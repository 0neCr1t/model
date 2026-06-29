"""Quick test of the dataset pipeline."""
import sys
from pathlib import Path

_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root))

from model.dataset.preprocess import build_vocabularies, VGCDataset, collate_fn
from torch.utils.data import DataLoader

samples_dir = _project_root / "model" / "dataset" / "samples"
if not samples_dir.exists() or not list(samples_dir.glob("*_turn*.json")):
    samples_dir = _project_root / "scraper" / "ShowdownScraper" / "data" / "dataset" / "raw"

vocabs, vocab_lists = build_vocabularies(samples_dir, min_count=2)
print(f"Vocab sizes: species={len(vocabs['species'])}, moves={len(vocabs['move'])}, "
      f"items={len(vocabs['item'])}, abilities={len(vocabs['ability'])}")

dataset = VGCDataset(samples_dir, vocabs)
print(f"Dataset size: {len(dataset)} samples")

# Show a few samples
for i in [2, 5, 10]:
    if i >= len(dataset):
        break
    s = dataset[i]
    print(f"\nSample {i}: turn={s['turn']}")
    print(f"  species: {[p['species_idx'] for p in s['pokemon']]}")
    print(f"  hp_pct: {[round(p['hp_pct'],2) for p in s['pokemon']]}")
    print(f"  boosts: {[p['boosts'].tolist() for p in s['pokemon']]}")
    print(f"  labels: {s['labels']}")

# Test DataLoader with a batch
loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
for batch in loader:
    print(f"\nBatch: species={batch['species'].shape}, hp={batch['hp_pct'].shape}")
    print(f"  move_labels: {batch['move_labels']}")
    break

print("\nDataset pipeline OK!")
