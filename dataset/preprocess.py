"""Convert scraper GameState JSONs to tensor features for training.

Feature vector per active Pokemon (4 in doubles = 4 tensors):
  - species: index into vocabulary (1 int)
  - hp_pct: float [0, 1] (1 float)
  - status: one-hot 7 (7 floats)
  - boosts: 5 floats normalized to [-1, 1] (5 floats)
  - item_known: bool (1 float)
  - ability_known: bool (1 float)
  - moves_mask: multi-hot over move vocab (size = len(move_vocab))

Field features:
  - weather: one-hot 6 (6 floats)
  - terrain: one-hot 5 (5 floats)
  - trick_room: bool (1 float)
  - tailwind_ally: bool (1 float)
  - tailwind_rival: bool (1 float)

Bench features (per Pokemon, up to 4 per side):
  - species index + hp_pct

Label:
  - For each active ally slot: move_index (int) + target_slot (int)
"""

import json
import math
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).parent.parent.parent

# ── vocabulary building ─────────────────────────────────────────────────────

def build_vocabularies(samples_dir: Path, min_count: int = 5):
    """Scan all samples and build species / move / item / ability vocabularies."""
    species_counter = Counter()
    move_counter = Counter()
    item_counter = Counter()
    ability_counter = Counter()

    files = sorted(samples_dir.glob("*.json"))
    for fpath in files:
        try:
            data = json.loads(fpath.read_text())
            gs = data["state"]
            # Count species from both sides
            for side in [gs["ally"], gs["rival"]]:
                for p in side.get("active", []):
                    species_counter[p["species"]] += 1
                    item_counter[p.get("item", "unknown")] += 1
                    ability_counter[p.get("ability", "unknown")] += 1
                    for m in p.get("moves", p.get("moves_seen", [])):
                        move_counter[m] += 1
                for p in side.get("team", side.get("team_seen", [])):
                    species_counter[p["species"]] += 1
        except Exception:
            continue

    # Filter by min_count and add special tokens
    species = ["<UNK>"] + [s for s, c in species_counter.items() if c >= min_count]
    moves = ["<NONE>"] + [m for m, c in move_counter.items() if c >= min_count]
    items = ["unknown", "none"] + [i for i, c in item_counter.items()
                                    if c >= min_count and i not in ("unknown", "none")]
    abilities = ["unknown", "none"] + [a for a, c in ability_counter.items()
                                        if c >= min_count and a not in ("unknown", "none")]

    return {
        "species": {s: i for i, s in enumerate(species)},
        "move": {m: i for i, m in enumerate(moves)},
        "item": {it: i for i, it in enumerate(items)},
        "ability": {a: i for i, a in enumerate(abilities)},
    }, {
        "species": species,
        "move": moves,
        "item": items,
        "ability": abilities,
    }


# ── feature extraction ──────────────────────────────────────────────────────

STATUS_MAP = {"brn": 0, "par": 1, "slp": 2, "frz": 3, "psn": 4, "tox": 5}
WEATHER_MAP = {"sun": 0, "rain": 1, "sand": 2, "hail": 3, "snow": 4}
TERRAIN_MAP = {"electric": 0, "grassy": 1, "misty": 2, "psychic": 3}
N_FIELD_FEATURES = 6 + 5 + 1 + 1 + 1  # weather + terrain + trick_room + tailwind_ally + tailwind_rival


def encode_pokemon(p: dict, vocabs: dict, is_ally: bool) -> dict:
    """Encode one Pokemon into feature tensors."""
    sp_idx = vocabs["species"].get(p["species"], 0)

    hp = p.get("hp_current") or 0
    hp_max = p.get("hp_max") or 100
    hp_pct = hp / max(hp_max, 1)

    status = p.get("status")
    status_onehot = [0.0] * 7
    if status and status in STATUS_MAP:
        status_onehot[STATUS_MAP[status]] = 1.0

    boosts = p.get("boosts", {})
    boost_vec = [
        (boosts.get("atk", 0) or 0) / 6.0,
        (boosts.get("def", boosts.get("def_", 0)) or 0) / 6.0,
        (boosts.get("spa", 0) or 0) / 6.0,
        (boosts.get("spd", 0) or 0) / 6.0,
        (boosts.get("spe", 0) or 0) / 6.0,
    ]

    item = p.get("item", "unknown") or "unknown"
    ability = p.get("ability", "unknown") or "unknown"

    moves_list = p.get("moves", p.get("moves_seen", [])) if is_ally else p.get("moves_seen", [])

    return {
        "species_idx": sp_idx,
        "hp_pct": hp_pct,
        "status_onehot": torch.tensor(status_onehot, dtype=torch.float32),
        "boosts": torch.tensor(boost_vec, dtype=torch.float32),
        "item": item,
        "ability": ability,
        "moves": moves_list,
        "item_known": 1.0 if item not in ("unknown", "none", "", None) else 0.0,
        "ability_known": 1.0 if ability not in ("unknown", "none", "", None) else 0.0,
    }


def encode_field(field: dict) -> torch.Tensor:
    """Encode field conditions into a fixed-size tensor."""
    weather = field.get("weather") or "none"
    terrain = field.get("terrain") or "none"
    trick_room = float(field.get("trick_room", False))
    tailwind_ally = float(field.get("tailwind_ally", False))
    tailwind_rival = float(field.get("tailwind_rival", False))

    weather_vec = [0.0] * 6
    if weather in WEATHER_MAP:
        weather_vec[WEATHER_MAP[weather]] = 1.0
    elif weather and weather != "none":
        weather_vec[5] = 1.0  # other/unknown

    terrain_vec = [0.0] * 5
    if terrain in TERRAIN_MAP:
        terrain_vec[TERRAIN_MAP[terrain]] = 1.0
    elif terrain and terrain != "none":
        terrain_vec[4] = 1.0  # other

    return torch.tensor(
        weather_vec + terrain_vec + [trick_room, tailwind_ally, tailwind_rival],
        dtype=torch.float32,
    )


def encode_label(moves_this_turn: list[dict], ally_pokemon: list[dict], vocabs: dict) -> dict:
    """Encode the action taken as label indices.

    Returns:
        {"slot_0": {"move_idx": int, "target": int}, "slot_1": {...}}
    """
    labels = {}
    for m in moves_this_turn:
        slot = m["slot"]
        si = 0 if slot == "a" else 1
        if si >= len(ally_pokemon):
            continue
        move_name = m["move"]
        target_raw = m.get("target", "")
        target_slot = 0 if (len(target_raw) > 2 and target_raw[2] == "a") else 1

        moves_available = ally_pokemon[si].get("moves", ally_pokemon[si].get("moves_seen", []))
        try:
            move_idx = moves_available.index(move_name)  # 0-indexed into available moves
        except ValueError:
            move_idx = 0

        labels[f"slot_{si}"] = {"move_idx": move_idx, "target_slot": target_slot}
    return labels


# ── Dataset ──────────────────────────────────────────────────────────────────

class VGCDataset(Dataset):
    """PyTorch Dataset of VGC training samples."""

    def __init__(self, samples_dir: Path, vocabs: dict, max_samples: int = None):
        self.samples_dir = Path(samples_dir)
        self.vocabs = vocabs
        self.files = sorted(self.samples_dir.glob("*_turn*.json"))
        if max_samples:
            self.files = self.files[:max_samples]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fpath = self.files[idx]
        data = json.loads(fpath.read_text(encoding="utf-8"))
        gs = data["state"]

        # Encode field
        field_tensor = encode_field(gs["field"])

        # Encode active Pokemon (4 in doubles: 2 ally, 2 rival)
        pokemon_features = []
        for side_key, is_ally in [("ally", True), ("rival", False)]:
            active = gs[side_key]["active"]
            for p in active[:2]:
                pokemon_features.append(encode_pokemon(p, self.vocabs, is_ally))

        # Pad to exactly 4 Pokemon
        while len(pokemon_features) < 4:
            pokemon_features.append({
                "species_idx": 0,
                "hp_pct": 0.0,
                "status_onehot": torch.zeros(7, dtype=torch.float32),
                "boosts": torch.zeros(5, dtype=torch.float32),
                "item": "unknown",
                "ability": "unknown",
                "moves": [],
                "item_known": 0.0,
                "ability_known": 0.0,
            })

        # Encode labels
        moves_this_turn = gs.get("moves_this_turn", [])
        ally_active = gs["ally"]["active"][:2]
        labels = encode_label(moves_this_turn, ally_active, self.vocabs)

        return {
            "field": field_tensor,
            "pokemon": pokemon_features,
            "labels": labels,
            "replay_id": data.get("replay_id", ""),
            "turn": gs["turn"],
        }


def collate_fn(batch: list[dict]) -> dict:
    """Custom collate: handles variable-length lists of Pokemon."""
    field = torch.stack([b["field"] for b in batch])

    # Each batch has B samples, each with 4 Pokemon
    species = torch.tensor([[p["species_idx"] for p in b["pokemon"]] for b in batch], dtype=torch.long)
    hp_pct = torch.tensor([[p["hp_pct"] for p in b["pokemon"]] for b in batch], dtype=torch.float32)
    status = torch.stack([torch.stack([p["status_onehot"] for p in b["pokemon"]]) for b in batch])
    boosts = torch.stack([torch.stack([p["boosts"] for p in b["pokemon"]]) for b in batch])
    item_known = torch.tensor([[p["item_known"] for p in b["pokemon"]] for b in batch], dtype=torch.float32)
    ability_known = torch.tensor([[p["ability_known"] for p in b["pokemon"]] for b in batch], dtype=torch.float32)

    # Labels
    move_labels = torch.tensor([
        [b["labels"].get("slot_0", {}).get("move_idx", 0),
         b["labels"].get("slot_1", {}).get("move_idx", 0)]
        for b in batch
    ], dtype=torch.long)

    target_labels = torch.tensor([
        [b["labels"].get("slot_0", {}).get("target_slot", 0),
         b["labels"].get("slot_1", {}).get("target_slot", 0)]
        for b in batch
    ], dtype=torch.long)

    return {
        "field": field,
        "species": species,
        "hp_pct": hp_pct,
        "status": status,
        "boosts": boosts,
        "item_known": item_known,
        "ability_known": ability_known,
        "move_labels": move_labels,
        "target_labels": target_labels,
    }


if __name__ == "__main__":
    samples_dir = PROJECT_ROOT / "model" / "dataset" / "samples"
    if not samples_dir.exists() or not list(samples_dir.glob("*_turn*.json")):
        # Fallback: try the old scraper data location
        samples_dir = PROJECT_ROOT / "scraper" / "ShowdownScraper" / "data" / "dataset" / "raw"
    vocabs, _ = build_vocabularies(samples_dir, min_count=2)
    print(f"Vocab sizes: species={len(vocabs['species'])}, moves={len(vocabs['move'])}, "
          f"items={len(vocabs['item'])}, abilities={len(vocabs['ability'])}")

    dataset = VGCDataset(samples_dir, vocabs)
    print(f"Dataset size: {len(dataset)} samples")

    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Sample 0: turn={sample['turn']}, field={sample['field'].numpy()}")
        print(f"  Labels: {sample['labels']}")
