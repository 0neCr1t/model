"""Species and move embedding layers."""

import torch
import torch.nn as nn


class SpeciesEmbedding(nn.Module):
    """Learned embedding for Pokemon species.

    Args:
        num_species: Size of species vocabulary.
        dim: Embedding dimension.
    """
    def __init__(self, num_species: int, dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(num_species, dim, padding_idx=0)
        self.dim = dim

    def forward(self, species_idx: torch.Tensor) -> torch.Tensor:
        """species_idx: (B, 4) -> (B, 4, dim)"""
        return self.embedding(species_idx)


class MoveEmbedding(nn.Module):
    """Learned embedding for Pokemon moves.

    Args:
        num_moves: Size of move vocabulary.
        dim: Embedding dimension.
    """
    def __init__(self, num_moves: int, dim: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(num_moves, dim, padding_idx=0)
        self.dim = dim

    def forward(self, move_indices: torch.Tensor) -> torch.Tensor:
        """move_indices: (B, 4, max_moves) -> (B, 4, max_moves, dim)"""
        return self.embedding(move_indices)


class PokemonEncoder(nn.Module):
    """Encode a single Pokemon into a fixed-size vector.

    Input features per Pokemon:
      - species_idx: int (embedded)
      - hp_pct: float
      - status: one-hot 7
      - boosts: 5 floats
      - item_known: float
      - ability_known: float

    Output: vector of size hidden_dim
    """

    STATIC_FEATURES = 1 + 7 + 5 + 1 + 1  # hp + status + boosts + item_known + ability_known

    def __init__(self, num_species: int, species_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.species_embed = SpeciesEmbedding(num_species, species_dim)
        self.proj = nn.Sequential(
            nn.Linear(species_dim + self.STATIC_FEATURES, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        species_idx: torch.Tensor,
        hp_pct: torch.Tensor,
        status: torch.Tensor,
        boosts: torch.Tensor,
        item_known: torch.Tensor,
        ability_known: torch.Tensor,
    ) -> torch.Tensor:
        """
        All inputs: (B, 4, ...)
        Returns: (B, 4, hidden_dim)
        """
        emb = self.species_embed(species_idx)  # (B, 4, species_dim)
        hp = hp_pct.unsqueeze(-1)  # (B, 4, 1)
        ik = item_known.unsqueeze(-1)  # (B, 4, 1)
        ak = ability_known.unsqueeze(-1)  # (B, 4, 1)
        combined = torch.cat([emb, hp, status, boosts, ik, ak], dim=-1)
        return self.proj(combined)
