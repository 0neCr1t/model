"""Policy and Value heads for the VGC neural network."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyHead(nn.Module):
    """Predicts move choice for each active ally slot.

    For each of the 2 ally slots (indices 0 and 1 in the Pokemon sequence):
      - move_logits: distribution over the Pokemon's available moves
      - target_logits: distribution over opposing slots (0 or 1)

    Args:
        hidden_dim: Dimension of transformer output.
        max_moves: Maximum number of moves per Pokemon (typically 4).
    """

    def __init__(self, hidden_dim: int = 128, max_moves: int = 4):
        super().__init__()
        self.max_moves = max_moves

        # Move prediction per slot
        self.move_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_moves),
        )

        # Target prediction per slot (which opposing slot to target)
        self.target_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),  # rival_left, rival_right
        )

    def forward(self, pokemon_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pokemon_tokens: (B, 4, hidden_dim) — context-aware Pokemon

        Returns:
            move_logits: (B, 2, max_moves) — move distribution for ally slot 0 and 1
            target_logits: (B, 2, 2) — target distribution for ally slot 0 and 1
        """
        ally_tokens = pokemon_tokens[:, :2, :]  # (B, 2, hidden_dim)

        move_logits = self.move_head(ally_tokens)  # (B, 2, max_moves)
        target_logits = self.target_head(ally_tokens)  # (B, 2, 2)

        return move_logits, target_logits


class ValueHead(nn.Module):
    """Predicts win probability from the current state.

    Args:
        hidden_dim: Dimension of transformer output.
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.value_net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),  # pool all 4 Pokemon
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, pokemon_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pokemon_tokens: (B, 4, hidden_dim)

        Returns:
            value: (B, 1) — win probability logit
        """
        pooled = pokemon_tokens.reshape(pokemon_tokens.size(0), -1)  # (B, 4 * hidden_dim)
        return self.value_net(pooled)


class VGCNetwork(nn.Module):
    """Complete VGC battle neural network.

    Architecture:
      PokemonEncoder → BattleTransformer → PolicyHead + ValueHead

    Args:
        num_species: Number of species in vocabulary.
        hidden_dim: Internal dimension.
        num_layers: Transformer encoder layers.
        num_heads: Attention heads.
    """

    def __init__(self, num_species: int = 256, hidden_dim: int = 128,
                 num_layers: int = 4, num_heads: int = 4, max_moves: int = 4):
        super().__init__()

        from model.network.embeddings import PokemonEncoder
        from model.network.transformer import BattleTransformer

        self.encoder = PokemonEncoder(num_species=num_species, hidden_dim=hidden_dim)
        self.transformer = BattleTransformer(
            hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads,
        )
        self.policy_head = PolicyHead(hidden_dim=hidden_dim, max_moves=max_moves)
        self.value_head = ValueHead(hidden_dim=hidden_dim)

    def forward(self, batch: dict) -> dict:
        """
        Args:
            batch: Dictionary from VGCDataset collate_fn with keys:
                species, hp_pct, status, boosts, item_known, ability_known, field

        Returns:
            dict with keys:
                move_logits: (B, 2, max_moves)
                target_logits: (B, 2, 2)
                value: (B, 1)
        """
        pokemon_tokens = self.encoder(
            species_idx=batch["species"],
            hp_pct=batch["hp_pct"],
            status=batch["status"],
            boosts=batch["boosts"],
            item_known=batch["item_known"],
            ability_known=batch["ability_known"],
        )

        context = self.transformer(pokemon_tokens, batch["field"])

        move_logits, target_logits = self.policy_head(context)
        value = self.value_head(context)

        return {
            "move_logits": move_logits,
            "target_logits": target_logits,
            "value": value,
        }
