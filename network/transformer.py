"""Transformer encoder for Pokemon battle state.

Processes the 4 active Pokemon (2 ally + 2 rival) plus field context
through self-attention to model positional relationships and synergies.
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for the 4 battle slots."""

    def __init__(self, d_model: int, max_len: int = 6):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, seq_len, d_model)"""
        return x + self.pe[:x.size(1)].unsqueeze(0)


class BattleTransformer(nn.Module):
    """Self-attention over battle slots.

    Sequence: [ally_slot0, ally_slot1, rival_slot0, rival_slot1, field_token]
    The field token carries global state (weather, terrain, etc.) and
    attends to all Pokemon.

    Args:
        hidden_dim: Dimension of each Pokemon token.
        num_layers: Number of transformer encoder layers.
        num_heads: Number of attention heads.
        dropout: Dropout rate.
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 4,
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.field_proj = nn.Linear(14, hidden_dim)  # 14 field features
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=6)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, activation='gelu', batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, pokemon_tokens: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pokemon_tokens: (B, 4, hidden_dim) — encoded Pokemon
            field: (B, 14) — field features

        Returns:
            (B, 4, hidden_dim) — context-aware Pokemon representations
        """
        B = pokemon_tokens.size(0)

        # Create field token and prepend to sequence
        field_token = self.field_proj(field).unsqueeze(1)  # (B, 1, hidden_dim)

        # Sequence: [field, ally_0, ally_1, rival_0, rival_1]
        seq = torch.cat([field_token, pokemon_tokens], dim=1)  # (B, 5, hidden_dim)

        # Add positional encoding
        seq = self.pos_encoder(seq)

        # Self-attention with causal mask disabled (full bidirectional attention)
        attended = self.encoder(seq)  # (B, 5, hidden_dim)

        # Return only the 4 Pokemon tokens (drop field token)
        return attended[:, 1:, :]  # (B, 4, hidden_dim)
