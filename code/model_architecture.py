import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer


# ==========================================
# Module 2: Dynamic Multiscale Feature Routing
# (Ref: Section 2.2)
# ==========================================
class DynamicMultiscaleRouter(nn.Module):
    def __init__(self, input_dim, patch_sizes, embed_dim, num_heads):
        super(DynamicMultiscaleRouter, self).__init__()
        # Multi-head attention for routing weight calculation
        self.transformers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads) for _ in patch_sizes
        ])
        self.patch_sizes = patch_sizes

    def forward(self, x):
        # Input: (batch, seq, embed_dim)
        routing_weights = []
        for transformer in self.transformers:
            x_t = x.permute(1, 0, 2)  # (seq, batch, embed)
            attn_out, _ = transformer(x_t, x_t, x_t)
            # Global pooling for routing decision
            weight = torch.mean(attn_out, dim=0)
            routing_weights.append(weight)
        return torch.stack(routing_weights, dim=1)


class MultiscaleAggregator(nn.Module):
    def __init__(self, input_dim, patch_sizes, embed_dim):
        super(MultiscaleAggregator, self).__init__()
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.patch_sizes = patch_sizes

    def forward(self, x, weights):
        # Feature aggregation based on routing weights
        aggregated = []
        for i, _ in enumerate(self.patch_sizes):
            feat = x * weights[:, i, :].unsqueeze(1)
            feat = self.linear(feat)
            aggregated.append(feat)
        return torch.stack(aggregated, dim=1).sum(dim=1)


# ==========================================
# PhysScaleFormer Architecture
# Integrates Modules 1, 2, 3, and 4
# ==========================================
class PhysScaleFormer(nn.Module):
    def __init__(self, input_dim_wind, input_dim_bridge, hidden_dim, output_dim,
                 num_heads=8, patch_sizes=[2, 4, 8], embed_dim=64):
        super(PhysScaleFormer, self).__init__()

        # --- Module 1: Physics-Prioritized Input Alignment (Section 2.1) ---
        # Dynamic wind load processing
        self.lstm = nn.LSTM(input_dim_wind, hidden_dim, num_layers=2, batch_first=True)
        # Static structural parameter embedding
        self.bridge_fc = nn.Sequential(
            nn.Linear(input_dim_bridge, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        # Projection for dimensionality alignment
        combined_dim = hidden_dim * 2
        self.feature_projection = nn.Linear(combined_dim, embed_dim)

        # --- Module 2: Dynamic Multiscale Routing (Section 2.2) ---
        self.router = DynamicMultiscaleRouter(embed_dim, patch_sizes, embed_dim, num_heads)
        self.aggregator = MultiscaleAggregator(embed_dim, patch_sizes, embed_dim)

        # --- Module 3: Physics-Enhanced Transformer (Section 2.3) ---
        encoder_layer = TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                                dim_feedforward=embed_dim * 2, batch_first=True)
        self.transformer = TransformerEncoder(encoder_layer, num_layers=2)

        # --- Module 4: Adaptive Multitask Output (Section 2.4) ---
        self.output_head = nn.Linear(embed_dim, output_dim)

    def forward(self, x_wind, x_bridge):
        # 1. Input Alignment
        lstm_out, _ = self.lstm(x_wind)

        batch, seq, _ = x_wind.shape
        bridge_feat = self.bridge_fc(x_bridge.view(-1, x_bridge.shape[-1])).view(batch, seq, -1)

        fused = torch.cat((lstm_out, bridge_feat), dim=-1)
        projected = self.feature_projection(fused)

        # 2. Multiscale Routing
        weights = self.router(projected)
        agg_feat = self.aggregator(projected, weights)

        # 3. Transformer Encoding
        trans_out = self.transformer(agg_feat)

        # 4. Prediction
        prediction = self.output_head(trans_out)
        return prediction