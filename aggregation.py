"""
aggregation.py — Improved hidden-state aggregation for hallucination detection.

This version uses:
1. Multiple upper transformer layers instead of only the final layer.
2. Several token-pooling strategies:
   - last-token pooling
   - mean pooling
   - max pooling
3. Representation-drift features between intermediate and final layers.
4. Optional geometric/statistical features if USE_GEOMETRIC=True in solution.py.

The goal is to capture richer signals from Qwen hidden states, because
hallucination-related information may appear across several layers and not only
in the last token of the final layer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _safe_layer_indices(n_layers: int) -> list[int]:
    """
    Select useful transformer layers safely for models with different depths.

    Layer 0 is usually the embedding layer.
    The final layers often contain the most task-specific information, while
    intermediate layers may preserve semantic and uncertainty-related signals.
    """
    candidates = [
        n_layers - 1,          # final layer
        n_layers - 2,
        n_layers - 4,
        n_layers - 8,
        n_layers // 2,         # middle layer
    ]

    layer_ids: list[int] = []
    for idx in candidates:
        if 0 <= idx < n_layers and idx not in layer_ids:
            layer_ids.append(idx)

    return layer_ids


def _get_valid_tokens(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """
    Move attention mask to the same device as hidden states and identify
    real non-padding tokens.
    """
    device = hidden_states.device

    valid = attention_mask.to(device).bool()
    real_positions = valid.nonzero(as_tuple=False).flatten()

    if real_positions.numel() == 0:
        # Safety fallback, although this should not happen for valid inputs.
        last_pos = hidden_states.shape[1] - 1
        valid = torch.ones(hidden_states.shape[1], dtype=torch.bool, device=device)
    else:
        last_pos = int(real_positions[-1].item())

    return valid, last_pos


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Convert per-token hidden states into a single feature vector.

    Args:
        hidden_states:
            Tensor of shape (n_layers, seq_len, hidden_dim).
            Layer index 0 is the embedding layer; index -1 is the final layer.

        attention_mask:
            Tensor of shape (seq_len,), with 1 for real tokens and 0 for padding.

    Returns:
        A 1-D feature tensor.

    Strategy:
        For several selected layers, concatenate:
        - last real token representation
        - mean-pooled token representation
        - max-pooled token representation

        Then add representation-drift features between the final layer and
        selected earlier layers.
    """
    n_layers, seq_len, hidden_dim = hidden_states.shape
    valid, last_pos = _get_valid_tokens(hidden_states, attention_mask)

    layer_ids = _safe_layer_indices(n_layers)

    features: list[torch.Tensor] = []

    # ------------------------------------------------------------
    # 1. Multi-layer token pooling
    # ------------------------------------------------------------
    for layer_idx in layer_ids:
        layer = hidden_states[layer_idx]          # (seq_len, hidden_dim)
        valid_tokens = layer[valid]               # (n_valid_tokens, hidden_dim)

        last_token = layer[last_pos]              # (hidden_dim,)
        mean_pool = valid_tokens.mean(dim=0)      # (hidden_dim,)
        max_pool = valid_tokens.max(dim=0).values # (hidden_dim,)

        features.append(last_token)
        features.append(mean_pool)
        features.append(max_pool)

    # ------------------------------------------------------------
    # 2. Representation drift between final and earlier layers
    # ------------------------------------------------------------
    final_last = hidden_states[-1, last_pos]

    for layer_idx in layer_ids:
        if layer_idx == n_layers - 1:
            continue

        earlier_last = hidden_states[layer_idx, last_pos]
        drift = final_last - earlier_last

        features.append(drift)

    # ------------------------------------------------------------
    # 3. Small scalar features included directly in aggregation
    #    These are useful even when USE_GEOMETRIC=False.
    # ------------------------------------------------------------
    seq_len_real = valid.sum().float()

    scalar_features = torch.tensor(
        [
            seq_len_real / 512.0,
            final_last.norm() / 100.0,
            hidden_states[-1, valid].mean(dim=0).norm() / 100.0,
        ],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    features.append(scalar_features)

    return torch.cat(features, dim=0)


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Extract optional hand-crafted geometric/statistical features.

    This function is only used if USE_GEOMETRIC=True in solution.py.

    Features include:
    - sequence length
    - layer-wise activation norms
    - cosine similarity between final and intermediate layers
    - representation drift norms

    Returns:
        1-D tensor with fixed length for every sample.
    """
    n_layers, seq_len, hidden_dim = hidden_states.shape
    valid, last_pos = _get_valid_tokens(hidden_states, attention_mask)

    layer_ids = _safe_layer_indices(n_layers)

    final_last = hidden_states[-1, last_pos]
    final_mean = hidden_states[-1, valid].mean(dim=0)

    geo_features: list[torch.Tensor] = []

    # Sequence length feature
    seq_len_real = valid.sum().float()
    geo_features.append((seq_len_real / 512.0).view(1))

    # Final-layer norm features
    geo_features.append((final_last.norm() / 100.0).view(1))
    geo_features.append((final_mean.norm() / 100.0).view(1))

    # Layer-wise norms and cosine similarities
    for layer_idx in layer_ids:
        layer = hidden_states[layer_idx]
        layer_last = layer[last_pos]
        layer_mean = layer[valid].mean(dim=0)

        last_norm = layer_last.norm() / 100.0
        mean_norm = layer_mean.norm() / 100.0

        cos_last = F.cosine_similarity(
            final_last.view(1, -1),
            layer_last.view(1, -1),
            dim=1,
            eps=1e-8,
        )[0]

        cos_mean = F.cosine_similarity(
            final_mean.view(1, -1),
            layer_mean.view(1, -1),
            dim=1,
            eps=1e-8,
        )[0]

        drift_norm = (final_last - layer_last).norm() / 100.0

        geo_features.extend(
            [
                last_norm.view(1),
                mean_norm.view(1),
                cos_last.view(1),
                cos_mean.view(1),
                drift_norm.view(1),
            ]
        )

    return torch.cat(geo_features, dim=0).to(
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """
    Main entry point called from solution.py.

    Args:
        hidden_states:
            Tensor of shape (n_layers, seq_len, hidden_dim).

        attention_mask:
            Tensor of shape (seq_len,).

        use_geometric:
            Whether to append optional geometric features.

    Returns:
        A 1-D feature tensor.
    """
    agg_features = aggregate(hidden_states, attention_mask)

    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features], dim=0)

    return agg_features