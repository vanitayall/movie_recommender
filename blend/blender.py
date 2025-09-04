from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml


@dataclass
class BlenderConfig:
    weight_cf: float = 0.7
    weight_content: float = 0.3
    mmr_lambda: float = 0.4
    k: int = 10


def load_config(path: str) -> BlenderConfig:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    return BlenderConfig(
        weight_cf=float(data.get("weight_cf", 0.7)),
        weight_content=float(data.get("weight_content", 0.3)),
        mmr_lambda=float(data.get("mmr_lambda", 0.4)),
        k=int(data.get("k", 10)),
    )


def weighted_fusion(
    cf_scores: Dict[int, float], content_scores: Dict[int, float], w_cf: float, w_content: float
) -> Dict[int, float]:
    items = set(cf_scores.keys()) | set(content_scores.keys())
    fused: Dict[int, float] = {}
    for i in items:
        fused[i] = w_cf * cf_scores.get(i, 0.0) + w_content * content_scores.get(i, 0.0)
    return fused


def mmr(
    candidates: Sequence[int],
    relevance: Dict[int, float],
    similarity_provider,
    mmr_lambda: float,
    top_k: int,
) -> List[int]:
    selected: List[int] = []
    candidate_set = set(candidates)
    while len(selected) < min(top_k, len(candidates)):
        best_item = None
        best_score = float("-inf")
        for c in candidate_set:
            if not selected:
                div = 0.0
            else:
                # max similarity to already selected
                div = max(similarity_provider(c, s) for s in selected)
            score = mmr_lambda * relevance.get(c, 0.0) - (1 - mmr_lambda) * div
            if score > best_score:
                best_score = score
                best_item = c
        if best_item is None:
            break
        selected.append(best_item)
        candidate_set.remove(best_item)
    return selected
