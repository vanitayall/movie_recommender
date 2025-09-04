from __future__ import annotations

from typing import Iterable, List, Sequence, Set
import math


def recall_at_k(truth: Sequence[Iterable[int]], preds: Sequence[Sequence[int]], k: int) -> float:
    total = 0
    hit = 0
    for t, p in zip(truth, preds):
        tset: Set[int] = set(t)
        if not tset:
            continue
        topk = set(p[:k])
        hit += len(tset & topk) / len(tset)
        total += 1
    return hit / total if total else 0.0


def average_precision_at_k(truth: Sequence[Iterable[int]], preds: Sequence[Sequence[int]], k: int) -> float:
    total = 0
    ap_sum = 0.0
    for t, p in zip(truth, preds):
        tset: Set[int] = set(t)
        if not tset:
            continue
        hit = 0
        precision_sum = 0.0
        for i, item in enumerate(p[:k], start=1):
            if item in tset:
                hit += 1
                precision_sum += hit / i
        ap_sum += precision_sum / min(len(tset), k)
        total += 1
    return ap_sum / total if total else 0.0


def ndcg_at_k(truth: Sequence[Iterable[int]], preds: Sequence[Sequence[int]], k: int) -> float:
    def dcg(rels: List[int]) -> float:
        return sum((1.0 / math.log2(i + 2)) for i, r in enumerate(rels) if r)

    total = 0
    ndcg_sum = 0.0
    for t, p in zip(truth, preds):
        tset: Set[int] = set(t)
        if not tset:
            continue
        rel = [1 if item in tset else 0 for item in p[:k]]
        ideal = sorted(rel, reverse=True)
        idcg = dcg(ideal)
        ndcg_sum += (dcg(rel) / idcg) if idcg > 0 else 0.0
        total += 1
    return ndcg_sum / total if total else 0.0
