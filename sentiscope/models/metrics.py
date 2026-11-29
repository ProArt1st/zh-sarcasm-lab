# -*- coding: utf-8 -*-
"""二分类评测指标（纯标准库，前后端共用一套口径）。"""
from __future__ import annotations

from typing import Dict, List, Sequence


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def binary_metrics(labels: Sequence[str], scores: Sequence[float],
                   threshold: float = 0.5) -> Dict:
    """labels: 'positive' / 'negative'；scores: 0~1 正向概率。"""
    if len(labels) != len(scores):
        raise ValueError("labels 与 scores 长度不一致")
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores):
        pred_pos = score >= threshold
        if label == "positive":
            if pred_pos:
                tp += 1
            else:
                fn += 1
        else:
            if pred_pos:
                fp += 1
            else:
                tn += 1

    total = tp + fp + tn + fn
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    neg_precision = _safe_div(tn, tn + fn)
    neg_recall = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    neg_f1 = _safe_div(2 * neg_precision * neg_recall, neg_precision + neg_recall)
    accuracy = _safe_div(tp + tn, total)
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "macro_f1": round((f1 + neg_f1) / 2, 4),
        "negative_precision": round(neg_precision, 4),
        "negative_recall": round(neg_recall, 4),
        "negative_f1": round(neg_f1, 4),
        "support": {"positive": tp + fn, "negative": tn + fp, "total": total},
        "confusion": {
            # rows = 实际，cols = 预测；顺序 [negative, positive]
            "labels": ["negative", "positive"],
            "matrix": [[tn, fp], [fn, tp]],
        },
        "threshold": threshold,
    }


def predictions_at_threshold(scores: List[float], threshold: float = 0.5) -> List[str]:
    return ["positive" if s >= threshold else "negative" for s in scores]
