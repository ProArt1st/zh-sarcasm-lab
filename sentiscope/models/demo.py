# -*- coding: utf-8 -*-
"""离线演示引擎。

这两个类不是真正的 SnowNLP / BERT，而是用于在未安装依赖时预览界面的
轻量基线：一个偏“词典累加”，一个偏“分句 + 上下文规则”。它们刻意使用
不同策略，好让对比视图在演示模式下也有分歧可看。

真实推理路径见 models/adapters.py。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from . import lexicon

_LEXICON: Dict[str, float] = {w: v for w, v in lexicon.POSITIVE.items()}
_LEXICON.update({w: -v for w, v in lexicon.NEGATIVE.items()})
_MAX_WORD = max(len(w) for w in _LEXICON)
_SENT_RE = re.compile(r"(?<=[。！？!?；;…\n])")
_CLAUSE_RE = re.compile(r"[，,。！？!?；;\n]+")
_EMOJI_RE = re.compile("|".join(re.escape(e) for e in lexicon.EMOJI))
_RHETORICAL_RE = re.compile(r"(难道|岂能|岂不|不是).{0,12}[吗嘛]|[难道岂].{0,20}[？?]")


@dataclass
class RawPrediction:
    """模型层输出：统一为 0~1 的正向概率。"""

    score: float
    detail: Dict = field(default_factory=dict)


def split_sentences(text: str, limit: int = 40) -> List[str]:
    """按中文句末标点 / 换行分句，保留标点本身。"""
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_RE.split(text)]
    parts = [p for p in parts if p]
    if len(parts) > limit:
        parts = parts[: limit - 1] + ["".join(parts[limit - 1:])]
    return parts


def _blocked_mask(text: str) -> List[bool]:
    mask = [False] * len(text)
    for phrase in lexicon.EXCEPTIONS:
        start = 0
        while True:
            idx = text.find(phrase, start)
            if idx < 0:
                break
            for k in range(idx, idx + len(phrase)):
                mask[k] = True
            start = idx + 1
    return mask


def _tokens_in_window(window: str, vocab: Iterable[str]) -> List[Tuple[int, str]]:
    """在窗口内做最长匹配，返回 (结束位置, 词)。"""
    vocab_set = vocab if isinstance(vocab, (set, frozenset)) else set(vocab)
    lengths = sorted({len(v) for v in vocab_set}, reverse=True)
    found: List[Tuple[int, str]] = []
    i = 0
    while i < len(window):
        hit = None
        for size in lengths:
            if i + size <= len(window) and window[i:i + size] in vocab_set:
                hit = window[i:i + size]
                break
        if hit:
            found.append((i + len(hit), hit))
            i += len(hit)
        else:
            i += 1
    return found


def _scan(text: str) -> Dict:
    """扫描情感词，返回总强度、命中词与上下文特征。"""
    mask = _blocked_mask(text)
    hits: List[Dict] = []
    total = 0.0
    features: List[str] = []
    neg_count = 0
    degree_used = 1.0

    i = 0
    n = len(text)
    while i < n:
        matched = None
        for size in range(min(_MAX_WORD, n - i), 0, -1):
            word = text[i:i + size]
            if word in _LEXICON and not any(mask[i:i + size]):
                matched = word
                break
        if not matched:
            i += 1
            continue

        # 找到词前最后一个分句标点，否定/程度只在当前分句内生效
        boundary = max(text.rfind(p, 0, i) for p in "，,。！？!?；;\n")
        window = text[boundary + 1:i]
        neg_tokens = [t for end, t in _tokens_in_window(window, lexicon.NEGATIONS)
                      if len(window) - end <= 3]
        degrees = [t for end, t in _tokens_in_window(window, lexicon.DEGREE)
                   if len(window) - end <= 2]

        negated = len(neg_tokens) % 2 == 1
        if neg_tokens:
            neg_count += len(neg_tokens)
            features.append("double_negation" if len(neg_tokens) >= 2 else "negation")
        multiplier = 1.0
        if degrees and not negated:
            multiplier = lexicon.DEGREE[degrees[-1]]
            if multiplier != 1.0:
                features.append("degree")
                degree_used = max(degree_used, multiplier)

        base = _LEXICON[matched]
        polarity = -base if negated else base
        weight = polarity * multiplier
        total += weight
        hits.append({
            "word": matched,
            "weight": round(weight, 2),
            "negated": negated,
            "degree": degrees[-1] if degrees else None,
        })
        i += len(matched)

    # 表情
    emojis = _EMOJI_RE.findall(text)
    if emojis:
        emoji_score = sum(lexicon.EMOJI[e] for e in emojis)
        total += emoji_score
        features.append("emoji")

    # 叹号 / 波浪号强化
    bangs = min(3, text.count("！") + text.count("!"))
    if bangs and abs(total) > 0.1:
        total += math.copysign(0.22 * bangs, total)
        features.append("punctuation")

    return {
        "total": total,
        "hits": hits,
        "features": list(dict.fromkeys(features)),
        "neg_count": neg_count,
        "degree": degree_used,
        "emojis": emojis,
    }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _top_words(hits: List[Dict], limit: int = 5) -> List[str]:
    ranked = sorted(hits, key=lambda h: abs(h["weight"]), reverse=True)
    return list(dict.fromkeys(h["word"] for h in ranked))[:limit]


def _feature_text(features: List[str]) -> List[str]:
    return [lexicon.FEATURE_LABELS[f] for f in features if f in lexicon.FEATURE_LABELS]


class SnowNlpBaseline:
    """偏词典累加的基线，模拟 SnowNLP 的朴素贝叶斯“整段打分”行为。"""

    def predict(self, texts: List[str]) -> List[RawPrediction]:
        out: List[RawPrediction] = []
        for text in texts:
            scan = _scan(text)
            score = 0.5 + 0.5 * math.tanh(scan["total"] * 0.62)
            score = min(0.985, max(0.015, score))
            out.append(RawPrediction(score=score, detail={
                "kind": "baseline",
                "keywords": _top_words(scan["hits"]),
                "hits": scan["hits"][:8],
                "features": _feature_text(scan["features"]),
                "explain": "词典累加基线",
            }))
        return out


class BertBaseline:
    """分句 + 上下文规则的基线，模拟 BERT 的“整体语境”判断倾向。"""

    def predict(self, texts: List[str]) -> List[RawPrediction]:
        out: List[RawPrediction] = []
        for text in texts:
            clauses = [c.strip() for c in _CLAUSE_RE.split(text) if c.strip()]
            if not clauses:
                out.append(RawPrediction(score=0.5, detail={
                    "kind": "baseline", "keywords": [], "hits": [],
                    "features": [], "explain": "无有效文本",
                }))
                continue

            polarities: List[float] = []
            weights: List[float] = []
            all_hits: List[Dict] = []
            features: List[str] = []

            for idx, clause in enumerate(clauses):
                scan = _scan(clause)
                p = 2.0 * (0.5 + 0.5 * math.tanh(scan["total"] * 0.7)) - 1.0
                weight = 1.0
                if idx == 0 and re.search(r"(虽然|尽管|虽)", clause):
                    weight = 0.7
                    features.append("contrast")
                if re.search(r"(但是|但|不过|然而|可是|却|只是)", clause):
                    weight = 1.55
                    features.append("contrast")
                if idx == len(clauses) - 1 and len(clauses) > 1:
                    weight *= 1.25

                strong = next((c for c in lexicon.SARCASM_STRONG if c in clause), None)
                if strong:
                    p = -max(1.0, abs(p))
                    weight *= 1.6
                    features.append("sarcasm")
                elif _RHETORICAL_RE.search(clause):
                    p = -p * 0.85
                    weight *= 1.15
                    features.append("rhetorical")

                polarities.append(p)
                weights.append(weight)
                all_hits.extend(scan["hits"])
                features.extend(scan["features"])

            polarity = sum(p * w for p, w in zip(polarities, weights)) / max(0.001, sum(weights))
            score = 0.5 + 0.5 * math.tanh(polarity * 1.45)
            score = min(0.985, max(0.015, score))
            cues = _feature_text(list(dict.fromkeys(features)))
            out.append(RawPrediction(score=score, detail={
                "kind": "baseline",
                "keywords": _top_words(all_hits),
                "hits": all_hits[:8],
                "features": cues,
                "explain": "分句语境基线",
            }))
        return out


def detect_divergence_hint(text: str) -> Optional[str]:
    """给界面一句人话解释，说明两个模型可能为什么吵架。"""
    if re.search(r"(但是|但|不过|然而|可是|却|只是)", text):
        return "文本含转折结构，两个模型对主句的权重分配不同。"
    if any(c in text for c in lexicon.SARCASM_STRONG) or "呵呵" in text:
        return "文本疑似含反讽，词典式模型容易按字面打高分。"
    if any(n in text for n in ("不", "没", "未", "别")):
        return "文本含否定结构，否定范围容易造成判断差异。"
    if any(e in text for e in lexicon.EMOJI):
        return "文本含表情符号，不同模型对表情的情绪权重不一致。"
    return None
