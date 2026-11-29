# -*- coding: utf-8 -*-
"""真实模型适配层：SnowNLP 与 BERT-base-chinese。

设计原则
--------
1. 未安装依赖 / 未准备权重时，自动使用 demo.py 的离线基线，界面照常可用；
2. 依赖与权重就绪后，同一条 API 自动切换为真实推理；
3. 真实推理失败时（首次下载超时、显存不足等）回退到基线，并在响应里带上 notice。
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import lexicon
from .demo import (
    _CLAUSE_RE,
    _RHETORICAL_RE,
    BertBaseline,
    RawPrediction,
    SnowNlpBaseline,
    _feature_text,
    _scan,
    split_sentences,
)

log = logging.getLogger("sentiscope.models")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BERT_DIR = ROOT / "checkpoints" / "bert-base-chinese-chnsenticorp"
BERT_MODEL_ENV = "SENTI_BERT_MODEL"
ONNX_MODEL_ENV = "SENTI_ONNX_MODEL"
FORCE_DEMO = os.environ.get("SENTI_FORCE_DEMO", "").lower() in {"1", "true", "yes"}
ALLOW_FALLBACK = os.environ.get("SENTI_FALLBACK", "1").lower() not in {"0", "false", "no"}


def _find_local_onnx() -> Optional[tuple[Path, Path]]:
    """查找本地 ONNX 量化模型及同目录下的分词器文件。"""
    candidates: List[Path] = []
    env = os.environ.get(ONNX_MODEL_ENV)
    if env:
        candidates.append(Path(env).expanduser())
    else:
        candidates.extend([
            ROOT / "model" / "model_int8.onnx",
            ROOT.parent / "model" / "model_int8.onnx",
        ])

    for onnx_path in candidates:
        tok_path = onnx_path.with_name("tokenizer.json")
        if onnx_path.is_file() and tok_path.is_file():
            return onnx_path, tok_path
    return None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _module_version(name: str, fallback: str = "unknown") -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return fallback


def _find_local_checkpoint() -> Optional[Path]:
    """环境变量优先；否则找默认目录；再否则找 checkpoints/ 下任意可用目录。"""
    env = os.environ.get(BERT_MODEL_ENV)
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p
        # 允许 HF Hub 模型 ID：交给 transformers 联网/缓存处理
        return None
    if (DEFAULT_BERT_DIR / "config.json").exists():
        return DEFAULT_BERT_DIR
    base = ROOT / "checkpoints"
    if base.is_dir():
        candidates = [p for p in base.iterdir() if (p / "config.json").exists()]
        if candidates:
            return max(candidates, key=lambda p: p.stat().st_mtime)
    return None


def _bert_target() -> Optional[str]:
    env = os.environ.get(BERT_MODEL_ENV)
    if env:
        local = Path(env).expanduser()
        if local.exists():
            return str(local)
        # 明显的本地路径写错时直接视为未就绪，避免把 demo 结果伪装成真实模型
        looks_local = (
            local.is_absolute()
            or env.startswith(".")
            or "\\" in env
            or env.lower().startswith(("checkpoints/", "checkpoints\\"))
            or (len(env) > 1 and env[1] == ":")
        )
        if looks_local:
            return None
        # 形如 uer/xxx 的 Hub ID 也接受
        return env
    local = _find_local_checkpoint()
    return str(local) if local else None


@dataclass
class ModelRun:
    predictions: List[RawPrediction]
    source: str  # real | demo | fallback
    latency_ms: float
    notice: Optional[str] = None


@dataclass
class ModelInfo:
    id: str
    name: str
    subtitle: str
    real_available: bool
    source: str
    version: str
    hint: str
    loaded: bool = False


class BaseAdapter:
    id = "base"
    name = "Base"
    subtitle = ""
    demo_factory = SnowNlpBaseline
    install_hint = ""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False
        self._load_error: Optional[str] = None
        self._load_ms = 0.0
        self.demo = self.demo_factory()

    # --- 子类实现 ---
    def check_available(self) -> bool:
        raise NotImplementedError

    def load(self) -> None:
        raise NotImplementedError

    def infer(self, texts: List[str]) -> List[RawPrediction]:
        raise NotImplementedError

    def version(self) -> str:
        return "offline-baseline"

    # --- 通用 ---
    def info(self) -> ModelInfo:
        available = self.check_available() and not FORCE_DEMO
        return ModelInfo(
            id=self.id,
            name=self.name,
            subtitle=self.subtitle,
            real_available=available,
            source="real" if available else "demo",
            version=self.version() if available else "offline-baseline",
            hint=self.install_hint,
            loaded=self._loaded,
        )

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            started = time.perf_counter()
            self.load()
            self._load_ms = (time.perf_counter() - started) * 1000
            self._loaded = True
            log.info("%s loaded in %.0f ms", self.name, self._load_ms)

    def analyze(self, texts: List[str]) -> ModelRun:
        if not texts:
            return ModelRun([], "demo", 0.0)
        if self.check_available() and not FORCE_DEMO:
            try:
                was_loaded = self._loaded
                with self._lock:
                    self.ensure_loaded()
                    started = time.perf_counter()
                    raw = self.infer(texts)
                    elapsed = (time.perf_counter() - started) * 1000
                if not was_loaded:
                    elapsed += self._load_ms
                return ModelRun(raw, "real", elapsed)
            except Exception as exc:  # noqa: BLE001 - 需要兜底保证界面可用
                log.exception("%s inference failed", self.name)
                self._load_error = str(exc)[:400]
                if not ALLOW_FALLBACK:
                    raise
                started = time.perf_counter()
                raw = self.demo.predict(texts)
                elapsed = (time.perf_counter() - started) * 1000
                return ModelRun(
                    raw, "fallback", elapsed,
                    notice=f"真实模型调用失败，已回退到离线基线：{self._load_error}",
                )
        started = time.perf_counter()
        raw = self.demo.predict(texts)
        elapsed = (time.perf_counter() - started) * 1000
        return ModelRun(raw, "demo", elapsed)


class SnowNlpAdapter(BaseAdapter):
    id = "snownlp"
    name = "传统词频模型"
    subtitle = "词典 + 统计概率"
    demo_factory = SnowNlpBaseline
    install_hint = "pip install snownlp"

    def check_available(self) -> bool:
        return _has_module("snownlp")

    def version(self) -> str:
        return _module_version("snownlp", "0.12.x")

    def load(self) -> None:
        from snownlp import SnowNLP  # noqa: F401

        # 预热，避免首个请求触发内部初始化
        SnowNLP("很好").sentiments

    def infer(self, texts: List[str]) -> List[RawPrediction]:
        from snownlp import SnowNLP
        from snownlp.sentiment import classifier as snow_classifier

        out: List[RawPrediction] = []
        for text in texts:
            s = SnowNLP(text)
            score = float(s.sentiments)
            keywords: List[str] = []
            hits: List[Dict] = []
            try:
                keywords = [str(k) for k in s.keywords(6)]
                for word in keywords:
                    if not snow_classifier.handle(word):
                        continue
                    diff = round(float(SnowNLP(word).sentiments) - 0.5, 3)
                    if abs(diff) >= 0.08:
                        hits.append({"word": word, "weight": diff})
            except Exception:  # noqa: BLE001 - 关键词失败不影响主分数
                keywords = []
                hits = []
            out.append(RawPrediction(score=score, detail={
                "kind": "real",
                "keywords": keywords,
                "hits": hits,
                "features": [],
                "explain": "传统词频统计输出",
            }))
        return out


class BertAdapter(BaseAdapter):
    id = "bert"
    name = "上下文语义模型"
    subtitle = "预训练语言模型 · 语境理解"
    demo_factory = BertBaseline
    install_hint = (
        "pip install onnxruntime tokenizers numpy，并确保 model/model_int8.onnx 存在；"
        "或安装 torch transformers 并设置 SENTI_BERT_MODEL"
    )

    def __init__(self) -> None:
        super().__init__()
        self._backend: Optional[str] = None
        self._model = None
        self._tokenizer = None
        self._ort_session = None
        self._ort_input_names: set[str] = set()
        self._device = "cpu"
        self._positive_index: Optional[int] = None
        self._neutral_index: Optional[int] = None
        self._target: Optional[str] = None

    def _onnx_ready(self) -> Optional[tuple[Path, Path]]:
        if not (_has_module("onnxruntime") and _has_module("tokenizers") and _has_module("numpy")):
            return None
        return _find_local_onnx()

    def check_available(self) -> bool:
        if self._onnx_ready() is not None:
            return True
        if not (_has_module("torch") and _has_module("transformers")):
            return False
        target = _bert_target()
        if not target:
            return False
        # 本地目录必须有 config.json，否则视为无效
        p = Path(target)
        if p.exists() and not (p / "config.json").exists():
            return False
        return True

    def version(self) -> str:
        if self._onnx_ready() is not None:
            return f"onnxruntime {_module_version('onnxruntime')} (INT8)"
        transformer_ver = _module_version("transformers")
        torch_ver = _module_version("torch")
        return f"transformers {transformer_ver} / torch {torch_ver}"

    def load(self) -> None:
        onnx_pair = self._onnx_ready()
        if onnx_pair is not None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            onnx_path, tok_path = onnx_pair
            max_length = int(os.environ.get("SENTI_BERT_MAX_LEN", "256"))
            tokenizer = Tokenizer.from_file(str(tok_path))
            tokenizer.enable_truncation(max_length=max_length)
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

            self._tokenizer = tokenizer
            self._ort_session = session
            self._ort_input_names = {item.name for item in session.get_inputs()}
            self._target = str(onnx_path)
            self._backend = "onnx"
            log.info("loading ONNX semantic model from %s", onnx_path)
            return

        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        target = _bert_target()
        if not target:
            raise FileNotFoundError(
                "未找到 BERT 权重。请运行 scripts/train_bert.py，"
                "或设置环境变量 SENTI_BERT_MODEL 指向已微调的模型。"
            )
        self._target = target
        log.info("loading BERT model from %s", target)

        forced_device = os.environ.get("SENTI_DEVICE", "").strip().lower()
        if forced_device:
            self._device = forced_device
        elif torch.cuda.is_available():
            self._device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(target)
        self._model = AutoModelForSequenceClassification.from_pretrained(target)
        self._model.to(self._device)
        self._model.eval()

        config = AutoConfig.from_pretrained(target)
        id2label = {int(k): str(v) for k, v in (config.id2label or {}).items()}
        label_map_file = Path(target) / "label_map.json"
        if label_map_file.exists():
            try:
                mapping = json.loads(label_map_file.read_text(encoding="utf-8"))
                id2label = {int(k): str(v) for k, v in mapping.items()}
            except Exception:  # noqa: BLE001
                log.warning("invalid label_map.json, fallback to config.id2label")

        self._positive_index = self._resolve_label(id2label, positive=True)
        self._neutral_index = self._resolve_label(id2label, positive=None, neutral=True)
        if self._positive_index is None:
            raise ValueError(
                f"无法从模型标签 {id2label} 识别正面类别；"
                f"请在 {target}/label_map.json 中显式声明。"
            )
        self._backend = "torch"
        log.info("BERT labels=%s positive=%s neutral=%s device=%s",
                 id2label, self._positive_index, self._neutral_index, self._device)

    @staticmethod
    def _resolve_label(id2label: Dict[int, str], positive: bool = True,
                       neutral: bool = False) -> Optional[int]:
        labels = {idx: str(name).lower() for idx, name in id2label.items()}
        if neutral:
            for idx, low in labels.items():
                if "neutral" in low or "中性" in low:
                    return idx
            return None
        for idx, low in labels.items():
            if "neg" in low or "负" in low:
                continue
            if any(k in low for k in ("pos", "positive", "正面", "好评")):
                return idx
        # 纯 LABEL_0 / LABEL_1 的二分类，按常见顺序 1=positive
        if len(labels) == 2:
            return 1
        return None

    def _run_onnx_probs(self, texts: List[str]) -> List[float]:
        import numpy as np

        if self._ort_session is None or self._tokenizer is None:
            raise RuntimeError("ONNX 语义模型尚未加载")

        batch_size = int(os.environ.get("SENTI_BERT_BATCH", "16"))
        probs_out: List[float] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            encodings = [self._tokenizer.encode(t) for t in chunk]
            max_len = max(len(enc.ids) for enc in encodings)

            input_ids = np.zeros((len(encodings), max_len), dtype=np.int64)
            attention_mask = np.zeros((len(encodings), max_len), dtype=np.int64)
            token_type_ids = np.zeros((len(encodings), max_len), dtype=np.int64)
            for idx, enc in enumerate(encodings):
                seq_len = len(enc.ids)
                input_ids[idx, :seq_len] = enc.ids
                attention_mask[idx, :seq_len] = enc.attention_mask
                token_type_ids[idx, :seq_len] = enc.type_ids

            feed = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._ort_input_names:
                feed["token_type_ids"] = token_type_ids

            raw_logits = self._ort_session.run(["logits"], feed)[0]
            if not isinstance(raw_logits, np.ndarray):
                raise TypeError(f"模型输出类型异常：{type(raw_logits)}")
            exp_logits = np.exp(raw_logits - np.max(raw_logits, axis=1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            # id2label: 0 -> Negative, 1 -> Positive
            probs_out.extend(float(row[1]) for row in probs)
        return probs_out

    @staticmethod
    def _segment_for_evidence(text: str) -> List[str]:
        if _has_module("snownlp"):
            from snownlp import SnowNLP

            raw_words = [w for w in SnowNLP(text).words if w.strip()]
        else:
            raw_words = re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", text)
        return [w for w in raw_words if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", w)][:48]

    @staticmethod
    def _extract_context_features(text: str) -> List[str]:
        clauses = [c.strip() for c in _CLAUSE_RE.split(text) if c.strip()]
        features: List[str] = []
        for idx, clause in enumerate(clauses):
            scan = _scan(clause)
            features.extend(scan["features"])
            if idx == 0 and re.search(r"(虽然|尽管|虽)", clause):
                features.append("contrast")
            if re.search(r"(但是|但|不过|然而|可是|却|只是)", clause):
                features.append("contrast")
            if any(c in clause for c in lexicon.SARCASM_STRONG):
                features.append("sarcasm")
            elif _RHETORICAL_RE.search(clause):
                features.append("rhetorical")
        return _feature_text(list(dict.fromkeys(features)))[:4]

    def _extract_onnx_evidence(self, text: str, orig_pos: float) -> tuple[List[str], List[Dict], List[str]]:
        words = self._segment_for_evidence(text)
        masked_texts: List[str] = []
        cursor = 0
        for word in words:
            pos = text.find(word, cursor)
            if pos != -1:
                masked_texts.append(text[:pos] + text[pos + len(word):])
                cursor = pos + len(word)
            else:
                masked_texts.append(text.replace(word, "", 1))

        impacts: List[tuple[str, float]] = []
        if masked_texts:
            masked_probs = self._run_onnx_probs(masked_texts)
            seen: set[str] = set()
            for word, masked_pos in zip(words, masked_probs):
                delta = round(orig_pos - masked_pos, 3)
                if abs(delta) >= 0.02 and word not in seen:
                    seen.add(word)
                    impacts.append((word, delta))
            impacts.sort(key=lambda item: abs(item[1]), reverse=True)
            impacts = impacts[:5]

        keywords = [w for w, _ in impacts]
        hits = [{"word": w, "weight": d} for w, d in impacts]
        features = self._extract_context_features(text)
        return keywords, hits, features

    def _infer_onnx(self, texts: List[str]) -> List[RawPrediction]:
        probs = self._run_onnx_probs(texts)
        if len(texts) == 1:
            p_pos = probs[0]
            keywords, hits, features = self._extract_onnx_evidence(texts[0], p_pos)
            return [RawPrediction(score=p_pos, detail={
                "kind": "real",
                "keywords": keywords,
                "hits": hits,
                "features": features,
                "explain": "上下文语义模型输出",
            })]

        return [
            RawPrediction(score=p_pos, detail={
                "kind": "real",
                "keywords": [],
                "hits": [],
                "features": [],
                "explain": "上下文语义模型输出",
            })
            for p_pos in probs
        ]

    def infer(self, texts: List[str]) -> List[RawPrediction]:
        if self._backend == "onnx":
            return self._infer_onnx(texts)

        import torch

        if self._model is None or self._tokenizer is None:
            raise RuntimeError("上下文语义模型尚未加载")
        batch_size = int(os.environ.get("SENTI_BERT_BATCH", "16"))
        max_length = int(os.environ.get("SENTI_BERT_MAX_LEN", "256"))
        out: List[RawPrediction] = []

        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            encoded = self._tokenizer(
                chunk, padding=True, truncation=True, max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
            with torch.inference_mode():
                logits = self._model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu()

            for row in probs:
                p_pos = float(row[self._positive_index])
                if self._neutral_index is not None:
                    # 中性概率折中到 0.5，保持统一的正向概率语义
                    p_pos = p_pos + 0.5 * float(row[self._neutral_index])
                out.append(RawPrediction(score=p_pos, detail={
                    "kind": "real",
                    "keywords": [],
                    "hits": [],
                    "features": [],
                    "explain": "上下文语义模型输出",
                }))
        return out


class ModelRegistry:
    def __init__(self) -> None:
        self.snownlp = SnowNlpAdapter()
        self.bert = BertAdapter()

    @property
    def models(self) -> List[BaseAdapter]:
        return [self.snownlp, self.bert]

    def get(self, model_id: str) -> Optional[BaseAdapter]:
        return next((m for m in self.models if m.id == model_id), None)

    def health(self) -> Dict:
        infos = [m.info() for m in self.models]
        sources = {i.source for i in infos}
        if sources == {"real"}:
            mode = "live"
        elif sources == {"demo"}:
            mode = "demo"
        else:
            mode = "mixed"
        return {
            "app": "SentiScope",
            "version": "1.0.0",
            "mode": mode,
            "force_demo": FORCE_DEMO,
            "fallback": ALLOW_FALLBACK,
            "models": [
                {
                    "id": i.id, "name": i.name, "subtitle": i.subtitle,
                    "available": i.real_available, "source": i.source,
                    "version": i.version, "hint": i.hint, "loaded": i.loaded,
                }
                for i in infos
            ],
            "bert_target": str(onnx_pair[0]) if (onnx_pair := _find_local_onnx()) else _bert_target(),
        }


__all__ = ["ModelRegistry", "ModelRun", "RawPrediction", "split_sentences"]
