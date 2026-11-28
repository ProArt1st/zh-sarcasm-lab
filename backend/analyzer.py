"""纯离线情感对比推理模块：SnowNLP + INT8 量化 ONNX 模型（支持逐词打分与本地缓存）。"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np
import onnxruntime as ort
from snownlp import SnowNLP
from snownlp.sentiment import classifier as snow_classifier
from tokenizers import Tokenizer

from backend.config import AppConfig

MAX_ATTRIBUTION_WORDS = 64


class SarcasmAnalyzer:
    """封装 SnowNLP 与 ONNX RoBERTa 双模型推理、逐词打分及本地结果缓存。"""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._validate_model_files()

        self._tokenizer = Tokenizer.from_file(str(config.tokenizer_path))
        self._tokenizer.enable_truncation(max_length=config.max_length)
        self._session = ort.InferenceSession(
            str(config.onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}

        self._signature = self._build_signature()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        if self._cache_active():
            self._load_cache()

    @property
    def cache_size(self) -> int:
        """返回当前内存中缓存的条数。"""
        with self._lock:
            return len(self._cache)

    def _cache_active(self) -> bool:
        return self._config.cache_enabled and self._config.cache_max_entries > 0

    def _build_signature(self) -> str:
        stat = self._config.onnx_path.stat()
        return (
            f"v2|{self._config.onnx_path.name}|{stat.st_size}|{stat.st_mtime_ns}|"
            f"{self._config.max_length}|{self._config.positive_threshold}|"
            f"{self._config.negative_threshold}"
        )

    def _load_cache(self) -> None:
        cache_path = self._config.cache_path
        if not cache_path.is_file():
            return
        try:
            with cache_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return

        if not isinstance(data, dict) or data.get("signature") != self._signature:
            return
        items = data.get("items")
        if not isinstance(items, dict):
            return

        for key, val in items.items():
            if isinstance(key, str) and self._is_valid_entry(val):
                self._cache[key] = val
                if len(self._cache) >= self._config.cache_max_entries:
                    break

    @staticmethod
    def _is_valid_entry(entry: Any) -> bool:
        return (
            isinstance(entry, dict)
            and isinstance(entry.get("snownlp"), dict)
            and isinstance(entry.get("roberta"), dict)
            and isinstance(entry.get("disagree"), bool)
            and isinstance(entry.get("words"), list)
        )

    def _save_cache(self) -> None:
        cache_path = self._config.cache_path
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp")
        payload = {"signature": self._signature, "items": dict(self._cache)}
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        tmp_path.replace(cache_path)

    def _validate_model_files(self) -> None:
        if not self._config.onnx_path.is_file():
            raise FileNotFoundError(
                f"未找到离线模型文件：{self._config.onnx_path}\n"
                "请从仓库 Releases 下载 model_int8.onnx 并放入 model/ 目录。"
            )
        if not self._config.tokenizer_path.is_file():
            raise FileNotFoundError(
                f"未找到分词器文件：{self._config.tokenizer_path}\n"
                "请检查仓库 model/ 目录是否完整。"
            )

    def _classify_snownlp(self, text: str) -> dict[str, Any]:
        score = float(SnowNLP(text).sentiments)
        if score >= self._config.positive_threshold:
            label = "正面"
        elif score <= self._config.negative_threshold:
            label = "负面"
        else:
            label = "中性"
        return {
            "label": label,
            "positive_prob": round(score, 3),
        }

    def _predict_roberta_batch(self, texts: list[str]) -> np.ndarray:
        encodings = [self._tokenizer.encode(t) for t in texts]
        batch_size = len(encodings)
        max_len = max(len(enc.ids) for enc in encodings)

        input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)

        for idx, enc in enumerate(encodings):
            seq_len = len(enc.ids)
            input_ids[idx, :seq_len] = enc.ids
            attention_mask[idx, :seq_len] = enc.attention_mask
            token_type_ids[idx, :seq_len] = enc.type_ids

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = token_type_ids

        raw_logits = self._session.run(["logits"], feed)[0]
        if not isinstance(raw_logits, np.ndarray):
            raise TypeError(f"模型输出类型异常：{type(raw_logits)}")

        exp_logits = np.exp(raw_logits - np.max(raw_logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    @staticmethod
    def _segment_words(text: str) -> list[str]:
        words = [word for word in SnowNLP(text).words if word.strip()]
        return words if words else list(text)

    @staticmethod
    def _build_masked_texts(text: str, words: list[str]) -> list[str]:
        masked: list[str] = []
        cursor = 0
        for word in words:
            idx = text.find(word, cursor)
            if idx != -1:
                masked.append(text[:idx] + text[idx + len(word) :])
                cursor = idx + len(word)
            else:
                masked.append(text.replace(word, "", 1))
        return masked

    @staticmethod
    def _score_snownlp_word(word: str) -> tuple[bool, float | None]:
        if not snow_classifier.handle(word):
            return True, None
        return False, round(float(SnowNLP(word).sentiments), 3)

    def _analyze_with_words(self, text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        words = self._segment_words(text)
        attributed_words = words[:MAX_ATTRIBUTION_WORDS]
        masked_texts = self._build_masked_texts(text, attributed_words)

        probs = self._predict_roberta_batch([text, *masked_texts])
        neg_prob = float(probs[0, 0])
        pos_prob = float(probs[0, 1])

        if pos_prob >= neg_prob:
            label = "正面"
            confidence = pos_prob
        else:
            label = "负面"
            confidence = neg_prob

        roberta_res = {
            "label": label,
            "confidence": round(confidence, 3),
            "positive_prob": round(pos_prob, 3),
            "negative_prob": round(neg_prob, 3),
        }

        word_scores: list[dict[str, Any]] = []
        for idx, word in enumerate(words):
            is_stopword, snow_prob = self._score_snownlp_word(word)
            if idx < len(attributed_words):
                impact = round(pos_prob - float(probs[idx + 1, 1]), 3)
            else:
                impact = 0.0
            word_scores.append(
                {
                    "word": word,
                    "is_stopword": is_stopword,
                    "snownlp_prob": snow_prob,
                    "roberta_impact": impact,
                }
            )
        return roberta_res, word_scores

    def analyze(self, text: str) -> dict[str, Any]:
        """对单条中文文本同时运行两个模型，返回整体与逐词对比结果。"""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("请输入待检测的中文文本")

        start = time.perf_counter()
        with self._lock:
            if self._cache_active() and cleaned in self._cache:
                self._cache.move_to_end(cleaned)
                entry = self._cache[cleaned]
                elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
                return {
                    "text": cleaned,
                    "snownlp": dict(entry["snownlp"]),
                    "roberta": dict(entry["roberta"]),
                    "disagree": bool(entry["disagree"]),
                    "words": [dict(item) for item in entry["words"]],
                    "elapsed_ms": elapsed_ms,
                }

            snow_res = self._classify_snownlp(cleaned)
            roberta_res, word_scores = self._analyze_with_words(cleaned)
            disagree = snow_res["label"] != roberta_res["label"]

            if self._cache_active():
                self._cache[cleaned] = {
                    "snownlp": dict(snow_res),
                    "roberta": dict(roberta_res),
                    "disagree": disagree,
                    "words": [dict(item) for item in word_scores],
                }
                while len(self._cache) > self._config.cache_max_entries:
                    self._cache.popitem(last=False)
                self._save_cache()

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        return {
            "text": cleaned,
            "snownlp": snow_res,
            "roberta": roberta_res,
            "disagree": disagree,
            "words": word_scores,
            "elapsed_ms": elapsed_ms,
        }
