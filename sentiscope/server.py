#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SentiScope 后端：零第三方依赖（Python 3.9+ 标准库）。

启动：
    python server.py
    python server.py --port 8770 --open
    python server.py --demo            # 强制离线演示模式
    python server.py --preload         # 启动时预加载真实模型

API：
    GET  /api/health
    GET  /api/samples
    POST /api/analyze      {"text": "...", "segment": true}
    POST /api/batch        {"texts": ["...", "..."]}
    GET  /api/benchmark    [?force=1]
"""
from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent


def _maybe_enter_venv() -> None:
    if "--demo" in sys.argv or sys.prefix != sys.base_prefix:
        return
    if os.environ.get("ZH_SARCASM_PORTABLE") == "1" or os.environ.get("SENTI_VENV_CHECKED") == "1":
        return
    rel_py = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for venv_dir in (ROOT / ".venv", ROOT.parent / ".venv"):
        venv_py = venv_dir / rel_py
        if venv_py.is_file():
            env = os.environ.copy()
            env["SENTI_VENV_CHECKED"] = "1"
            result = subprocess.run([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env, check=False)
            sys.exit(result.returncode)


_maybe_enter_venv()

# --demo 必须在导入 models 之前生效
if "--demo" in sys.argv:
    os.environ["SENTI_FORCE_DEMO"] = "1"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import ModelRegistry, binary_metrics, split_sentences
from models.adapters import ModelRun
from models.demo import detect_divergence_hint

STATIC_DIR = ROOT / "static"
STATIC_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
}
DATA_DIR = ROOT / "data"
BENCHMARK_FILE = DATA_DIR / "benchmark.jsonl"
SAMPLES_FILE = DATA_DIR / "samples.json"
MAX_TEXT = 2000
MAX_BATCH = 200
MAX_BODY = 1_500_000
BENCH_TTL = 120.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sentiscope")

REGISTRY: Optional[ModelRegistry] = None
BENCH_SAMPLES: List[Dict[str, Any]] = []
SAMPLES: Dict[str, Any] = {}
_BENCH_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_BENCH_LOCK = threading.Lock()

LABEL_TEXT = {"positive": "正面", "negative": "负面", "neutral": "中性"}


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def label_of(score: float) -> str:
    if score >= 0.6:
        return "positive"
    if score <= 0.4:
        return "negative"
    return "neutral"


def source_text(source: str) -> str:
    return {
        "real": "真实模型",
        "demo": "离线基线",
        "fallback": "回退基线",
    }.get(source, source)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _model_payload(adapter, run: ModelRun, idx: int = 0, *, error: Optional[str] = None) -> Dict[str, Any]:
    info = adapter.info()
    base = {
        "id": adapter.id,
        "name": adapter.name,
        "subtitle": adapter.subtitle,
        "source": run.source if not error else "error",
        "source_label": source_text(run.source) if not error else "调用失败",
        "latency_ms": round(run.latency_ms, 2),
        "notice": run.notice,
    }
    if error:
        base.update({"score": None, "label": None, "label_text": "—",
                     "confidence": None, "detail": {}, "error": error})
        return base
    if idx >= len(run.predictions):
        base.update({"score": None, "label": None, "label_text": "—",
                     "confidence": None, "detail": {}, "error": "模型未返回结果"})
        return base
    pred = run.predictions[idx]
    score = max(0.0, min(1.0, float(pred.score)))
    label = label_of(score)
    base.update({
        "score": round(score, 4),
        "label": label,
        "label_text": LABEL_TEXT[label],
        "confidence": round(max(score, 1 - score), 4),
        "detail": pred.detail or {},
        "error": None,
        "installed_version": info.version,
    })
    return base


def _error_payload(adapter, message: str) -> Dict[str, Any]:
    return _model_payload(adapter, ModelRun([], "demo", 0.0), error=message)


def _agreement(s: Dict[str, Any], b: Dict[str, Any], text: str) -> Dict[str, Any]:
    if s.get("score") is None or b.get("score") is None:
        return {"agree": None, "delta": None, "index": None,
                "headline": "无法比较", "note": "至少一个模型没有返回结果。"}
    delta = abs(s["score"] - b["score"])
    agree = s["label"] == b["label"]
    if agree:
        if s["label"] == "neutral":
            headline = "两模型都认为倾向不明显"
            note = "分数落在中性区间（0.40–0.60），两边都没有明显把握。"
        else:
            headline = f"两模型结论一致：{s['label_text']}"
            note = f"两个模型都判为{s['label_text']}，分歧指数仅 {round(delta * 100)}。"
    else:
        headline = f"结论分歧：{s['label_text']} vs {b['label_text']}"
        note = (f"传统词频模型判为{s['label_text']}（{round(s['score'] * 100)}），"
                f"上下文语义模型判为{b['label_text']}（{round(b['score'] * 100)}）。")
        hint = detect_divergence_hint(text)
        if hint:
            note += hint
    return {
        "agree": agree,
        "delta": round(delta, 4),
        "index": round(delta * 100),
        "headline": headline,
        "note": note,
    }


def _mode_from_sources(sources: List[str]) -> str:
    if all(s == "real" for s in sources):
        return "live"
    if all(s == "demo" for s in sources):
        return "demo"
    return "mixed"


# --------------------------------------------------------------------------- #
# 分析流程
# --------------------------------------------------------------------------- #
def analyze_text(text: str, segment: bool = True) -> Dict[str, Any]:
    assert REGISTRY is not None
    text = text.strip()
    if not text:
        raise ValueError("文本不能为空")
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT]

    started = time.perf_counter()
    segments = split_sentences(text) if segment else []
    models: Dict[str, Any] = {}
    sentence_runs: Dict[str, List[Dict[str, Any]]] = {}

    for adapter in REGISTRY.models:
        model_started = time.perf_counter()
        try:
            run = adapter.analyze([text])
            payload = _model_payload(adapter, run)
            seg_payloads: List[Dict[str, Any]] = []
            if len(segments) > 1:
                seg_run = adapter.analyze(segments)
                run_for_total = run.latency_ms + seg_run.latency_ms
                for i, seg in enumerate(segments):
                    if i < len(seg_run.predictions):
                        sc = max(0.0, min(1.0, float(seg_run.predictions[i].score)))
                        lab = label_of(sc)
                        seg_payloads.append({
                            "text": seg,
                            "score": round(sc, 4),
                            "label": lab,
                            "label_text": LABEL_TEXT[lab],
                        })
                payload["latency_ms"] = round(run_for_total, 2)
            elif segments:
                pred = run.predictions[0]
                sc = max(0.0, min(1.0, float(pred.score)))
                lab = label_of(sc)
                seg_payloads.append({
                    "text": segments[0], "score": round(sc, 4),
                    "label": lab, "label_text": LABEL_TEXT[lab],
                })
            sentence_runs[adapter.id] = seg_payloads
            models[adapter.id] = payload
        except Exception as exc:  # noqa: BLE001
            log.exception("model %s failed", adapter.id)
            models[adapter.id] = _error_payload(adapter, str(exc)[:300])
        finally:
            log.debug("%s analyze took %.1f ms", adapter.id, (time.perf_counter() - model_started) * 1000)

    s, b = models.get("snownlp"), models.get("bert")
    sentences: List[Dict[str, Any]] = []
    both_ok = bool(s and b and s.get("score") is not None and b.get("score") is not None)
    if both_ok and len(segments) > 1:
        for i, seg in enumerate(segments):
            sp = sentence_runs.get("snownlp", [])
            bp = sentence_runs.get("bert", [])
            if i < len(sp) and i < len(bp):
                sentences.append({"text": seg, "snownlp": sp[i], "bert": bp[i]})
    elif both_ok and len(segments) == 1:
        sp = sentence_runs.get("snownlp", [])
        bp = sentence_runs.get("bert", [])
        if sp and bp:
            sentences = [{"text": segments[0], "snownlp": sp[0], "bert": bp[0]}]

    agreement = _agreement(s or {}, b or {}, text)
    sources = [m["source"] for m in models.values() if m.get("source") != "error"]
    notices = [m["notice"] for m in models.values() if m.get("notice")]

    return {
        "text": text,
        "chars": len(text),
        "segment_count": len(segments),
        "models": models,
        "sentences": sentences,
        "agreement": agreement,
        "mode": _mode_from_sources(sources) if sources else "demo",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "notices": notices,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def _run_model_over(adapter, texts: List[str]) -> Tuple[ModelRun, Optional[str]]:
    try:
        return adapter.analyze(texts), None
    except Exception as exc:  # noqa: BLE001
        log.exception("model %s failed on batch", adapter.id)
        return ModelRun([], "demo", 0.0), str(exc)[:300]


def run_benchmark(force: bool = False) -> Dict[str, Any]:
    assert REGISTRY is not None
    cache_key = "v1"
    now = time.time()
    with _BENCH_LOCK:
        cached = _BENCH_CACHE.get(cache_key)
        if cached and not force and now - cached[0] < BENCH_TTL:
            return {**cached[1], "cached": True}

    started = time.perf_counter()
    texts = [row["text"] for row in BENCH_SAMPLES]
    labels = [row["label"] for row in BENCH_SAMPLES]
    model_results: Dict[str, Any] = {}
    for adapter in REGISTRY.models:
        run, error = _run_model_over(adapter, texts)
        entry: Dict[str, Any] = {
            "id": adapter.id,
            "name": adapter.name,
            "source": run.source if not error else "error",
            "source_label": source_text(run.source) if not error else "调用失败",
            "latency_ms": round(run.latency_ms, 2),
            "notice": run.notice,
            "error": error,
        }
        if error or len(run.predictions) != len(texts):
            entry["metrics"] = None
            entry["predictions"] = []
        else:
            scores = [max(0.0, min(1.0, float(p.score))) for p in run.predictions]
            entry["metrics"] = binary_metrics(labels, scores, threshold=0.5)
            entry["predictions"] = scores
        model_results[adapter.id] = entry

    rows: List[Dict[str, Any]] = []
    agree_count = 0
    valid_count = 0
    deltas: List[float] = []
    for i, sample in enumerate(BENCH_SAMPLES):
        s_score = (model_results.get("snownlp", {}).get("predictions") or [None] * len(texts))[i]
        b_score = (model_results.get("bert", {}).get("predictions") or [None] * len(texts))[i]
        row: Dict[str, Any] = {
            "index": i + 1,
            "text": sample["text"],
            "label": sample["label"],
            "label_text": LABEL_TEXT[sample["label"]],
            "difficulty": sample.get("difficulty", "easy"),
        }
        for key, score in (("snownlp", s_score), ("bert", b_score)):
            if score is None:
                row[key] = None
            else:
                pred = "positive" if score >= 0.5 else "negative"
                row[key] = {
                    "score": round(score, 4),
                    "pred": pred,
                    "pred_text": LABEL_TEXT[pred],
                    "correct": pred == sample["label"],
                }
        if s_score is not None and b_score is not None:
            delta = abs(s_score - b_score)
            deltas.append(delta)
            row["delta"] = round(delta, 4)
            row["agree"] = (s_score >= 0.5) == (b_score >= 0.5)
            valid_count += 1
            if row["agree"]:
                agree_count += 1
        rows.append(row)

    payload = {
        "dataset": {
            "name": (SAMPLES.get("benchmark") or {}).get("name", "中文情感基准"),
            "description": (SAMPLES.get("benchmark") or {}).get("description", ""),
            "size": len(BENCH_SAMPLES),
            "positive": sum(1 for x in labels if x == "positive"),
            "negative": sum(1 for x in labels if x == "negative"),
            "threshold": 0.5,
        },
        "models": model_results,
        "rows": rows,
        "agreement": {
            "rate": round(agree_count / valid_count, 4) if valid_count else None,
            "disagreements": valid_count - agree_count,
            "valid": valid_count,
            "mean_abs_delta": round(sum(deltas) / len(deltas), 4) if deltas else None,
        },
        "mode": _mode_from_sources([m["source"] for m in model_results.values()]),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "cached": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with _BENCH_LOCK:
        _BENCH_CACHE[cache_key] = (time.time(), payload)
    return payload


def run_batch(texts: List[str]) -> Dict[str, Any]:
    assert REGISTRY is not None
    cleaned = [t.strip()[:MAX_TEXT] for t in texts if t and t.strip()][:MAX_BATCH]
    if not cleaned:
        raise ValueError("请至少提供一条文本")
    started = time.perf_counter()
    models: Dict[str, Any] = {}
    for adapter in REGISTRY.models:
        run, error = _run_model_over(adapter, cleaned)
        entry = {
            "id": adapter.id,
            "name": adapter.name,
            "source": run.source if not error else "error",
            "source_label": source_text(run.source) if not error else "调用失败",
            "latency_ms": round(run.latency_ms, 2),
            "notice": run.notice,
            "error": error,
            "scores": [],
        }
        if not error:
            entry["scores"] = [round(max(0.0, min(1.0, float(p.score))), 4) for p in run.predictions]
        models[adapter.id] = entry

    rows: List[Dict[str, Any]] = []
    positive_s = positive_b = 0
    valid = 0
    agree = 0
    deltas: List[float] = []
    for i, text in enumerate(cleaned):
        s_score = models["snownlp"]["scores"][i] if i < len(models["snownlp"]["scores"]) else None
        b_score = models["bert"]["scores"][i] if i < len(models["bert"]["scores"]) else None
        row = {"index": i + 1, "text": text}
        s_label = b_label = None
        for key, score in (("snownlp", s_score), ("bert", b_score)):
            if score is None:
                row[key] = None
                continue
            lab = label_of(score)
            if key == "snownlp":
                s_label = lab
            else:
                b_label = lab
            row[key] = {"score": score, "label": lab, "label_text": LABEL_TEXT[lab]}
            if lab == "positive":
                if key == "snownlp":
                    positive_s += 1
                else:
                    positive_b += 1
        if s_label is not None and b_label is not None:
            delta = abs(s_score - b_score)
            deltas.append(delta)
            row["delta"] = round(delta, 4)
            row["agree"] = s_label == b_label
            valid += 1
            if row["agree"]:
                agree += 1
        rows.append(row)

    return {
        "count": len(cleaned),
        "models": models,
        "rows": rows,
        "summary": {
            "agreement_rate": round(agree / valid, 4) if valid else None,
            "mean_abs_delta": round(sum(deltas) / len(deltas), 4) if deltas else None,
            "positive_rate_snownlp": round(positive_s / len(cleaned), 4),
            "positive_rate_bert": round(positive_b / len(cleaned), 4),
            "valid": valid,
        },
        "mode": _mode_from_sources([m["source"] for m in models.values()]),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "SentiScope/1.0"
    protocol_version = "HTTP/1.1"

    # ---- 基础响应 ----
    def _send(self, status: int, body: bytes, content_type: str,
              extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message, "status": status})

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("请求体为空")
        if length > MAX_BODY:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"JSON 解析失败：{exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        log.info("%s - %s", self.address_string(), fmt % args)

    # ---- 静态文件 ----
    def _serve_static(self, path: str) -> None:
        if path in ("/", ""):
            file_path = STATIC_DIR / "index.html"
        else:
            rel = unquote(path).lstrip("/")
            file_path = (STATIC_DIR / rel).resolve()
            try:
                file_path.relative_to(STATIC_DIR.resolve())
            except ValueError:
                self._error(HTTPStatus.FORBIDDEN, "非法路径")
                return
        if not file_path.is_file():
            self._error(HTTPStatus.NOT_FOUND, "资源不存在")
            return
        content_type = STATIC_MIME_TYPES.get(file_path.suffix.lower())
        if content_type is None:
            content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type in {"application/javascript", "application/json"}:
                content_type += "; charset=utf-8"
        body = file_path.read_bytes()
        cache = "no-store" if file_path.name == "index.html" else "no-cache"
        self._send(HTTPStatus.OK, body, content_type, {"Cache-Control": cache})

    # ---- 路由 ----
    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/health":
                assert REGISTRY is not None
                health = REGISTRY.health()
                health.update({
                    "benchmark_size": len(BENCH_SAMPLES),
                    "max_text": MAX_TEXT,
                    "max_batch": MAX_BATCH,
                    "demo_notice": (
                        "未检测到完整真实模型，当前由内置离线基线生成分数，"
                        "用于预览交互与对比流程。"
                    ) if health["mode"] != "live" else None,
                })
                self._json(HTTPStatus.OK, health)
                return
            if path == "/api/samples":
                assert REGISTRY is not None
                self._json(HTTPStatus.OK, {
                    "samples": SAMPLES,
                    "benchmark_size": len(BENCH_SAMPLES),
                    "mode": REGISTRY.health()["mode"],
                })
                return
            if path == "/api/benchmark":
                qs = parse_qs(parsed.query)
                force = qs.get("force", ["0"])[0] in {"1", "true", "yes"}
                self._json(HTTPStatus.OK, run_benchmark(force=force))
                return
            if path.startswith("/api/"):
                self._error(HTTPStatus.NOT_FOUND, "接口不存在")
                return
            self._serve_static(path)
        except Exception as exc:  # noqa: BLE001
            log.exception("GET %s failed", self.path)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc)[:300])

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/analyze":
                data = self._read_json()
                text = str(data.get("text") or "")
                segment = bool(data.get("segment", True))
                self._json(HTTPStatus.OK, analyze_text(text, segment=segment))
                return
            if path == "/api/batch":
                data = self._read_json()
                texts = data.get("texts")
                if not isinstance(texts, list):
                    raise ValueError("texts 必须是字符串数组")
                self._json(HTTPStatus.OK, run_batch([str(t) for t in texts]))
                return
            if path in ("/api/benchmark", "/api/benchmark/run"):
                self._json(HTTPStatus.OK, run_benchmark(force=True))
                return
            self._error(HTTPStatus.NOT_FOUND, "接口不存在")
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("POST %s failed", self.path)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc)[:300])


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def bind(host: str, port: int, attempts: int = 20) -> Server:
    last_error: Optional[Exception] = None
    for candidate in range(port, port + attempts):
        try:
            return Server((host, candidate), Handler)
        except OSError as exc:
            last_error = exc
            log.warning("端口 %s 不可用，尝试下一个…", candidate)
    raise SystemExit(f"无法绑定端口 {port}-{port + attempts - 1}：{last_error}")


def main() -> None:
    global REGISTRY, BENCH_SAMPLES, SAMPLES
    parser = argparse.ArgumentParser(description="SentiScope · 情感分析对照台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，仅本机）")
    parser.add_argument("--port", type=int, default=8770, help="监听端口（默认 8770）")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    parser.add_argument("--preload", action="store_true", help="启动时预加载真实模型")
    parser.add_argument("--demo", action="store_true", help="强制使用离线演示基线")
    parser.add_argument("--benchmark", action="store_true", help="启动后跑一次基准评测并打印指标")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    SAMPLES = load_json(SAMPLES_FILE)
    BENCH_SAMPLES = load_jsonl(BENCHMARK_FILE)
    REGISTRY = ModelRegistry()

    health = REGISTRY.health()
    log.info("模式：%s", health["mode"])
    for info in health["models"]:
        log.info("  %-20s %s  %s", info["name"],
                 "真实模型" if info["available"] else "离线基线",
                 info["version"])

    if args.preload:
        for adapter in REGISTRY.models:
            if adapter.check_available():
                try:
                    adapter.ensure_loaded()
                except Exception as exc:  # noqa: BLE001
                    log.error("%s 预加载失败：%s", adapter.name, exc)
            else:
                log.info("%s 未安装/未就绪，跳过预加载", adapter.name)

    if args.benchmark:
        result = run_benchmark(force=True)
        for key in ("snownlp", "bert"):
            entry = result["models"][key]
            metrics = entry.get("metrics")
            if metrics:
                log.info("%s  accuracy=%.3f  f1=%.3f  macro_f1=%.3f",
                         entry["name"], metrics["accuracy"], metrics["f1"], metrics["macro_f1"])
            else:
                log.info("%s  %s", entry["name"], entry.get("error"))

    server = bind(args.host, args.port)
    port = server.server_address[1]
    url = f"http://{args.host}:{port}"
    log.info("SentiScope 已启动：%s", url)
    log.info("按 Ctrl+C 停止")

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("正在停止…")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
