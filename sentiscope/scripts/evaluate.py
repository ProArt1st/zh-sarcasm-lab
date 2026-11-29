#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在带标注的数据上批量对比 SnowNLP 与 BERT，输出指标、混淆矩阵与逐条明细。

用法：
    python scripts/evaluate.py
    python scripts/evaluate.py --data data/benchmark.jsonl
    python scripts/evaluate.py --data my_reviews.csv --real-only
    python scripts/evaluate.py --bert-model checkpoints/bert-base-chinese-chnsenticorp

报告默认写入 reports/。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models import ModelRegistry, binary_metrics  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "benchmark.jsonl"
LABEL_MAP = {
    "positive": "positive", "pos": "positive", "1": "positive", "正面": "positive", "好评": "positive",
    "negative": "negative", "neg": "negative", "0": "negative", "负面": "negative", "差评": "negative",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SnowNLP × BERT 情感分析批量评测")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help=".jsonl / .json / .csv / .tsv，需包含 text 与 label")
    parser.add_argument("--models", default="snownlp,bert", help="逗号分隔：snownlp,bert")
    parser.add_argument("--bert-model", default="", help="临时指定 BERT 权重目录或 HF ID")
    parser.add_argument("--output", default=str(ROOT / "reports"), help="报告输出目录")
    parser.add_argument("--real-only", action="store_true", help="模型未就绪时直接跳过，不用离线基线")
    parser.add_argument("--threshold", type=float, default=0.5, help="二分类判定阈值")
    return parser.parse_args()


def normalize_label(value: Any) -> str:
    key = str(value).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"无法识别的标签：{value!r}")
    return LABEL_MAP[key]


def find_text_key(row: Dict[str, Any]) -> str:
    for key in ("text", "review", "content", "sentence", "comment"):
        if key in row:
            return key
    raise ValueError(f"找不到文本列，现有列：{list(row.keys())}")


def load_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在：{path}")
    suffix = path.suffix.lower()
    rows: List[Dict[str, str]] = []
    if suffix in {".jsonl", ".json"}:
        text = path.read_text(encoding="utf-8").strip()
        if suffix == ".jsonl":
            raw = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            parsed = json.loads(text)
            raw = parsed.get("rows", parsed) if isinstance(parsed, dict) else parsed
        if not isinstance(raw, list):
            raise ValueError("JSON 数据应为数组")
        for item in raw:
            text_key = find_text_key(item)
            rows.append({"text": str(item[text_key]), "label": str(item.get("label", ""))})
    else:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            for item in reader:
                text_key = find_text_key(item)
                rows.append({"text": str(item[text_key]), "label": str(item.get("label", ""))})
    cleaned = []
    for row in rows:
        if not row["text"].strip():
            continue
        row["label"] = normalize_label(row["label"])
        cleaned.append(row)
    if not cleaned:
        raise ValueError("数据为空")
    return cleaned


def matrix_text(metrics: Dict[str, Any]) -> str:
    [[tn, fp], [fn, tp]] = metrics["confusion"]["matrix"]
    return (
        "                     预测负面   预测正面\n"
        f"    实际负面            {tn:>4}       {fp:>4}\n"
        f"    实际正面            {fn:>4}       {tp:>4}"
    )


def fmt(value: Optional[float]) -> str:
    return "  —  " if value is None else f"{value:.3f}"


def main() -> None:
    args = parse_args()
    if args.bert_model:
        os.environ["SENTI_BERT_MODEL"] = args.bert_model

    data_path = Path(args.data).expanduser().resolve()
    rows = load_rows(data_path)
    texts = [row["text"] for row in rows]
    labels = [row["label"] for row in rows]
    selected = [name.strip() for name in args.models.split(",") if name.strip()]

    print(f"\n数据集：{data_path}")
    print(f"样本数：{len(rows)}（正面 {labels.count('positive')} / 负面 {labels.count('negative')}）\n")

    registry = ModelRegistry()
    adapters = [registry.get(name) for name in selected]
    adapters = [adapter for adapter in adapters if adapter is not None]
    if not adapters:
        raise SystemExit("没有可用的模型，请检查 --models")

    started = datetime.now()
    results: Dict[str, Any] = {}
    scores_by_model: Dict[str, List[float]] = {}

    for adapter in adapters:
        if args.real_only and not adapter.check_available():
            print(f"[跳过] {adapter.name} 未就绪（--real-only）")
            continue
        run = adapter.analyze(texts)
        if len(run.predictions) != len(texts):
            print(f"[跳过] {adapter.name} 返回数量不匹配")
            continue
        scores = [max(0.0, min(1.0, float(pred.score))) for pred in run.predictions]
        scores_by_model[adapter.id] = scores
        metrics = binary_metrics(labels, scores, threshold=args.threshold)
        results[adapter.id] = {
            "name": adapter.name,
            "source": run.source,
            "notice": run.notice,
            "metrics": metrics,
            "scores": scores,
        }
        print(f"[{adapter.name}] 来源：{run.source}" + (f"；{run.notice}" if run.notice else ""))
        print(matrix_text(metrics))
        print()

    if not results:
        raise SystemExit("没有任何模型完成评测。")

    header = f"{'模型':<22}{'来源':<10}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'Macro-F1':>11}"
    print(header)
    print("-" * len(header))
    for entry in results.values():
        metrics = entry["metrics"]
        print(
            f"{entry['name']:<22}{entry['source']:<10}"
            f"{fmt(metrics['accuracy']):>10}{fmt(metrics['precision']):>11}"
            f"{fmt(metrics['recall']):>9}{fmt(metrics['f1']):>9}{fmt(metrics['macro_f1']):>11}"
        )
    print()

    ids = list(results.keys())
    if len(ids) == 2:
        a, b = scores_by_model[ids[0]], scores_by_model[ids[1]]
        agree = sum(1 for x, y in zip(a, b) if (x >= args.threshold) == (y >= args.threshold))
        deltas = [abs(x - y) for x, y in zip(a, b)]
        print(f"两模型一致率：{agree / len(a):.1%}；平均 |Δ|：{sum(deltas) / len(deltas):.3f}；"
              f"分歧 {len(a) - agree} 条\n")

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%d-%H%M%S")
    json_path = output_dir / f"eval-{stamp}.json"
    csv_path = output_dir / f"eval-{stamp}.csv"

    report = {
        "created_at": started.isoformat(timespec="seconds"),
        "dataset": str(data_path),
        "size": len(rows),
        "positive": labels.count("positive"),
        "negative": labels.count("negative"),
        "threshold": args.threshold,
        "models": {
            key: {
                "name": entry["name"],
                "source": entry["source"],
                "notice": entry["notice"],
                "metrics": entry["metrics"],
            }
            for key, entry in results.items()
        },
    }
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = ["index", "text", "label"]
    for adapter in adapters:
        if adapter.id in results:
            fieldnames += [f"{adapter.id}_score", f"{adapter.id}_pred", f"{adapter.id}_correct"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            record: Dict[str, Any] = {"index": index + 1, "text": row["text"], "label": row["label"]}
            for adapter in adapters:
                if adapter.id not in results:
                    continue
                score = results[adapter.id]["scores"][index]
                pred = "positive" if score >= args.threshold else "negative"
                record[f"{adapter.id}_score"] = f"{score:.4f}"
                record[f"{adapter.id}_pred"] = pred
                record[f"{adapter.id}_correct"] = "1" if pred == row["label"] else "0"
            writer.writerow(record)

    print(f"报告已写入：\n  {json_path}\n  {csv_path}")
    if any(entry["source"] != "real" for entry in results.values()):
        print("\n注意：部分结果来自离线演示基线，不代表真实模型性能。")
        print("安装依赖并训练 BERT 后，重新运行即可得到真实指标。")


if __name__ == "__main__":
    main()
