#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在中文情感数据上微调 bert-base-chinese，产出 SentiScope 可直接加载的权重目录。

示例：
    python scripts/train_bert.py
    python scripts/train_bert.py --dataset lansinuote/ChnSentiCorp --epochs 3
    python scripts/train_bert.py --dataset data/my_reviews.csv --output checkpoints/my-bert

说明：bert-base-chinese 只是基座模型，没有情感分类头。本脚本会接上二分类头，
在 ChnSentiCorp 上微调，并把 tokenizer、config、label_map.json 一并保存。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_DATASET = "lansinuote/ChnSentiCorp"
DEFAULT_OUTPUT = ROOT / "checkpoints" / "bert-base-chinese-chnsenticorp"
TEXT_COLUMNS = ("text", "review", "content", "sentence", "comment")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="微调 bert-base-chinese 情感分类模型")
    parser.add_argument("--model", default="bert-base-chinese", help="基座模型（HF ID 或本地路径）")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="HF 数据集名，或本地 .csv/.json/.jsonl 文件")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出目录")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=0, help="仅用前 N 条训练，0 表示全部（调试用）")
    return parser.parse_args()


def normalize_label(value) -> int:
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"positive", "pos", "1", "正面", "好评", "好评率"}:
            return 1
        if low in {"negative", "neg", "0", "负面", "差评"}:
            return 0
        value = int(float(low))
    result = int(value)
    if result not in (0, 1):
        raise ValueError(f"只支持二分类标签 0/1，收到：{value!r}")
    return result


def find_text_column(columns: List[str]) -> str:
    for name in TEXT_COLUMNS:
        if name in columns:
            return name
    raise ValueError(f"找不到文本列，现有列：{columns}；请把文本列命名为 text。")


def load_dataset_dict(name: str, seed: int):
    from datasets import load_dataset

    path = Path(name).expanduser()
    if path.exists():
        suffix = path.suffix.lower()
        if suffix in {".csv", ".tsv"}:
            ds = load_dataset("csv", data_files=str(path), delimiter="\t" if suffix == ".tsv" else ",")
        elif suffix == ".jsonl":
            ds = load_dataset("json", data_files=str(path))
        elif suffix == ".json":
            ds = load_dataset("json", data_files=str(path))
        else:
            raise ValueError(f"不支持的数据文件：{path}")
        if "train" not in ds:
            ds = ds["train"].train_test_split(test_size=0.2, seed=seed, stratify_by_column="label")
            ds["validation"] = ds.pop("test")
        return ds

    # 依次尝试几个常见镜像/命名
    candidates = [name]
    if name == DEFAULT_DATASET:
        candidates += ["seamew/ChnSentiCorp", "chnsenticorp"]
    last_error = None
    for candidate in candidates:
        try:
            print(f"[data] 加载 {candidate} …")
            return load_dataset(candidate)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"数据集加载失败：{last_error}")


def prepare_dataset(ds, tokenizer, text_col: str, max_length: int, seed: int, max_train: int):
    from datasets import DatasetDict

    if "train" not in ds:
        raise ValueError("数据集缺少 train split")

    # 统一标签列，并剔除无法识别标签的样本
    def normalize(example):
        return {"label": normalize_label(example["label"])}

    ds = ds.map(normalize, desc="标准化标签")

    if "validation" not in ds:
        if "test" in ds:
            ds["validation"] = ds["test"]
        else:
            split = ds["train"].train_test_split(test_size=0.1, seed=seed, stratify_by_column="label")
            ds = DatasetDict({"train": split["train"], "validation": split["test"]})
    if "test" not in ds:
        ds["test"] = ds["validation"]

    if max_train > 0:
        ds["train"] = ds["train"].select(range(min(max_train, len(ds["train"]))))

    def tokenize(batch):
        return tokenizer(batch[text_col], truncation=True, max_length=max_length)

    remove_cols = [c for c in ds["train"].column_names
                   if c not in {"input_ids", "attention_mask", "token_type_ids", "label"}]
    tokenized = ds.map(tokenize, batched=True, remove_columns=remove_cols, desc="分词")
    tokenized.set_format("torch")
    return tokenized


def compute_metrics(eval_pred) -> Dict[str, float]:
    import torch

    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1)[:, 1].tolist()
    label_names = ["positive" if int(y) == 1 else "negative" for y in labels.tolist()]
    from models.metrics import binary_metrics

    metrics = binary_metrics(label_names, probs, threshold=0.5)
    return {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }


def main() -> None:
    args = parse_args()
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "缺少训练依赖。请先安装：\n"
            "    pip install -r requirements.txt\n"
            f"原始错误：{exc}"
        )

    try:
        import datasets  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"缺少 datasets。请先执行 pip install -r requirements.txt\n原始错误：{exc}")

    started = time.time()
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    print(f"[env] torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[warn] 未检测到 CUDA，CPU 微调会比较慢；可用 --max-train 2000 先跑通流程。")

    raw = load_dataset_dict(args.dataset, args.seed)
    text_col = find_text_column(raw["train"].column_names)
    print(f"[data] 文本列 = {text_col}；splits = {list(raw.keys())}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )

    tokenized = prepare_dataset(raw, tokenizer, text_col, args.max_length, args.seed, args.max_train)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    common = dict(
        output_dir=str(output / "_training"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.06,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=args.seed,
    )
    try:
        training_args = TrainingArguments(evaluation_strategy="epoch", **common)
    except TypeError:
        training_args = TrainingArguments(eval_strategy="epoch", **common)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    try:
        # transformers ≥ 4.46 的新参数名
        trainer = Trainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = Trainer(tokenizer=tokenizer, **trainer_kwargs)

    print(f"[train] 训练集 {len(tokenized['train'])} 条 / 验证集 {len(tokenized['validation'])} 条")
    trainer.train()

    print("\n[test] 在测试集上评估 …")
    test_metrics = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))

    print(f"\n[save] 写入 {output}")
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    (output / "label_map.json").write_text(
        json.dumps({"0": "negative", "1": "positive"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "training_meta.json").write_text(
        json.dumps({
            "base_model": args.model,
            "dataset": args.dataset,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "max_length": args.max_length,
            "train_size": len(tokenized["train"]),
            "test_metrics": test_metrics,
            "elapsed_seconds": round(time.time() - started, 1),
        }, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n完成。重启服务即可自动加载：")
    print("    python server.py --preload")
    print(f"或临时指定：set SENTI_BERT_MODEL={output}")


if __name__ == "__main__":
    main()
