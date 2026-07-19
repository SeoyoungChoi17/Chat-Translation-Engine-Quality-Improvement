#!/usr/bin/env python3
"""Run an English-to-Korean MT baseline on chat-like parallel data.

Default model:
  google/madlad400-3b-mt

The default is intentionally quality-oriented rather than tiny. For a lighter
run, pass --model facebook/nllb-200-distilled-600M --model-family nllb.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from io import StringIO
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import requests
import sacrebleu
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MADLAD_DEFAULT_MODEL = "google/madlad400-3b-mt"
NLLB_DEFAULT_MODEL = "facebook/nllb-200-1.3B"
LIGHT_NLLB_MODEL = "facebook/nllb-200-distilled-600M"
FLORES_PAIR_MIRROR = "bri25yu/flores200_devtest_translation_pairs"
FLORES_ENG_KOR_SHARD = "data/devtest-00008-of-00036-37343ad2e5d01b9c.parquet"
WMT_CHAT_BASE_URL = (
    "https://raw.githubusercontent.com/WMT-Chat-task/chat-task-2024-data/main/{split}/en-ko.csv"
)

MANUAL_CHATLIKE_EXAMPLES = [
    {
        "source": "What are you doing?",
        "reference": "뭐 하는 거야?",
    },
    {
        "source": "Wait, I'll join now.",
        "reference": "잠깐만, 나 지금 들어갈게.",
    },
    {
        "source": "Oh really? Then let's try again.",
        "reference": "아 진짜? 그럼 우리 다시 해보자.",
    },
    {
        "source": "Heal me! I'm almost dead.",
        "reference": "힐 좀 줘! 나 거의 죽었어.",
    },
    {
        "source": "It's okay, we can win the next round.",
        "reference": "괜찮아, 다음 판에 이기면 돼.",
    },
]

MANUAL_CHAT_GAME_EXAMPLES = [
    {
        "source": "Heal me! I'm almost dead.",
        "reference": "힐 좀 줘! 나 거의 죽었어.",
    },
    {
        "source": "Wait, I'll join now.",
        "reference": "잠깐만, 나 지금 들어갈게.",
    },
    {
        "source": "Push mid after I respawn.",
        "reference": "내가 부활하면 미드 밀자.",
    },
    {
        "source": "Don't fight yet, we need vision.",
        "reference": "아직 싸우지 마, 시야가 필요해.",
    },
    {
        "source": "Nice ult! We can win this.",
        "reference": "궁 좋았어! 이길 수 있어.",
    },
    {
        "source": "I'm lagging so hard right now.",
        "reference": "나 지금 렉이 너무 심해.",
    },
    {
        "source": "Group up and take the objective.",
        "reference": "모여서 오브젝트 먹자.",
    },
    {
        "source": "My bad, I missed the skill shot.",
        "reference": "내 실수야, 논타겟을 못 맞췄어.",
    },
    {
        "source": "Can someone cover top?",
        "reference": "누가 탑 좀 봐줄래?",
    },
    {
        "source": "Save your cooldowns for the next fight.",
        "reference": "다음 한타를 위해 쿨타임 아껴.",
    },
]

GAME_PREPROCESS_REPLACEMENTS = {
    "Heal me!": "Please heal me!",
    "Push mid": "Push the middle lane",
    "respawn": "come back to life",
    "ult": "ultimate skill",
    "lagging": "having severe lag",
    "Group up": "Gather together",
    "objective": "map objective",
    "skill shot": "non-targeted skill shot",
    "cover top": "watch the top lane",
    "cooldowns": "skill cooldowns",
}


@dataclass
class TranslationResult:
    index: int
    source: str
    reference: str
    prediction: str
    latency_ms: float
    source_chars: int
    prediction_chars: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate English-to-Korean translation on chat-like data."
    )
    parser.add_argument(
        "--model",
        default=MADLAD_DEFAULT_MODEL,
        help=(
            "Hugging Face model id. Recommended quality-oriented default: "
            f"{MADLAD_DEFAULT_MODEL}. Lighter option: {LIGHT_NLLB_MODEL}."
        ),
    )
    parser.add_argument(
        "--model-family",
        choices=["madlad", "nllb", "generic"],
        default="madlad",
        help="Translation prompting/decoding convention for the selected model.",
    )
    parser.add_argument(
        "--dataset",
        choices=[
            "manual",
            "manual_chat_game",
            "flores",
            "flores_plus",
            "wmt_chat",
            "opus100",
            "open_subtitles",
        ],
        default="flores",
        help=(
            "manual is a tiny built-in smoke test. flores/flores_plus are aligned "
            "MT evaluation benchmarks. opus100/open_subtitles are retained for "
            "exploration but can contain noisy alignments."
        ),
    )
    parser.add_argument("--split", default="devtest", help="Dataset split to use.")
    parser.add_argument("--limit", type=int, default=50, help="Number of rows to evaluate.")
    parser.add_argument("--batch-size", type=int, default=1, help="Generation batch size.")
    parser.add_argument("--num-beams", type=int, default=4, help="Beam size for generation.")
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--quantization", choices=["none", "dynamic-int8"], default="none")
    parser.add_argument("--preprocess", choices=["none", "game-glossary"], default="none")
    parser.add_argument("--postprocess", choices=["none", "ko-spacing"], default="none")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def pick_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        if device_arg == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if device_arg == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clean_parallel_text(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    return text.replace('""', '"').strip()


def load_examples(dataset_name: str, split: str, limit: int, seed: int) -> list[dict[str, str]]:
    if dataset_name == "manual":
        return MANUAL_CHATLIKE_EXAMPLES[:limit]

    if dataset_name == "manual_chat_game":
        return MANUAL_CHAT_GAME_EXAMPLES[:limit]

    if dataset_name == "flores":
        try:
            ds = load_dataset("facebook/flores", "eng_Latn-kor_Hang", split=split)
        except Exception as exc:  # noqa: BLE001
            if split != "devtest":
                raise RuntimeError(
                    "facebook/flores is gated in this environment, and the public "
                    "FLORES mirror fallback only provides devtest."
                ) from exc
            shard = hf_hub_download(
                repo_id=FLORES_PAIR_MIRROR,
                filename=FLORES_ENG_KOR_SHARD,
                repo_type="dataset",
            )
            df = pd.read_parquet(shard)
            df = df[(df["source_lang"] == "eng_Latn") & (df["target_lang"] == "kor_Hang")]
            df = df.sample(frac=1, random_state=seed).head(limit)
            return [
                {
                    "source": clean_parallel_text(row["source"]),
                    "reference": clean_parallel_text(row["target"]),
                }
                for row in df.to_dict("records")
                if row.get("source") and row.get("target")
            ]
        ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
        return [
            {
                "source": clean_parallel_text(row["sentence_eng_Latn"]),
                "reference": clean_parallel_text(row["sentence_kor_Hang"]),
            }
            for row in ds
            if row.get("sentence_eng_Latn") and row.get("sentence_kor_Hang")
        ]

    if dataset_name == "flores_plus":
        src = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split=split)
        tgt = load_dataset("openlanguagedata/flores_plus", "kor_Hang", split=split)
        src_by_id = {str(row["id"]): row for row in src}
        tgt_by_id = {str(row["id"]): row for row in tgt}
        common_ids = sorted(src_by_id.keys() & tgt_by_id.keys(), key=lambda value: int(value))
        examples = [
            {
                "source": src_by_id[row_id]["text"].strip(),
                "reference": tgt_by_id[row_id]["text"].strip(),
            }
            for row_id in common_ids
            if src_by_id[row_id].get("text") and tgt_by_id[row_id].get("text")
        ]
        if seed is not None:
            examples = pd.DataFrame(examples).sample(frac=1, random_state=seed).to_dict("records")
        return examples[:limit]

    if dataset_name == "wmt_chat":
        if split not in {"train", "valid", "test"}:
            raise RuntimeError("wmt_chat split must be one of: train, valid, test.")
        url = WMT_CHAT_BASE_URL.format(split=split)
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        df = pd.read_csv(StringIO(response.text))
        if "reference" not in df.columns:
            raise RuntimeError(
                "wmt_chat test split does not include references. "
                "Use --split valid for automatic evaluation."
            )
        df = df[(df["source_language"] == "en") & (df["target_language"] == "ko")]
        df = df.reset_index(drop=True)
        if limit > 0:
            df = df.head(limit)
        return [
            {
                "source": clean_parallel_text(row["source"]),
                "reference": clean_parallel_text(row["reference"]),
            }
            for row in df.to_dict("records")
            if row.get("source") and row.get("reference")
        ]

    if dataset_name == "opus100":
        ds = load_dataset("Helsinki-NLP/opus-100", "en-ko", split=split)
        ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
        return [
            {
                "source": row["translation"]["en"].strip(),
                "reference": row["translation"]["ko"].strip(),
            }
            for row in ds
            if row["translation"].get("ko") and row["translation"].get("en")
        ]

    # OpenSubtitles is closer to chat/dialogue. HF's legacy loader has changed
    # across datasets versions, so try the most common loading forms.
    errors: list[str] = []
    for kwargs in (
        {"path": "Helsinki-NLP/open_subtitles", "name": "en-ko", "split": split},
    ):
        try:
            ds = load_dataset(**kwargs, trust_remote_code=True)
            ds = ds.shuffle(seed=seed).select(range(min(limit, len(ds))))
            examples = []
            for row in ds:
                translation = row.get("translation", {})
                ko = translation.get("ko") or translation.get("kor")
                en = translation.get("en") or translation.get("eng")
                if ko and en:
                    examples.append({"source": en.strip(), "reference": ko.strip()})
            if examples:
                return examples
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{kwargs}: {exc}")

    joined_errors = "\n".join(errors)
    raise RuntimeError(
        "Could not load OpenSubtitles en-ko from Hugging Face. "
        "Use --dataset opus100 for a stable run, or download OPUS OpenSubtitles "
        f"manually. Loader errors:\n{joined_errors}"
    )


def prepare_inputs(texts: list[str], model_family: str) -> list[str]:
    if model_family == "madlad":
        return [f"<2ko> {text}" for text in texts]
    return texts


def preprocess_source(text: str, mode: str) -> str:
    if mode == "game-glossary":
        for src, tgt in GAME_PREPROCESS_REPLACEMENTS.items():
            text = text.replace(src, tgt)
    return text


def postprocess_prediction(text: str, mode: str) -> str:
    if mode != "ko-spacing":
        return text
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\s+(은|는|이|가|을|를|의|에|에서|으로|로|와|과|도|만|부터|까지|처럼|보다)\b", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def load_model_and_tokenizer(
    model_name: str, model_family: str, device: torch.device, quantization: str
) -> tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if quantization == "dynamic-int8" and device.type != "cpu":
        raise RuntimeError("dynamic-int8 quantization is CPU-only. Pass --device cpu.")

    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.float16

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype, low_cpu_mem_usage=True)
    if quantization == "dynamic-int8":
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    model.to(device)
    model.eval()

    if model_family == "nllb":
        tokenizer.src_lang = "eng_Latn"

    return tokenizer, model


def translate_batch(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForSeq2SeqLM,
    model_family: str,
    device: torch.device,
    max_source_length: int,
    max_new_tokens: int,
    num_beams: int,
) -> list[str]:
    encoded = tokenizer(
        prepare_inputs(texts, model_family),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_source_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": num_beams,
        "do_sample": False,
    }
    if model_family == "nllb":
        generation_kwargs["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids("kor_Hang")

    with torch.inference_mode():
        output_ids = model.generate(**encoded, **generation_kwargs)

    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)


def run_translation(args: argparse.Namespace) -> tuple[list[TranslationResult], dict[str, Any]]:
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    examples = load_examples(args.dataset, args.split, args.limit, args.seed)
    tokenizer, model = load_model_and_tokenizer(
        args.model, args.model_family, device, args.quantization
    )

    results: list[TranslationResult] = []
    for start in tqdm(range(0, len(examples), args.batch_size), desc="Translating"):
        batch = examples[start : start + args.batch_size]
        sources = [preprocess_source(row["source"], args.preprocess) for row in batch]
        t0 = time.perf_counter()
        predictions = translate_batch(
            sources,
            tokenizer,
            model,
            args.model_family,
            device,
            args.max_source_length,
            args.max_new_tokens,
            args.num_beams,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / max(len(batch), 1)
        predictions = [postprocess_prediction(prediction.strip(), args.postprocess) for prediction in predictions]
        for offset, (row, prediction) in enumerate(zip(batch, predictions, strict=True)):
            results.append(
                TranslationResult(
                    index=start + offset,
                    source=row["source"],
                    reference=row["reference"],
                    prediction=prediction,
                    latency_ms=per_item_ms,
                    source_chars=len(row["source"]),
                    prediction_chars=len(prediction.strip()),
                )
            )

    predictions = [row.prediction for row in results]
    references = [[row.reference for row in results]]
    bleu = sacrebleu.corpus_bleu(predictions, references)
    chrf = sacrebleu.corpus_chrf(predictions, references)
    latencies = [row.latency_ms for row in results]
    summary = {
        "model": args.model,
        "model_family": args.model_family,
        "dataset": args.dataset,
        "split": args.split,
        "num_examples": len(results),
        "device": str(device),
        "quantization": args.quantization,
        "preprocess": args.preprocess,
        "postprocess": args.postprocess,
        "num_beams": args.num_beams,
        "bleu": bleu.score,
        "chrf": chrf.score,
        "avg_latency_ms": statistics.mean(latencies) if latencies else None,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95) if latencies else None,
        "sacrebleu_signature": bleu.signature.format() if hasattr(bleu, "signature") else None,
    }
    return results, summary


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * (q / 100.0)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def save_outputs(results: list[TranslationResult], summary: dict[str, Any], output_dir: str) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)

    with (path / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    rows = [asdict(row) for row in results]
    with (path / "translations.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    pd.DataFrame(rows).to_json(
        path / "translations.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )


def main() -> None:
    args = parse_args()
    results, summary = run_translation(args)
    save_outputs(results, summary, args.output_dir)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nExamples:")
    for row in results[:5]:
        print(f"- SRC: {row.source}")
        print(f"  REF: {row.reference}")
        print(f"  PRED: {row.prediction}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
