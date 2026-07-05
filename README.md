# English-to-Korean Chat Translation Baseline

English-to-Korean chat-style translation baseline experiment.

## Model Choice

Quality-first default:

- `google/madlad400-3b-mt`
- 3B parameter multilingual MT model
- Apache-2.0
- Uses target-language prefix such as `<2ko>`

Lighter alternatives:

- `facebook/nllb-200-1.3B`
- `facebook/nllb-200-distilled-600M`
- `Helsinki-NLP/opus-mt-tc-big-en-ko`

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Smoke Test

This uses five built-in chat-like examples, so it is useful for checking that
the model and metrics pipeline works.

```bash
python run_translation_baseline.py \
  --dataset manual \
  --limit 5 \
  --model google/madlad400-3b-mt \
  --model-family madlad \
  --output-dir results/madlad_manual
```

If local memory is tight:

```bash
python run_translation_baseline.py \
  --dataset manual \
  --limit 5 \
  --model facebook/nllb-200-distilled-600M \
  --model-family nllb \
  --output-dir results/nllb600m_manual
```

## Baseline Run

Stable aligned metric run:

```bash
python run_translation_baseline.py \
  --dataset flores \
  --split devtest \
  --limit 100 \
  --batch-size 2 \
  --model facebook/nllb-200-1.3B \
  --model-family nllb \
  --output-dir results/enko_nllb13b_flores_devtest_100
```

Chat/dialogue-like run:

```bash
python run_translation_baseline.py \
  --dataset open_subtitles \
  --split train \
  --limit 100 \
  --batch-size 4 \
  --model google/madlad400-3b-mt \
  --model-family madlad \
  --output-dir results/madlad_opensubtitles_100
```

## Outputs

- `summary.json`: BLEU, chrF, average latency, median latency, p95 latency
- `translations.csv`: source, reference, prediction, latency per example
- `translations.jsonl`: same rows in JSONL format

## Report Template

| Model | Dataset | N | BLEU | chrF | Avg latency | p95 latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| facebook/nllb-200-1.3B | FLORES devtest en-ko | 20 | 14.95 | 36.70 | 7165 ms | 9062 ms |
| facebook/nllb-200-1.3B | manual chat-like smoke | 5 | 15.02 | 21.58 | 3362 ms | 5241 ms |
| facebook/nllb-200-distilled-600M | manual chat-like smoke | 3 | 8.50 | 22.42 | 1282 ms | 1701 ms |
| facebook/nllb-200-distilled-600M | OPUS-100 en-ko | 10 | 1.88 | 9.50 | 1284 ms | 2005 ms |
| Helsinki-NLP/opus-mt-tc-big-en-ko | manual chat-like smoke | 3 | 3.74 | 1.89 | 789 ms | 850 ms |

`Helsinki-NLP/opus-mt-tc-big-en-ko` loaded successfully in this environment, but
the smoke-test outputs were unusable. Use NLLB as the verified local baseline.
For a quality-first Colab run, try `google/madlad400-3b-mt` after the verified
`facebook/nllb-200-1.3B` baseline.

OPUS-100 can contain visibly noisy subtitle alignments. For example, some
English inputs and Korean references may not be true translations.
Use this as a reason to include data filtering/cleaning in the final report,
and run a larger cleaned subset for the final baseline.

FLORES is the preferred automatic-evaluation dataset because it is an aligned
MT benchmark. In this environment, `facebook/flores` is gated, so the script
falls back to the public `bri25yu/flores200_devtest_translation_pairs` mirror
and filters only `eng_Latn -> kor_Hang` rows.

Manual error categories to inspect:

- colloquial/slang mistranslation
- missing subject recovery failure
- tense/aspect error
- omitted emotion or interjection
- game term mistranslation
- hallucination or over-translation
