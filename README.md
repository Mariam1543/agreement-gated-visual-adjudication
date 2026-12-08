# Agreement-Gated Visual Adjudication for Long Visual Document Question Answering

Code, saved results and paper for **gated visual adjudication**, an extension of
[DocLens](https://github.com/dwzhu-pku/DocLens) (Zhu et al., ACL 2026) that changes only its last step.

DocLens samples eight candidate answers and always asks a text-only Adjudicator to choose one. We add

1. an **agreement gate**: when all eight sampled answers agree, the majority answer is returned and the Adjudicator is skipped;
2. a **visual Adjudicator**: when the answers disagree, the judge reads the evidence pages and cropped tables and figures, not only the text of the candidates.

No training is needed, and the Lens Module and the Answer Sampler are unchanged.

![Pipeline](paper/figures/fig_pipeline.png)

*Blue outlines mark our additions to DocLens. The paper is in [`paper/main.pdf`](paper/main.pdf).*

## Why

In DocLens with Qwen3-VL-8B, the eight sampled answers already agree on 48.0% of the questions, and the text-only Adjudicator and a plain majority vote score differently on only 4.5% of them. For another 15.5% of the questions a correct candidate exists, but the final answer is wrong. So the judge is not needed when the answers agree, and it needs more than the candidates' text when they do not.

## Method in short

The agreement of a question is `a(q) = max_c m_c / |V|`, where `m_c` counts the valid candidates equal to answer `c`. With the threshold `tau = 1` (fixed in advance, nothing is tuned) the gate returns the majority answer when `a(q) >= tau`, and otherwise calls the visual Adjudicator. The visual Adjudicator gets the page screenshots, the cropped tables and figures and the page text, plus the candidates. It may only choose one candidate or answer "Not answerable". The paper also derives the accuracy change and the token cost of such a gate (Propositions 1 and 2).

## Results (Qwen3-VL-8B, 200 random MMLongBench-Doc questions, seed 0, 2 x T4)

| System | Adjudicator calls | Accuracy (%) |
|---|---|---|
| Vanilla (screenshots) | – | 40.9 |
| Screenshots + OCR | – | 37.3 |
| Majority vote of 8 answers | 0% | 54.8 |
| DocLens (text-only Adjudicator, always) | 100% | 56.3 |
| Gate + text-only Adjudicator | 52% | 56.3 |
| **Gate + visual Adjudicator (ours)** | **52%** | **57.3** |

The gain over DocLens is +1.0 point (95% paired-bootstrap CI -2.5 to +4.5), so it is **not statistically significant** on 200 questions. It is concentrated on table (+5.0) and figure (+2.0) questions, and the method costs 6.7% more tokens. See the paper for the full analysis.

Further numbers from the paper: the gate alone (text-only judge) removes 48% of the judge calls with no loss of accuracy; 72.0% of the questions have at least one correct candidate among the eight (pass@8); most remaining errors come from finding and reading the evidence, not from the final decision; one visual call costs about six times as much as a text-only call, so the method reduces judge calls but not the total token bill.

Our baselines are below the published Qwen3-VL-8B numbers (DocLens 56.3 against 61.1, OCR 37.3 against 42.9, vanilla 40.9 against 43.0), because of the T4 memory (40,960-token context), the Qwen answer extractor and a lower page recall (88.4% against 97.3%). The order of the methods does not change with a stricter extraction prompt.

## Layout

| Path | Content |
|---|---|
| `notebooks/01_vanilla_qwen3vl8b.ipynb` | Baseline: Qwen3-VL-8B with page screenshots |
| `notebooks/02_ocr_qwen3vl8b.ipynb` | Baseline: screenshots + OCR text |
| `notebooks/03_doclens_qwen3vl8b.ipynb` | DocLens reproduction with a local vLLM server |
| `notebooks/04_agreement_gated_visual_adjudication.ipynb` | Our method, run on top of the DocLens run |
| `notebooks/05_extra_questions_gated_visual_adjudication.ipynb` | DocLens + gated visual Adjudicator on new questions (seed 1), split over several Kaggle accounts |
| `notebooks/06_verify_then_vote_adjudicator.ipynb` | Gate + verify-then-vote Adjudicator: each distinct sampled answer is checked against the evidence (P(Yes)), combined with its vote share; settings: full pages, Lens crops + text, text only. Reuses the saved Lens outputs and samples |
| `cdc/` | Python package: local Qwen client, DocLens processor, visual Adjudicator |
| `run_cdc.py` | Entry point (modes `vanilla`, `vanilla_ocr`, `doclens`, `visual_adj`, ...) |
| `scripts/analyze_gate.py` | Gate analysis: accuracy, over-correction, fix rate, thresholds, paired bootstrap |
| `scripts/report_visual_adj.py` | Report for the visual Adjudicator run |
| `results/` | Saved DocLens answers for the 200 questions and the gate report |
| `paper/` | LaTeX source (`main.tex`, `sections/`, `figures/`) |
| `tests/` | Offline tests with a fake LLM |
| `archive/degradation_check/` | An earlier idea (a page-quality check before the Reasoning Module) that we dropped; kept for reference |

The Python package keeps the internal name `cdc` for historical reasons.

## Reproduce

The notebooks run on Kaggle (GPU T4 x2, internet on). Each one clones this repository and DocLens, serves Qwen3-VL-8B with vLLM and writes its results to `/kaggle/working`. Run 01 to 03 for the baselines, then 04 for our method. To re-check the numbers above without a GPU:

```bash
pip install numpy
python scripts/analyze_gate.py results/qwen_doclens_original.jsonl --out gate_report.md
```

To rebuild the paper figures and the PDF: `python paper/figures/make_figures.py` (in `paper/figures`), then `pdflatex`/`bibtex` on `paper/main.tex`.

## Note on the data

`results/qwen_doclens_original.jsonl` holds the saved DocLens run (sampled answers, scores, tokens). The raw output file of the visual Adjudicator run (57.3) is not in this repository yet; add it to `results/` so that the whole table can be re-checked.

## Setup used for the paper

Qwen3-VL-8B-Instruct served with vLLM (tensor parallelism 2) on Kaggle 2 x NVIDIA T4, MinerU 2.7.6 for page text and layout, context 40,960 tokens, Page Navigator with 8 samples over chunks of 6 pages, Answer Sampler k = 8 at temperature 0.7, visual Adjudicator at temperature 0 with analyses cut to 2,000 characters, 200 questions (seed 0) from 95 documents, about 4.5 minutes per question.

## Credits

This work builds on [DocLens](https://github.com/dwzhu-pku/DocLens) and the [MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) benchmark. The DocLens code is cloned by the notebooks and is not copied here.

## Author

Mariam Zahid, Artificial Intelligence, Fast NUCES, Islamabad, Pakistan.
