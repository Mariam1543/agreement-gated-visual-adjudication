"""
Verify-then-vote visual Adjudicator behind the agreement gate (notebook 06).

The gate is unchanged: when all k sampled answers agree, that answer is returned and no Adjudicator
runs. When they disagree, the Adjudicator no longer reads the k analyses and writes a new answer.
Instead every DISTINCT sampled answer is checked on its own against the document evidence:

    "Question ... Proposed answer ... Is the proposed answer correct and supported by the evidence?
     Reply with only Yes or No."

The model writes one token; P(Yes) is read from its log-probabilities. The final answer is chosen
offline (scripts/report_verify_vote.py) by

    score(c) = log P(Yes | evidence, c) + lambda * log(vote share of c)

so the selected answer is always one of the sampled answers and keeps the score it already has
(no re-scoring, every method is compared under the same extraction).

Evidence shown to the verifier (the same for every candidate of a question, so all candidates are
judged on equal evidence and the image prefix is shared through vLLM prefix caching):
    the pages the k analyses cite most often, restricted to the Lens' located pages
    (fallback: the first located pages), at most --max_pages.

Settings (--setting):
    pages : full page screenshots of those pages
    crops : the Element Localizer view of those pages: MinerU figure/table crops (at most
            --max_crops, tiny ones skipped) + the parsed page text, no full screenshot
    text  : the parsed page text only, no image (ablation: is the visual evidence what helps?)

Output: one JSON line per question with the per-candidate P(Yes), vote counts, scores and token
counts. Unanimous questions are written too (verifier not called), so the report covers all
questions. Resumable: questions already in --output are skipped.

    python scripts/verify_then_vote.py --doclens a.jsonl b.jsonl --docs_root <ROOT>/clean \
        --dataset MMLongBenchDoc --setting pages --output vtv_pages.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import re
import sys
import time
from ast import literal_eval
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

SETTINGS = ("pages", "crops", "text")
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM = ("You are a careful fact checker for questions about long documents. You are shown evidence "
          "from a document, a question and ONE proposed answer. Decide whether the proposed answer is "
          "correct and supported by the evidence. Check numbers, units, names and every item of a list. "
          "If the proposed answer says the question is not answerable, reply Yes only if the evidence "
          "really does not contain the information. Reply with only one word: Yes or No.")
PAGE_REF = re.compile(r"\b(?:pages?|image)\s*((?:\d+(?:\s*(?:,|and|&|to|-|–)\s*)?)+)", re.I)
MAX_TEXT_CHARS = 2500      # parsed text kept per page (about 600 tokens)
MIN_CROP_SIDE = 80         # crops smaller than this (logos, icons) are skipped


def norm(a) -> str:  # same normalisation as cdc/confidence.py::_norm_answer
    a = str(a).lower().strip()
    return re.sub(r"[\s\"'`.,;:!?()\[\]{}]+", " ", a).strip()


def qkey(r) -> str:
    return f"{r['doc_id']}||{r['question']}||{r.get('answer', '')}"


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def as_list(x) -> List[int]:
    if isinstance(x, list):
        return [int(p) for p in x if str(p).lstrip("-").isdigit()]
    try:
        v = literal_eval(str(x))
        return [int(p) for p in v] if isinstance(v, (list, tuple)) else []
    except Exception:
        return []


def candidates(r: dict) -> List[dict]:
    k = 0
    while f"doclens_cand{k + 1}_prediction" in r:
        k += 1
    return [{"prediction": str(r[f"doclens_cand{i}_prediction"]),
             "analysis": str(r.get(f"doclens_cand{i}_analysis", "")),
             "score": num(r.get(f"doclens_cand{i}_score"))} for i in range(1, k + 1)]


def groups_of(cands: List[dict]) -> List[dict]:
    """Distinct answers (after normalisation), most voted first; ties keep sampling order."""
    out: Dict[str, dict] = {}
    for i, c in enumerate(cands):
        n = norm(c["prediction"])
        if not n or n == "error":
            continue
        g = out.setdefault(n, {"norm": n, "prediction": c["prediction"], "score": c["score"], "members": []})
        g["members"].append(i)
    valid = sum(len(g["members"]) for g in out.values())
    gs = sorted(out.values(), key=lambda g: (-len(g["members"]), g["members"][0]))
    for g in gs:
        g["votes"] = len(g["members"])
        g["share"] = g["votes"] / valid
    return gs


def cited_pages(r: dict, cands: List[dict], max_pages: int, doc_pages: Optional[List[int]] = None) -> List[int]:
    """Pages the sampled analyses cite most often, among the Lens' located pages. As in DocLens, an
    empty (or unusable) located-page list falls back to all pages of the document."""
    located = as_list(r.get("pgnav_all_located_pages"))
    if doc_pages is not None:
        located = [p for p in located if p in set(doc_pages)] or list(doc_pages)
    count = Counter()
    for c in cands:
        for m in PAGE_REF.finditer(c["analysis"]):
            for d in re.findall(r"\d+", m.group(1)):
                count[int(d)] += 1
    order = {p: i for i, p in enumerate(located)}
    cited = sorted((p for p in count if p in order), key=lambda p: (-count[p], order[p]))
    pages = cited[:max_pages]
    for p in located:                      # fill up with the Lens' own order
        if len(pages) >= max_pages:
            break
        if p not in pages:
            pages.append(p)
    return pages


def doc_dir(docs_root: Path, dataset: str, doc_id: str) -> Path:
    p = Path(docs_root) / "data" / dataset / "documents" / doc_id
    return p.parent / p.stem


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _img(path: Path) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(path)}"}}


def _page_text(d: Path, p: int) -> str:
    f = d / f"MinerU_Page{p}" / f"{p}.md"
    try:
        t = f.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    return t[:MAX_TEXT_CHARS] + (" [...]" if len(t) > MAX_TEXT_CHARS else "")


def _crops(d: Path, p: int) -> List[Path]:
    from PIL import Image
    out = []
    for c in sorted((d / f"MinerU_Page{p}" / "images").glob("*.jpg")):
        try:
            with Image.open(c) as im:
                if min(im.size) >= MIN_CROP_SIDE:
                    out.append(c)
        except Exception:
            continue
    return out


def evidence(setting: str, d: Path, pages: List[int], max_crops: int) -> List[dict]:
    """The content shown before the question (identical for every candidate of a question)."""
    content: List[dict] = []
    crops_left = max_crops
    for p in pages:
        if setting == "pages":
            img = d / f"{p}.jpeg"
            if img.exists():
                content += [{"type": "text", "text": f"---- Screenshot of page {p} ----\n"}, _img(img)]
            continue
        if setting == "crops":
            crops = _crops(d, p)[:max(crops_left, 0)]
            crops_left -= len(crops)
            if crops:
                content.append({"type": "text", "text": f"---- Figures, charts and tables of page {p} ----\n"})
                content += [_img(c) for c in crops]
        text = _page_text(d, p)
        if text:
            content.append({"type": "text", "text": f"---- Text of page {p} ----\n{text}\n"})
    return content


def question_block(question: str, answer: str) -> dict:
    return {"type": "text", "text": f"\n\n**Question**: {question}\n\n**Proposed answer**: {answer}\n\n"
                                    "Is the proposed answer correct and supported by the evidence? "
                                    "Reply with only Yes or No."}


def p_yes(top_logprobs) -> Optional[float]:
    """P(Yes) renormalised over the Yes/No tokens of the first generated position."""
    yes = no = 0.0
    for t in top_logprobs or []:
        tok = str(getattr(t, "token", t.get("token") if isinstance(t, dict) else "")).strip().lower()
        lp = getattr(t, "logprob", t.get("logprob") if isinstance(t, dict) else None)
        if lp is None:
            continue
        if tok in ("yes", "y"):
            yes += math.exp(lp)
        elif tok in ("no", "n"):
            no += math.exp(lp)
    if yes + no == 0:
        return None
    return yes / (yes + no)


async def verify(client, model, content, question, answer, sem, retries=3):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": content + [question_block(question, answer)]}]
    for attempt in range(retries):
        try:
            async with sem:
                r = await client.chat.completions.create(model=model, messages=msgs, max_tokens=1, temperature=0,
                                                         logprobs=True, top_logprobs=20)
            ch = r.choices[0]
            tops = ch.logprobs.content[0].top_logprobs if ch.logprobs and ch.logprobs.content else []
            p = p_yes(tops)
            if p is None:  # neither token in the top 20: read the generated word itself
                p = 1.0 if str(ch.message.content).strip().lower().startswith("y") else 0.0
            u = r.usage
            return p, int(u.prompt_tokens), int(u.completion_tokens)
        except Exception as e:  # server hiccup: retry, then give up on this question (next run retries)
            if attempt == retries - 1:
                raise
            await asyncio.sleep(5 * (attempt + 1))


async def process(r, a, client, sem):
    cands = candidates(r)
    gs = groups_of(cands)
    base = num(r.get("lens_tokens")) + num(r.get("doclens_sampler_tokens"))
    out = {k: r.get(k) for k in ("doc_id", "question", "answer", "evidence_pages", "evidence_sources",
                                  "answer_format", "doc_type")}
    out.update({"setting": a.setting, "source_file": r["_source"], "base_tokens": base,
                "b1_prediction": r.get("final_prediction", ""), "b1_score": num(r.get("final_score")),
                "b1_tokens": num(r.get("final_tokens")) or base + num(r.get("doclens_adjudicator_tokens")),
                "pass_at_k": max((c["score"] for c in cands), default=0.0),
                "agreement": (gs[0]["votes"] / sum(g["votes"] for g in gs)) if gs else 0.0,
                "groups": [{k: g[k] for k in ("prediction", "votes", "share", "score")} for g in gs]})
    if len(gs) <= 1:                      # the gate: unanimous -> no verifier call
        out.update({"verified": False, "verifier_tokens": 0, "verifier_calls": 0, "pages": []})
        return out
    d = doc_dir(a.docs_root, a.dataset, r["doc_id"])
    doc_pages = sorted(int(p.stem) for p in d.glob("*.jpeg") if p.stem.isdigit())
    pages = cited_pages(r, cands, a.max_pages, doc_pages)
    content = evidence(a.setting, d, pages, a.max_crops)
    if a.setting == "pages" and not any(c["type"] == "image_url" for c in content):
        raise RuntimeError(f"no page images found under {d}")
    start = time.time()
    res = await asyncio.gather(*(verify(client, a.model, content, r.get("preprocessed_question") or r["question"],
                                        g["prediction"], sem) for g in gs))
    for g, (p, pt, ct) in zip(out["groups"], res):
        g["p_yes"], g["prompt_tokens"], g["completion_tokens"] = p, pt, ct
    out.update({"verified": True, "pages": pages,
                "n_images": sum(c["type"] == "image_url" for c in content),
                "verifier_tokens": sum(pt + ct for _, pt, ct in res), "verifier_calls": len(res),
                "verifier_time_sec": time.time() - start})
    return out


def load_doclens(paths) -> List[dict]:
    best = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "cdc_error" in r or "final_score" not in r or "doclens_cand1_score" not in r:
                continue
            r["_source"] = Path(path).name
            best[qkey(r)] = r
    return list(best.values())


async def main_async(a):
    import openai
    recs = load_doclens(a.doclens)
    done = set()
    if Path(a.output).exists():
        for line in Path(a.output).read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(qkey(json.loads(line)))
    todo = [r for r in recs if qkey(r) not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{a.setting}: {len(recs)} questions, {len(done)} already done, {len(todo)} to run", flush=True)
    client = openai.AsyncOpenAI(base_url=a.base_url, api_key="EMPTY", timeout=600)
    sem = asyncio.Semaphore(a.parallel)
    lock = asyncio.Lock()
    n_ok = n_fail = 0

    async def one(r):
        nonlocal n_ok, n_fail
        try:
            res = await process(r, a, client, sem)
        except Exception as e:
            n_fail += 1
            print(f"  failed ({type(e).__name__}: {str(e)[:200]}) {r['doc_id']}", flush=True)
            return
        async with lock:
            with open(a.output, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            n_ok += 1
            if n_ok % 20 == 0:
                print(f"  {time.strftime('%H:%M')} {n_ok}/{len(todo)}", flush=True)

    await asyncio.gather(*(one(r) for r in todo))
    print(f"{a.setting}: wrote {n_ok}, failed {n_fail} (re-run to retry the failed ones)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--doclens", nargs="+", required=True, help="scored DocLens result files (doclens mode)")
    p.add_argument("--docs_root", required=True, help="the --data_root used for DocLens (holds data/<dataset>/documents)")
    p.add_argument("--dataset", default="MMLongBenchDoc")
    p.add_argument("--setting", choices=SETTINGS, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base_url", default="http://localhost:8000/v1")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--max_pages", type=int, default=3)
    p.add_argument("--max_crops", type=int, default=4)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="only this many new questions (pilot)")
    a = p.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    sys.exit(main())
