"""CSICL prompting pipeline: build demonstrations, query a model, score Belebele.

Conditions come from the config. Each condition is a ramp: a list of steps
(lang_a, lang_b, ratio). A demonstration is one pool question:
  user turn:      the question in the target language (step 1 of every ramp)
  assistant turn: the ramp instruction, steps 2..n of the ramp, "The answer is X."
Original CSICL (Yoo et al., arXiv:2510.05678) is the ramp target -> English at
0/25/50/75/100% English; the two-stage ramp is target, target+bridge, bridge,
bridge+English, English. Conditions without steps are zero-shot; a single
target-only step gives plain few-shot demonstrations without a ramp.

Within a resample every condition uses the same demonstration questions, so the
conditions differ only in how those demonstrations are written.

Usage:
  python -m highway.csicl --config configs/urd_hin.yaml [--limit 8 --model Qwen/Qwen3-0.6B ...]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .backends import LETTERS
from .config import fill, load_config
from .data import Item, load_belebele, sample_demos, split_items
from .metrics import summarize
from .mixing import build_ramp

TASK_INSTRUCTION = ("Read the passage and answer the question. "
                    "End your reply with \"The answer is X\", where X is A, B, C or D.")
ANSWER_PREFILL = "The answer is"


def format_fields(fields: dict) -> str:
    opts = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(fields["options"]))
    return f"Passage: {fields['passage']}\nQuestion: {fields['question']}\n{opts}"


def user_turn(item: Item, lang: str, instruction: str = "") -> str:
    """The question in `lang`. Ramp conditions also ask for the gradual translation
    (CSICL Sec 2.1: repeat the instruction, show each step, then answer)."""
    head = TASK_INSTRUCTION
    if instruction:
        head += (f" Before answering, repeat this instruction and write out every step: {instruction}")
    return f"{head}\n\n{format_fields(item.text[lang])}"


def demo_assistant_turn(item: Item, steps: list, instruction: str, seed: int, chunk_words: int) -> str:
    answer = f"{ANSWER_PREFILL} {LETTERS[item.answer]}."
    if len(steps) <= 1:            # few-shot without a ramp
        return answer
    ramp = build_ramp(item, steps, seed=seed, chunk_words=chunk_words)
    # Step 1 is the target-language question already shown in the user turn.
    body = "\n\n".join(f"Step {k} ({st['label']}):\n{format_fields(st['fields'])}"
                       for k, st in enumerate(ramp[1:], start=2))
    return f"{instruction}\n\n{body}\n\n{answer}"


def build_messages(cfg: dict, cond: dict, demos: list[Item], test_item: Item, seed: int) -> list[dict]:
    target = cfg["target"]
    steps = cond.get("steps", [])
    if steps:
        a, _, r = steps[0]
        assert a == target and r == 0, "every ramp must start from the pure target language"
    instruction = fill(cond.get("instruction", ""), cfg) if len(steps) > 1 else ""
    messages = []
    if cfg["csicl"].get("system_prompt"):
        messages.append({"role": "system", "content": cfg["csicl"]["system_prompt"]})
    for d in demos if steps else []:
        messages.append({"role": "user", "content": user_turn(d, target, instruction)})
        messages.append({"role": "assistant",
                         "content": demo_assistant_turn(d, steps, instruction, seed, cfg["csicl"]["chunk_words"])})
    messages.append({"role": "user", "content": user_turn(test_item, target, instruction)})
    return messages


def run(cfg: dict, out_dir: Path, backend=None) -> dict:
    c = cfg["csicl"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    langs = [cfg["target"], cfg["bridge"], cfg["english"]]
    split = split_items(load_belebele(langs), **cfg["split"])
    test = split.test[: c["limit"]] if c.get("limit") else split.test
    print(f"pool {len(split.pool)} | cscl-train {len(split.train)} | test {len(split.test)} (running {len(test)})")

    if backend is None:
        from .backends import HFBackend
        backend = HFBackend(c["model"], dtype=c.get("dtype", "auto"),
                            chat_template_kwargs=c.get("chat_template_kwargs"), adapter=c.get("adapter"))

    pred_path = out_dir / "predictions.jsonl"
    done = set()
    records = []
    if pred_path.exists():
        for line in pred_path.read_text().splitlines():
            r = json.loads(line)
            records.append(r)
            done.add((r["condition"], r["resample"], r["idx"]))

    mode = c["mode"]
    with pred_path.open("a") as fout:
        for name, cond in c["conditions"].items():
            n_res = c["n_resamples"] if cond.get("steps") else 1
            for res in range(n_res):
                seed = c["demo_seed"] + res
                demos = sample_demos(split.pool, c["n_shots"], seed)
                t0 = time.time()
                for k, item in enumerate(test):
                    if (name, res, item.idx) in done:
                        continue
                    messages = build_messages(cfg, cond, demos, item, seed)
                    prefill = ANSWER_PREFILL if mode == "score" else ""
                    text = backend.render(messages, assistant_prefill=prefill)
                    start = text.rfind(messages[-1]["content"])
                    prefix_ids, suffix_ids = backend.split_ids(text, start)
                    if k == 0:
                        (out_dir / f"prompt_{name}_r{res}.txt").write_text(text)
                    if mode == "score":
                        out = backend.score(prefix_ids, suffix_ids)
                    else:
                        out = backend.generate(prefix_ids, suffix_ids, c["max_new_tokens"])
                    rec = {"condition": name, "resample": res, "idx": item.idx, "gold": item.answer,
                           "correct": out["pred"] == item.answer, "demo_idx": [d.idx for d in demos], **out}
                    records.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                print(f"{name} r{res}: {len(test)} questions in {time.time() - t0:.0f}s")

    summary = summarize(records, list(c["conditions"]), baseline=c["baseline"], n_boot=c.get("n_boot", 2000))
    summary["mode"] = mode
    summary["model"] = c["model"] + (f" + {c['adapter']}" if c.get("adapter") else "")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="output folder (default results/<run_name>/csicl_<mode>_<model>)")
    ap.add_argument("--model")
    ap.add_argument("--adapter", help="LoRA adapter folder from highway.cscl, applied on top of --model")
    ap.add_argument("--mode", choices=["score", "generate"])
    ap.add_argument("--limit", type=int, help="score only the first N test questions")
    ap.add_argument("--n-shots", type=int)
    ap.add_argument("--n-resamples", type=int)
    ap.add_argument("--max-new-tokens", type=int, help="generate mode: generation length cap")
    ap.add_argument("--conditions", nargs="+", help="subset of condition names to run")
    args = ap.parse_args()

    cfg = load_config(args.config)
    c = cfg["csicl"]
    for key, val in [("model", args.model), ("adapter", args.adapter), ("mode", args.mode),
                     ("limit", args.limit), ("n_shots", args.n_shots), ("n_resamples", args.n_resamples),
                     ("max_new_tokens", args.max_new_tokens)]:
        if val is not None:
            c[key] = val
    if args.conditions:
        c["conditions"] = {k: v for k, v in c["conditions"].items() if k in args.conditions}
        if c["baseline"] not in c["conditions"]:
            print(f"note: baseline {c['baseline']} not run, so no gains are reported")
    tag = c["model"].split("/")[-1] + ("+" + Path(c["adapter"]).name if c.get("adapter") else "")
    out = Path(args.out) if args.out else Path("results") / cfg["run_name"] / f"csicl_{c['mode']}_{tag}"
    if (out / "summary.json").exists():   # a requeued job restarts from the top: skip finished runs
        print(f"skip: {out} already has summary.json")
        return
    summary = run(cfg, out)
    print(json.dumps(summary, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
