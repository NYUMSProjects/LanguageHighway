"""Small CSCL training pipeline: curriculum LoRA training, then Belebele evaluation.

CSCL (Yoo et al., Findings of ACL 2025) continues pre-training on token-level
code-switched text, then sentence-level code-switched text, then monolingual
target text, with about 1B tokens per phase. This is a toy-scale version for a
very small model, built on the same data split, mixer and evaluation as CSICL:

  * text: passages from the CSCL-train part of the split (Belebele passages that
    are in neither the CSICL demo pool nor the test set), in the target, bridge
    and English versions.
  * phases: each arm in the config lists its phases. A code-switched phase mixes
    the given language pairs with the rule-based mixer (`chunk_words` > 0 is
    token-level, 0 is sentence-level); a mono phase uses plain text. The direct
    arm mixes target with English, the bridge arm mixes target with bridge and
    bridge with English, and the mono arm is a control without code-switching.
  * budget: every arm sees `tokens_per_phase` tokens in every phase, so arms
    differ only in what the text looks like.
  * training: LoRA, causal-LM loss on packed `max_len` blocks, phases in order.
  * evaluation: the saved adapter is scored by highway.csicl on the same test set.

Usage:
  python -m highway.cscl --config configs/urd_hin.yaml --arm bridge [--tokens-per-phase 4000 --eval-limit 20]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .backends import attn_implementation, pick_device
from .config import load_config
from .data import Item, load_belebele, split_items
from .mixing import mix_item, split_sentences


def unique_passages(items: list[Item]) -> list[Item]:
    seen, out = set(), []
    for it in items:
        if it.passage_id not in seen:
            seen.add(it.passage_id)
            out.append(it)
    return out


def phase_documents(phase: dict, passages: list[Item], tok, budget: int, seed: int,
                    counts: dict | None = None) -> list[str]:
    """Generate one phase's documents until the token budget is reached.

    Code-switched documents are new random mixes on every pass over the passages,
    so the phase has varied text; mono documents repeat the passages as epochs.
    If `counts` is given, it gets passage_id -> number of documents made from it.
    """
    if phase.get("pairs"):
        cw = phase["chunk_words"]
        variants = [(a, b, r) for a, b in phase["pairs"] for r in phase["ratios"]]
        usable = passages
        if cw == 0:   # sentence-level switching needs sentence-aligned passages
            usable = [p for p in passages
                      if all(len(split_sentences(p.text[a]["passage"])) == len(split_sentences(p.text[b]["passage"])) >= 2
                             for a, b in phase["pairs"])]
        source = [(p, v) for p in usable for v in variants]
        make = lambda p, v, k: mix_item(p, v[0], v[1], v[2], seed=seed * 1000 + k, chunk_words=cw)["passage"]
    else:
        source = [(p, lang) for p in passages for lang in phase["mono"]]
        make = lambda p, lang, k: p.text[lang]["passage"]
    if not source:
        raise ValueError(f"phase {phase['name']}: no usable passages")

    docs, n_tok, k = [], 0, 0
    rng = random.Random(seed)
    while n_tok < budget:
        order = list(range(len(source)))
        rng.shuffle(order)
        for j in order:
            doc = make(*source[j], k)
            docs.append(doc)
            if counts is not None:
                counts[source[j][0].passage_id] = counts.get(source[j][0].passage_id, 0) + 1
            n_tok += len(tok.encode(doc, add_special_tokens=False)) + 1
            if n_tok >= budget:
                break
        k += 1
    return docs


def pack(docs: list[str], tok, max_len: int) -> list[list[int]]:
    eos = tok.eos_token_id
    stream = []
    for d in docs:
        stream += tok.encode(d, add_special_tokens=False) + [eos]
    return [stream[i:i + max_len] for i in range(0, len(stream) - max_len + 1, max_len)] or [stream]


def lr_factor(step: int, warmup: int, total: int, schedule: str) -> float:
    """Multiplier on the peak LR at optimizer step `step` (0-based): linear warmup, then
    constant or linear decay toward 0 over the remaining steps."""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    if schedule == "linear":
        return max(0.0, (total - step) / max(1, total - warmup))
    raise ValueError(f"unknown lr_schedule {schedule!r}")


def train(cfg: dict, arm_name: str, out_dir: Path, tokens_per_phase: int | None = None,
          extra_corpus: str | None = None) -> Path:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    c = cfg["cscl"]
    budget = tokens_per_phase or c["tokens_per_phase"]
    arm = c["arms"][arm_name]
    torch.manual_seed(c["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    split = split_items(load_belebele([cfg["target"], cfg["bridge"], cfg["english"]]), **cfg["split"])
    passages = unique_passages(split.train)
    n_belebele = len(passages)
    if extra_corpus:   # outside text (highway.extra_corpus), added to the Belebele CSCL-train passages
        from .extra_corpus import load_extra
        passages += load_extra(extra_corpus, [cfg["target"], cfg["bridge"], cfg["english"]])
    tok = AutoTokenizer.from_pretrained(c["model"])

    phases = []
    n_blocks = budget // c["max_len"]   # identical for every phase of every arm
    for i, ph in enumerate(arm["phases"]):
        # Generate one block's worth of slack, then cut to exactly n_blocks full blocks.
        counts: dict = {}
        docs = phase_documents(ph, passages, tok, budget + c["max_len"], seed=c["seed"] + i, counts=counts)
        blocks = pack(docs, tok, c["max_len"])[:n_blocks]
        assert len(blocks) == n_blocks and all(len(x) == c["max_len"] for x in blocks)
        phases.append({"name": ph["name"], "docs": docs, "blocks": blocks, "counts": counts})
    with (out_dir / "corpus_sample.txt").open("w") as f:   # what the model actually reads
        for ph in phases:
            f.write(f"===== {ph['name']}: {len(ph['docs'])} docs, {len(ph['blocks'])} blocks\n")
            for d in ph["docs"][:3]:
                f.write(d + "\n\n")

    device = pick_device()
    train_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(c["model"], dtype=train_dtype,
                                                 attn_implementation=attn_implementation(device))
    model.config.use_cache = False
    # Without checkpointing, 4 x 512 tokens on a 0.6B model in float32 took 25 GB on the laptop.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = c["lora"]
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["lr"])
    micro = c.get("micro_batch_size", 1)          # sequences per forward pass
    accum = max(1, c["batch_size"] // micro)      # forward passes per optimizer step
    total_steps = sum(math.ceil(len(ph["blocks"]) / (micro * accum)) for ph in phases)
    warmup = max(1, total_steps // 20)
    schedule = c.get("lr_schedule", "constant")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warmup, total_steps, schedule))

    def micro_loss(batch: list[list[int]]) -> torch.Tensor:
        width = max(len(x) for x in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        mask = torch.zeros_like(ids)
        for r, x in enumerate(batch):
            ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        labels = ids.masked_fill(mask == 0, -100)
        return model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss

    log = []
    step, t0 = 0, time.time()
    rng = random.Random(c["seed"])
    for ph in phases:   # curriculum: phases in the configured order, shuffled within a phase
        blocks = ph["blocks"][:]
        rng.shuffle(blocks)
        for b in range(0, len(blocks), micro * accum):
            group = blocks[b:b + micro * accum]
            parts = [group[i:i + micro] for i in range(0, len(group), micro)]
            total = 0.0
            for part in parts:
                loss = micro_loss(part) / len(parts)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            log.append({"step": step, "phase": ph["name"], "loss": round(total, 4)})
            if step % 5 == 0 or step == total_steps:
                print(f"step {step}/{total_steps} [{ph['name']}] loss {total:.3f} ({time.time() - t0:.0f}s)",
                      flush=True)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    meta = {"arm": arm_name, "model": c["model"], "tokens_per_phase": budget, "steps": total_steps,
            "batch_size": micro * accum, "micro_batch_size": micro, "lr": c["lr"], "lr_schedule": schedule,
            "lora": c["lora"], "train_passages": len(passages), "belebele_train_passages": n_belebele,
            "extra_corpus": extra_corpus, "seconds": round(time.time() - t0),
            # docs generated per passage (one block of slack included): how often each text is seen
            "phases": [{"name": ph["name"], "docs": len(ph["docs"]), "blocks": len(ph["blocks"]),
                        "tokens": sum(len(x) for x in ph["blocks"]),
                        "passages_seen": len(ph["counts"]),
                        "max_docs_per_passage": max(ph["counts"].values()),
                        "mean_docs_per_passage": round(len(ph["docs"]) / len(ph["counts"]), 2)} for ph in phases]}
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in log) + "\n")
    print(json.dumps(meta, indent=2))
    return adapter_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--arm", required=True, help="arm name from cscl.arms in the config")
    ap.add_argument("--model", help="override cscl.model from config")
    ap.add_argument("--tokens-per-phase", type=int)
    ap.add_argument("--extra-corpus", help="JSON-lines corpus from highway.extra_corpus, added to the Belebele passages")
    ap.add_argument("--lr", type=float, help="override cscl.lr")
    ap.add_argument("--lr-schedule", choices=["constant", "linear"], help="override cscl.lr_schedule (default constant)")
    ap.add_argument("--out", help="default results/<run_name>/cscl_<arm>_<model>")
    ap.add_argument("--no-eval", action="store_true", help="train only")
    ap.add_argument("--eval-mode", default="score", choices=["score", "generate"])
    ap.add_argument("--eval-limit", type=int, help="score only the first N test questions")
    ap.add_argument("--eval-conditions", nargs="+", default=["zero_shot"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["cscl"]["model"] = args.model
    if args.lr is not None:
        cfg["cscl"]["lr"] = args.lr
    if args.lr_schedule:
        cfg["cscl"]["lr_schedule"] = args.lr_schedule
    model_tag = cfg["cscl"]["model"].split("/")[-1]
    out = Path(args.out) if args.out else Path("results") / cfg["run_name"] / f"cscl_{args.arm}_{model_tag}"
    # A requeued job (e.g. a reclaimed cloud node) restarts from the top: skip finished work.
    # Evaluation itself resumes from predictions.jsonl, so it must reuse the same adapter.
    if (out / f"eval_{args.eval_mode}" / "summary.json").exists():
        print(f"skip: {out} already evaluated")
        return
    if (out / "train_meta.json").exists() and (out / "adapter").is_dir():
        adapter = out / "adapter"
        print(f"reusing trained adapter {adapter}")
    else:
        adapter = train(cfg, args.arm, out, args.tokens_per_phase, args.extra_corpus)
    if args.no_eval:
        return

    from .csicl import run
    c = cfg["csicl"]
    c.update(model=cfg["cscl"]["model"], adapter=str(adapter), mode=args.eval_mode, limit=args.eval_limit)
    c["conditions"] = {k: v for k, v in c["conditions"].items() if k in args.eval_conditions}
    summary = run(cfg, out / f"eval_{args.eval_mode}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
