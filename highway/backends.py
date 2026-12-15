"""Model backends. Only a local Hugging Face backend for now.

Two ways to get an answer:
  * score: the assistant turn is pre-filled with "The answer is" and the model's
    next-token log-probabilities for " A", " B", " C", " D" are compared. Cheap,
    deterministic, and never fails to parse. It does not let the model write its
    own gradual translation, so it is a proxy for CSICL, not the paper's protocol.
  * generate: greedy decoding; the model writes its gradual translation and then
    "The answer is X", which is parsed. This is the CSICL protocol.

The demonstrations are the same for every test question within one resample, so
their KV cache is computed once and cropped back after each question.
"""

from __future__ import annotations

import re

import torch

LETTERS = ["A", "B", "C", "D"]
ANSWER_RE = re.compile(r"answer is\s*:?\s*\(?\**\s*([ABCD])\b", re.IGNORECASE)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def attn_implementation(device: str) -> str:
    # torch 2.6 on Apple MPS crashes in fused SDPA with grouped-query attention
    # (Qwen3: 16 query heads, 8 KV heads); eager attention repeats the KV heads instead.
    return "eager" if device == "mps" else "sdpa"


def parse_answer(text: str) -> int | None:
    """Index of the last 'The answer is X' in a generation, or None."""
    hits = ANSWER_RE.findall(text)
    return LETTERS.index(hits[-1].upper()) if hits else None


class HFBackend:
    def __init__(self, model_name: str, dtype: str = "auto", device: str = "auto",
                 chat_template_kwargs: dict | None = None, adapter: str | None = None,
                 prefill_chunk: int = 1024):
        self.prefill_chunk = prefill_chunk
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device if device != "auto" else pick_device()
        if dtype == "auto":
            # bf16 on MPS moved letter log-probs by up to 0.57 nats between two equivalent
            # forward passes (cached vs uncached); float32 agreed to 1e-4. Keep bf16 for CUDA.
            dtype = "bfloat16" if self.device == "cuda" else "float32"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype),
                                                     attn_implementation=attn_implementation(self.device))
        if adapter:   # LoRA weights from highway.cscl, merged for plain inference
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.letter_ids = []
        for letter in LETTERS:
            ids = self.tok.encode(" " + letter, add_special_tokens=False)
            assert len(ids) == 1, f"' {letter}' is not a single token for {model_name}"
            self.letter_ids.append(ids[0])
        self._prefix_ids: list[int] = []
        self._cache = None

    # ---------- prompt rendering ----------
    def render(self, messages: list[dict], assistant_prefill: str = "") -> str:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            **self.chat_template_kwargs)
        return text + assistant_prefill

    def split_ids(self, full_text: str, suffix_start: int) -> tuple[list[int], list[int]]:
        """Tokenize prefix and suffix separately so the prefix ids are identical across questions."""
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        return enc(full_text[:suffix_start]), enc(full_text[suffix_start:])

    # ---------- cached forward ----------
    @torch.no_grad()
    def _ensure_prefix(self, prefix_ids: list[int]):
        if prefix_ids == self._prefix_ids:
            return
        self._cache = None
        if self.device == "mps":     # hand the old prefix's memory back before building the next one
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()
        # Chunked prefill: attention memory grows with chunk x prefix, not prefix^2, and only
        # the last position's logits are materialized (the vocabulary is ~150k wide).
        for s in range(0, len(prefix_ids), self.prefill_chunk):
            chunk = torch.tensor([prefix_ids[s:s + self.prefill_chunk]], device=self.device)
            out = self.model(chunk, past_key_values=self._cache, use_cache=True, logits_to_keep=1)
            self._cache = out.past_key_values
        self._prefix_ids = prefix_ids

    def _reset_cache(self):
        # Drop everything past the prefix. Use the negative form (number of tokens to remove):
        # transformers 5.4 also accepted a positive target length, but 5.27+ rejects it.
        if self._cache is not None:
            extra = self._cache.get_seq_length() - len(self._prefix_ids)
            if extra > 0:
                self._cache.crop(-extra)

    @torch.no_grad()
    def score(self, prefix_ids: list[int], suffix_ids: list[int]) -> dict:
        self._ensure_prefix(prefix_ids)
        try:
            out = self.model(torch.tensor([suffix_ids], device=self.device), past_key_values=self._cache,
                             use_cache=self._cache is not None, logits_to_keep=1)
            logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        finally:
            self._reset_cache()
        letter_logp = logp[self.letter_ids]
        return {
            "pred": int(letter_logp.argmax()),
            "letter_logprobs": [round(x, 4) for x in letter_logp.tolist()],
            "letter_mass": float(letter_logp.exp().sum()),   # how much probability sits on A-D at all
            "n_prompt_tokens": len(prefix_ids) + len(suffix_ids),
        }

    @torch.no_grad()
    def generate(self, prefix_ids: list[int], suffix_ids: list[int], max_new_tokens: int) -> dict:
        self._ensure_prefix(prefix_ids)
        ids = torch.tensor([prefix_ids + suffix_ids], device=self.device)
        try:
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=self._cache,
                                      max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
        finally:
            self._reset_cache()
        new = out[0, ids.shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        return {
            "pred": parse_answer(text),
            "generation": text,
            "n_prompt_tokens": ids.shape[1],
            "n_new_tokens": int(new.shape[0]),
        }
