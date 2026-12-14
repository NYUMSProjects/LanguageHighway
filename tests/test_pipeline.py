"""Checks for the parts a silent bug would corrupt: the split, the mixer, the prompt cache.

Run: python -m pytest tests -q        (the cache test loads Qwen3-0.6B; skip it with -k "not cached")
"""

import pytest

from highway.config import load_config
from highway.data import load_belebele, sample_demos, split_items
from highway.mixing import build_units, mix_item, switched_units

CFG = load_config("configs/urd_hin.yaml")
LANGS = [CFG["target"], CFG["bridge"], CFG["english"]]


@pytest.fixture(scope="module")
def split():
    return split_items(load_belebele(LANGS), **CFG["split"])


def test_split_is_disjoint_and_fixed(split):
    parts = [{it.passage_id for it in p} for p in (split.pool, split.train, split.test)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert len(split.pool) + len(split.train) + len(split.test) == 900
    again = split_items(load_belebele(LANGS), **CFG["split"])
    assert [it.idx for it in again.test] == [it.idx for it in split.test]


def test_demos_come_from_pool_with_distinct_passages(split):
    pool_ids = {it.idx for it in split.pool}
    for seed in range(5):
        demos = sample_demos(split.pool, 5, seed)
        assert all(d.idx in pool_ids for d in demos)
        assert len({d.passage_id for d in demos}) == 5


def test_mix_endpoints(split):
    it = split.test[0]
    t, e = CFG["target"], CFG["english"]
    assert mix_item(it, t, e, 0, seed=1, chunk_words=6) == it.text[t]
    assert mix_item(it, t, e, 1, seed=1, chunk_words=6) == it.text[e]


def test_mix_is_nested_across_ratios(split):
    t, b = CFG["target"], CFG["bridge"]
    for it in split.test[:20]:
        n = len(build_units(it.text[t], it.text[b], 6))
        sets = [switched_units(it, t, b, r, 7, n) for r in (0.25, 0.5, 0.75)]
        assert sets[0] <= sets[1] <= sets[2]


def test_bengali_bridge_differs_from_hindi_only_in_the_bridge(split):
    """urd_ben must share urd_hin's settings, split, demos and every non-bridge prompt.

    ben_Latn rows are in a different order from urd/hin/eng in Belebele, so this also
    checks that the loader matches rows by question, not by position."""
    import yaml
    from highway.csicl import build_messages

    shared = [{k: v for k, v in yaml.safe_load(open(f"configs/{n}.yaml")).items() if k not in ("run_name", "bridge")}
              for n in ("urd_hin", "urd_ben")]
    assert shared[0] == shared[1]
    ben = load_config("configs/urd_ben.yaml")
    bsplit = split_items(load_belebele([ben["target"], ben["bridge"], ben["english"]]), **ben["split"])
    for part in ("pool", "train", "test"):
        assert [it.idx for it in getattr(bsplit, part)] == [it.idx for it in getattr(split, part)]
    t = CFG["target"]
    assert all(a.text[t] == b.text[t] for a, b in zip(split.test, bsplit.test))
    for cname, cond in CFG["csicl"]["conditions"].items():
        demos_h, demos_b = sample_demos(split.pool, 5, 42), sample_demos(bsplit.pool, 5, 42)
        assert [d.idx for d in demos_h] == [d.idx for d in demos_b]
        same = (build_messages(CFG, cond, demos_h, split.test[0], 42)
                == build_messages(ben, ben["csicl"]["conditions"][cname], demos_b, bsplit.test[0], 42))
        assert same == (cname != "csicl_bridge"), cname


def test_cached_prefix_matches_full_forward(split):
    torch = pytest.importorskip("torch")
    from highway.backends import HFBackend
    from highway.csicl import ANSWER_PREFILL, build_messages

    be = HFBackend("Qwen/Qwen3-0.6B", dtype="float32", chat_template_kwargs={"enable_thinking": False},
                   prefill_chunk=256)
    cond = CFG["csicl"]["conditions"]["csicl_bridge"]
    demos = sample_demos(split.pool, 1, 42)
    for it in split.test[:3]:   # several questions in a row: the cache must be cropped back each time
        msgs = build_messages(CFG, cond, demos, it, 42)
        text = be.render(msgs, ANSWER_PREFILL)
        pre, suf = be.split_ids(text, text.rfind(msgs[-1]["content"]))
        cached = be.score(pre, suf)["letter_logprobs"]
        with torch.no_grad():
            logits = be.model(torch.tensor([pre + suf], device=be.device)).logits[0, -1].float()
        full = torch.log_softmax(logits, -1)[be.letter_ids].tolist()
        assert max(abs(x - y) for x, y in zip(cached, full)) < 1e-3, (cached, full)


def test_all_configs_differ_from_hindi_only_in_languages():
    """Every config must share urd_hin's split, seeds, model and settings, so runs across
    targets and bridges are scored on the same questions with the same demonstrations."""
    import glob
    from pathlib import Path

    import yaml

    langs = ("run_name", "target", "bridge")
    base = {k: v for k, v in yaml.safe_load(open("configs/urd_hin.yaml")).items() if k not in langs}
    for path in sorted(glob.glob("configs/*.yaml")):
        cfg = yaml.safe_load(open(path))
        assert cfg["run_name"] == Path(path).stem, path
        assert {k: v for k, v in cfg.items() if k not in langs} == base, path


def test_romanizers_casual_spellings():
    """Spot checks of the rule-based romanizers behind tam_Latn and mal_Latn."""
    from highway.romanize import romanize_malayalam, romanize_tamil

    tamil = {"தமிழ்": "thamizh", "நான்": "naan", "எங்கள்": "engal", "வேண்டும்": "vendum",
             "அன்பு": "anbu", "பேச்சு": "pechu", "காற்று": "kaatru", "பத்து": "patthu"}
    malayalam = {"മലയാളം": "malayaalam", "ആണ്": "aanu", "എന്റെ": "ente", "കുട്ടി": "kutti",
                 "നിങ്ങൾ": "ningal", "വെള്ളം": "vellam", "ചന്ദ്രൻ": "chandran", "പാമ്പ്": "paampu"}
    for word, want in tamil.items():
        assert romanize_tamil(word) == want, (word, romanize_tamil(word))
    for word, want in malayalam.items():
        assert romanize_malayalam(word) == want, (word, romanize_malayalam(word))
    mixed = "Belebele 2024: மலர், മലർ."
    assert romanize_tamil(mixed).startswith("Belebele 2024: malar")   # Latin text and digits pass through
