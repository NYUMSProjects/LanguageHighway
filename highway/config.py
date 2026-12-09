"""YAML config loading. Ramp steps may name languages by role: target, bridge, english."""

from __future__ import annotations

import copy

import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return resolve_roles(cfg)


def resolve_roles(cfg: dict) -> dict:
    """Replace role names (target/bridge/english) in ramp and curriculum steps with language codes."""
    cfg = copy.deepcopy(cfg)
    roles = {"target": cfg["target"], "bridge": cfg["bridge"], "english": cfg["english"]}
    sub = lambda x: roles.get(x, x)
    for cond in cfg.get("csicl", {}).get("conditions", {}).values():
        cond["steps"] = [[sub(a), sub(b), float(r)] for a, b, r in cond.get("steps", [])]
    for arm in cfg.get("cscl", {}).get("arms", {}).values():
        for phase in arm["phases"]:
            phase["pairs"] = [[sub(a), sub(b)] for a, b in phase.get("pairs", [])]
            phase["mono"] = [sub(x) for x in phase.get("mono", [])]
    return cfg


def fill(text: str, cfg: dict) -> str:
    """Fill {target}/{bridge}/{english} in an instruction with display names."""
    from .data import lang_name

    return text.format(target=lang_name(cfg["target"]), bridge=lang_name(cfg["bridge"]),
                       english=lang_name(cfg["english"]))
