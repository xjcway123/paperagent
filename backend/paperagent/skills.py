"""Trusted procedures selected by workflow stage, never by document text."""
from pathlib import Path
from functools import lru_cache

SKILLS={'plan':'规划补充检索','screen':'筛选证据','coverage':'判定覆盖度'}

@lru_cache(maxsize=len(SKILLS))
def load(name):
    if name not in SKILLS:
        raise ValueError('Unknown procedure')
    return (Path(__file__).parent/'skills'/name/'SKILL.md').read_text(encoding='utf8').strip()

