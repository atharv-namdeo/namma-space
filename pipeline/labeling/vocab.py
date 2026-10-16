"""Vocabulary file parsing + synonym groups for multi-view merging."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VOCAB = Path(__file__).with_name("vocab_indoor.txt")

# Labels in the same group may be merged into one object across views
# (OWL often calls the same thing "table" in one frame and "desk" in the next).
SYNONYMS: list[set[str]] = [
    {"table", "desk"},
    {"monitor", "tv", "computer"},
    {"backpack", "bag", "suitcase"},
    {"ceiling light", "tube light", "lamp"},
    {"shelf", "cabinet", "locker", "drawer unit"},
    {"chair", "stool"},
    {"painting", "notice board", "sign", "whiteboard", "blackboard", "projector screen"},
    {"sink", "tap"},
    {"switchboard", "power strip"},
    {"box", "toolbox"},
    {"wall fan", "ceiling fan"},
]


@dataclass
class VocabClass:
    label: str
    category: str
    interact: str
    prompts: list[str] = field(default_factory=list)
    threshold: float | None = None

    @property
    def ignore(self) -> bool:
        return self.interact == "ignore"


def parse_vocab(text: str) -> list[VocabClass]:
    out: list[VocabClass] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        label = parts[0]
        category = parts[1] if len(parts) > 1 and parts[1] else "object"
        interact = parts[2] if len(parts) > 2 and parts[2] else "info"
        if interact not in ("toggle", "grab", "info", "ignore"):
            raise ValueError(f"bad interact type {interact!r} for {label!r}")
        prompts = [p.strip() for p in parts[3].split(";") if p.strip()] if len(parts) > 3 else []
        if not prompts:
            prompts = [f"a {label}"]
        thr = float(parts[4]) if len(parts) > 4 and parts[4] else None
        out.append(VocabClass(label, category, interact, prompts, thr))
    labels = [c.label for c in out]
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate labels in vocab")
    return out


def load_vocab(path: str | Path | None = None) -> list[VocabClass]:
    return parse_vocab(Path(path or DEFAULT_VOCAB).read_text(encoding="utf-8"))


def synonym_key(label: str) -> str:
    """Canonical merge key: the alphabetically first member of the label's group."""
    for g in SYNONYMS:
        if label in g:
            return sorted(g)[0]
    return label


def same_group(a: str, b: str) -> bool:
    return synonym_key(a) == synonym_key(b)
