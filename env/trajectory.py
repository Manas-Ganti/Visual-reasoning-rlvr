"""Parsing and accumulation of the evidence-ledger trajectory.

The agent speaks only in text. Every turn it emits one labelled block (see
``env/prompts.FORMAT_SPEC``) carrying, at most:

    OBSERVATION  what the last reveal (or the overview) shows
    FINDING      ARTIFACT | CLEAN | NOT THERE for the cell just revealed
    HYPOTHESIS   a testable prediction about the cell it will inspect next
    CASE         final turn only: the findings laid out and weighed
    P(fake)      final turn only: the judgement on that case
    ACTION       INSPECT <n>  |  VERDICT <AI|REAL> confidence=<c>

``parse_turn`` turns one completion into a :class:`TurnEntry`; :class:`Trajectory`
accumulates the episode. The reward (``env/reward.py``) reads *only* the
structured fields extracted here — never the free prose — which is what keeps the
reward mechanically verifiable and free of any LLM judge.

Parsing is deliberately tolerant (case-insensitive labels, optional colons,
``INSPECT(5)`` / ``VERDICT: AI`` variants) so a slightly malformed but usable
completion is scored on its content rather than thrown away.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

# Canonical action / label / reconciliation tokens.
INSPECT = "inspect"
VERDICT = "verdict"
INVALID = "invalid"

AI = "AI"
REAL = "REAL"

ARTIFACT = "artifact"
CLEAN = "clean"
NOT_THERE = "not_there"

# --------------------------------------------------------------------------- #
# Field regexes. Each label captures lazily up to the next known label or EOS.
# FINDING and CASE are ordinary words, so they only count at the start of a line
# and with a colon.
# --------------------------------------------------------------------------- #
_BOUNDARY = (
    r"\n\s*(?:(?:OBSERVATION|HYPOTHESIS|ACTION)\b|(?:FINDING|CASE)\s*:|P\s*\(\s*fake)"
)


def _field(label: str) -> re.Pattern:
    return re.compile(
        rf"(?:{label})\s*:?\s*(.*?)(?={_BOUNDARY}|\Z)",
        re.IGNORECASE | re.DOTALL,
    )


_RE_OBSERVATION = _field("OBSERVATION")
_RE_HYPOTHESIS = _field("HYPOTHESIS")
_RE_CASE = re.compile(
    r"^\s*CASE\s*:\s*(.*?)(?=\n\s*(?:P\s*\(\s*fake|ACTION\b)|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_RE_FINDING = re.compile(
    r"^\s*FINDING\s*:\s*(NOT[\s_-]*THERE|ARTIFACT|CLEAN)\b", re.IGNORECASE | re.MULTILINE
)

# [\s]* spans the newline in "ACTION:\\nINSPECT 6" — after strip_emphasis the
# asterisks are gone, but the line break the model puts after the label is not.
_RE_ACTION_LINE = re.compile(r"ACTION\s*:?\s*(.+)", re.IGNORECASE)
_RE_INSPECT = re.compile(r"\bINSPECT\b\s*\(?\s*(\d{1,2})\s*\)?", re.IGNORECASE)
_RE_VERDICT = re.compile(r"\bVERDICT\b\s*:?\s*\(?\s*([A-Za-z]+)", re.IGNORECASE)
# P(fake) probability, and a standalone confidence=... value.
_RE_PFAKE = re.compile(r"P\s*\(?\s*fake\s*\)?\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", re.IGNORECASE)
# A completion that opens with the verdict word alone on its first line (direct mode).
_RE_LEADING_VERDICT = re.compile(r"\s*([A-Za-z]+)\s*(?:\n|$)")
_RE_CONFIDENCE = re.compile(r"conf(?:idence)?\s*[:=]?\s*([01](?:\.\d+)?|\.\d+)", re.IGNORECASE)


def _clean(text: Optional[str]) -> str:
    return (text or "").strip()


def _search(pat: re.Pattern, text: str) -> str:
    m = pat.search(text)
    return _clean(m.group(1)) if m else ""


def parse_finding(text: str) -> Optional[str]:
    """The FINDING tag, or None when the turn carries no recognised one."""
    m = _RE_FINDING.search(text)
    if not m:
        return None
    tag = m.group(1).lower()
    return NOT_THERE if tag.startswith("not") else tag


def parse_pfake(text: str) -> Optional[float]:
    """The last explicit ``P(fake)=..`` in the turn, clamped to [0, 1]."""
    found = _RE_PFAKE.findall(text)
    return max(0.0, min(1.0, float(found[-1]))) if found else None


def normalize_verdict(token: str) -> Optional[str]:
    t = token.strip().lower()
    if t in {"ai", "fake", "synthetic", "generated", "artificial", "gan"}:
        return AI
    if t in {"real", "authentic", "genuine", "photo", "photograph", "camera"}:
        return REAL
    return None


def label_to_verdict(label: int) -> str:
    """Manifest label (0=Real, 1=AI) -> canonical verdict string."""
    return AI if int(label) == 1 else REAL


@dataclass
class TurnEntry:
    """One parsed assistant turn."""

    action_type: str = INVALID            # inspect | verdict | invalid
    cell: Optional[int] = None            # set for inspect (1..grid^2, unclamped here)
    verdict: Optional[str] = None         # AI | REAL, set for verdict
    confidence: Optional[float] = None    # set for verdict
    p_fake: Optional[float] = None        # belongs to the final turn only
    finding: Optional[str] = None         # artifact | clean | not_there
    observation: str = ""
    case: str = ""
    hypothesis: str = ""
    raw: str = ""

    @property
    def is_terminal(self) -> bool:
        return self.action_type == VERDICT


# Models label fields with markdown emphasis — "**ACTION:**" on one line and the
# value on the next — far more often than the format spec's plain "ACTION: ...".
# Every label regex here anchors on "LABEL:" followed by whitespace, so emphasis
# breaks all of them at once: field boundaries stop matching, and the action line
# captures "**" instead of "INSPECT 6". The turn then scores INVALID despite being
# perfectly well reasoned.
#
# Strip the emphasis markers before parsing. Safe by construction: the reward
# reads only structured fields (numeric P(fake), reconciliation direction,
# verdict, confidence), never prose, so removing ** and __ cannot change a score
# except by letting a field be found at all.
_RE_EMPHASIS = re.compile(r"\*\*|__")


def strip_emphasis(text: str) -> str:
    return _RE_EMPHASIS.sub("", text or "")


def parse_turn(text: str) -> TurnEntry:
    """Parse one completion into a :class:`TurnEntry`.

    Only the *last* ACTION line is honored, so a model that narrates a plan
    ("I will INSPECT then VERDICT") before committing is not misread.
    """
    raw_text = text
    text = strip_emphasis(text)

    entry = TurnEntry(
        raw=raw_text,
        observation=_search(_RE_OBSERVATION, text),
        case=_search(_RE_CASE, text),
        hypothesis=_search(_RE_HYPOTHESIS, text),
        finding=parse_finding(text),
        p_fake=parse_pfake(text),
    )

    # Direct mode: the completion opens with the verdict word itself ("AI\nP(fake)=
    # 0.83\nREASON: ..."). Checked FIRST: a ledger turn opens with OBSERVATION,
    # never a lone AI/REAL line, so this cannot change how any ledger turn parses, and
    # a REASON that says "the verdict is AI" cannot override the word the answer led with.
    lead_m = _RE_LEADING_VERDICT.match(text)
    if lead_m:
        verdict = normalize_verdict(lead_m.group(1))
        if verdict:
            entry.action_type = VERDICT
            entry.verdict = verdict
            # Direct mode states no separate confidence; the verdict's own
            # confidence is the probability it puts on the side it chose.
            if entry.p_fake is not None:
                entry.confidence = entry.p_fake if verdict == AI else 1.0 - entry.p_fake
            return entry

    action_lines = _RE_ACTION_LINE.findall(text)
    candidate = action_lines[-1] if action_lines else text

    verdict_m = _RE_VERDICT.search(candidate)
    if verdict_m:
        verdict = normalize_verdict(verdict_m.group(1))
        if verdict:
            entry.action_type = VERDICT
            entry.verdict = verdict
            conf_m = _RE_CONFIDENCE.search(candidate) or _RE_CONFIDENCE.search(text)
            if conf_m:
                try:
                    entry.confidence = max(0.0, min(1.0, float(conf_m.group(1))))
                except ValueError:
                    entry.confidence = None
            return entry
        return entry  # INVALID: unrecognized verdict token

    inspect_m = _RE_INSPECT.search(candidate)
    if inspect_m:
        entry.action_type = INSPECT
        entry.cell = int(inspect_m.group(1))
        return entry

    return entry  # INVALID


@dataclass
class Trajectory:
    """Ordered accumulation of an episode's turns plus derived signals the reward
    consumes."""

    entries: list[TurnEntry] = field(default_factory=list)

    def add(self, entry: TurnEntry) -> None:
        self.entries.append(entry)

    # -- derived views used by env/reward.py -------------------------------- #
    @property
    def final(self) -> Optional[TurnEntry]:
        return self.entries[-1] if self.entries else None

    @property
    def answered(self) -> bool:
        return bool(self.final and self.final.is_terminal)

    @property
    def final_verdict(self) -> Optional[str]:
        return self.final.verdict if self.answered else None

    @property
    def final_confidence(self) -> Optional[float]:
        return self.final.confidence if self.answered else None

    def final_belief(self) -> Optional[float]:
        """P(fake) from the verdict turn. A number written earlier never counts."""
        return self.final.p_fake if self.answered else None

    def findings(self) -> list[str]:
        """Recognised FINDING tags in turn order."""
        return [e.finding for e in self.entries if e.finding]

    def early_belief_turns(self) -> int:
        """Inspection turns that wrote a P(fake) despite the format forbidding it."""
        return sum(e.p_fake is not None for e in self.entries if not e.is_terminal)

    def num_inspects(self) -> int:
        return sum(e.action_type == INSPECT for e in self.entries)
