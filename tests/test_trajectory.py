"""Edge-case tests for the evidence-ledger trajectory parser."""

from env.trajectory import (
    AI,
    ARTIFACT,
    CLEAN,
    INSPECT,
    INVALID,
    NOT_THERE,
    REAL,
    VERDICT,
    Trajectory,
    normalize_verdict,
    parse_turn,
)

FINAL = (
    "OBSERVATION: The window frames line up.\n"
    "FINDING: CLEAN\n"
    "CASE:\n"
    "cell 6: ARTIFACT - the lettering is garbled, strong evidence.\n"
    "cell 8: CLEAN - frames are straight, weak evidence.\n"
    "In this case one clear artifact outweighs a clean cell.\n"
    "P(fake)=0.9\n"
    "ACTION: VERDICT AI confidence=0.85"
)


# --------------------------------------------------------------------------- #
# Field parsing
# --------------------------------------------------------------------------- #
def test_first_turn_has_no_finding_or_belief():
    e = parse_turn(
        "OBSERVATION: A blurry face, roughly centered.\n"
        "HYPOTHESIS: If AI, the left iris in cell 6 will be misshapen.\n"
        "ACTION: INSPECT 6"
    )
    assert e.action_type == INSPECT and e.cell == 6
    assert e.finding is None and e.p_fake is None and e.case == ""
    assert "iris" in e.hypothesis
    assert e.observation == "A blurry face, roughly centered."


def test_later_inspection_turn():
    e = parse_turn(
        "OBSERVATION: A warped iris edge.\n"
        "FINDING: ARTIFACT\n"
        "HYPOTHESIS: If AI, the earring in cell 8 will be asymmetric.\n"
        "ACTION: INSPECT 8"
    )
    assert e.finding == ARTIFACT
    assert e.observation == "A warped iris edge."
    assert e.p_fake is None


def test_final_turn_case_belief_and_verdict():
    e = parse_turn(FINAL)
    assert e.action_type == VERDICT and e.verdict == AI
    assert e.confidence == 0.85 and e.p_fake == 0.9
    assert e.finding == CLEAN
    assert "cell 6" in e.case and "outweighs" in e.case
    assert "P(fake)" not in e.case


def test_finding_variants():
    assert parse_turn("FINDING: not there\nACTION: INSPECT 1").finding == NOT_THERE
    assert parse_turn("FINDING: NOT_THERE\nACTION: INSPECT 1").finding == NOT_THERE
    assert parse_turn("**FINDING:** Clean\nACTION: INSPECT 1").finding == CLEAN
    assert parse_turn("**FINDING:**\nARTIFACT\nACTION: INSPECT 1").finding == ARTIFACT


def test_unrecognized_finding_is_none():
    # "no artifact" must not be read as ARTIFACT.
    assert parse_turn("FINDING: no artifact\nACTION: INSPECT 1").finding is None


def test_the_words_case_and_finding_in_prose_are_not_labels():
    e = parse_turn(
        "OBSERVATION: in this case finding the edge is hard\nACTION: INSPECT 2"
    )
    assert e.case == "" and e.finding is None
    assert e.observation == "in this case finding the edge is hard"


def test_tolerant_action_variants():
    assert parse_turn("ACTION: inspect(11)").cell == 11
    assert parse_turn("action inspect 3").cell == 3
    v = parse_turn("ACTION: VERDICT: REAL confidence 0.4")
    assert v.verdict == REAL and v.confidence == 0.4


def test_only_last_action_line_honored():
    e = parse_turn(
        "REASONING: first I will INSPECT then maybe VERDICT.\n"
        "ACTION: INSPECT 2\n"
        "ACTION: VERDICT AI confidence=0.6"
    )
    assert e.action_type == VERDICT and e.verdict == AI


def test_invalid_when_no_action():
    e = parse_turn("OBSERVATION: I am unsure what to do.")
    assert e.action_type == INVALID
    assert e.cell is None and e.verdict is None


def test_unrecognized_verdict_token_is_invalid():
    assert parse_turn("ACTION: VERDICT maybe confidence=0.5").action_type == INVALID


def test_confidence_defaults_to_none_when_absent():
    assert parse_turn("ACTION: VERDICT REAL").confidence is None


# --------------------------------------------------------------------------- #
# P(fake) extraction
# --------------------------------------------------------------------------- #
def test_pfake_variants():
    assert parse_turn("P(fake)=0.3\nACTION: VERDICT REAL").p_fake == 0.3
    assert parse_turn("P(fake): .8\nACTION: VERDICT AI").p_fake == 0.8
    assert parse_turn("P(fake)=1.0\nACTION: VERDICT AI").p_fake == 1.0


def test_pfake_takes_the_last_number_and_ignores_bare_ones():
    assert parse_turn("CASE: P(fake)=0.2 at first\nP(fake)=0.7\nACTION: VERDICT AI").p_fake == 0.7
    assert parse_turn("CASE: around 0.6 fake\nACTION: VERDICT AI").p_fake is None


def test_normalize_verdict():
    assert normalize_verdict("fake") == AI
    assert normalize_verdict("Genuine") == REAL
    assert normalize_verdict("banana") is None


# --------------------------------------------------------------------------- #
# Trajectory accumulation
# --------------------------------------------------------------------------- #
def _traj(*texts) -> Trajectory:
    t = Trajectory()
    for x in texts:
        t.add(parse_turn(x))
    return t


def test_trajectory_derived_views():
    t = _traj(
        "OBSERVATION: x\nHYPOTHESIS: h\nACTION: INSPECT 6",
        "OBSERVATION: y\nFINDING: ARTIFACT\nHYPOTHESIS: h\nACTION: INSPECT 8",
        FINAL,
    )
    assert t.num_inspects() == 2
    assert t.final_verdict == AI and t.final_confidence == 0.85
    assert t.final_belief() == 0.9
    assert t.findings() == [ARTIFACT, CLEAN]
    assert t.early_belief_turns() == 0


def test_only_the_verdict_turn_sets_the_belief():
    early = "FINDING: CLEAN\nP(fake)=0.2\nACTION: INSPECT 3"
    t = _traj(early, "ACTION: VERDICT AI confidence=0.6")
    assert t.final_belief() is None
    assert t.early_belief_turns() == 1
    assert _traj(early).final_belief() is None


def test_unanswered_trajectory():
    t = _traj("OBSERVATION: x\nACTION: INSPECT 5")
    assert t.answered is False
    assert t.final_verdict is None


# --------------------------------------------------------------------------- #
# Markdown emphasis around labels
# --------------------------------------------------------------------------- #
# The SFT-trained policy writes "**ACTION:**" with the value on the next line far
# more often than the spec's plain "ACTION: ...". Before strip_emphasis every one
# of those turns parsed INVALID — the action line captured "**" — which cost the
# episode its verdict and handed it the -1.00 no-answer penalty despite sound
# reasoning. Regression-guard the shapes actually observed in rollouts.

def test_markdown_action_label_parses():
    e = parse_turn("**ACTION:**\nINSPECT 6\n")
    assert e.action_type == INSPECT
    assert e.cell == 6


def test_markdown_action_same_line_parses():
    e = parse_turn("**ACTION:** INSPECT 6\n")
    assert e.action_type == INSPECT and e.cell == 6


def test_markdown_verdict_keeps_confidence():
    e = parse_turn("**ACTION:**\nVERDICT AI confidence=0.8\n")
    assert e.action_type == VERDICT
    assert e.verdict == "AI"
    assert abs(e.confidence - 0.8) < 1e-9


def test_underscore_emphasis_parses():
    e = parse_turn("__ACTION:__ INSPECT 12\n")
    assert e.action_type == INSPECT and e.cell == 12


def test_emphasised_fields_still_yield_belief_and_finding():
    e = parse_turn(
        "**FINDING:** ARTIFACT\n"
        "**P(fake)=**0.75\n"
        "**ACTION:**\nINSPECT 3\n"
    )
    assert abs(e.p_fake - 0.75) < 1e-9
    assert e.finding == ARTIFACT
    assert e.action_type == INSPECT and e.cell == 3


def test_plain_format_unaffected():
    e = parse_turn("ACTION: INSPECT 6\n")
    assert e.action_type == INSPECT and e.cell == 6
