"""Frozen environment mappings for the patch-closure A/B gate."""

HYPOTHESIS = "patch-closure-2026-08-04"
ARM_HYPOTHESIS: dict[str, str] = {
    "base": "byte-reconstructed-v7-control",
    "candidate": "animation-grinder-heartbeat-600-candidate",
}

BASE_ENV: dict[str, str] = {
    "TAAF_WATCHDOG": "1",
    "TAAF_WATCHDOG_STALL_S": "900",
    "TAAF_HUD_MASK": "1",
    "TAAF_WIN_REPLAY": "1",
    "TAAF_ANTIFREEZE": "1",
    "TAAF_ANIMATION": "0",
    "TAAF_GRAPH": "0",
    "TAAF_GRAPH_GRIND_AGE_ACTIONS": "120",
    "TAAF_GRAPH_GRIND_AGE_TURNS": "10",
    "TAAF_GRAPH_GRIND_MAX_PER_LEVEL": "2",
    "TAAF_COMPACT": "0",
    "TAAF_PLAYBOOK": "0",
    "TAAF_GRID_BURNER": "0",
}

CANDIDATE_ENV: dict[str, str] = {
    **BASE_ENV,
    "TAAF_WATCHDOG_STALL_S": "600",
    "TAAF_ANIMATION": "1",
    "TAAF_GRAPH": "1",
}

ARM_ENV: dict[str, dict[str, str]] = {
    "base": BASE_ENV,
    "candidate": CANDIDATE_ENV,
}

OFFICIAL_SOURCE_IDS: tuple[str, ...] = (
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59", "lf52",
    "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26", "sc25", "sk48",
    "sp80", "su15", "tn36", "tr87", "tu93", "vc33", "wa30",
)
EXPECTED_CLONE_IDS: tuple[str, ...] = tuple(f"k{index:03d}" for index in range(28))
EXPECTED_CLONE_SOURCE_MAP: dict[str, str] = dict(
    zip(
        EXPECTED_CLONE_IDS,
        OFFICIAL_SOURCE_IDS + OFFICIAL_SOURCE_IDS[:3],
        strict=True,
    )
)
