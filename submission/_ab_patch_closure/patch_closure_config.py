"""Frozen environment mappings for the patch-closure A/B gate."""

import re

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
OFFICIAL_VERSIONED_SOURCE_IDS: tuple[str, ...] = (
    "ar25-0c556536",
    "bp35-0a0ad940",
    "cd82-fb555c5d",
    "cn04-2fe56bfb",
    "dc22-fdcac232",
    "ft09-0d8bbf25",
    "g50t-5849a774",
    "ka59-38d34dbb",
    "lf52-271a04aa",
    "lp85-305b61c3",
    "ls20-9607627b",
    "m0r0-492f87ba",
    "r11l-495a7899",
    "re86-8af5384d",
    "s5i5-18d95033",
    "sb26-7fbdac44",
    "sc25-635fd71a",
    "sk48-d8078629",
    "sp80-589a99af",
    "su15-1944f8ab",
    "tn36-ef4dde99",
    "tr87-cd924810",
    "tu93-0768757b",
    "vc33-5430563c",
    "wa30-ee6fef47",
)
OFFICIAL_SOURCE_VERSION_MAP: dict[str, str] = dict(
    zip(OFFICIAL_SOURCE_IDS, OFFICIAL_VERSIONED_SOURCE_IDS, strict=True)
)
EXPECTED_CLONE_IDS: tuple[str, ...] = tuple(f"k{index:03d}" for index in range(28))
EXPECTED_CLONE_SOURCE_MAP: dict[str, str] = dict(
    zip(
        EXPECTED_CLONE_IDS,
        OFFICIAL_SOURCE_IDS + OFFICIAL_SOURCE_IDS[:3],
        strict=True,
    )
)
EXPECTED_CLONE_VERSIONED_SOURCE_MAP: dict[str, str] = {
    clone_id: OFFICIAL_SOURCE_VERSION_MAP[source]
    for clone_id, source in EXPECTED_CLONE_SOURCE_MAP.items()
}


def normalize_versioned_source_game_id(value: object) -> str:
    """Return the frozen four-character source ID for one reviewed full ID."""
    if not isinstance(value, str):
        raise ValueError("versioned source game ID must be a string")
    match = re.fullmatch(r"([a-z0-9]{4})-([0-9a-f]{8})", value)
    if match is None:
        raise ValueError(f"malformed versioned source game ID: {value!r}")
    source = match.group(1)
    reviewed = OFFICIAL_SOURCE_VERSION_MAP.get(source)
    if reviewed is None:
        raise ValueError(f"unknown source game ID: {source!r}")
    if value != reviewed:
        raise ValueError(f"unreviewed versioned source game ID: {value!r}")
    return source


def normalized_clone_source_maps(
    environments: object,
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate clone source tags and return normalized and full provenance maps."""
    normalized: dict[str, str] = {}
    versioned: dict[str, str] = {}
    for environment in environments:
        clone_id = str(getattr(environment, "game_id", ""))
        if clone_id in normalized:
            raise ValueError(f"duplicate clone environment: {clone_id!r}")
        source_tags = [
            str(tag).split(":", 1)[1]
            for tag in (getattr(environment, "private_tags", None) or [])
            if str(tag).startswith("taaf_source_game:")
        ]
        if len(source_tags) != 1:
            raise ValueError(
                f"clone {clone_id!r} requires exactly one taaf_source_game tag"
            )
        full_source = source_tags[0]
        normalized[clone_id] = normalize_versioned_source_game_id(full_source)
        versioned[clone_id] = full_source
    if normalized != EXPECTED_CLONE_SOURCE_MAP:
        raise ValueError(f"clone source map does not match frozen contract: {normalized}")
    if versioned != EXPECTED_CLONE_VERSIONED_SOURCE_MAP:
        raise ValueError(
            f"versioned clone source map does not match frozen contract: {versioned}"
        )
    return normalized, versioned
