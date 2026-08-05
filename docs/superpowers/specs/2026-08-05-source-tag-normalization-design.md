# Patch-Closure Source-Tag Normalization Design

## Scope

Fix the production boundary between `CompetitionArcadeServer` private source
tags and patch-closure result rows. The change is limited to frozen source
identity, generated result emission, completed-result provenance validation,
the local dry run, tests, canonical pair regeneration, and the integration
report. It does not execute Kaggle or add deferred runtime/status harnesses.

## Frozen identity and normalization

The reviewed competition dataset contains 25 immutable versioned game IDs in
the exact form `<four-character-base>-<eight-lowercase-hex>`. Configuration
freezes both the sorted base IDs and exact versioned IDs, plus base-to-version
and deterministic 28-clone maps.

`normalize_versioned_source_game_id(value)` accepts only a string matching the
strict pattern, requires the base ID to be official, and requires the complete
versioned ID to equal the frozen dataset identity for that base. It returns the
four-character base ID. Malformed, unknown, or unreviewed versions raise a
`ValueError`.

`normalized_clone_source_maps(environments)` requires exactly one
`taaf_source_game:` private tag per clone, normalizes every versioned value,
and requires both the normalized and preserved 28-clone maps to equal the
frozen contracts. It returns `(base_map, versioned_map)`.

## Generated and classified evidence

The builder embeds the exact shared normalizer and map helper source in each
generated run cell. The production mapping statement calls that helper on the
server's cloned environments. Result rows write the normalized four-character
ID to `source_game` and the original reviewed version to
`source_game_versioned`; the envelope also writes `source_game_versions` as
the complete clone-to-version map.

For completed results, the classifier validates the top-level version map,
every row's versioned ID, its normalized relationship to `source_game`, the
exact frozen 28-clone order, and cross-arm equality. Infrastructure failures
remain exempt from complete row provenance under the existing phased contract.
The local dry run emits the same complete evidence.

## Test and release flow

The production-emitter regression builds a notebook, executes the generated
normalization definitions and actual mapping assignment against fake clone
environments populated with all real metadata IDs, and asserts the exact base
and preserved maps. Separate cases reject malformed, unknown, wrong-version,
missing, and duplicate tags. Classifier regressions reject decorative or
mismatched preserved provenance. After focused and combined suites pass, the
hashed implementation is committed, a fresh pair is prepared and committed
separately, and default and pinned verifiers must report zero tracked drift.
