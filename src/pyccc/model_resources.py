from __future__ import annotations

from pathlib import Path


PACKAGE_MODEL_ROOT = Path(__file__).resolve().parent / "models"
UNIVERSAL_DBFREE_ROLE_MODEL_V0 = PACKAGE_MODEL_ROOT / "universal_esmc300m_lgbm_role_classifiers_v0"
UNIVERSAL_DBFREE_PAIR_MODEL_V0 = PACKAGE_MODEL_ROOT / "universal_esmc300m_lgbm_pair_ranker_v0"
ANIMAL_DBFREE_ROLE_MODEL_V0 = PACKAGE_MODEL_ROOT / "animal_esmc300m_lgbm_role_classifiers_v0"
ANIMAL_DBFREE_PAIR_MODEL_V0 = PACKAGE_MODEL_ROOT / "animal_esmc300m_lgbm_pair_ranker_v0"
ANIMAL_DBFREE_ROLE_MODEL_V1 = PACKAGE_MODEL_ROOT / "animal_esmc300m_localization_v1"
ANIMAL_DBFREE_PAIR_MODEL_V1 = PACKAGE_MODEL_ROOT / "animal_esmc300m_pair_ranker_v1"

# The generic production default is intentionally animal-only and remains
# fail-closed until callers declare species_hint="animal". Historical v0
# artifacts stay addressable through their explicit names above.
ANIMAL_DBFREE_ROLE_MODEL = ANIMAL_DBFREE_ROLE_MODEL_V1
ANIMAL_DBFREE_PAIR_MODEL = ANIMAL_DBFREE_PAIR_MODEL_V1
DEFAULT_DBFREE_ROLE_MODEL = ANIMAL_DBFREE_ROLE_MODEL_V1
DEFAULT_DBFREE_PAIR_MODEL = ANIMAL_DBFREE_PAIR_MODEL_V1


def resolve_dbfree_model_path(model: str | Path, *, expected_file: str | None = None) -> Path:
    """Resolve an existing explicit path or an unambiguous bundled-model alias.

    Bare model directory names and ``builtin:<name>`` are aliases. A missing
    path that contains a parent directory is returned unchanged so callers can
    report the real missing input instead of silently substituting a bundled
    artifact with the same basename.
    """

    model_text = str(model)
    alias = model_text.removeprefix("builtin:") if model_text.startswith("builtin:") else None
    path = Path(alias if alias is not None else model_text)
    if _model_path_exists(path, expected_file=expected_file):
        return path
    if alias is None and path.parent != Path("."):
        return path
    bundled = {
        UNIVERSAL_DBFREE_ROLE_MODEL_V0.name: UNIVERSAL_DBFREE_ROLE_MODEL_V0,
        UNIVERSAL_DBFREE_PAIR_MODEL_V0.name: UNIVERSAL_DBFREE_PAIR_MODEL_V0,
        ANIMAL_DBFREE_ROLE_MODEL_V0.name: ANIMAL_DBFREE_ROLE_MODEL_V0,
        ANIMAL_DBFREE_PAIR_MODEL_V0.name: ANIMAL_DBFREE_PAIR_MODEL_V0,
        ANIMAL_DBFREE_ROLE_MODEL_V1.name: ANIMAL_DBFREE_ROLE_MODEL_V1,
        ANIMAL_DBFREE_PAIR_MODEL_V1.name: ANIMAL_DBFREE_PAIR_MODEL_V1,
    }.get(path.name)
    if bundled is not None and _model_path_exists(bundled, expected_file=expected_file):
        return bundled
    return path


def _model_path_exists(path: Path, *, expected_file: str | None) -> bool:
    if expected_file is None:
        return path.exists()
    return (path / expected_file).exists()
