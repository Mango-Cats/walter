"""
Settings for phonetic tools, pronunciation models, and speech similarity binaries.

This module configures paths to external helper tools:
    - phoc: Fast phonetic similarity scoring tool.
    - tbb-cli: Filipino loanword adaptation tool.
    - Phonetisaurus: Filipino grapheme-to-phoneme pronunciation model.
"""

from pathlib import Path

PHOC_BIN: Path = Path("bin/phoc")
PHOC_CONFIG_DIR: Path = Path("bin/pho_conf")

PHONETIC_ALGORITHMS: frozenset[str] = frozenset({"aline"})

PHONETIC_CONFIG_LANGS: dict[str, tuple[str, ...]] = {
    "aline_kondrak": ("eng", "fil_r", "fil_na"),
    "aline_cangu": ("fil_na",),
}

_SALTS_AND_HYDRATES: frozenset[str] = frozenset(
    {
        "acetate", "bromide", "carbonate", "chloride", "citrate", "dihydrate",
        "dihydrochloride", "dipropionate", "fumarate", "gluconate", "hcl",
        "hydrobromide", "hydrochloride", "hydroxide", "maleate", "monohydrate",
        "mononitrate", "phosphate", "potassium", "propionate", "sodium",
        "succinate", "sulfate", "sulphate", "trihydrate", "valerate", "besilate",
    }
)  # fmt: skip
_FORMS_AND_ROUTES: frozenset[str] = frozenset(
    {
        "adsorbed", "cap", "capsule", "capsules", "cream", "drops", "er", "eye",
        "formulation", "gel", "iv", "mg", "mr", "odt", "ointment", "reformulated",
        "solution", "sr", "suspension", "syrup", "tab", "tablet", "tablets",
        "topical", "xr",
    }
)  # fmt: skip
_QUALIFIERS_AND_CONNECTORS: frozenset[str] = frozenset(
    {"advance", "and", "ds", "for", "forte", "kids", "od", "plus", "with"}
)
_BRAND_PREFIXES: frozenset[str] = frozenset(
    {
        "bio", "co", "dr", "fin", "go", "md", "mega", "neo", "neuro", "new", "one",
        "rapid", "st", "tri",
    }
)  # fmt: skip
_SHARED_INGREDIENT_WORDS: frozenset[str] = frozenset(
    {
        "calcium", "human", "insulin", "iron", "magnesium", "multivitamins",
        "potassium", "purified", "sodium", "tetanus", "vitamin", "zinc",
    }
)  # fmt: skip

CORE_LEADING_EXCLUDED: frozenset[str] = _FORMS_AND_ROUTES | _QUALIFIERS_AND_CONNECTORS
CORE_NAME_STOPWORDS: frozenset[str] = _SALTS_AND_HYDRATES | CORE_LEADING_EXCLUDED
CORE_LEADING_WORDS: frozenset[str] = _BRAND_PREFIXES | _SHARED_INGREDIENT_WORDS

CORE_ORTHOGRAPHIC_CONFIGS: tuple[str, ...] = (
    "bisim",
    "editex",
    "lcsubstring",
    "lcsuf",
    "levenshtein",
    "levenshtein_consonant",
    "prefix",
    "visual_weighted",
)
CORE_PHONETIC_CONFIGS: tuple[str, ...] = ("aline_kondrak", "aline_cangu")
CORE_COLUMN_PREFIX: str = "core_"

TBB_BIN: Path = Path("bin/tbb-cli")

IPA_BATCH_SIZE: int = 256

FIL_G2P_BIN: str | None = None
FIL_G2P_MODEL: Path = Path("bin/cwik_model.fst")
FIL_G2P_BATCH_SIZE: int = 2048
