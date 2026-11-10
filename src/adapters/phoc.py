"""Phonetic similarity scoring using the bundled `phoc` tool.

What this file does:
1. Takes a CSV of drug pairs and their spoken pronunciations (IPA).
2. Runs the fast `phoc` tool (located in `bin/phoc`) to compare each pair.
3. Calculates similarity scores using multiple phonetic algorithms:
   - Compares English spoken pronunciations.
   - Compares Filipino spoken pronunciations, raw and nativized.
   - Compares raw drug name spellings (edit distance, prefix/suffix match).
4. Appends these similarity scores as new columns and saves the enriched dataset (D_pho.csv).
"""

import csv
import errno
import os
import shutil
import stat
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    COL_LABEL,
    COL_T1,
    COL_T2,
    COL_X1,
    COL_X2,
    CORE_COLUMN_PREFIX,
    CORE_ORTHOGRAPHIC_CONFIGS,
    CORE_PHONETIC_CONFIGS,
    PHOC_BIN,
    PHOC_CONFIG_DIR,
    PHONETIC_ALGORITHMS,
    PHONETIC_CONFIG_LANGS,
    POSITIVE_LABEL,
    RETIRED_COLUMNS,
    TRANSCRIPTION_LANGS,
)
from src.adapters.g2p.eng import transcribe_names as transcribe_english
from src.adapters.g2p.fil import stressed_transcriptions, transcribe_stressed
from src.pipeline.core_name import core_name
from src.pipeline.prosody import (
    FIL_POST_TONIC_ALINE,
    FIL_RHYTHM_SIMILARITY,
    FIL_STRESS_FROM_END_MATCH,
    FIL_STRESSED_SYLLABLE_ALINE,
    PROSODY_ALINE_CONFIG,
    PROSODY_COLUMNS,
    rhythm_similarity,
    stress_of,
    stress_position_match,
)

# Filipino conditions, which ALINE scores with stress marks, and whether each is nativized.
_STRESSED_LANGS: dict[str, bool] = {"fil_r": False, "fil_na": True}
_SEPARATE_SUFFIXES = ("_substitutions", "_indels", "_indel_diff")


def _header(csv_path: Path) -> list[str]:
    """Read the header row of column names from a CSV file.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        List of column name strings.

    """
    with csv_path.open(newline="") as f:
        return next(csv.reader(f), [])


def run_phoc(
    input_csv: Path,
    output_csv: Path,
    config_dir: Path = PHOC_CONFIG_DIR,
) -> list[str]:
    """Run the phoc command-line tool to calculate similarity scores between pairs.

    Args:
        input_csv: Path to input CSV file.
        output_csv: Path to output CSV file with added feature columns.
        config_dir: Directory containing algorithm configuration TOML files.

    Returns:
        List of new column names added by phoc.

    Raises:
        FileNotFoundError: If the phoc binary or configuration folder is missing.
        PermissionError: If the phoc binary cannot be made executable.
        RuntimeError: If phoc execution returns a non-zero exit code.

    """
    if not PHOC_BIN.exists():
        raise FileNotFoundError(
            f"phoc binary not found at {PHOC_BIN}. "
            "It ships in the repo under bin/phoc - check it out or rebuild it."
        )

    if not os.access(PHOC_BIN, os.X_OK):
        try:
            mode = PHOC_BIN.stat().st_mode
            PHOC_BIN.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError as e:
            raise PermissionError(
                f"phoc binary at {PHOC_BIN} is not executable and could not be "
                f"made executable ({e}). Run: chmod +x {PHOC_BIN}"
            ) from e
    if not config_dir.is_dir():
        raise FileNotFoundError(
            f"phoc config dir not found at {config_dir}. "
            "It must contain one .toml per feature column."
        )

    input_cols = _header(input_csv)

    cmd = [
        str(PHOC_BIN),
        "csv",
        "--input",
        str(input_csv),
        "--output",
        str(output_csv),
        "--config-dir",
        str(config_dir),
    ]

    for attempt in range(5):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            break
        except OSError as e:
            if e.errno == errno.ETXTBSY and attempt < 4:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
    if result.returncode != 0:
        raise RuntimeError(
            f"phoc failed (exit {result.returncode}) on {input_csv}:\n"
            f"{result.stderr.strip()}"
        )

    output_cols = _header(output_csv)
    return [c for c in output_cols if c not in input_cols]


def _stem_columns(stem: str, separate: bool) -> list[str]:
    """Determine the output column names for a configuration stem.

    Args:
        stem: Base name of the configuration file.
        separate: Whether the algorithm emits separate insertion/deletion/substitution scores.

    Returns:
        List of column name strings.

    """
    if separate:
        return [f"{stem}{suffix}" for suffix in _SEPARATE_SUFFIXES]
    return [stem]


def _classify_configs(
    config_dir: Path,
) -> tuple[list[str], list[str], dict[str, bool]]:
    """Classify configuration files into phonetic (IPA-based) and orthographic (spelling-based).

    Args:
        config_dir: Directory containing configuration TOML files.

    Returns:
        A tuple of (phonetic_stems, orthographic_stems, separate_mapping).

    Raises:
        FileNotFoundError: If no configuration files are found in the directory.

    """
    phonetic: list[str] = []
    orthographic: list[str] = []
    separate: dict[str, bool] = {}
    for path in sorted(config_dir.glob("*.toml")):
        with path.open("rb") as f:
            conf = tomllib.load(f)
        algorithm = str(conf.get("algorithm", "")).lower()
        target = phonetic if algorithm in PHONETIC_ALGORITHMS else orthographic
        target.append(path.stem)
        separate[path.stem] = bool(conf.get("separate", False))

    if not phonetic and not orthographic:
        raise FileNotFoundError(f"No .toml configs found in {config_dir}")
    return phonetic, orthographic, separate


def _config_langs(stem: str, langs: dict[str, tuple[str, str]]) -> list[str]:
    """List the transcription languages a phonetic configuration is scored over.

    Args:
        stem: Base name of the phonetic configuration file.
        langs: Mapping of language codes to transcription column names.

    Returns:
        Language codes from `langs` that apply to this configuration.

    """
    allowed = PHONETIC_CONFIG_LANGS.get(stem, tuple(langs))
    return [lang for lang in langs if lang in allowed]


def _phonetic_column(col: str, lang: str) -> str:
    """Name the feature column for a phonetic configuration and transcription.

    Args:
        col: phoc output column, named `aline_<variant>` after its configuration file.
        lang: Language code of the transcription it was scored over.

    Returns:
        Column name of the form `aline_var:<variant>_g2p:<lang>`.

    """
    algorithm, _, variant = col.partition("_")
    return f"{algorithm}_var:{variant}_g2p:{lang}"


def _feature_names(
    phonetic: list[str],
    orthographic: list[str],
    langs: dict[str, tuple[str, str]],
    separate: dict[str, bool],
) -> list[str]:
    """Generate the full ordered list of feature column names produced by phoc.

    Args:
        phonetic: List of phonetic configuration stems.
        orthographic: List of orthographic configuration stems.
        langs: Mapping of language codes to transcription column names.
        separate: Mapping of stems to their separation boolean flag.

    Returns:
        List of all feature column names in output order.

    """
    orth_cols = [
        c for stem in orthographic for c in _stem_columns(stem, separate[stem])
    ]
    phon_cols = [
        _phonetic_column(col, lang)
        for stem in phonetic
        for col in _stem_columns(stem, separate[stem])
        for lang in _config_langs(stem, langs)
    ]
    return orth_cols + phon_cols


def run_phoc_multilingual(
    input_csv: Path,
    output_csv: Path,
    config_dir: Path = PHOC_CONFIG_DIR,
    langs: dict[str, tuple[str, str]] = TRANSCRIPTION_LANGS,
) -> list[str]:
    """Run phoc across all supported languages and merge the resulting feature columns.

    Args:
        input_csv: Path to input CSV containing drug pairs and IPA pronunciations.
        output_csv: Path to write the feature-augmented CSV file.
        config_dir: Directory containing algorithm configuration TOML files.
        langs: Dictionary mapping language codes to pairs of transcription columns.

    Returns:
        List of feature column names appended to the dataset.

    Raises:
        ValueError: If any required transcription columns are missing from the input CSV.
        RuntimeError: If a supposedly language-independent algorithm produces varying scores.

    """
    lang_cols = [c for pair in langs.values() for c in pair]
    base = pd.read_csv(input_csv, converters=dict.fromkeys(lang_cols, str))

    missing = [c for c in lang_cols if c not in base.columns]
    if missing:
        raise ValueError(
            f"{input_csv} is missing transcription columns {missing}. "
            f"Expected one pair per language in TRANSCRIPTION_LANGS: {lang_cols}"
        )

    phonetic, orthographic, separate = _classify_configs(config_dir)

    stale = [
        c
        for c in (
            *_feature_names(phonetic, orthographic, langs, separate),
            *RETIRED_COLUMNS,
        )
        if c in base.columns
    ]
    if stale:
        base = base.drop(columns=stale)

    features: dict[str, pd.Series] = {}
    orth_reference: dict[str, pd.Series] = {}

    with tempfile.TemporaryDirectory(prefix="phoc_") as tmpdir:
        tmp = Path(tmpdir)
        for lang, (col_1, col_2) in langs.items():
            staged = base.drop(columns=lang_cols)
            staged[COL_T1] = base[col_1].fillna("")
            staged[COL_T2] = base[col_2].fillna("")
            if lang in _STRESSED_LANGS:
                for name_col, t_col in ((COL_X1, COL_T1), (COL_X2, COL_T2)):
                    staged[t_col] = stressed_transcriptions(
                        base[name_col].fillna("").tolist(),
                        staged[t_col].tolist(),
                        nativized=_STRESSED_LANGS[lang],
                    )

            staged_csv = tmp / f"in_{lang}.csv"
            scored_csv = tmp / f"out_{lang}.csv"
            staged.to_csv(staged_csv, index=False)

            lang_config_dir = tmp / f"conf_{lang}"
            lang_config_dir.mkdir()
            for path in config_dir.glob("*.toml"):
                if path.stem in orthographic or lang in _config_langs(path.stem, langs):
                    shutil.copy(path, lang_config_dir / path.name)

            run_phoc(staged_csv, scored_csv, lang_config_dir)
            scored = pd.read_csv(scored_csv)

            for stem in phonetic:
                if lang not in _config_langs(stem, langs):
                    continue
                for col in _stem_columns(stem, separate[stem]):
                    features[_phonetic_column(col, lang)] = scored[col]

            for stem in orthographic:
                for col in _stem_columns(stem, separate[stem]):
                    if col not in orth_reference:
                        orth_reference[col] = scored[col]
                    elif not orth_reference[col].equals(scored[col]):
                        raise RuntimeError(
                            f"phoc config '{stem}' was treated as transcription-"
                            f"independent but its values changed for lang "
                            f"'{lang}'. Add its `algorithm` to "
                            "config.PHONETIC_ALGORITHMS."
                        )

    ordered = _feature_names(phonetic, orthographic, langs, separate)

    merged = base.copy()
    for col, values in orth_reference.items():
        merged[col] = values
    for name in ordered:
        if name in features:
            merged[name] = features[name]
        elif name in orth_reference:
            pass

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    return ordered


def _scoring_transcriptions(lang: str, names: list[str]) -> dict[str, str]:
    """Transcribe names the way ALINE scores them under one transcription condition.

    Args:
        lang: Language code from TRANSCRIPTION_LANGS.
        names: Names to transcribe.

    Returns:
        Mapping of each name to its transcription.

    """
    if lang in _STRESSED_LANGS:
        return dict(
            zip(names, transcribe_stressed(names, nativized=_STRESSED_LANGS[lang]))
        )
    return dict(zip(names, transcribe_english(names), strict=True))


def _score_pairs(
    x_1: pd.Series,
    x_2: pd.Series,
    stems: list[str],
    t_map: dict[str, str] | None,
    config_dir: Path,
    tmp: Path,
) -> pd.DataFrame:
    """Run phoc over name pairs with the given configurations.

    Args:
        x_1: First name of each pair.
        x_2: Second name of each pair.
        stems: Configuration file stems to score.
        t_map: Mapping of names to transcriptions, for phonetic configurations.
        config_dir: Directory containing algorithm configuration TOML files.
        tmp: Scratch directory.

    Returns:
        One column of scores per output column, kept as text exactly as phoc wrote it.

    """
    conf = tmp / "conf"
    shutil.rmtree(conf, ignore_errors=True)
    conf.mkdir()
    for stem in stems:
        shutil.copy(config_dir / f"{stem}.toml", conf / f"{stem}.toml")
    staged = pd.DataFrame(
        {COL_X1: x_1.to_numpy(dtype=object), COL_X2: x_2.to_numpy(dtype=object)}
    )
    if t_map is not None:
        staged[COL_T1] = staged[COL_X1].map(t_map)
        staged[COL_T2] = staged[COL_X2].map(t_map)
    staged.to_csv(tmp / "in.csv", index=False)
    run_phoc(tmp / "in.csv", tmp / "out.csv", conf)
    scored = pd.read_csv(tmp / "out.csv", dtype=str, keep_default_na=False)
    return scored.drop(columns=list(staged.columns))


def _core_scores(
    core_1: pd.Series,
    core_2: pd.Series,
    config_dir: Path,
    tmp: Path,
) -> dict[str, np.ndarray]:
    """Score core words with every core spelling and phonetic configuration.

    Args:
        core_1: First core word of each pair.
        core_2: Second core word of each pair.
        config_dir: Directory containing algorithm configuration TOML files.
        tmp: Scratch directory.

    Returns:
        Mapping of each core feature column to its scores, as text.

    """
    scores: dict[str, np.ndarray] = {}
    spelling = _score_pairs(
        core_1, core_2, list(CORE_ORTHOGRAPHIC_CONFIGS), None, config_dir, tmp
    )
    for stem in CORE_ORTHOGRAPHIC_CONFIGS:
        scores[f"{CORE_COLUMN_PREFIX}{stem}"] = spelling[stem].to_numpy()

    unique = sorted(set(core_1) | set(core_2))
    transcripts: dict[str, dict[str, str]] = {}
    for stem, lang in _core_phonetic_configs():
        if lang not in transcripts:
            transcripts[lang] = _scoring_transcriptions(lang, unique)
        scored = _score_pairs(core_1, core_2, [stem], transcripts[lang], config_dir, tmp)
        column = _phonetic_column(stem, lang)
        scores[f"{CORE_COLUMN_PREFIX}{column}"] = scored[stem].to_numpy()
    return scores


def score_lexicon(
    input_csv: Path,
    output_path: Path,
    config_dir: Path = PHOC_CONFIG_DIR,
    langs: dict[str, tuple[str, str]] = TRANSCRIPTION_LANGS,
) -> list[str]:
    """Score every LASA name against every name in a held-out pair CSV.

    Each name in a LASA pair becomes a query, ranked against all other names in
    the CSV. Feature columns match `run_phoc_multilingual` and `run_core_features`.
    Prosodic features are scored as in `run_prosody_features`. Other engineered
    features are not computed, so a model trained on them cannot be scored over
    this pool.

    Args:
        input_csv: CSV with x_1, x_2, label, and the transcription columns.
        output_path: Path to write the pool as Parquet.
        config_dir: Directory containing algorithm configuration TOML files.
        langs: Dictionary mapping language codes to pairs of transcription columns.

    Returns:
        List of feature column names in the pool.

    Raises:
        ValueError: If a required column is missing from the input CSV.

    """
    base = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    lang_cols = [c for pair in langs.values() for c in pair]
    missing = [c for c in (COL_X1, COL_X2, COL_LABEL, *lang_cols) if c not in base]
    if missing:
        raise ValueError(f"{input_csv} is missing required columns: {missing}")

    transcripts: dict[str, dict[str, str]] = {}
    for lang, (col_1, col_2) in langs.items():
        transcripts[lang] = dict(zip(base[COL_X1], base[col_1]))
        transcripts[lang].update(zip(base[COL_X2], base[col_2]))

    names = sorted(set(base[COL_X1]) | set(base[COL_X2]))
    positives = base[base[COL_LABEL] == str(POSITIVE_LABEL)]
    queries = sorted(set(positives[COL_X1]) | set(positives[COL_X2]))

    for lang, nativized in _STRESSED_LANGS.items():
        if lang in langs:
            transcripts[lang] = dict(
                zip(
                    names,
                    stressed_transcriptions(
                        names,
                        [transcripts[lang][n] for n in names],
                        nativized=nativized,
                    ),
                )
            )
    x_1 = pd.Series([q for q in queries for n in names if n != q], dtype=object)
    x_2 = pd.Series([n for q in queries for n in names if n != q], dtype=object)

    phonetic, orthographic, _separate = _classify_configs(config_dir)
    features: dict[str, np.ndarray] = {}

    with tempfile.TemporaryDirectory(prefix="phoc_lexicon_") as tmpdir:
        tmp = Path(tmpdir)
        scored = _score_pairs(x_1, x_2, orthographic, None, config_dir, tmp)
        for col, values in scored.items():
            features[col] = pd.to_numeric(values).to_numpy(np.float32)
        for lang in langs:
            stems = [s for s in phonetic if lang in _config_langs(s, langs)]
            scored = _score_pairs(x_1, x_2, stems, transcripts[lang], config_dir, tmp)
            for col, values in scored.items():
                features[_phonetic_column(col, lang)] = pd.to_numeric(values).to_numpy(
                    np.float32
                )

        core = {name: core_name(name) for name in names}
        core_scores = _core_scores(x_1.map(core), x_2.map(core), config_dir, tmp)
        for col, values in core_scores.items():
            features[col] = pd.to_numeric(pd.Series(values)).to_numpy(np.float32)

        for col, values in _prosody_scores(x_1, x_2, config_dir, tmp).items():
            features[col] = values.astype(np.float32)

    pool = pd.DataFrame(
        {
            COL_X1: [q for q in queries for n in names if n != q],
            COL_X2: [n for q in queries for n in names if n != q],
            **features,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(output_path, index=False)
    return list(features)


def _prosody_scores(
    x_1: pd.Series, x_2: pd.Series, config_dir: Path, tmp: Path
) -> dict[str, np.ndarray]:
    """Compare the Filipino stress of each pair's core words.

    Args:
        x_1: First name of each pair.
        x_2: Second name of each pair.
        config_dir: Directory containing algorithm configuration TOML files.
        tmp: Scratch directory.

    Returns:
        One array of scores per column in PROSODY_COLUMNS.

    """
    names = sorted(set(x_1) | set(x_2))
    core = {name: core_name(name) for name in names}
    cores = sorted(set(core.values()))
    stress = dict(zip(cores, map(stress_of, transcribe_stressed(cores, nativized=True))))
    by_name = {name: stress[core[name]] for name in names}
    left = [by_name[name] for name in x_1]
    right = [by_name[name] for name in x_2]

    scores = {
        FIL_STRESS_FROM_END_MATCH: np.array(
            [stress_position_match(a, b) for a, b in zip(left, right)], dtype=np.float64
        ),
        FIL_RHYTHM_SIMILARITY: np.array(
            [rhythm_similarity(a, b) for a, b in zip(left, right)], dtype=np.float64
        ),
    }
    for column, part in (
        (FIL_STRESSED_SYLLABLE_ALINE, "syllable"),
        (FIL_POST_TONIC_ALINE, "post_tonic"),
    ):
        t_map = {name: getattr(by_name[name], part) for name in names}
        scored = _score_pairs(x_1, x_2, [PROSODY_ALINE_CONFIG], t_map, config_dir, tmp)
        scores[column] = pd.to_numeric(scored.iloc[:, 0]).to_numpy(np.float64)
    return scores


def run_prosody_features(
    input_csv: Path,
    output_csv: Path,
    config_dir: Path = PHOC_CONFIG_DIR,
) -> list[str]:
    """Score each pair's Filipino stress and append the scores to the dataset.

    Existing columns are written back unchanged, so this can extend a finished
    dataset without recomputing or reformatting its features.

    Args:
        input_csv: Path to input CSV containing x_1 and x_2.
        output_csv: Path to write the CSV with added prosodic feature columns.
        config_dir: Directory containing algorithm configuration TOML files.

    Returns:
        List of feature column names appended to the dataset.

    Raises:
        ValueError: If x_1 or x_2 is missing from the input CSV.

    """
    base = pd.read_csv(input_csv, dtype=str, keep_default_na=False)

    missing = [c for c in (COL_X1, COL_X2) if c not in base.columns]
    if missing:
        raise ValueError(f"{input_csv} is missing required columns: {missing}")

    base = base.drop(columns=[c for c in PROSODY_COLUMNS if c in base.columns])
    with tempfile.TemporaryDirectory(prefix="phoc_prosody_") as tmpdir:
        scores = _prosody_scores(base[COL_X1], base[COL_X2], config_dir, Path(tmpdir))
    for column in PROSODY_COLUMNS:
        base[column] = scores[column]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(output_csv, index=False)
    return list(PROSODY_COLUMNS)


def _core_phonetic_configs() -> list[tuple[str, str]]:
    """List the phonetic configuration and transcription of each core column.

    Returns:
        (config stem, language code) pairs, in output order.

    """
    return [
        (stem, lang)
        for stem in CORE_PHONETIC_CONFIGS
        for lang in _config_langs(stem, TRANSCRIPTION_LANGS)
    ]


def core_feature_names() -> list[str]:
    """List the feature columns added by run_core_features.

    Returns:
        Column names in output order.

    """
    phonetic = [_phonetic_column(stem, lang) for stem, lang in _core_phonetic_configs()]
    return [
        f"{CORE_COLUMN_PREFIX}{col}" for col in [*CORE_ORTHOGRAPHIC_CONFIGS, *phonetic]
    ]


def run_core_features(
    input_csv: Path,
    output_csv: Path,
    config_dir: Path = PHOC_CONFIG_DIR,
) -> list[str]:
    """Score each pair's core words and append the scores to the dataset.

    Existing columns are written back unchanged, so this can extend a finished
    dataset without recomputing or reformatting its features.

    Args:
        input_csv: Path to input CSV containing x_1 and x_2.
        output_csv: Path to write the CSV with added core feature columns.
        config_dir: Directory containing algorithm configuration TOML files.

    Returns:
        List of feature column names appended to the dataset.

    Raises:
        ValueError: If x_1 or x_2 is missing from the input CSV.

    """
    base = pd.read_csv(input_csv, dtype=str, keep_default_na=False)

    missing = [c for c in (COL_X1, COL_X2) if c not in base.columns]
    if missing:
        raise ValueError(f"{input_csv} is missing required columns: {missing}")

    names = core_feature_names()
    base = base.drop(columns=[c for c in (*names, *RETIRED_COLUMNS) if c in base.columns])

    core_1 = base[COL_X1].map(core_name)
    core_2 = base[COL_X2].map(core_name)

    with tempfile.TemporaryDirectory(prefix="phoc_core_") as tmpdir:
        scores = _core_scores(core_1, core_2, config_dir, Path(tmpdir))

    for name in names:
        base[name] = scores[name]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(output_csv, index=False)
    return names
