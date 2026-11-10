"""Standard column names and dataset labels used across the Walter pipeline.

This module defines the table structure for drug pairs, pronunciation columns,
and numeric classification labels:
    - 1  : Confusable (positive LASA pair)
    - 0  : Non-confusable (unlabeled sample)
    - -1 : Explicitly rejected pair (soft label)
"""

REGISTRY_COL: str = "drug_name"

COL_X1: str = "x_1"
COL_X2: str = "x_2"

COL_T1: str = "t_1"
COL_T2: str = "t_2"

COL_T_ENG_1: str = "t_eng_1"
COL_T_ENG_2: str = "t_eng_2"
COL_T_FIL_R_1: str = "t_fil_r_1"
COL_T_FIL_R_2: str = "t_fil_r_2"
COL_T_FIL_NA_1: str = "t_fil_na_1"
COL_T_FIL_NA_2: str = "t_fil_na_2"

TRANSCRIPTION_LANGS: dict[str, tuple[str, str]] = {
    "eng": (COL_T_ENG_1, COL_T_ENG_2),
    "fil_r": (COL_T_FIL_R_1, COL_T_FIL_R_2),
    "fil_na": (COL_T_FIL_NA_1, COL_T_FIL_NA_2),
}
# Read these as text with `converters`: a transcription can be the string "nan", which
# pandas would otherwise read as missing ("none" nativizes to it).
TRANSCRIPTION_COLS: tuple[str, ...] = tuple(
    col for pair in TRANSCRIPTION_LANGS.values() for col in pair
)
# Columns from before the raw and nativized Filipino split. Dropped when found in an
# input, so a dataset never holds a Filipino column of unclear condition.
RETIRED_COLUMNS: tuple[str, ...] = (
    "t_fil_1",
    "t_fil_2",
    "aline_var:kondrak_g2p:fil",
    "aline_var:cangu_g2p:fil",
    "core_aline_var:cangu_g2p:fil",
)

COL_LABEL: str = "label"

P_INPUT_COLS: list[str] = [COL_X1, COL_X2]

POSITIVE_LABEL: int = 1
UNLABELED_LABEL: int = 0
NEGATIVE_LABEL: int = -1
