# `walter/docs`: Pipeline Reference

Walter makes datasets of drug-name pairs. Some pairs are Look-Alike, Sound-Alike (LASA) pairs: people can confuse the two names. The pipeline collects pairs, gives each pair a label, transcribes the names, and calculates features.

This document describes each command. For setup, see the [README](../README.md).

## Terms

| term | meaning |
| --- | --- |
| pair | two drug names, in the columns `x_1` and `x_2` |
| registry | a list of drug names |
| P | the positive pairs (label `1`) |
| N | the rejected pairs (label `-1`): a person or the LLM examined them and did not accept them |
| U | the sampled pairs (label `0`): no one examined them |
| D | the dataset that contains P, U, and, if you use soft labels, N |
| transcription | the pronunciation of a name, in IPA |
| feature | a number that compares the two names in a pair |

## Commands

```bash
# Make a dataset
uv run walter propose      # find more positive pairs  -> results/lasa_run.json
uv run walter noise        # sample U                  -> results/U.csv
uv run walter assemble     # merge and transcribe      -> results/D.csv
uv run walter phoc         # calculate features        -> results/D_pho.csv
uv run walter all          # do the four stages above

# Use pairs or a dataset that you have
uv run walter featurize --input pairs.csv              # -> pairs_pho.csv
uv run walter relabel --input D.csv --changes changes.csv --output pairs.csv
uv run walter lexicon --input test_pairs.csv --output pool.parquet
uv run walter prosody --input D.csv --output D_prosody.csv
```

`uv run walter` is the same as `uv run walter all`. You can do one stage again without the stages before it. The settings are in `config/`.

### Inputs and outputs

| command | reads | writes |
| --- | --- | --- |
| `propose` | a file of pairs | `lasa_run.json` in a directory |
| `noise` | `lasa_run.json` in a directory | `U.csv` and `U_report.txt` in a directory |
| `assemble` | `U.csv` and `lasa_run.json` in a directory | `D.csv` in a directory |
| `phoc` | `D.csv` in a directory | `D_pho.csv` in a directory |
| `all` | a file of pairs | all the files above, in a directory |
| `featurize` | a file of pairs | a CSV file |
| `relabel` | a dataset file and a file of changes | a CSV file |
| `lexicon` | a file of transcribed pairs | a Parquet file |
| `prosody` | a dataset file | a CSV file |

- For `noise`, `assemble`, and `phoc`, the default input and output directory is `results/`.
- For `propose` and `all`, the default input is `data/P_ph.csv` and the default output directory is `results/`. The repository does not contain `data/P_ph.csv`.
- For `featurize`, the default output is `<input>_pho.csv`, adjacent to the input.
- For `relabel`, `lexicon`, and `prosody`, you must give `--input` and `--output`.

To connect stages, give them the same directory:

```bash
uv run walter noise    --input my_dir --output my_dir
uv run walter assemble --input my_dir --output my_dir
uv run walter phoc     --input my_dir --output my_dir
```

If an input of `assemble` or `phoc` is missing, the error gives the command that makes it.

## Make a dataset

### `propose`

The input file has the columns `x_1` and `x_2`. For each pair, `propose` does these steps:

1. It finds registry names that are similar to `x_1`.
2. It asks the LLM which of these names people can confuse with `x_1`.
3. It writes the result to `lasa_run.json`.

The output always contains the input pairs. The LLM cannot remove them. `propose` calls the LLM one time for each pair, thus it can be expensive.

To use pairs without the LLM, set `FROM_FILE = True` in `config/proposer.py`:

| `FROM_FILE` | source of P for `noise` and `assemble` | `all` |
| --- | --- | --- |
| `False` (default) | `lasa_run.json` in the input directory | does `propose` |
| `True` | `data/P_ph.csv` | does not do `propose` |

`noise` and `assemble` do not start the LLM. If `lasa_run.json` is missing, they stop.

### `noise`

`noise` samples U from the registry. These flags are available for `noise` and `all`:

| flag | effect |
| --- | --- |
| `--labelled FILE` | use pairs with labels `1` and `-1`, and do not use the LLM |
| `--registry FILE` | use this registry, not the registry in `config/` |
| `--target N` | sample exactly N pairs |
| `--seed N` | set the random seed |
| `--random-share X` | with `--target`, the part that is random registry pairs (default: 0.1) |
| `--no-skip-variants` | with `--target`, keep pairs that are different only in strength, salt, form, or qualifier |

With `--target`, `noise` does not sample a pair that has a label. `U_report.txt` shows how frequently each name occurs in U.

### `assemble`

`assemble` merges the pairs, gives them labels, and transcribes the names. By default, the labels are `1` and `0`. To include N, use soft labels:

```bash
uv run walter assemble --soft-labels
uv run walter assemble --rejected data/N_ph.csv     # also sets --soft-labels
```

N comes from these sources:

- The names that the LLM did not accept, from `lasa_run.json`. `FROM_FILE = True` removes this source.
- The `--rejected` file. Without this flag, `assemble` uses `data/N_ph.csv` if that file exists. If you name a file that does not exist, the command stops.

If a pair is in more than one set, P has priority, then N, then U. `SOFT_LABELS` in `config/proposer.py` sets the default. `--no-soft-labels` cancels it for one run.

### `phoc`

`phoc` calculates the features in [Outputs](#outputs), but not the stress features. To add these, use `prosody`. `D.csv` does not change, thus a failure in `phoc` does not damage it.

### `all` with labelled pairs

If you have labelled pairs, `all` can do the full pipeline without the LLM. `pairs.csv` has the columns `x_1`, `x_2`, and `label` (`1` or `-1`):

```bash
uv run walter all --labelled pairs.csv --registry data/R_ph.csv \
    --target 19928 --seed 42 --output results/seed42
```

## Use pairs or a dataset that you have

### `featurize`

`featurize` transcribes pairs and calculates all features, with the stress features. It does not find or sample pairs.

The input must have `x_1` and `x_2`. `featurize` keeps these columns, `label`, and the row order. **It removes all other columns and calculates them again.** It also writes `<input>_t.csv`, which contains the transcriptions. If a later step fails, you keep this file.

### `relabel`

`relabel` changes labels. The file of changes has the columns `action` (`remove`, `relabel`, or `add`), `x_1`, `x_2`, and `new_label`. The output contains only `x_1`, `x_2`, and `label`, thus calculate the features again:

```bash
uv run walter relabel --input D.csv --changes changes.csv --output pairs.csv
uv run walter featurize --input pairs.csv --output D_new.csv
```

If a change does not agree with the dataset, the command stops. To apply changes from a different version of the dataset, use `--allow-missing`. The result of each change is in `<output>_changes.csv`.

### `lexicon`

`lexicon` makes a pool for a ranking evaluation. Each name in a positive pair becomes a query. `lexicon` compares each query with all other names in the input.

The input must have `x_1`, `x_2`, `label`, and all the transcription columns. If a Filipino transcription is different from the current result, the command stops. The pool has the `bin/pho_conf/`, core-word, and stress features. It does not have the other features.

### `prosody`

`prosody` adds four Filipino stress features to a dataset. It does not change the other columns.

## Outputs

`D.csv` has these columns:

`x_1, t_eng_1, t_fil_r_1, t_fil_na_1, x_2, t_eng_2, t_fil_r_2, t_fil_na_2, label`

`D_pho.csv` has the same columns and these features:

| features | source |
| --- | --- |
| similarity | the files in `bin/pho_conf/` (one file can give more than one column) |
| spelling and syllables | for example, `len_diff` and `syllable_diff` |
| Filipino sound | the `fil_*` columns |
| core word | the `core_*` columns |

The output of `featurize` also has the four stress features: `fil_stress_from_end_match`, `fil_rhythm_similarity`, `fil_stressed_syllable_aline`, and `fil_post_tonic_aline`.

To find the stressed syllable, Walter divides a group of consonants between two vowels before its last consonant. The last consonant goes to the next syllable.

`trigram_2b` is the Trigram-2B of Lambert et al. (1999). It puts two blanks before each name, makes trigrams, and compares them with the Dice coefficient.

### Transcriptions

| columns | transcription |
| --- | --- |
| `t_eng_1`, `t_eng_2` | English |
| `t_fil_r_1`, `t_fil_r_2` | Filipino, raw: Phonetisaurus reads the name as it is spelled |
| `t_fil_na_1`, `t_fil_na_2` | Filipino, nativized: `tbb-cli` spells each alphabetic word again, then Phonetisaurus reads it |

For example, the nativized spelling of `cephalexin` is `sefaleksin`. For the two Filipino types, words with digits keep their spelling, digits stay as digits, and words run together. The `fil_*` features use the nativized type.

Read the transcription columns as text. A transcription can be the word "nan" (for example, the nativized form of `none`), and pandas reads this word as a missing value. To prevent this, use `converters` in `pandas.read_csv` with `TRANSCRIPTION_COLS` from `config/schema.py`.

Old datasets can have `t_fil_1`, `t_fil_2`, `aline_var:*_g2p:fil`, or `core_aline_var:cangu_g2p:fil`. Walter does not write these columns now, and the feature stages remove them (see `RETIRED_COLUMNS` in `config/schema.py`). Thus, a dataset does not contain a Filipino column of unknown type. Use `featurize` to transcribe old pairs again.

### ALINE columns

ALINE compares transcriptions. Its columns have the name `aline_var:<weights>_g2p:<transcription>`:

| column | weights | transcription |
| --- | --- | --- |
| `aline_var:kondrak_g2p:eng` | Kondrak (`aline_kondrak.toml`) | English |
| `aline_var:kondrak_g2p:fil_r` | Kondrak (`aline_kondrak.toml`) | Filipino, raw |
| `aline_var:kondrak_g2p:fil_na` | Kondrak (`aline_kondrak.toml`) | Filipino, nativized |
| `aline_var:cangu_g2p:fil_na` | learned (`aline_cangu.toml`) | Filipino, nativized |

`PHONETIC_CONFIG_LANGS` in `config/phonetics.py` sets which transcriptions each file uses. A file that is not in this list uses all transcriptions. Core-word columns use the same transcriptions as the full-name columns, thus you can compare them.

For Filipino, Walter adds one stress mark (`ˈ`) to each word before ALINE compares them. The mark goes on the vowel that `tbb-cli` gives. If `tbb-cli` gives no vowel, the mark goes on the second-to-last syllable. Kondrak ignores the mark. The transcription columns do not contain it. `_STRESSED_LANGS` in `src/adapters/phoc.py` lists the two Filipino types, and shows which one is nativized.

### Core-word features

A registry name can contain a salt, form, strength, or qualifier. The core word is the first word that is not one of these (see `CORE_NAME_STOPWORDS` in `config/phonetics.py`):

| name | core word |
| --- | --- |
| `sevelamer hydrochloride` | `sevelamer` |
| `tored 10` | `tored` |
| `neo penotran` | `neo penotran` |
| `sodium valproate` | `sodium valproate` |

Some first words are too general to identify a product (see `CORE_LEADING_WORDS`). For these, the core word also includes the next usable word. Thus, `neo penotran` stays whole, and `sodium valproate` keeps its active ingredient.

There are twelve `core_*` columns: eight for spelling (`CORE_ORTHOGRAPHIC_CONFIGS`) and four for ALINE. They do not replace the full-name columns.
