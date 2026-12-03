# walter

LLM-assisted dataset construction for LASA drugs. *"Walter, are these two LASA drugs? Make no mistakes."*

## Setup

```bash
uv sync                # core dependencies, including the API backend
uv sync --extra llm    # optional: local transformers (src/adapters/llm/)
```

The LLM proposer uses the DeepSeek API by default (`USE_API_MODEL` in `config/proposer.py`). Set your key in the `DEEPSEEK_API_KEY` environment variable. Other commands do not need it.

External requirements, not included in this repository:

| tool | used for | setup |
| --- | --- | --- |
| [eSpeak-NG](https://github.com/espeak-ng/espeak-ng/releases) | English IPA | `apt install espeak-ng`, `brew install espeak-ng`, or the Windows `.msi` |
| Tagalog-G2P model | Filipino IPA | copy `notebook/train/cwik_model.fst` to `bin/` (override: `FIL_G2P_MODEL` in `config/phonetics.py`) |
| [`phoc`](https://github.com/Mango-Cats/pho) | similarity features | place the binary at `bin/phoc` and its configs in `bin/pho_conf/` |
| [`tbb-cli`](https://github.com/Mango-Cats/tagabaybay/) | Filipino nativization | place the binary and its prerequisites in `bin/` |

## Quick start

Build a dataset from labelled pairs, without the LLM:

```bash
uv run walter all --labelled pairs.csv --registry data/R_ph.csv \
    --target 19928 --seed 42 --output results/seed42
```

`pairs.csv` is yours to supply. It needs `x_1`, `x_2`, and `label` (`1` or `-1`). This samples exactly `--target` noise pairs: by default 10% are random registry pairs, and the rest exclude pairs that differ only in strength, salt, form, or qualifier.

`uv run walter` (same as `walter all`) runs the full pipeline with the LLM proposer. It needs predefined pairs at the path in `config/paths.py` (`data/P_ph.csv` by default), which are not included.

## Commands

| command | input | output | purpose |
| --- | --- | --- | --- |
| `all` | pairs CSV | every artifact | run the whole pipeline |
| `propose` | pairs CSV | `lasa_run.json` | augment LASA pairs with an LLM |
| `noise` | `lasa_run.json` | `U.csv` | sample unlabeled pairs |
| `assemble` | `U.csv`, `lasa_run.json` | `D.csv` | merge and transcribe |
| `phoc` | `D.csv` | `D_pho.csv` | add features, except stress |
| `featurize` | pairs CSV | `<input>_pho.csv` | transcribe and add features to existing pairs |
| `relabel` | dataset CSV, `--changes` CSV | CSV | apply reviewed label changes |
| `lexicon` | transcribed pairs CSV | Parquet | build a ranking evaluation pool |
| `prosody` | dataset CSV | CSV | add four Filipino stress features |

- `noise`, `assemble`, and `phoc` take directories, both defaulting to `results/`.
- `all` and `propose` read a file (default `data/P_ph.csv`) and write to a directory (default `results/`).
- `featurize`, `relabel`, `lexicon`, and `prosody` need `--input`. All but `featurize` also need `--output`.
- `featurize` keeps only `x_1`, `x_2`, and `label`, and rebuilds every other column.
- With `FROM_FILE = True` in `config/proposer.py`, `all` skips the LLM, and positives come from `data/P_ph.csv`.

Run `uv run walter <command> --help` for every flag, or see the [pipeline reference](docs/pipeline.md).

## Labels

| `label` | meaning |
| --- | --- |
| `1` | confusable: predefined, or proposed by the LLM |
| `-1` | judged and rejected |
| `0` | sampled, not judged |

`-1` appears with `--labelled`, `--soft-labels`, or `--rejected FILE`. Otherwise labels are `1` and `0`.

## Outputs

- `D.csv`: `x_1, t_eng_1, t_fil_r_1, t_fil_na_1, x_2, t_eng_2, t_fil_r_2, t_fil_na_2, label`
- `D_pho.csv`: `D.csv` plus the `bin/pho_conf/*.toml` features, general spelling and syllable features (such as `len_diff`), `fil_*` features, and `core_*` features. `featurize` and `prosody` also add stress features.
