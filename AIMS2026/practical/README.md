# Practicals

Hands-on Colab notebooks for [Advanced Language and Multimodal Models](../../README.md), AIMS South Africa, 2026. Every notebook is self-contained: it downloads its own data from the Hugging Face Hub, explains each step, lists the choices and alternatives, and ends with exercises.

| No. | Practical | You learn | Slides | Runtime | Estimated time | Full notebook | Practice notebook |
|---|---|---|---|---|---|---|---|
| 001 | [Full fine-tuning on AfriSenti](01_full_finetuning_afrisenti.ipynb) | baselines, frozen encoder, full and discriminative fine-tuning, error analysis, zero-shot transfer | [004](../lecture/04_Language_Modelling.pdf) | T4 | 15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) | [6 TODOs](practice/01_full_finetuning_afrisenti_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/01_full_finetuning_afrisenti_practice.ipynb) |
| 002 | [Adapters and LoRA](02_adapters_and_lora.ipynb) | hand-written bottleneck adapter, LoRA, IA3, merging, one adapter per language | [004](../lecture/04_Language_Modelling.pdf) | T4 | 20 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/02_adapters_and_lora.ipynb) | [6 TODOs](practice/02_adapters_and_lora_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/02_adapters_and_lora_practice.ipynb) |
| 003 | [Getting and preparing data for continued pretraining (CPT)](03_cpt_data_pipeline.ipynb) | inventory, download, Common Crawl, filters, language ID, exact and near-duplicate removal, decontamination, blending, packing | [005](../lecture/005_Pretraining_Corpora.pdf) | CPU | 15-25 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/03_cpt_data_pipeline.ipynb) | [6 TODOs](practice/03_cpt_data_pipeline_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/03_cpt_data_pipeline_practice.ipynb) |
| 004 | [Training from scratch](04_training_from_scratch.ipynb) | BPE tokeniser, token tax, a GPT in PyTorch, C = 6ND, bits per byte | [002](../lecture/02_Language_Modelling.pdf), [003](../lecture/03_language_Modelling.pdf), [005](../lecture/005_Pretraining_Corpora.pdf) | T4 | 15 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/04_training_from_scratch.ipynb) | [7 TODOs](practice/04_training_from_scratch_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/04_training_from_scratch_practice.ipynb) |
| 005 | [CPT: LAFT, DAFT, TAFT](05_cpt_laft_daft_taft.ipynb) | language, domain and task adaptation of an encoder, stacked, then fine-tuned | [004](../lecture/04_Language_Modelling.pdf) | T4 | 35-45 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/05_cpt_laft_daft_taft.ipynb) | [5 TODOs](practice/05_cpt_laft_daft_taft_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/05_cpt_laft_daft_taft_practice.ipynb) |
| 006 | [CPT of a decoder LLM](06_cpt_decoder_llm_forgetting.ipynb) | causal CPT, catastrophic forgetting, replay, LoRA CPT | Coming soon | T4 | 20-25 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/06_cpt_decoder_llm_forgetting.ipynb) | [3 TODOs](practice/06_cpt_decoder_llm_forgetting_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/06_cpt_decoder_llm_forgetting_practice.ipynb) |
| 007 | [LLM prompting and QLoRA](07_llm_prompting_and_qlora.ipynb) | zero-shot, few-shot, 4-bit fine-tuning on AfriSenti | Coming soon | T4 | 20 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/07_llm_prompting_and_qlora.ipynb) | [4 TODOs](practice/07_llm_prompting_and_qlora_practice.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/07_llm_prompting_and_qlora_practice.ipynb) |

Times are estimates for a free Colab T4 with the default fast settings. Allow more time for the practice versions.

## Two versions of each practical

- **Practice notebook:** the same notes and data, but key lines are replaced by `____`. Fill each `TODO`, then run the *Check your TODOs* cell.
- **Full notebook:** all the code is there. Follow it in class, or compare with it after you have tried the practice version.

## How to start

1. Click **Open in Colab**.
2. `Runtime > Change runtime type > T4 GPU` (Practical 003 needs no GPU).
3. `File > Save a copy in Drive`, so that your changes are kept.
4. Set the language in the configuration cell (`LANG`, or `TARGET_LANGS` in Practical 003) and run from top to bottom.

No Hugging Face account is needed with the default settings. If downloads are slow or rate-limited, create a free read token at <https://huggingface.co/settings/tokens> and add it in Colab under *Secrets* as `HF_TOKEN`.

## Language codes

Every corpus has its own convention. The practicals use ISO 639-3 (`hau`, `yor`, `swa`, ...). Where a corpus uses another code, the notebook has a table that translates it.

| Where | Hausa | Swahili | Oromo | Pidgin |
|---|---|---|---|---|
| ISO 639-3, AfriSenti, WURA, MasakhaNEWS | `hau` | `swa` | `orm` | `pcm` (not in WURA) |
| Wikipedia | `20231101.ha` | `20231101.sw` | `20231101.om` | `20231101.pcm` |
| FineWeb-2, HPLT, GlotLID, Belebele | `hau_Latn` | `swh_Latn` | `gaz_Latn` | `pcm_Latn` (not in HPLT, Belebele) |
| GlotCC | `hau-Latn` | `swh-Latn` | `gaz-Latn` | `pcm-Latn` |
| MADLAD-400 | `ha` | `sw` | `om` | none |

AfriSenti has training data for `amh arq ary hau ibo kin pcm por swa tso twi yor`. `orm` and `tir` are test-only languages: do not train on their `train` split, which holds English tweets in the copy we use.

## Data and licences

AfriSenti is licensed for non-commercial use (CC BY-NC-SA on its dataset card). The web corpora keep their own terms: check each source's dataset card before you share derived data. AfriSocial (Practical 005) states no licence on its card: use it for teaching and research only.

## If something breaks

| Problem | Fix |
|---|---|
| Out of memory | `Runtime > Restart session`, halve `BATCH_SIZE` (Practical 005: `MLM_BATCH`), run again |
| `No GPU found` | change the runtime type to T4 |
| Download stalls or HTTP 429 | wait a minute, run the cell again, add `HF_TOKEN` |
| Session disconnected | Colab deletes its disk: save results to Drive (shown in the notebooks) |
