# Advanced Language and Multimodal Models

AIMS South Africa, 2026. Taught by [Shamsuddeen Hassan Muhammad](https://shmuhammadd.github.io/) and [Idris Abdulmumin](https://abumafrim.com).

| No. | Lecture title | Slide | Reading material |
|---|---|---|---|
| 001 | Introduction | [Slide](AIMS2026/lecture/00_introduction.pdf) | 1. [Charting the Landscape of African NLP: Mapping Progress and Shaping the Road Ahead](https://aclanthology.org/2025.emnlp-main.1414/)<br>2. [Towards Afrocentric NLP for African Languages: Where We Are and Where We Can Go](https://aclanthology.org/2022.acl-long.265/)<br>3. [The Rise of AfricaNLP: A Survey of Contributions, Contributors, Community Impact, and Bibliometric Analysis](https://arxiv.org/abs/2509.25477) |
| 002 | From Counting Words to Pretrained Transformers (1) | [Slide](AIMS2026/lecture/02_Language_Modelling.pdf) | 1. [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)<br>2. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| 003 | From Counting Words to Pretrained Transformers (2) | [Slide](AIMS2026/lecture/03_language_Modelling.pdf) | 1. [The State of Large Language Models for African Languages: Progress and Challenges](https://arxiv.org/abs/2506.02280) |
| 004 | From Counting Words to Pretrained Transformers (3) | [Slide](AIMS2026/lecture/04_Language_Modelling.pdf) | 1. [A Comprehensive Overview of Large Language Models](https://arxiv.org/abs/2307.06435) |
| 005 | Fuel for Language Models (1): Data, compute and the laws of scale | [Slide](AIMS2026/lecture/005_Pretraining_Corpora.pdf) | 1. [Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets](https://arxiv.org/abs/2103.12028)<br>2. [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) |

## Practicals

Hands-on Colab notebooks that put the lectures into practice with African-language data. Each one downloads its own data from the Hugging Face Hub, explains every step, lists the choices and alternatives, and ends with exercises. They are planned for free Colab: a T4 GPU for 001 and 002, and CPU only for 003.

See the [practicals guide](AIMS2026/practical/README.md) for how to start, the matching slides, language codes, data licences, troubleshooting and the practicals coming soon.

| No. | Practical | Description | Colab notebook |
|---|---|---|---|
| 001 | [Full fine-tuning on AfriSenti](AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) | Fine-tune AfroXLMR for tweet sentiment, and compare it with TF-IDF and a frozen encoder | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) |
| 002 | [Adapters and LoRA (parameter-efficient fine-tuning)](AIMS2026/practical/02_adapters_and_lora.ipynb) | Write a bottleneck adapter, train LoRA, and compare both with full fine-tuning on quality, size and time | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/02_adapters_and_lora.ipynb) |
| 003 | [Getting and preparing data for continued pretraining (CPT)](AIMS2026/practical/03_cpt_data_pipeline.ipynb) | Download, filter, language-identify, deduplicate, decontaminate, blend and tokenise text in several African languages | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/03_cpt_data_pipeline.ipynb) |
