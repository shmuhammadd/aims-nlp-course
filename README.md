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

| No. | Practical | Description | Colab notebook | Reading material |
|---|---|---|---|---|
| 001 | [Full fine-tuning on AfriSenti](AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) | Fine-tune AfroXLMR for tweet sentiment, and compare it with TF-IDF and a frozen encoder | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) | 1. [AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages](https://aclanthology.org/2023.emnlp-main.862/)<br>2. [Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning](https://aclanthology.org/2022.coling-1.382/)<br>3. [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146) |
| 002 | [Adapters and LoRA (parameter-efficient fine-tuning)](AIMS2026/practical/02_adapters_and_lora.ipynb) | Write a bottleneck adapter, train LoRA, and compare both with full fine-tuning on quality, size and time | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/02_adapters_and_lora.ipynb) | 1. [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)<br>2. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)<br>3. [MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer](https://arxiv.org/abs/2005.00052) |
| 003 | [Getting and preparing data for continued pretraining (CPT)](AIMS2026/practical/03_cpt_data_pipeline.ipynb) | Download, filter, language-identify, deduplicate, decontaminate, blend and tokenise text in several African languages | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/03_cpt_data_pipeline.ipynb) | 1. [FineWeb2: One Pipeline to Scale Them All](https://arxiv.org/abs/2506.20920)<br>2. [Better Quality Pre-training Data and T5 Models for African Languages](https://aclanthology.org/2023.emnlp-main.11/)<br>3. [GlotLID: Language Identification for Low-Resource Languages](https://arxiv.org/abs/2310.16248) |

## Project

Choose **one** of two options: take part in a shared task, or write a paper on your own topic for AfricaNLP 2027.

### Option 1: Take part in a shared task

| Shared task | What you build | African languages | Key dates |
|---|---|---|---|
| [MMCultureQA](https://mmcultureqa-semeval27.github.io) (SemEval-2027 Task 6) | A system that answers a written or spoken question about an image | Swahili and Amharic; Oromo and Somali announced | Evaluation: 10–31 January 2027<br>Paper: February 2027 (tentative) |
| [CLaS: Cross-Lingual Alignment and Steering of LLMs](https://clas-semeval2027.github.io/clas.semeval2027/task/) (SemEval-2027 Task 7) | A method that makes an LLM answer in a target language by changing its internal activations | Swahili | Evaluation: 10–31 January 2027<br>Paper: February 2027 (tentative) |
| [ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) (SemEval-2027 Task 12) | A model that predicts the emotion or sentiment a painting evokes in speakers of different languages | Hausa, Igbo, Yoruba, Swahili, Kinyarwanda, Emakhuwa, isiZulu, isiXhosa, Setswana, isiNdebele, Darija | Evaluation: 10–31 January 2027; subtask 3 closes 16 January<br>Paper: February 2027 (tentative) |
| [AfriGuard](https://africanlp.github.io/2027/shared-task) (AfricaNLP 2027) | A small generative LLM (at most 5B parameters) that classifies prompts as safe or unsafe and by safety category | Amharic, Hausa, Igbo, Oromo, Shona, Swahili, Twi, Wolof, Yoruba, isiZulu | Development: 18 November – 23 December 2026<br>Test: 24 December 2026 – 5 January 2027<br>Paper: 10 January 2027 |

You submit your predictions to the task and write a system-description paper. Read the rules on the task page before you start.

### Option 2: Suggest a topic for AfricaNLP 2027

Suggest any topic that fits the [AfricaNLP 2027 call for papers](https://africanlp.github.io/2027/cfp) and write a paper for submission to the workshop. **A TA must approve your topic before you start.**

- **Formats:** a full paper (4 to 8 pages) or an extended abstract (up to 2 pages, non-archival).
- **Deadline:** 15 December 2026, 11:59 PM anywhere on Earth, for direct submission on [OpenReview](https://openreview.net/group?id=eacl.org/EACL/2027/Workshop/AfricaNLP). Notification is on 9 January 2027.
- **OpenReview profile:** create it now. A new profile without an institutional email can take up to two weeks to be approved.

### Writing the paper

- [SemEval system-paper guide](https://semeval.github.io/system-paper-template.html)
- [Writing a system-description paper](https://github.com/nedjmaou/Writing_a_task_description_paper)
- [ACL style files](https://github.com/acl-org/acl-style-files)
- Example: [AAdaM at SemEval-2024 Task 1](https://aclanthology.org/2024.semeval-1.114/)
