# Advanced Language and Multimodal Models

AIMS South Africa, 2026. Taught by [Shamsuddeen Hassan Muhammad](https://shmuhammadd.github.io/) and [Idris Abdulmumin](https://abumafrim.com).

## About the course

This course teaches how language and multimodal models are trained, adapted, aligned, evaluated and steered. It is taught with African languages and limited compute in view: the practicals use African-language data and are planned for free Google Colab.

The lectures start with n-grams, attention and the Transformer, then move to pretraining data, fine-tuning and alignment. Later lectures cover multilingual data, image and speech models, evaluation, steering, retrieval and agents.

By the end, you can:

- Implement causal attention and next-token training.
- Explain prompting, LoRA, preference optimisation and safety alignment.
- Build a multilingual dataset and measure how far annotators agree.
- Work with image-text, vision-language and speech models.
- Benchmark a system with the right metric and a paired significance test.
- Find a direction in a model's activations and steer the model with it.
- Defend a result with controlled ablations.

You also take on a [project](#project): enter a shared task, or write a paper for AfricaNLP 2027.

## Lectures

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

| No. | Practical | Reading material |
|:---:|---|---|
| 001 | **[Full fine-tuning on AfriSenti](AIMS2026/practical/01_full_finetuning_afrisenti.ipynb)**<br>Fine-tune AfroXLMR for tweet sentiment, and compare it with TF-IDF and a frozen encoder.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) | 1. [AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages](https://aclanthology.org/2023.emnlp-main.862/)<br>2. [Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning](https://aclanthology.org/2022.coling-1.382/)<br>3. [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146) |
| 002 | **[Adapters and LoRA (parameter-efficient fine-tuning)](AIMS2026/practical/02_adapters_and_lora.ipynb)**<br>Write a bottleneck adapter, train LoRA, and compare both with full fine-tuning on quality, size and time.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/02_adapters_and_lora.ipynb) | 1. [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)<br>2. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)<br>3. [MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer](https://arxiv.org/abs/2005.00052) |
| 003 | **[Getting and preparing data for continued pretraining (CPT)](AIMS2026/practical/03_cpt_data_pipeline.ipynb)**<br>Download, filter, language-identify, deduplicate, decontaminate, blend and tokenise text in several African languages.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/03_cpt_data_pipeline.ipynb) | 1. [FineWeb2: One Pipeline to Scale Them All](https://arxiv.org/abs/2506.20920)<br>2. [Better Quality Pre-training Data and T5 Models for African Languages](https://aclanthology.org/2023.emnlp-main.11/)<br>3. [GlotLID: Language Identification for Low-Resource Languages](https://arxiv.org/abs/2310.16248) |

## Project

Choose **one** of two options: take part in a shared task, or write a paper on your own topic for AfricaNLP 2027.

### Option 1: Take part in a shared task

| Shared task | What you build |
|---|---|
| [MMCultureQA](https://mmcultureqa-semeval27.github.io) (SemEval-2027 Task 6) | A system that answers a written or spoken question about an image |
| [CLaS: Cross-Lingual Alignment and Steering of LLMs](https://clas-semeval2027.github.io/clas.semeval2027/task/) (SemEval-2027 Task 7) | A method that makes an LLM answer in a target language by changing its internal activations |
| [ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) (SemEval-2027 Task 12) | A model that predicts the emotion or sentiment a painting evokes in speakers of different languages |
| [AfriGuard](https://africanlp.github.io/2027/shared-task) (AfricaNLP 2027) | A small generative LLM (at most 5B parameters) that classifies prompts as safe or unsafe and by safety category |

You submit your predictions to the task and write a system-description paper. Select an African language from those the task offers. Read the rules and dates on the task page before you start.

### Option 2: Suggest a topic for AfricaNLP 2027

Suggest any topic that fits the [AfricaNLP 2027 call for papers](https://africanlp.github.io/2027/cfp) and write a paper for submission to the workshop. **A TA must approve your topic before you start.**

- **Format:** a full paper (4 to 8 pages). Extended abstracts are not accepted for this project.
- **OpenReview profile:** create it now. A new profile without an institutional email can take up to two weeks to be approved.

### Writing the paper

- [SemEval system-paper guide](https://semeval.github.io/system-paper-template.html)
- Guide to writing a SemEval system-description paper: [guide](https://github.com/nedjmaou/Writing_a_task_description_paper) and [slides](https://docs.google.com/presentation/d/1QPy0RNzr5qEX0bmmDh7Op15ChM94KKk1FMjPC29MFjA/edit?usp=sharing)
- Guide to scientific writing in the age of LLMs: [guide](https://github.com/nedjmaou/Writing-Tips)
- [ACL style files](https://github.com/acl-org/acl-style-files)

### Examples of the best SemEval papers

| Paper | Award | Topic |
|---|---|---|
| [GUIR at SemEval-2026 Task 7](https://aclanthology.org/2026.semeval-1.438/) | Best system paper, Task 7 | Cultural knowledge in LLMs |
| [AILS-NTUA at SemEval-2025 Task 4](https://aclanthology.org/2025.semeval-1.184/) | Best system paper, overall | Unlearning in LLMs |
| [PALI-NLP at SemEval-2025 Task 1](https://aclanthology.org/2025.semeval-1.161/) | Honourable mention; best system paper, Task 1 | Multimodal idiom recognition |
| [JNLP at SemEval-2025 Task 11](https://aclanthology.org/2025.semeval-1.4/) | Best system paper, Task 11 | Cross-lingual emotion detection |
| [AAdaM at SemEval-2024 Task 1](https://aclanthology.org/2024.semeval-1.114/) | Best system paper, overall | Textual relatedness for African and Asian languages |
| [DAMO-NLP at SemEval-2023 Task 2](https://aclanthology.org/2023.semeval-1.277/) | Best system paper, overall | Multilingual named entity recognition |
| [NLNDE at SemEval-2023 Task 12](https://aclanthology.org/2023.semeval-1.68/) | Nominated for best system paper | Sentiment analysis for African languages |

All winners: [2026](https://semeval.github.io/SemEval2026/awards.html), [2025](https://semeval.github.io/SemEval2025/awards.html), [2024](https://semeval.github.io/SemEval2024/awards.html), [2023](https://semeval.github.io/SemEval2023/awards.html).

### Examples of the best AfricaNLP papers

Each paper won a best paper award at the workshop.

| Paper | Year | Topic |
|---|:---:|---|
| [Evaluating Robustness of LLMs to Typographical Noise in Yorùbá QA](https://aclanthology.org/2025.africanlp-1.29/) | 2025 | Question answering |
| [ANGOFA: Leveraging OFA Embedding Initialization and Synthetic Data for Angolan Language Model](https://arxiv.org/abs/2404.02534) | 2024 | Pretrained models |
| [AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages](https://aclanthology.org/2023.emnlp-main.862/) | 2023 | Sentiment analysis |
| [MasakhaNEWS: News Topic Classification for African languages](https://arxiv.org/abs/2304.09972) | 2023 | Text classification |
| [AfriSign: Machine Translation for African Sign Languages](https://openreview.net/forum?id=EHldk3J2xk) | 2023 | Sign language translation |
| [MasakhaNER: Named Entity Recognition for African Languages](https://aclanthology.org/2021.tacl-1.66/) | 2021 | Named entity recognition |
| [Congolese Swahili Machine Translation for Humanitarian Response](https://arxiv.org/abs/2103.10734) | 2021 | Machine translation |

More papers: [AfricaNLP 2026 proceedings](https://aclanthology.org/events/africanlp-2026/) and [AfricaNLP 2025 proceedings](https://aclanthology.org/events/africanlp-2025/).
