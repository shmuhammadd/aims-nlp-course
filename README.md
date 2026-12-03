# Advanced Language and Multimodal Models

AIMS South Africa, 2026. Taught by [Shamsuddeen Hassan Muhammad](https://shmuhammadd.github.io/) and [Idris Abdulmumin](https://abumafrim.com).

## About the course

This course teaches how language and multimodal models are trained, adapted, aligned, evaluated and steered. It is taught with African languages and limited compute in view.

By the end, you can:

- Build language models and fine-tune them with full fine-tuning, adapters and LoRA (see the [practicals](AIMS2026/practical/README.md)).
- Explain prompting, LoRA, preference optimisation and safety alignment.
- Build a multilingual dataset and measure how far annotators agree.
- Work with image-text, vision-language and speech models.
- Benchmark a system with the right metric and a paired significance test.
- Align large language models in post-training.

You also take on a [project](#project): enter a shared task, or write a paper for AfricaNLP 2027.

## Lectures

| No. | Lecture title | Slide | Reading material |
|---|---|---|---|
| 001 | Introduction | [Slide](AIMS2026/lecture/00_introduction.pdf) | 1. [Charting the Landscape of African NLP: Mapping Progress and Shaping the Road Ahead](https://aclanthology.org/2025.emnlp-main.1414/)<br>2. [Towards Afrocentric NLP for African Languages: Where We Are and Where We Can Go](https://aclanthology.org/2022.acl-long.265/)<br>3. [The Rise of AfricaNLP: A Survey of Contributions, Contributors, Community Impact, and Bibliometric Analysis](https://arxiv.org/abs/2509.25477) |
| 002 | From Counting Words to Pretrained Transformers (1) | [Slide](AIMS2026/lecture/02_Language_Modelling.pdf) | 1. [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)<br>2. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| 003 | From Counting Words to Pretrained Transformers (2) | [Slide](AIMS2026/lecture/03_language_Modelling.pdf) | 1. [The State of Large Language Models for African Languages: Progress and Challenges](https://arxiv.org/abs/2506.02280) |
| 004 | From Counting Words to Pretrained Transformers (3) | [Slide](AIMS2026/lecture/04_Language_Modelling.pdf) | 1. [A Comprehensive Overview of Large Language Models](https://arxiv.org/abs/2307.06435) |
| 005 | Fuel for Language Models (1): Data, compute and the laws of scale | [Slide](AIMS2026/lecture/005_Pretraining_Corpora.pdf) | 1. [Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets](https://arxiv.org/abs/2103.12028)<br>2. [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) |
| 006 | Fuel for Language Models (2): Data, compute and the laws of scale | [Slide](AIMS2026/lecture/006_Pretraining_Corpora_2.pdf) | 1. [Whose Language Counts as High Quality? Measuring Language Ideologies in Text Data Selection](https://arxiv.org/abs/2201.10474)<br>2. [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)<br>3. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) |

## Practicals

Hands-on Colab notebooks that put the lectures into practice with African-language data. Each one downloads its own data from the Hugging Face Hub, explains every step, lists the choices and alternatives, and ends with exercises. They are planned for free Colab: CPU only for 003, and a T4 GPU for the others.

Each practical comes in two versions. The **practice notebook** has gaps (`TODO`s) for you to fill, with cells that check your answers. The **full notebook** has all the code, so use it to follow along or to compare afterwards.

See the [practicals guide](AIMS2026/practical/README.md) for how to start, the matching slides, language codes, data licences and troubleshooting.

| No. | Practical | Practice notebook | Reading material |
|:---:|---|---|---|
| 001 | **[Full fine-tuning on AfriSenti](AIMS2026/practical/01_full_finetuning_afrisenti.ipynb)**<br>Fine-tune AfroXLMR for tweet sentiment, and compare it with TF-IDF and a frozen encoder.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/01_full_finetuning_afrisenti.ipynb) | [Practice](AIMS2026/practical/practice/01_full_finetuning_afrisenti_practice.ipynb) (6 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/01_full_finetuning_afrisenti_practice.ipynb) | 1. [AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages](https://aclanthology.org/2023.emnlp-main.862/)<br>2. [Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning](https://aclanthology.org/2022.coling-1.382/)<br>3. [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146) |
| 002 | **[Adapters and LoRA (parameter-efficient fine-tuning)](AIMS2026/practical/02_adapters_and_lora.ipynb)**<br>Write a bottleneck adapter, train LoRA, and compare both with full fine-tuning on quality, size and time.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/02_adapters_and_lora.ipynb) | [Practice](AIMS2026/practical/practice/02_adapters_and_lora_practice.ipynb) (6 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/02_adapters_and_lora_practice.ipynb) | 1. [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)<br>2. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)<br>3. [MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer](https://arxiv.org/abs/2005.00052) |
| 003 | **[Getting and preparing data for continued pretraining (CPT)](AIMS2026/practical/03_cpt_data_pipeline.ipynb)**<br>Download, filter, language-identify, deduplicate, decontaminate, blend and tokenise text in several African languages.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/03_cpt_data_pipeline.ipynb) | [Practice](AIMS2026/practical/practice/03_cpt_data_pipeline_practice.ipynb) (6 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/03_cpt_data_pipeline_practice.ipynb) | 1. [FineWeb2: One Pipeline to Scale Them All](https://arxiv.org/abs/2506.20920)<br>2. [Better Quality Pre-training Data and T5 Models for African Languages](https://aclanthology.org/2023.emnlp-main.11/)<br>3. [GlotLID: Language Identification for Low-Resource Languages](https://arxiv.org/abs/2310.16248) |
| 004 | **[Training from scratch](AIMS2026/practical/04_training_from_scratch.ipynb)**<br>Train a tokeniser, measure the token tax, write a small GPT in PyTorch and train it on African-language text.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/04_training_from_scratch.ipynb) | [Practice](AIMS2026/practical/practice/04_training_from_scratch_practice.ipynb) (7 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/04_training_from_scratch_practice.ipynb) | 1. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)<br>2. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)<br>3. [Small Data? No Problem! Exploring the Viability of Pretrained Multilingual Language Models for Low-resourced Languages](https://aclanthology.org/2021.mrl-1.11/) |
| 005 | **[Continued pretraining: LAFT, DAFT and TAFT](AIMS2026/practical/05_cpt_laft_daft_taft.ipynb)**<br>Adapt an encoder to a language, a domain and a task's own text, then fine-tune each version and compare.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/05_cpt_laft_daft_taft.ipynb) | [Practice](AIMS2026/practical/practice/05_cpt_laft_daft_taft_practice.ipynb) (5 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/05_cpt_laft_daft_taft_practice.ipynb) | 1. [Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964)<br>2. [Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning](https://aclanthology.org/2022.coling-1.382/)<br>3. [AfroXLMR-Social: Adapting Pre-trained Language Models for African Languages Social Media Text](https://arxiv.org/abs/2503.18247) |
| 006 | **[Continued pretraining of a decoder LLM](AIMS2026/practical/06_cpt_decoder_llm_forgetting.ipynb)**<br>Continue pretraining a generative model, measure what it learns and what it forgets, and add replay.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/06_cpt_decoder_llm_forgetting.ipynb) | [Practice](AIMS2026/practical/practice/06_cpt_decoder_llm_forgetting_practice.ipynb) (3 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/06_cpt_decoder_llm_forgetting_practice.ipynb) | 1. [Simple and Scalable Strategies to Continually Pre-train Large Language Models](https://arxiv.org/abs/2403.08763)<br>2. [Lugha-Llama: Adapting Large Language Models for African Languages](https://arxiv.org/abs/2504.06536) |
| 007 | **[LLM prompting and QLoRA](AIMS2026/practical/07_llm_prompting_and_qlora.ipynb)**<br>Classify AfriSenti tweets with zero-shot and few-shot prompts, then fine-tune the model with QLoRA.<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/07_llm_prompting_and_qlora.ipynb) | [Practice](AIMS2026/practical/practice/07_llm_prompting_and_qlora_practice.ipynb) (4 TODOs)<br><br>[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/practice/07_llm_prompting_and_qlora_practice.ipynb) | 1. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)<br>2. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)<br>3. [IrokoBench: A New Benchmark for African Languages in the Age of Large Language Models](https://arxiv.org/abs/2406.03368) |

## Project

We support you in both the required and the optional parts. Request an office hour to discuss your work.

### Required: one multimodal shared task

Every student takes part in one of these two tasks and writes a system-description paper.

| Shared task | What you build |
|---|---|
| [MMCultureQA](https://mmcultureqa-semeval27.github.io) (SemEval-2027 Task 6) | A system that answers a written or spoken question about an image |
| [ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) (SemEval-2027 Task 12) | A model that predicts the emotion or sentiment a painting evokes in speakers of different languages |

Submit your predictions to the task. Select an African language from those the task offers. Read the rules and dates on the task page before you start.

### Optional: another shared task or an AfricaNLP paper

You may also do one of the following, in addition to the required task.

If you take on an optional part, we give you additional office hours for it. Use them to discuss your idea, plan your experiments and get help when you are stuck. Request one whenever you need it.

| Option | What you do |
|---|---|
| [CLaS: Cross-Lingual Alignment and Steering of LLMs](https://clas-semeval2027.github.io/clas.semeval2027/task/) (SemEval-2027 Task 7) | Build a method that makes an LLM answer in a target language by changing its internal activations |
| [AfriGuard](https://africanlp.github.io/2027/shared-task) (AfricaNLP 2027) | Build a small generative LLM (at most 5B parameters) that classifies prompts as safe or unsafe and by safety category |
| Your own topic for AfricaNLP 2027 | Write a paper on any topic that fits the [call for papers](https://africanlp.github.io/2027/cfp). |

> **Warning:** to submit a paper to AfricaNLP, you need an [OpenReview](https://openreview.net) account. Create it early: a new profile without an institutional email can take up to two weeks to be approved.

### Writing the paper

- [SemEval system-paper guide](https://semeval.github.io/system-paper-template.html)
- Guide to writing a SemEval system-description paper: [guide](https://github.com/nedjmaou/Writing_a_task_description_paper) and [slides](https://docs.google.com/presentation/d/1QPy0RNzr5qEX0bmmDh7Op15ChM94KKk1FMjPC29MFjA/edit?usp=sharing)
- Guide to scientific writing in the age of LLMs: [guide](https://github.com/nedjmaou/Writing-Tips)
- [The Missing NLP Paper Guide](https://shmuhammadd.github.io/missing-guide-nlp/), by Shamsuddeen Muhammad. Start with [What kind of paper are you writing?](https://shmuhammadd.github.io/missing-guide-nlp/chapters/paper-types)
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

