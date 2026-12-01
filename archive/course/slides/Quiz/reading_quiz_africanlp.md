# Reading quiz: the state of African NLP

Name: ______________________________ &nbsp;&nbsp; Score: ____ / 15

Sat at the start of the next class · 20 minutes · 15 points · closed book

Readings: Adebara and Abdul-Mageed (2022), *Towards Afrocentric NLP for African Languages* ([PDF](2022.acl-long.265.pdf)), and Alabi et al. (2025), *Charting the Landscape of African NLP* ([PDF](2025.emnlp-main.1414.pdf)).

Questions 1, 2 and 4 to 8 are multiple choice: circle one letter. Answer the others in two or three sentences.

---

**1. (1 point)** SIB-200, Taxi-1500 and FLEURS cover many African languages. All three were built by translating English text. What is the main risk of building African-language datasets this way?

- A. The datasets are too small to train a model on.
- B. The text can read as translationese and miss the cultural context of the people who will use the system.
- C. Translation breaks the dataset licence.
- D. Translated text cannot be tokenised by multilingual models.

**2. (1 point)** Off-the-shelf fastText embeddings for Yorùbá have a vocabulary of 150K words. A team trains new Yorùbá embeddings on a smaller, hand-curated dataset, and the new embeddings perform better. What explains this?

- A. A smaller vocabulary always gives better embeddings.
- B. fastText cannot read words that carry diacritics.
- C. About 135K of the 150K fastText words belong to other languages, such as English, French and Arabic.
- D. The curated dataset was translated from English, so it is cleaner.

**3. (2 points)** A manual check of the Yorùbá part of FLORES-101 found 12.4% incorrect tone marks and 2.7% inconsistent spellings.

a. Explain how inconsistent spelling and tone marking hurt a model trained on little data. (1)

<!-- answer -->

b. Removing all tone marks barely changed Bambara→English translation quality but clearly hurt Yorùbá→English. What does this tell you about stripping diacritics as a standard preprocessing step? (1)

<!-- answer -->

**4. (1 point)** Hausa uses tone to mark grammar. *jáá tàfí* means "he went", *jáà tàfí* means "he may go" and *jà tàfí* means "he should go". Standard Hausa spelling marks neither tone nor vowel length, so all three look the same on the page. What problem does this cause for an NLP system that reads standard Hausa text?

- A. The system cannot tell the three meanings apart unless the context makes it clear.
- B. The tokenizer cannot handle Hausa letters.
- C. The system will translate all three as the future tense.
- D. Hausa text cannot be used to train language models.

**5. (1 point)** English *believe* is *gbà gbó* in Yorùbá, literally "receive hear". *Believe it* is *gbà á gbó*, with the object between the two verbs. Why does this make it hard to evaluate cross-lingual word embeddings with a word-to-word bilingual dictionary?

- A. One English verb matches two Yorùbá verbs, and other words can come between them.
- B. Yorùbá has no verbs, only nouns.
- C. Yorùbá words have too many letters for the embedding model.
- D. English has no word for *believe* that a dictionary can list.

**6. (1 point)** A multilingual pretrained model saw almost no Tigrinya during pretraining. Its tokenizer splits Tigrinya words into many tiny pieces. Which approach do African NLP researchers commonly use to fix this?

- A. Translate the Tigrinya test set into English and evaluate in English.
- B. Filter the English pretraining data more strictly.
- C. Use zero-shot transfer from English with no change to the model.
- D. Continue pretraining the model on Tigrinya text (adaptive pretraining).

**7. (1 point)** Afrikaans (7.3M speakers), Tswana (6M) and Tsonga (2.5M) are among the 20 African languages with the most NLP papers from 2019 to 2024. All three rank much lower among African languages by number of speakers. Which explanation fits the evidence best?

- A. These languages have the richest morphology, so they attract more work.
- B. Languages with official status and strong institutions get more resources and research, not only languages with many speakers.
- C. The speaker counts for these languages are wrong.
- D. These languages use a script that is easier to process.

**8. (1 point)** A survey finds papers by matching "Africa", the 54 African country names and 2,290 African language names against titles and abstracts. Which paper would this search most likely miss?

- A. "Named Entity Recognition for Amharic News Text"
- B. "Swahili–English Machine Translation with Back-Translation"
- C. A paper whose title and abstract mention only "low-resource languages", although all its experiments use Hausa tweets
- D. "Speech Recognition for Yoruba Radio Broadcasts"

**9. (3 points)** Many African languages have millions of speakers, yet little machine-readable text.

a. Give two reasons for this. (2)

<!-- answer -->

b. Give one step that would produce more text in these languages. (1)

<!-- answer -->

**10. (3 points)** The number of NLP papers on African languages roughly quadrupled between 2019 and 2024.

a. Name three drivers of this growth. (2)

<!-- answer -->

b. For one driver, give a concrete piece of evidence: a named organisation, a named initiative or a number. (1)

<!-- answer -->
