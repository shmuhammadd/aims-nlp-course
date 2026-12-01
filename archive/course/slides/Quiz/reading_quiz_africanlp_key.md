# Reading quiz key: the state of African NLP

Instructor copy. Do not share before the quiz.

Sources: Adebara and Abdul-Mageed (2022), ACL; Alabi et al. (2025), EMNLP.

## Multiple choice (1 point each)

1. **B.** Alabi et al. §4.4: 401 papers (about 45%) create datasets, and 126 of them do it by translation. Translated data "often lacks cultural relevance and may exhibit translationese". The Discussion adds that such data can bias QA towards Western concepts.

2. **C.** Adebara and Abdul-Mageed §5, citing Alabi et al. (2020): about 135K of the 150K words in the fastText Yorùbá embeddings belong to other languages. Curated embeddings beat them although they have fewer words. Lesson: clean data beats more data.

4. **A.** Adebara and Abdul-Mageed §2.1 (No tone marking): the missing tone causes ambiguity "that may not be resolved in context". A system has to rely on context alone.

5. **A.** Adebara and Abdul-Mageed §2.3: serial verb constructions use two or more verbs where English uses one, and other words can come between the verbs. A one-word-to-one-word dictionary cannot represent this, so it cannot fairly test cross-lingual embeddings. The authors suggest building dictionaries made for African languages.

6. **D.** Alabi et al. §4.5 (Transfer learning): the main challenge comes when the language "is not well represented in the pretrained model or its tokenizer". The listed fixes are adaptive pretraining and embedding initialisation. C is the technique that fails here. Link to Day 1: a tokenizer that breaks every word into tiny pieces makes sequences long and the model weak.

7. **B.** Alabi et al. §4.2 credits "significant research efforts dedicated to South African languages". Adebara and Abdul-Mageed §3 give the general pattern: every African language with a Joshi et al. diversity index above zero is an official, regional or educational language, or a language of wider communication. Languages with official status have more NLP resources. Afrikaans is the only African language in Joshi's "rising stars" class.

8. **C.** A, B and D each name a language in the title. The search never looks at the full text, so a paper that names no African country or language in its title or abstract never enters the pool.

## Short answers

**3.** (2 points)

a. (1) The same word appears in many written forms, so each form is seen fewer times in training. This is data sparsity: the model learns each form from fewer examples, and forms it never saw become unknown words. Also accept: search engines and retrieval fail to match a word written with and without diacritics.

b. (1) Tone matters more in some languages than in others, so no single rule fits all languages. Check how tone works in each language before removing it. Removing it from Yorùbá throws away meaning. (§2.1 and Appendix Table A.2. The authors also warn that a language's spelling rules are a poor guide to how much meaning tone carries.)

**9.** (3 points)

a. (2) Any two, 1 point each:
- Many educated Africans cannot read or write their Indigenous languages. Schools teach literacy mostly in English, French or Portuguese.
- Few languages have official status (Nigeria recognises 3 of 512 as regional languages). Government, courts and schools work in foreign languages.
- Media and government archive only the foreign-language version. Some broadcasters keep the English news and discard the local-language news.
- Most Africans post on social media in foreign languages.
- Keyboards often lack the symbols for tone and other features.
- Many speakers have little access to devices or the internet.

b. (1) Any one:
- Archive education, commerce, media and government records in Indigenous languages as well.
- Adopt language policies that require Indigenous languages in media and government.
- Fund literacy in Indigenous languages: teaching materials, teacher training.
- Build keyboards that support tone marks.

Accept "religious texts" (the Bible in more than 1,000 African languages, JW300) only if the student notes their limits: one domain, and not always sentence-aligned.

**10.** (3 points)

a. (2) All three for 2 points, two for 1 point (Alabi et al. §4.1):
- more multilingual language resources (datasets, embeddings, language models);
- community-led groups: Masakhane, EthioNLP, HausaNLP, GhanaNLP;
- targeted funding: Lacuna Fund, AI4D.

Shared tasks also count if a student names them in place of one driver.

b. (1) Any one concrete fact, for example:
- Masakhane, EthioNLP, HausaNLP or GhanaNLP named as a community.
- Lacuna Fund or AI4D named as a funder.
- Shared-task papers grew from 1 in 2019 to 41 in 2023.
- Papers grew from about 57 in 2019 to 232 in 2024.
- Adebara and Abdul-Mageed list further communities: Deep Learning Indaba, Black in AI, Zindi.

## Discussion points for after the quiz

- The two papers are three years apart. Ask which of Adebara and Abdul-Mageed's 2022 recommendations show up as progress in Alabi et al.'s 2019–2024 data (communities, datasets, language ID tools) and which still lag (literacy, speech data, culturally grounded data).
- Adebara and Abdul-Mageed set Arabic aside because it spans Africa and Asia. Alabi et al. include Arabic dialects. Ask how this choice changes which languages and countries look "well covered".
