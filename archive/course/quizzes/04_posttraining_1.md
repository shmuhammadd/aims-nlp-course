# Quiz 4 — Post-training I: prompting and instruction tuning

[Course home](../../README.md) · [Lecture notes](../lectures/04_posttraining_1.md) · Sat at the start of day 5 · 10 minutes · 10 points · closed book

**1. (1 point)** A base model given "What is the capital of Nigeria?" writes three more questions. Why?

- A. The tokenizer does not know the word "Nigeria".
- B. It was trained to continue text, and a list of questions is a likely continuation.
- C. Its context window is too short for the question.
- D. It has not been trained on any text about Africa.

**2. (1 point)** In few-shot prompting, what happens to the model's weights?

- A. They are updated once per demonstration.
- B. They are updated once per prompt.
- C. They do not change.
- D. Only the output layer is updated.

**3. (1 point)** A paper reports that an ability "suddenly appears" above a model size, measured with exact match. What should you check first?

- A. Whether a smoother metric on the same outputs also shows a jump.
- B. Whether the largest model was trained longer.
- C. Whether the ability appears in English.
- D. Nothing: exact match is the strictest metric.

**4. (1 point)** In response-only supervised fine-tuning, what happens to the prompt tokens?

- A. They are removed from the input.
- B. They stay in the input and their labels are set to −100.
- C. They stay in the input and their labels are set to the padding ID.
- D. They are moved after the response.

**5. (3 points)** A team tries six orders of the same four demonstrations on 100 development items. The accuracies are 0.52, 0.55, 0.58, 0.60, 0.61 and 0.66.

a. Give the lowest, highest and mean. (1)
b. The team reports 0.66 on these same 100 items. What is wrong with that number? (1)
c. What should they report instead? (1)

**6. (3 points)** An instruction dataset of Hausa examples was written entirely by one commercial model.

a. Name two risks this brings to a model tuned on it. (2)
b. Name one thing instruction tuning on any such dataset cannot teach, which day 6 addresses. (1)
