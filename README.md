# Response Clarity Classification on QEvasion

Fine-tuning transformer-based models for **response clarity classification** on political question–answer pairs from the [CLARITY (QEvasion) dataset](https://huggingface.co/datasets/ailsntua/QEvasion).

## Task

Given a `(question, answer)` pair from a political interview, classify the answer into one of three categories:

- **Clear Reply** — the answer directly addresses the question.
- **Ambivalent** — the answer is partial, hedged, or evasive without being a flat refusal.
- **Clear Non-Reply** — the answer does not address the question at all.

This is a 3-class sequence classification problem over short text pairs, where the difficulty lies in modeling the *interaction* between the question and the answer rather than either utterance in isolation.

## Models

Three pretrained transformer encoders are fine-tuned independently and compared head-to-head:

- [`bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased)
- [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased)
- [`microsoft/deberta-v3-base`](https://huggingface.co/microsoft/deberta-v3-base)

Larger / stronger variants ([`bert-large-uncased`](https://huggingface.co/google-bert/bert-large-uncased), [`roberta-base`](https://huggingface.co/FacebookAI/roberta-base), [`roberta-large`](https://huggingface.co/FacebookAI/roberta-large), [`microsoft/deberta-v3-large`](https://huggingface.co/microsoft/deberta-v3-large)) are explored as optional capacity experiments for comparison.

## Stack

- **Framework:** PyTorch
- **Models / tokenizers:** Hugging Face `transformers` (`AutoModelForSequenceClassification`, `AutoTokenizer`)
- **Data:** Hugging Face `datasets`
- **Training loop:** explicit and hand-written — the Hugging Face `Trainer` API is intentionally **not** used, so every step (forward, loss, backward, optimizer, scheduler, gradient clipping, AMP, evaluation, checkpointing) is visible and controllable.

## Pipeline (per model)

1. **Input construction.** The question and the answer are combined into a single transformer input. Multiple formulations are compared: paired encoding `(question, answer)`, reversed `(answer, question)`, and a templated single-sequence form (`"Question: {q} Answer: {a}"`).
2. **Tokenization.** Each model uses its own pretrained tokenizer — DeBERTa-v3's SentencePiece tokenizer is not interchangeable with BERT/DistilBERT's WordPiece. `token_type_ids` is forwarded only when the tokenizer produces it.
3. **Fine-tuning.** `AutoModelForSequenceClassification` with `num_labels=3` and an explicit `id2label` / `label2id` mapping.
4. **Training.** AdamW with weight decay on non-bias / non-LayerNorm parameters, linear warmup + decay schedule, gradient clipping, mixed-precision training on GPU. Best checkpoint selected on **validation macro-F1**.
5. **Class imbalance.** Label distribution is inspected; weighted cross-entropy (inverse-frequency class weights) is compared against uniform loss.
6. **Evaluation.** Accuracy, precision (macro), recall (macro), macro-F1, weighted-F1, per-class F1, and a normalized confusion matrix on a held-out validation split.
7. **Test inference.** Predictions are produced over the official test split and written to a Kaggle-formatted submission CSV.

## Reproducibility

A fixed random seed is set across `random`, `numpy`, `torch`, `torch.cuda` (with `torch.backends.cudnn.deterministic = True`) and `transformers.set_seed`. The same seed is used across all three notebooks so cross-model comparisons are meaningful.

## Experiments

The investigation goes beyond final scores. The following are systematically examined and discussed:

- **Hyperparameter sensitivity** — learning rate, batch size, epochs, `max_length`, weight decay, warmup ratio.
- **Input formulation** — `(q, a)` vs `(a, q)` vs templated single-sequence.
- **Model capacity** — base vs large variants for at least one model family.
- **Cross-model comparison** — head-to-head between the three required base models.
- **Subgroup performance** — F1 broken down by question-length and answer-length bins.

## Error Analysis

A central component of this work is understanding *why* the models fail, not just *how often*. The analysis addresses:

- Which class is hardest to predict, and why.
- Recurring linguistic patterns in mispredictions (hedging, topic-shift, partial answers, rhetorical reframing).
- Whether larger / stronger models fail **differently** from smaller baselines, or simply less often.
- The fundamental source of error — what about the question–answer *interaction* the models fail to capture.
- Characteristics an ideal model would need in order to handle this task well.
- Which modifications were attempted, whether they helped, and why.

Concrete misclassified examples are reported alongside the aggregated metrics.

## Metrics

The Kaggle leaderboard's primary metric is **F1-score** (weighted). **Macro F1** is reported as the additional metric required by the brief, alongside accuracy, precision, and recall.

## Dataset

[`ailsntua/QEvasion`](https://huggingface.co/datasets/ailsntua/QEvasion) — political question–answer pairs annotated for response clarity (CLARITY).
