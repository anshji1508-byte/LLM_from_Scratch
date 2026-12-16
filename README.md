# 97M Parameter From-Scratch LLM Project

## 1. Project Introduction

This project is a complete small-language-model development pipeline built from scratch. The goal is to train a decoder-only Transformer model that can learn general language patterns, follow conversational instructions, and prefer better responses over weaker responses.

The project uses one architecture and trains it in stages:

1. Pretraining on general educational web text.
2. Supervised fine-tuning on instruction and question-answer data.
3. Direct Preference Optimization (DPO) on chosen and rejected responses.
4. Text generation and qualitative testing.

### Project At a Glance

| Item | Project Value |
|---|---:|
| Model size | 97.08 million parameters |
| Model type | Decoder-only Transformer |
| Embedding dimension | 768 |
| Attention heads | 12 |
| Decoder layers | 12 |
| Latent KV dimension | 128 |
| No-position-embedding head dimension | 32 |
| RoPE head dimension | 32 |
| Value head dimension | 64 |
| Vocabulary size | 30,000 |
| Training context length | 512 tokens |
| Pretraining tokens | 409,600,000 |
| Pretraining steps | 50,000 |
| Pretraining batch size | 16 |
| SFT steps | 12,000 |
| SFT batch size | 16 |
| DPO data | 21,037 saved pairs |
| DPO pairs prepared after length filtering | 17,220 |
| DPO pairs skipped for being overlength | 3,817 |

### Project Goal

The primary goal is to learn the complete LLM training pipeline rather than optimize for a state-of-the-art leaderboard score. Success is measured through decreasing training loss and improved qualitative response behavior.

The notebook includes a DPO reward-margin check and an LLM-as-a-judge comparison. These are useful project checks, but they are not standard benchmarks or general task-accuracy scores. The DPO preference-pair subset comes from the prepared DPO data rather than a documented held-out split, and the judge test is small and subjective. No held-out pretraining/SFT perplexity or benchmark accuracy is reported.

### Training Time

The notebook does not record wall-clock training time or hardware details. The `time` module is imported, but it is not used to print a measured duration. Consequently, the exact hours spent on pretraining, SFT, or DPO cannot be stated accurately.

## 2. Repository and Notebook Structure

The main implementation is split across two notebooks:

- `Data_Gathering.ipynb`: downloads and prepares pretraining, SFT, and DPO data.
- `modeling.ipynb`: defines the model, trains it, saves weights, and generates responses.

The important generated files are:

- `llm_tokenizer.json`: trained Byte Pair Encoding tokenizer.
- `pretrain.text`: cleaned text used for pretraining.
- `pretrrained.bin`: uint16 token-ID data for pretraining.
- `pretrained.safetensors`: model after pretraining.
- `sftchat.txt`: formatted instruction-following examples.
- `chatbot_llm.safetensors`: model after supervised fine-tuning.
- `chosen_dpo.text`: preferred DPO responses.
- `rejected_dpo.text`: less preferred DPO responses.
- `chatbot_llm_dpo.safetensors`: model after DPO.

## 3. Training Pipeline

```text
Raw datasets
    |
    v
Data collection and formatting
    |
    v
Byte Pair Encoding tokenizer
    |
    v
Pretraining
    |
    v
Supervised Fine-Tuning
    |
    v
Direct Preference Optimization
    |
    v
Inference
```

## 4. Pretraining Data Preparation

### Standard LLM Data-Curation Steps

Large language-model training pipelines commonly apply:

- **Deduplication:** removes repeated or nearly repeated documents.
- **PII filtering:** removes personal information such as names, addresses, phone numbers, or credentials.
- **Language filtering:** keeps documents in the required language and removes unwanted language data.
- **Classifier filtering:** uses trained classifiers to remove low-quality, harmful, or non-useful text.
- **Data mixing:** combines documents from several sources in controlled proportions.

These steps are standard production practices, but they are not all required for every project.

### This Project's Pretraining Data

This project loads the Hugging Face dataset `HuggingFaceFW/fineweb-edu`, specifically the `sample-10BT` split, using streaming mode in `Data_Gathering.ipynb`.

FineWeb-Edu is already curated and education-focused. Therefore, this project intentionally does not run separate deduplication, PII filtering, language filtering, classifier filtering, or custom data-mixing stages. It applies a smaller project-specific filter:

- only documents with more than 200 characters are kept;
- each selected document is stripped of leading/trailing whitespace;
- an `<EOS>` boundary is appended;
- collection stops after 150,000 documents.

This is simpler than a full production ingestion pipeline, but it is enough for an educational 97M parameter model.

## 5. Tokenization

### Why Tokenization Is Needed

The model cannot process raw text as neural-network numbers. Tokenization converts text into integer vocabulary IDs.

This project uses **Byte Pair Encoding (BPE)** with the Hugging Face `tokenizers` library. BPE starts with small character/byte units and repeatedly merges the most frequent adjacent units. This allows the vocabulary to represent common words as single tokens while retaining rare words as combinations of subwords.

The tokenizer configuration uses:

- vocabulary size: 30,000;
- special tokens: `<SOS>`, `<SEP>`, `<PAD>`, `<UNK>`, and `<EOS>`;
- ByteLevel pre-tokenization.

The trained tokenizer is saved as `llm_tokenizer.json`.

### Special Boundaries

- `<SOS>` marks the beginning of a prompt or conversation.
- `<SEP>` separates the user prompt/instruction from the assistant response.
- `<EOS>` marks the end of a document or assistant response.
- `<PAD>` fills a sequence so multiple examples have the same length.
- `<UNK>` represents an unknown token.

### EOS Boundaries

Every pretraining document receives `<EOS>` after its text in `Data_Gathering.ipynb`. This teaches the model where one independent document ends and the next begins. It prevents the model from being trained as if unrelated documents form one continuous sequence.

The DPO and SFT files use `<SOS>`, `<SEP>`, and `<EOS>` in the same way.

## 6. Token Encoding and Sequence Packing

`modeling.ipynb` encodes the pretraining text into integer token IDs and writes them to `pretrrained.bin` as `uint16` values. The file contains 157,201,847 token IDs.

For pretraining, the implementation randomly selects 512-token blocks from the token stream. This is a random block-window approach rather than a formal sequence-packing implementation.

For SFT, the notebook pads each conversation to a fixed length of 512 tokens. This is related to batching but is not standard sequence packing. It uses more memory because padding tokens are included and only response tokens contribute to the masked training loss.

### What Sequence Packing Means

Sequence packing means removing padding by packing multiple short examples into one fixed-length context and using boundaries or attention masks to prevent examples from attending to each other. It improves GPU/accelerator utilization.

This project does not implement true cross-example sequence packing. It pads examples to 512 tokens for SFT and DPO and packs pretraining blocks directly from a single token stream. Padding masks are used for SFT and DPO instead of sequence-packing metadata.

## 7. Model Architecture

The architecture is implemented in `modeling.ipynb`.

It contains:

- a token embedding table;
- 12 decoder blocks;
- RMS normalization;
- multi-head latent attention;
- RoPE for rotating positional information;
- SwiGLU feed-forward layers;
- an output linear projection tied to the embedding table.

The exact parameter count is 97.08 million.

## 8. Pretraining

Pretraining is the first and longest training stage. The model learns next-token prediction:

```text
Given previous tokens, predict the next token.
```

The training objective is masked or standard cross-entropy over a 512-token block.

The notebook ran for 50,000 steps with a batch size of 16 and logged 50 weight checkpoints at 1,000-step intervals. The first recorded loss was 6.4354 and the final recorded loss was 3.5371.

This decrease indicates that the model learned useful token and document patterns, but it is not a human-level accuracy metric. A perplexity value could be calculated from cross-entropy, for example `exp(loss)`, but no separate held-out perplexity evaluation is recorded.

## 9. Supervised Fine-Tuning

Supervised Fine-Tuning (SFT) teaches the pretrained model to follow an input-to-output pattern. The training data is stored in `sftchat.txt` with `<SOS>`, `<SEP>`, and `<EOS>` markers.

### Instruction Tuning

Instruction tuning trains the model on `(instruction, answer)` pairs.

This project uses:

- `teknium/OpenHermes-2.5`;
- `tatsu-lab/alpaca`.

The first 70,000 OpenHermes examples with a human user turn and GPT assistant turn are collected. Alpaca examples are then appended until the dataset reaches 100,000 pairs. The actual saved count is 99,177 pairs.

For every line:

- text before `<SEP>` is the prompt;
- text after `<SEP>` is the assistant response;
- prompt tokens are masked;
- response tokens contribute to the cross-entropy loss.

This is the instruction-tuning part of this project.

### Classification Fine-Tuning

Classification fine-tuning normally replaces or adapts the language-model output head to predict a fixed label, for example:

```text
input text -> positive / negative / neutral
```

It usually uses a cross-entropy classifier objective and a labeled dataset.

This project does **not** implement classification fine-tuning. Its SFT objective remains next-token prediction on full generated responses, while the loss mask prevents prompt tokens from contributing.

## 10. SFT Training Configuration

The SFT stage ran for 12,000 steps with:

- batch size 16;
- context length 512;
- bfloat16 model weights;
- AdamW optimization;
- a warmup learning-rate schedule followed by cosine decay;
- response-only masking.

The first recorded loss was 3.1212 and the final recorded loss was 2.5386.

The notebook also demonstrates qualitative chat output after SFT.

## 11. Direct Preference Optimization

DPO is the final alignment stage in this project.

Instead of training against a separate reward model, DPO directly compares:

- a chosen response;
- a rejected response.

The objective increases the policy model's preference for the chosen response relative to a frozen reference model.

The DPO implementation uses:

- `HuggingFaceH4/ultrafeedback_binarized`;
- the `train_prefs` split;
- ASCII-only English filtering;
- removal of prompts containing Persian or translation instructions;
- paired `<SOS> ... <SEP> ... <EOS>` formatting;
- only chosen/rejected examples shorter than 500 characters.

The dataset-preparation notebook saved 21,037 pairs. After tokenizing and filtering against the 512-token limit, `modeling.ipynb` prepared 17,220 pairs and skipped 3,817 overlength pairs.

The DPO loss is:

```text
softplus(-beta * [(chosen_policy - rejected_policy)
                  - (chosen_reference - rejected_reference)])
```

The reference model is frozen. Only the policy model receives gradients.

The notebook records DPO training loss and evaluates DPO against SFT. The training loss is not itself an accuracy score.

## 12. Model Evaluation

### 12.1 Training Loss

| Stage | Recorded Metric | Initial or Final Result |
|---|---|---:|
| Pretraining | Cross-entropy loss | 6.4354 initial, 3.5371 final |
| SFT | Cross-entropy loss | 3.1212 initial, 2.5386 final |
| DPO | Preference loss | 0.693147 at step 1; train 0.479620 and diagnostic eval 0.396735 at step 200 |

The DPO diagnostic eval loss and margin are computed on a fixed 32-pair slice from the training data, not a held-out set. Training loss is measured on changing minibatches, so it can fluctuate and should not be read as held-out performance.

### 12.2 DPO Reward-Margin Pair Check

The notebook compares policy and reference log-probabilities for chosen and rejected answers. It reports a pair as correct when the DPO-adjusted reward margin for the chosen answer is positive:

```text
margin = (policy_chosen - reference_chosen)
       - (policy_rejected - reference_rejected)
```

Recorded result:

| Evaluation set | Prepared pairs | Skipped as overlength | Reward accuracy | Average margin |
|---|---:|---:|---:|---:|
| Last 500 DPO examples | 413 | 87 | 76.51% | 0.0387 |

This is **pairwise preference/reward accuracy**, not general question-answering accuracy. The earlier saved notebook output showed zero; reloading the saved DPO policy and SFT reference checkpoints and rerunning the check produced the result above. It evaluates examples from the same DPO dataset used to construct training data, not a held-out test set, so it should not be treated as a generalization score.

### 12.3 SFT-versus-DPO LLM-as-a-Judge

The notebook generates SFT and DPO answers for the same 10 prompts and asks `mlx-community/Qwen2.5-3B-Instruct-4bit` to choose the more helpful, clear, fluent, and relevant answer. Response order is randomly swapped before judging.

Recorded result:

| Prompts | DPO wins | SFT wins | Ties | DPO win rate |
|---:|---:|---:|---:|---:|
| 10 | 4 | 6 | 0 | 40.0% |

This is a small, subjective LLM-judge comparison, not a human evaluation or statistically strong benchmark. The result is only evidence from these 10 prompts; more prompts, repeated judge runs, and human review would be needed for a reliable broad claim.

### 12.4 Qualitative Generation Checks

The notebook generates answers from the pretrained, SFT, and DPO checkpoints for the same prompt (“Give three ways to stay healthy.”) and displays them in a Markdown comparison table. These examples are qualitative, not a numeric accuracy metric.


## 13. Final Summary

This project demonstrates an end-to-end LLM workflow:

1. obtain and filter data;
2. train a 30,000-token BPE tokenizer;
3. encode text into token IDs;
4. pretrain a 97.08M parameter decoder-only model;
5. fine-tune it on 99,177 instruction examples;
6. align it with 17,220 usable preference pairs;
7. save checkpoints and compare generated responses.

The implementation is suitable as an educational from-scratch LLM project. It includes DPO, a small LLM-as-a-judge comparison, and qualitative generation examples, but it is not yet benchmark-complete: the DPO margin check needs debugging, held-out evaluation and broader testing are missing, and wall-clock resource usage is not measured.
