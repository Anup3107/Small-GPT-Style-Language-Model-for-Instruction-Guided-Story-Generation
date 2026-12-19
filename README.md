# Shatakshi GPT

**A 29-million-parameter GPT-style language model, built from scratch: data, tokenizer, architecture, pre-training, instruction tuning and a web demo.**

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![Model](https://img.shields.io/badge/Parameters-29.1M-green) ![Status](https://img.shields.io/badge/Status-Learning%20project-orange)

Shatakshi GPT is an end-to-end learning project. Instead of calling a hosted model through an API, every stage of building a language model was done by hand on free resources: a custom tokenizer, a decoder-only Transformer written in PyTorch, pre-training on a free Kaggle GPU, two rounds of instruction tuning, and a small web app that serves the model.

> **What it is:** a small model that writes short, simple English stories in the style of children's reading material.
> **What it is not:** a general-purpose chatbot. It does not answer questions, does not know facts about the world, and has no safety alignment. See [Limitations](#limitations).

---

## Table of contents

1. [Live demo](#live-demo)
2. [Key facts](#key-facts)
3. [How it works](#how-it-works)
4. [Model architecture](#model-architecture)
5. [Data and tokenizer](#data-and-tokenizer)
6. [Pre-training](#pre-training)
7. [Instruction tuning](#instruction-tuning)
8. [Sample outputs](#sample-outputs)
9. [Project layout](#project-layout)
10. [Quick start (run the model locally)](#quick-start-run-the-model-locally)
11. [Reproducing the training](#reproducing-the-training)
12. [Deployment (Hugging Face + Vercel)](#deployment-hugging-face--vercel)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)
15. [Roadmap](#roadmap)
16. [Data, licence and ethics](#data-licence-and-ethics)
17. [References](#references)
18. [Author and acknowledgements](#author-and-acknowledgements)

---

## Live demo

- **Web app:** https://shatakshi-ai.vercel.app
- **Model backend:** a Gradio app on Hugging Face Spaces (free tier). The first request after a long idle period can take one to two minutes while the Space wakes up.

Type an instruction such as:

```text
Write a short story about a cat named Luna. Include some dialogue.
```

## Key facts

| Item | Value |
|---|---|
| Parameters | 29,106,688 (about 29.1 M) |
| Architecture | Decoder-only Transformer: 8 layers, 8 heads, 512-dim embeddings, RoPE, RMSNorm, SwiGLU, tied embeddings |
| Context length | 256 tokens |
| Tokenizer | Byte-level BPE, 8,192 tokens, trained from scratch |
| Pre-training data | TinyStories subset: 490.5 MB, 554,794 stories, 121.4 M training tokens |
| Pre-training | 4,000 steps, about 524 M tokens, Kaggle Tesla T4, FP16, about 3.1 to 3.7 hours |
| Validation loss | about 1.39 (perplexity about 4.0) |
| Instruction tuning | Two stages (SFT v1 and SFT v2), loss on response tokens only |
| Checkpoint size | about 112 to 116 MB |
| Runs on | A laptop CPU (no GPU needed for inference) |

## How it works

```mermaid
flowchart LR
  A[TinyStories text] --> B[Clean and split by story]
  B --> C[Byte-level BPE tokenizer, 8192 tokens]
  C --> D[train.bin and val.bin]
  D --> E[Pre-training: 29.1M GPT on Kaggle T4]
  E --> F[Instruction tuning: SFT v1 and v2]
  F --> G[Hugging Face Space: Gradio app]
  G --> H[Vercel API route: /api/chat]
  H --> I[Web UI]
```

1. **Data:** about 500 MB of TinyStories text was streamed from the Hugging Face Hub.
2. **Tokenizer:** a byte-level BPE tokenizer with an 8,192-token vocabulary was trained on the training stories only.
3. **Binary files:** all tokens were stored as `uint16` in `train.bin` and `val.bin` (memory-mapped during training).
4. **Pre-training:** the model learns next-token prediction on random 256-token windows.
5. **Instruction tuning:** the pre-trained model is fine-tuned on instruction and story pairs so it follows prompts like "Write a short story about a dog named Max."
6. **Serving:** the tuned checkpoint is served by a Gradio app on a Hugging Face Space, and a Vercel API route forwards requests from the web page to it.

## Model architecture

| Setting | Value |
|---|---|
| Layers | 8 |
| Attention heads / head size | 8 / 64 |
| Embedding dimension | 512 |
| Feed-forward | SwiGLU, hidden size 1,344 |
| Position encoding | Rotary embeddings (RoPE), base 10,000 |
| Normalization | RMSNorm (pre-norm), epsilon 1e-6 |
| Bias terms / dropout | None / none |
| Embedding and output layer | Weights tied |
| Initialization | Normal(0, 0.02); residual projections scaled by 1/sqrt(2 x layers) |

Parameter count: embedding 4,194,304 + 8 layers x 3,113,984 (attention 1,048,576 + SwiGLU 2,064,384 + norms 1,024) + final norm 512 = **29,106,688**.

## Data and tokenizer

| Statistic | Value |
|---|---|
| Source | TinyStories (synthetic short stories written by large language models) |
| Text size used | 490.5 MB |
| Stories | 554,794 (549,247 train, 5,547 validation, split by story) |
| Training tokens | 121,448,378 |
| Validation tokens | 1,257,123 |
| Vocabulary | 8,192 (byte-level BPE, special token `<|endoftext|>`) |
| Approx. bytes per token | 4.0 |

Known data issue: the original TinyStories text contains some encoding artefacts (for example `â€™` instead of an apostrophe) and a few missing spaces between words. The artefacts were repaired for instruction tuning (SFT v2) but remain in the pre-training data.

## Pre-training

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 (matrices only) |
| Learning rate | 8e-4 peak, 8e-5 minimum, 200 warm-up steps, cosine decay |
| Batch | 64 sequences x 256 tokens x 8 accumulation steps = 131,072 tokens per step |
| Steps | 4,000 (about 4.3 epochs over the data) |
| Gradient clipping | 1.0 |
| Precision | FP16 with gradient scaling (the T4 has no BF16 support) |
| Evaluation | Every 250 steps on 100 batches; best checkpoint saved |

Selected points from the training log:

| Step | Train loss | Validation loss |
|---:|---:|---:|
| 0 | 9.09 | 9.09 |
| 250 | 2.27 | 2.24 |
| 1,000 | 1.64 | 1.64 |
| 2,000 | 1.48 | 1.50 |
| 3,000 to 3,750 | about 1.35 | 1.40 |
| 4,000 | 1.34 | 1.40 |

The released checkpoint reports a validation loss of 1.3918 at step 4,000, which is a perplexity of about 4.0. Train and validation loss stay within about 0.06 of each other, so there is no strong over-fitting.

### First attempt (for context)

A first model with about 1.8 M parameters, trained on about 10 MB of text with a batch of only 512 tokens per step, gave poor output. Diagnosis: too little data, a tiny batch, and repeated training on one small file. Moving to about 122 M training tokens and a 29 M-parameter model fixed this, which is the main lesson of the project.

## Instruction tuning

Both stages start from the pre-trained checkpoint and use this text template. The loss is computed only on the response tokens:

```text
### Instruction:
Write a short story about a cat named Luna.

### Response:
Once upon a time, there was a clever cat named Luna. ...<|endoftext|>
```

### SFT v1: simple instructions

- 40,000 training examples built from the TinyStories stories ("a girl named Lily" becomes the instruction "Write a short story about a girl named Lily.").
- 2 epochs, batch 32, learning rate 1e-4 to 1e-5.
- Response-only validation loss: **1.277 to 1.133**.
- Result: the model reliably follows the "animal and name" pattern, including new names and animals, but ignores extra details in the prompt (for example "who finds a bone").

### SFT v2: instructions with verifiable constraints

- 50,000 training examples. Each instruction can add constraints that are **true for the story**: a required word, "Include some dialogue" or "Do not use any dialogue", "End the story with a lesson", and a length hint.
- Five words (`bone`, `castle`, `pizza`, `drum`, `rocket`) were never used as required words in training, to test generalization.
- 3,124 steps, response-only validation loss **1.4914 to 1.3581**.

Instruction-following measurement (rule-based checks on generated stories; 8 prompts per category before, 25 after; roughly plus or minus 10 points of noise):

| Test | Base model | After SFT v2 |
|---|---:|---:|
| Character name appears in story | 0 to 3 of 8 | 24 to 25 of 25 |
| Dialogue requested | 62% | **84%** |
| "No dialogue" requested (no quotation marks) | 50% | **72%** |
| Two required words (seen words) | 0% | 8% |
| One required word never seen in training | 12% | 0% |
| Lesson at the end | 38% | 28% |
| Under 80 words | 100%* | 4% |

\* The base model's 100% on length is an artefact: it often stopped after a few meaningless words, which is not real instruction following.

**Takeaway:** a 29 M-parameter model learns the format, the character slots and dialogue control, but not required words, lessons or length. The likely reasons (a hypothesis, not proven here) are that these constraints give a very weak training signal (a single token among about 200) and that the model is small.

## Sample outputs

Prompt: `Write a short story about a frog called Pip.`

```text
Once upon a time, there was a little frog named Pip. Pip loved to jump around and
play all day long. One day, Pip saw a shiny rock in the pond. ...
```

Prompts outside the training pattern (for example "Write a poem about the moon.") produce an unrelated story. This is expected for a model trained only on story prompts.

## Project layout

> Edit this section to match your repositories. The model files below are the ones used by the Hugging Face Space.

```text
.
├── README.md
├── web/                        # Vercel project (front end)
│   ├── index.html              # chat / story page
│   └── api/
│       └── chat.js             # serverless route: forwards requests to the model Space
└── space/                      # Hugging Face Space (Gradio app)
    ├── app.py                  # Gradio UI and generate function
    ├── model.py                # GPT model definition (same as training)
    ├── requirements.txt
    ├── tokenizer_v1.json       # byte-level BPE tokenizer
    └── shatakshi_sft.pt        # instruction-tuned weights (about 116 MB, not stored on GitHub)
```

GitHub rejects files larger than 100 MB, so the weights live on Hugging Face and are not committed to this repository.

## Quick start (run the model locally)

Requirements: Python 3.10 or newer. A GPU is not needed.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install torch tokenizers numpy
```

1. Download `shatakshi_sft.pt` and `tokenizer_v1.json` from the Hugging Face Space (Files tab) into the project folder.
2. Run the inference script:

```bash
python generate_sft.py
```

3. Type an instruction in the same style as the training data:

```text
Instruction: Write a short story about a dog named Max. The story must include the word "park".
```

The script loads the checkpoint, wraps your text in the instruction template, and samples tokens (temperature 0.7, top-k 40) until the model produces its end-of-text token. The first printed line shows which checkpoint was loaded (step and validation loss), which is a quick check that you have the right file.

## Reproducing the training

The whole pipeline uses free tools. Approximate order:

1. **Download data:** stream about 500 MB of TinyStories with the Hugging Face `datasets` library (`download_data.py`).
2. **Prepare data:** train the tokenizer, split by story and write `train.bin`, `val.bin` and `tokenizer_v1.json` (`prepare_data.py`).
3. **Upload to Kaggle:** create a private Kaggle dataset with the three files.
4. **Pre-train:** run the training script in a Kaggle notebook with a **GPU T4** accelerator, FP16 and the hyperparameters above. Use *Save and Run All (Commit)* so that the run continues when your laptop is off.
5. **Download** `shatakshi_best.pt` from the notebook version's Output tab.
6. **Instruction tune:** upload the checkpoint as a second Kaggle dataset and run the SFT script (v1, then v2). The v2 script also prints the instruction-following measurement table.
7. **Test locally** with `generate_sft.py`.

Total cost: zero. Total GPU time: about 4 hours for pre-training and about 10 to 15 minutes per SFT stage.

## Deployment (Hugging Face + Vercel)

**Model backend (Hugging Face Space, Gradio):** the Space loads the checkpoint once at start-up and exposes a `generate(instruction, max_new_tokens, temperature, top_k)` function.

**Web front end (Vercel):** a static page plus a serverless route (`/api/chat`) that forwards the request to the Space and returns the story. The route should send a Hugging Face token when the Space is private.

Environment variables (set them in **Vercel, Settings, Environment Variables**, never in the code):

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face access token (read permission) for private Spaces |
| `HF_SPACE_URL` | URL or id of the model Space |

Security notes: never commit tokens or `.env` files; add them to `.gitignore`; and do not expose the token to browser code.

## Troubleshooting

| Symptom | Likely causes and checks |
|---|---|
| `Can't reach the model right now (HTTP 502)` on the web page | The route could not get a valid answer from the Space. Check: (1) is the Space status **Running** (free Spaces sleep after about 48 hours of inactivity and wake on the next visit); (2) is `HF_TOKEN` set in Vercel and sent by `api/chat.js` (required for a private Space); (3) is `HF_SPACE_URL` correct; (4) if the Space uses ZeroGPU, is the GPU quota exhausted (unauthenticated requests get a stricter quota). Look at **Vercel, Logs, Request Logs** and the Space **Logs** tab. |
| First request is very slow | The Space is waking up. Wait one to two minutes and retry. |
| `Loaded step 0` and random words when running locally | A very early checkpoint was loaded. Download the final `.pt` again. |
| Checkpoint downloaded as a folder or zip | Some browsers unpack `.pt` files, which are zip archives. Re-download the single file, or re-zip the folder as `shatakshi_sft.pt`. |
| `No module named 'torch'` | The virtual environment is not active. Run `source .venv/bin/activate`, then `python -m pip install torch tokenizers numpy`. |
| `Tokenizer.from_file` error | `tokenizer_v1.json` is missing from the working directory. |

## Limitations

- **Narrow domain:** trained only on simple, synthetic children's stories. It knows nothing about the real world and answers "how are you" or "India is a" with a story.
- **English only:** the tokenizer and data are English. Hindi and Hinglish are not supported.
- **Weak instruction following:** reliable for animal, name and dialogue; unreliable for required words, lessons and length.
- **Logic errors and repetition:** stories can contain inconsistencies and repeated phrases, typical for a 29 M model.
- **No safety alignment:** the model has not been aligned or filtered. A few training stories contain mild conflict, and outputs must be reviewed before they are shown to children.
- **Small evaluation:** the measurements use few samples, one training seed and rule-based checks, so differences of about 10 points are noise.
- **Data artefacts:** encoding artefacts and missing spaces from the source data can appear in the output.

## Roadmap

- [ ] Clean the pre-training data (encoding artefacts, missing spaces) and retrain.
- [ ] Make the required-word constraint easier to learn (for example, words that appear early in the story) and re-measure.
- [ ] Train 15 M, 29 M and 60 M models to plot loss against size (scaling-law experiment).
- [ ] Hindi / Hinglish tokenizer and corpus.
- [ ] KV-cache and quantization for faster CPU inference.
- [ ] Fine-tune an open model with LoRA for a more useful assistant.
- [ ] Better web error messages ("model is waking up, retry in a minute").

## Data, licence and ethics

- **Dataset:** TinyStories by Ronen Eldan and Yuanzhi Li. The stories were generated by large language models. Check the dataset card on Hugging Face for its licence and terms before any commercial use.
- **Model weights and code licence:** *choose a licence for your own code and weights (for example MIT) and add a `LICENSE` file.*
- **AI assistance:** an AI assistant (Claude by Anthropic) was used for guidance, code drafting and debugging. All experiments were run, observed and reported by the author.
- **Responsible use:** this is a learning project. It is not suitable for production, for factual questions, or for unsupervised use with children.

## References

1. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
2. Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.
3. Kaplan et al., *Scaling Laws for Neural Language Models*, arXiv:2001.08361, 2020.
4. Hoffmann et al., *Training Compute-Optimal Large Language Models*, arXiv:2203.15556, 2022.
5. Eldan and Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*, arXiv:2305.07759, 2023.
6. Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (BPE), ACL 2016.
7. Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, arXiv:2104.09864.
8. Zhang and Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019.
9. Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202, 2020.
10. Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (AdamW), ICLR 2019.
11. Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback*, NeurIPS 2022.
12. Karpathy, *nanoGPT*, https://github.com/karpathy/nanoGPT.

## Author and acknowledgements

Built by **<your name>** ([@Anup3107](https://github.com/Anup3107)) as a hands-on project to understand how language models are built.

Thanks to the TinyStories authors, the PyTorch and Hugging Face open-source communities, and Kaggle for the free GPU time.
