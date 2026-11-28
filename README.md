# Text Generation with GPT

Fine-tuning DistilGPT-2 on the Tiny Shakespeare dataset so that, given a prompt, it generates text that mimics Shakespearean dialogue and style. The whole project was trained on a CPU (no GPU).

## Overview

| Item | Details |
|---|---|
| Model | DistilGPT-2 (82M parameters) via Hugging Face Transformers |
| Dataset | Tiny Shakespeare (~1 MB of Shakespeare's plays) |
| Task | Causal language modeling (next-token prediction) |
| Hardware | CPU only |
| Goal | Generate coherent, contextually relevant text that follows the style and structure of the training data |

## Project structure

```
text-generation-with-gpt/
├── README.md
├── requirements.txt
├── prepare_data.py      # downloads Tiny Shakespeare to data/train.txt
├── train.py             # fine-tunes the model and reports perplexity
├── generate.py          # generates samples with 5 decoding strategies
├── results/
│   ├── before.txt       # samples from base distilgpt2
│   └── after.txt        # samples from the fine-tuned model
└── data/
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
torch
transformers
datasets
accelerate
requests
```

## Usage

```bash
python prepare_data.py                          # download dataset
mkdir results
python generate.py distilgpt2 > results/before.txt   # baseline samples
python train.py                                 # fine-tune (set QUICK_TEST = False)
python generate.py my-gpt2 > results/after.txt  # fine-tuned samples
```

## Method

1. **Data:** `data/train.txt` is loaded as plain text, empty lines are removed, and the data is split 90% train / 10% validation (29,499 training lines, 3,278 validation lines).
2. **Tokenization:** each line is tokenized with the GPT-2 tokenizer with its newline kept, so the model learns the line breaks and speaker layout. Tokens are then grouped into blocks of 128 tokens.
3. **Training:** the model is fine-tuned with the Hugging Face `Trainer`.

| Hyperparameter | Value |
|---|---|
| Base model | `distilgpt2` |
| Block size | 128 tokens |
| Epochs | 2 |
| Batch size | 4 (gradient accumulation 2, effective batch 8) |
| Learning rate | 5e-5 (linear decay) |
| Weight decay | 0.01 |
| Precision | fp32 (fp16 is not available on CPU) |
| Training time | about 2 h 45 min on CPU (578 steps) |

4. **Evaluation:** perplexity on the held-out validation split, computed as `exp(eval_loss)`, before and after fine-tuning.
5. **Generation:** the same three prompts are used with the base and the fine-tuned model, each with five decoding strategies (see `generate.py`), generating up to 80 new tokens.

## Results

### Perplexity (lower is better)

| Run | Training data | Base perplexity | Fine-tuned perplexity |
|---|---|---|---|
| Quick test (pipeline check) | 200 blocks, 2 epochs | 163.46 | 92.24 |
| **Full run** | **Full dataset, 2 epochs** | **160.15** | **55.71** |

The full run reduces validation perplexity by about 65% (160.15 to 55.71). Validation loss went from 4.06 after epoch 1 to 4.02 after epoch 2, so the second epoch gave only a small further gain. The base perplexity differs slightly between the two runs because the quick test was evaluated on a smaller validation slice.

### Sample output

**Prompt:** `KING HENRY:\nOnce more unto` (top-p 0.95, temperature 0.8)

**Before (base distilgpt2):**

```
KING HENRY:
Once more unto the God, for I say unto you, I am the God of the world.
So, the words, those words are true, and I am the God of the world, and you
know, the God of the world, and you know, the God of the world, ...
```

**After (fine-tuned):**

```
KING HENRY:
Once more unto him.
Now, with my grace, be sure of your soul
And, I have been with you all my life.
I should have said, 'tis not so.
So I will not give the king his crown,
KING RICHARD III:
But, with a wink, you will know nothing.
```

**Prompt:** `First Citizen:\nBefore we proceed` (top-p 0.95, temperature 0.8)

- **Before:** drifts into modern game-tutorial text ("let's begin with the basics of the process... the player is assigned...").
- **After:** `First Citizen: Before we proceed, I will set you straight. DUKE VINCENTIO: But he is not a man to blame. The king would not have been so mad;`

### What changed after fine-tuning

**Base model**
- Ignores the play format and drifts into modern web-style text (game tutorials, crowdfunding, religious passages).
- Falls into loops, for example "I am a man" and "unto the Lord" repeated.

**Fine-tuned model**
- Produces play structure: capitalized speaker labels followed by short verse-like lines.
- Uses characters from the plays (Duke Vincentio, Queen Margaret, Petruchio, Lucio, Coriolanus, Baptista).
- Uses archaic language ("thou shalt", "thy", "hath", "'tis not so").
- Stays inside the theatrical setting instead of drifting to unrelated topics.

## Decoding strategies compared

| Setting | Parameters | Observation |
|---|---|---|
| Greedy | `do_sample=False` | Worst. Falls into loops such as "And, as I have said, I will not be so" repeated until the token limit. Happens in both models. |
| Beam search | `num_beams=5`, `no_repeat_ngram_size=2` | Avoids loops and reads fluently, but wanders and mixes names oddly (e.g. "KING HENRY VI DUKE OF AUMERLE OF YORK"). The base model produced long, bland modern paragraphs. |
| Temperature 0.5 | `top_k=50` | Safe and well structured, but repeats phrases ("I will not do this; I will not do this", "princely princely prince"). |
| Temperature 1.2 | `top_k=50` | Most creative and most archaic, but least coherent, with broken grammar and invented words. |
| Top-p 0.95 | `temperature=0.8` | Best balance. Keeps the style, gives varied lines, and mostly sensible sentences. |

## Limitations

- **Style is learned better than meaning.** Lines such as "what light is the light?" sound plausible but do not follow a clear thought. Coherence across several lines is weak.
- **Mixed-up characters.** The model blends play names and titles because it has no notion of who is speaking to whom.
- **Repetition under greedy decoding** remains even after fine-tuning.
- **Small model and short training.** DistilGPT-2 (82M parameters) trained for 2 epochs on CPU, and a final perplexity of 55.71 is still high.
- **Small, single-domain dataset.** About 1 MB of text limits vocabulary and variety.
- **Single run.** Results come from one training run and one sample per setting, so the qualitative comparison is illustrative rather than statistically rigorous.

## Future work

- Train for more epochs and use `gpt2` or `gpt2-medium` on a GPU (for example Google Colab).
- Use a larger or cleaner corpus, or combine several Shakespeare works.
- Add repetition penalties and tune `top_p` and temperature.
- Evaluate with more prompts and human ratings of style and coherence.

## References

- [How to generate text: using different decoding methods for language generation with Transformers](https://huggingface.co/blog/how-to-generate)
- Tiny Shakespeare dataset, Andrej Karpathy (`char-rnn`)
- Hugging Face Transformers and Datasets documentation
