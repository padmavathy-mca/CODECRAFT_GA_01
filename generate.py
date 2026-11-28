import sys
from transformers import pipeline

model_path = sys.argv[1] if len(sys.argv) > 1 else "my-gpt2"   # "gpt2" for the base model

PROMPTS = [
    "ROMEO:\nBut soft, what light",
    "First Citizen:\nBefore we proceed",
    "KING HENRY:\nOnce more unto",
]

SETTINGS = {
    "greedy":      dict(do_sample=False),
    "beam_search": dict(do_sample=False, num_beams=5, no_repeat_ngram_size=2),
    "temp_0.5":    dict(do_sample=True, temperature=0.5, top_k=50),
    "temp_1.2":    dict(do_sample=True, temperature=1.2, top_k=50),
    "top_p_0.95":  dict(do_sample=True, top_p=0.95, temperature=0.8),
}

gen = pipeline("text-generation", model=model_path)

for prompt in PROMPTS:
    print("=" * 70)
    print("PROMPT:", repr(prompt))
    for name, cfg in SETTINGS.items():
        out = gen(prompt, max_new_tokens=80, pad_token_id=50256, **cfg)
        print(f"\n--- {name} ---\n{out[0]['generated_text']}")