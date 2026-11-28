import math
import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
            TrainingArguments, DataCollatorForLanguageModeling)

MODEL_NAME = "distilgpt2"
BLOCK_SIZE = 128
EPOCHS = 2
OUTPUT_DIR = "my-gpt2"
QUICK_TEST = False      # set to False for the full run

if __name__ == "__main__":
    torch.set_num_threads(torch.get_num_threads())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("text", data_files={"train": "data/train.txt"})
    dataset = dataset.filter(lambda x: len(x["text"].strip()) > 0)
    dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)

    def tokenize(batch):
        return tokenizer([t + "\n" for t in batch["text"]])

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

    def group_texts(examples):
        concat = {k: sum(examples[k], []) for k in examples}
        total = (len(concat["input_ids"]) // BLOCK_SIZE) * BLOCK_SIZE
        result = {k: [t[i:i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]
            for k, t in concat.items()}
        result["labels"] = result["input_ids"].copy()
        return result

    lm_dataset = tokenized.map(group_texts, batched=True)

    if QUICK_TEST:
        lm_dataset["train"] = lm_dataset["train"].select(range(200))
        lm_dataset["test"] = lm_dataset["test"].select(range(50))

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    args = TrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=0.01,
        eval_strategy="epoch",       # "evaluation_strategy" on older versions
        save_strategy="epoch",
        fp16=False,
        logging_steps=20,
        report_to="none",
        dataloader_num_workers=0,
        use_cpu=True,                # "no_cuda=True" on older versions
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=lm_dataset["train"],
        eval_dataset=lm_dataset["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    base_loss = trainer.evaluate()["eval_loss"]
    print(f"Base perplexity: {math.exp(base_loss):.2f}")

    trainer.train()

    tuned_loss = trainer.evaluate()["eval_loss"]
    print(f"Fine-tuned perplexity: {math.exp(tuned_loss):.2f}")

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}/")