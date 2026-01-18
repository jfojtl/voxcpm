#!/usr/bin/env python3
"""
Script to fine-tune Gemma 3 1B on Czech transcripts from Mozilla Common Voice.
Assumes the dataset is downloaded locally (e.g., from Hugging Face).
"""

import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset

def main():
    # Model and tokenizer
    model_name = "google/gemma-3-1b-it"  # Correct ID for Gemma 3 1B instruction-tuned
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,  # Use bfloat16 for memory efficiency
        device_map="auto",  # Auto-detect device (MPS for Mac, CUDA for GPU)
    )

    # Add pad token if missing (Gemma might need this)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset (assuming local Common Voice Czech)
    dataset_path = "./assets/cv-corpus-24.0-2025-12-05/cs"
    dataset = load_dataset("csv", data_files={"train": os.path.join(dataset_path, "train.tsv")}, sep="\t")

    # Preprocess: Extract and tokenize transcripts
    def tokenize_function(examples):
        # Assuming 'sentence' column for transcripts; adjust if different
        texts = examples["sentence"]  # Change to your column name
        return tokenizer(texts, truncation=True, padding="max_length", max_length=512)

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset["train"].column_names)

    # Limit for testing (set to None for full training)
    limit = 1000  # Change to None to use full dataset
    if limit is not None:
        tokenized_dataset["train"] = tokenized_dataset["train"].select(range(min(limit, len(tokenized_dataset["train"]))))

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir="./gemma3_finetuned_czech",
        num_train_epochs=2,  # Adjust epochs
        per_device_train_batch_size=2,  # Small batch for 16GB RAM
        gradient_accumulation_steps=4,  # Effective batch size 8
        learning_rate=1e-5,
        weight_decay=0.01,
        warmup_steps=100,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        eval_strategy="no",  # No eval for simplicity
        fp16=False,  # Use bfloat16 instead
        bf16=True,  # Enable bfloat16
        dataloader_num_workers=0,  # For Mac compatibility
        report_to="none",  # Disable wandb/tensorboard
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        data_collator=data_collator,
    )

    # Train
    trainer.train()

    # Save model
    trainer.save_model("./gemma3_finetuned_czech_final")

if __name__ == "__main__":
    main()
