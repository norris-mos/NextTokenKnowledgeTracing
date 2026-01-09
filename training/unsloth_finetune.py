import argparse
import json
import os
import random
from typing import List

from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template

import numpy as np
import torch
from datasets import DatasetDict, load_from_disk
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from trl import SFTTrainer


class CorrectnessDataCollatorForSeq2Seq(DataCollatorForSeq2Seq):
    """Mask everything except content inside <cr>...</cr> spans."""

    def __init__(self, tokenizer, **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.cr_start_patterns = self._build_patterns(
            tokenizer,
            ["<cr>", " <cr>", "\n<cr>", "\n <cr>", "\t<cr>", "\t <cr>"],
        )
        self.cr_end_patterns = self._build_patterns(
            tokenizer,
            ["</cr>", " </cr>", "\n</cr>", "\n </cr>", "\t</cr>", "\t </cr>"],
        )
        if not self.cr_start_patterns or not self.cr_end_patterns:
            raise ValueError("Unable to locate tokenizer patterns for <cr> spans.")

    def _get_token_pattern(self, tokenizer, text: str) -> List[int]:
        pattern = tokenizer.encode(text, add_special_tokens=False)
        return [token_id for token_id in pattern]

    def _build_patterns(self, tokenizer, candidates: List[str]) -> List[List[int]]:
        patterns = []
        for candidate in candidates:
            pattern = self._get_token_pattern(tokenizer, candidate)
            if pattern:
                patterns.append(pattern)
        # Deduplicate identical patterns while preserving order
        unique_patterns = []
        seen = set()
        for pattern in patterns:
            key = tuple(pattern)
            if key not in seen:
                seen.add(key)
                unique_patterns.append(pattern)
        return unique_patterns

    def _find_token_sequence(self, input_ids: torch.Tensor, target_sequence: List[int]) -> List[int]:
        positions = []
        target_len = len(target_sequence)
        for idx in range(len(input_ids) - target_len + 1):
            if input_ids[idx : idx + target_len].tolist() == target_sequence:
                positions.append(idx)
        return positions

    def _collect_positions(self, input_ids: torch.Tensor, patterns: List[List[int]]) -> List[tuple]:
        """Return sorted list of (position, pattern_length) without duplicates."""
        positions = {}
        for pattern in patterns:
            matches = self._find_token_sequence(input_ids, pattern)
            for pos in matches:
                # Keep the shortest pattern length for a given start index
                positions[pos] = min(positions.get(pos, len(pattern)), len(pattern))
        return sorted((pos, length) for pos, length in positions.items())

    def __call__(self, features):
        batch = super().__call__(features)
        input_ids = batch["input_ids"]
        labels = batch["labels"]

        for i, (input_seq, label_seq) in enumerate(zip(input_ids, labels)):
            start_positions = self._collect_positions(input_seq, self.cr_start_patterns)
            end_positions = self._collect_positions(input_seq, self.cr_end_patterns)

            labels[i] = torch.full_like(label_seq, -100)

            start_idx = 0
            end_idx = 0

            while start_idx < len(start_positions) and end_idx < len(end_positions):
                start_pos, start_len = start_positions[start_idx]
                end_pos, _ = end_positions[end_idx]

                if end_pos <= start_pos:
                    end_idx += 1
                    continue

                content_start = start_pos + start_len
                content_end = end_pos
                if content_start < content_end:
                    labels[i][content_start:content_end] = input_seq[content_start:content_end]

                start_idx += 1
                end_idx += 1

        batch["labels"] = labels
        return batch


class FullSequenceDataCollatorForSeq2Seq(DataCollatorForSeq2Seq):
    """Keep full labels but track <cr> spans for evaluation."""

    def __init__(self, tokenizer, **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.cr_start_patterns = self._build_patterns(
            tokenizer,
            ["<cr>", " <cr>", "\n<cr>", "\n <cr>", "\t<cr>", "\t <cr>"],
        )
        self.cr_end_patterns = self._build_patterns(
            tokenizer,
            ["</cr>", " </cr>", "\n</cr>", "\n </cr>", "\t</cr>", "\t </cr>"],
        )

    def _get_token_pattern(self, tokenizer, text: str) -> List[int]:
        pattern = tokenizer.encode(text, add_special_tokens=False)
        return [token_id for token_id in pattern]

    def _build_patterns(self, tokenizer, candidates: List[str]) -> List[List[int]]:
        patterns = []
        for candidate in candidates:
            pattern = self._get_token_pattern(tokenizer, candidate)
            if pattern:
                patterns.append(pattern)
        unique_patterns = []
        seen = set()
        for pattern in patterns:
            key = tuple(pattern)
            if key not in seen:
                seen.add(key)
                unique_patterns.append(pattern)
        return unique_patterns

    def _find_token_sequence(self, input_ids: torch.Tensor, target_sequence: List[int]) -> List[int]:
        positions = []
        target_len = len(target_sequence)
        for idx in range(len(input_ids) - target_len + 1):
            if input_ids[idx : idx + target_len].tolist() == target_sequence:
                positions.append(idx)
        return positions

    def _collect_positions(self, input_ids: torch.Tensor, patterns: List[List[int]]) -> List[tuple]:
        positions = {}
        for pattern in patterns:
            matches = self._find_token_sequence(input_ids, pattern)
            for pos in matches:
                positions[pos] = min(positions.get(pos, len(pattern)), len(pattern))
        return sorted((pos, length) for pos, length in positions.items())

    def __call__(self, features):
        batch = super().__call__(features)
        input_ids = batch["input_ids"]
        cr_positions = []

        for input_seq in input_ids:
            start_positions = self._collect_positions(input_seq, self.cr_start_patterns)
            end_positions = self._collect_positions(input_seq, self.cr_end_patterns)

            seq_cr_positions = []
            start_idx = 0
            end_idx = 0

            while start_idx < len(start_positions) and end_idx < len(end_positions):
                start_pos, start_len = start_positions[start_idx]
                end_pos, _ = end_positions[end_idx]

                if end_pos <= start_pos:
                    end_idx += 1
                    continue

                content_start = start_pos + start_len
                content_end = end_pos

                if content_start < content_end:
                    seq_cr_positions.append((content_start, content_end))

                start_idx += 1
                end_idx += 1

            cr_positions.append(seq_cr_positions)

        batch["cr_positions"] = cr_positions
        return batch


class UnslothFriendlySFTTrainer(SFTTrainer):
    """Wrapper around SFTTrainer that skips TRL's entropy bookkeeping for Unsloth logits."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = Trainer.compute_loss(
            self,
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )
        return (loss, outputs) if return_outputs else loss


def chat_formatting_binary(examples):
    """Convert prompts + correctness labels into chat conversations with <cr> tags."""
    system_prompt = (
        "Given the following student question and answer history, predict whether the student will "
        "answer the target question correctly or incorrectly. The target question is enclosed in "
        "<target> tags and the options are enclosed in <options> tags. Respond with \"Correct\" if "
        "you think they will answer correctly, or \"Incorrect\" if you think they will answer incorrectly."
    )
    phrase_len = len("Given the following students question and answer history: ")
    system = {"content": system_prompt, "role": "system"}

    binary_labels: List[str] = []

    if "is_correct" in examples:
        for is_correct in examples["is_correct"]:
            truthy = (
                is_correct == "1"
                or is_correct == 1
                or is_correct == "True"
                or is_correct is True
                or (isinstance(is_correct, str) and is_correct.lower() == "true")
            )
            binary_labels.append(" <cr> Correct </cr> " if truthy else " <cr> Incorrect </cr> ")
    elif "completion" in examples:
        for completion in examples["completion"]:
            label = completion.strip().lower()
            if label in {
                "correct",
                "<cr> correct </cr>",
                "true",
                "1",
                "[correct]",
                "[ correct ]",
            }:
                binary_labels.append(" <cr> Correct </cr> ")
            elif label in {
                "incorrect",
                "<cr> incorrect </cr>",
                "false",
                "0",
                "[incorrect]",
                "[ incorrect ]",
            }:
                binary_labels.append(" <cr> Incorrect </cr> ")
            else:
                raise ValueError(f"Unrecognized completion label: {completion}")
    else:
        raise KeyError("Dataset is missing both 'is_correct' and 'completion' fields required for binary formatting.")

    conversations = [
        [
            system,
            {"content": prompt[phrase_len:], "role": "user"},
            {"content": label, "role": "assistant"},
        ]
        for prompt, label in zip(examples["prompt"], binary_labels)
    ]

    return {"conversations": conversations}


def to_ntkt_chat_binary(dataset: DatasetDict, tokenizer, max_seq_length=None):
    """Format dataset splits into chat conversation inputs using <cr> tags."""
    dataset = dataset.map(chat_formatting_binary, batched=True)
    for split_name in dataset.keys():
        print(f"{split_name} split -> {len(dataset[split_name])} examples")
    return dataset


def preprocess_logits_for_metrics(logits, labels, tokenizer):
    """Extract logits for the Correct/Incorrect tokens inside <cr> spans."""
    correct_tokens = []
    incorrect_tokens = []

    for word in ["Correct", " Correct"]:
        try:
            token_id = tokenizer.encode(word, add_special_tokens=False)[0]
            correct_tokens.append(token_id)
        except Exception:
            pass

    for word in ["Incorrect", " Incorrect"]:
        try:
            token_id = tokenizer.encode(word, add_special_tokens=False)[0]
            incorrect_tokens.append(token_id)
        except Exception:
            pass

    batch_size, seq_len, vocab_size = logits.shape
    prediction_logits = []

    for batch_idx in range(batch_size):
        label_seq = labels[batch_idx]
        valid_positions = torch.where(label_seq != -100)[0]

        if len(valid_positions) > 0:
            seq_logits = logits[batch_idx, valid_positions, :].detach()
            if correct_tokens and incorrect_tokens:
                binary_logits = seq_logits[:, [incorrect_tokens[0], correct_tokens[0]]]
                prediction_logits.append(binary_logits)

    if prediction_logits:
        return torch.cat(prediction_logits, dim=0).to("cpu")
    return logits.new_empty((0, 2)).to("cpu")


def compute_metrics(eval_pred, tokenizer):
    """Compute accuracy/F1/AUC over Correct/Incorrect predictions."""
    predictions, labels = eval_pred

    correct_tokens = []
    incorrect_tokens = []

    for word in ["Correct", " Correct"]:
        try:
            token_id = tokenizer.encode(word, add_special_tokens=False)[0]
            correct_tokens.append(token_id)
        except Exception:
            pass

    for word in ["Incorrect", " Incorrect"]:
        try:
            token_id = tokenizer.encode(word, add_special_tokens=False)[0]
            incorrect_tokens.append(token_id)
        except Exception:
            pass

    correct_token_set = set(correct_tokens)
    incorrect_token_set = set(incorrect_tokens)

    prediction_probs = torch.softmax(torch.tensor(predictions), dim=1)
    binary_predictions = np.argmax(predictions, axis=1)

    binary_labels = []

    for label_seq in labels:
        valid_tokens = label_seq[label_seq != -100]
        for token in valid_tokens:
            token_id = token.item()
            if token_id in correct_token_set:
                binary_labels.append(1)
            elif token_id in incorrect_token_set:
                binary_labels.append(0)

    if not binary_labels:
        return {"accuracy": 0.0, "f1": 0.0, "auc": 0.0}

    binary_labels = np.array(binary_labels)
    min_len = min(len(binary_predictions), len(binary_labels))
    binary_predictions = binary_predictions[:min_len]
    binary_labels = binary_labels[:min_len]
    prediction_probs = prediction_probs[:min_len]

    accuracy = accuracy_score(binary_labels, binary_predictions)
    f1 = f1_score(binary_labels, binary_predictions, average="binary", zero_division=0)
    auc = 0.0

    if len(np.unique(binary_labels)) > 1:
        try:
            correct_probs = prediction_probs[:, 1].numpy()
            auc = roc_auc_score(binary_labels, correct_probs)
        except ValueError:
            pass

    return {
        "accuracy": accuracy,
        "f1": f1,
        "auc": auc,
    }


def str_to_bool(value, default=False):
    """Utility to coerce configurations into booleans."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return default


class NTKTUnslothRaw:
    """Class-based orchestrator for raw NTKT fine-tuning."""

    def __init__(self, config, seed, loss_scheme="masked", debug_limit=None):
        self.config = config
        self.seed = seed
        self.loss_scheme = loss_scheme
        self.debug_limit = debug_limit

        self.model = None
        self.tokenizer = None
        self.dataset = None
        self.data_collator = None
        self.training_args = None
        self.trainer = None
        self.output_dir = None

        self._set_random_seed()
        self.load_model_and_tokenizer()
        self.setup_peft()
        self.prepare_dataset()
        self.configure_data_collator()
        self.configure_training_args()
        self.configure_trainer()

    def _set_random_seed(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

    def load_model_and_tokenizer(self):
        """Load model/tokenizer and install chat template."""
        print(f"Loading model: {self.config['model_name']}")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config["model_name"],
            load_in_4bit=str_to_bool(self.config.get("load_in_4bit", True), True),
            max_seq_length=self.config.get("max_seq_length", 4096),
            dtype=None,
        )
        self.tokenizer = get_chat_template(
            self.tokenizer, chat_template=self.config.get("chat_template", "llama-3.1")
        )

    def setup_peft(self):
        """Attach LoRA adapters using Unsloth helpers."""
        peft_cfg = self.config.get("peft_config", {})
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=peft_cfg.get("r", 16),
            target_modules=peft_cfg.get(
                "target_modules",
                [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
            lora_alpha=peft_cfg.get("lora_alpha", 16),
            lora_dropout=peft_cfg.get("lora_dropout", 0),
            bias=peft_cfg.get("bias", "none"),
            use_gradient_checkpointing=peft_cfg.get(
                "use_gradient_checkpointing", "unsloth"
            ),
            random_state=self.seed,
            use_rslora=peft_cfg.get("use_rslora", False),
            loftq_config=peft_cfg.get("loftq_config"),
        )

    def prepare_dataset(self):
        """Load, optionally subset, and tokenize dataset."""
        dataset_path = self.config.get(
            "dataset", "/mnt/ceph_rbd/hfdatasets/EEDI_custom_efficient"
        )
        print(f"Loading dataset from {dataset_path}")
        dataset = load_from_disk(dataset_path)

        if self.debug_limit is not None:
            limit = self.debug_limit
            print(f"[Debug] Limiting each dataset split to {limit} examples")
            reduced_splits = {}
            for split_name, split_dataset in dataset.items():
                reduced_splits[split_name] = split_dataset.select(
                    range(min(limit, len(split_dataset)))
                )
            dataset = DatasetDict(reduced_splits)

        dataset = to_ntkt_chat_binary(dataset, self.tokenizer)

        if "train" in dataset:
            remove_columns = dataset["train"].column_names
        else:
            first_split = next(iter(dataset.keys()))
            remove_columns = dataset[first_split].column_names

        dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=remove_columns,
            desc="Tokenizing dataset",
        )

        self.dataset = dataset

        if (
            self.debug_limit is not None
            and "train" in self.dataset
            and len(self.dataset["train"]) > 0
        ):
            self._show_debug_sample()

    def tokenize_function(self, examples):
        """Apply chat template and tokenize text conversations."""
        convos = examples["conversations"]
        texts = [
            self.tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in convos
        ]
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=self.config.get("max_seq_length", 15000),
            return_tensors=None,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    def _show_debug_sample(self):
        """Display masking behaviour on a single training example."""
        print("[Debug] Showing masking behavior on first training example")
        first_example = self.dataset["train"][0]
        raw_text = self.tokenizer.decode(first_example["input_ids"])
        print("[Debug] Full decoded sample:\n")
        print(raw_text)
        print("\n[Debug] --- end of sample ---\n")
        debug_collator = CorrectnessDataCollatorForSeq2Seq(tokenizer=self.tokenizer)
        debug_batch = debug_collator([first_example])
        labels = debug_batch["labels"][0]
        unmasked_positions = torch.where(labels != -100)[0]
        print(f"[Debug] Unmasked positions: {unmasked_positions.tolist()}")
        print(
            f"[Debug] Unmasked tokens: {[self.tokenizer.decode([first_example['input_ids'][idx]]) for idx in unmasked_positions]}"
        )
        print(f"[Debug] Total unmasked tokens: {len(unmasked_positions)}")

    def configure_data_collator(self):
        """Build the requested loss masking strategy."""
        if self.loss_scheme == "full":
            self.data_collator = FullSequenceDataCollatorForSeq2Seq(
                tokenizer=self.tokenizer
            )
            print("Using full-sequence loss.")
        else:
            self.data_collator = CorrectnessDataCollatorForSeq2Seq(
                tokenizer=self.tokenizer
            )
            print("Using masked loss over <cr> spans.")

    def configure_training_args(self):
        """Create TrainingArguments."""
        train_args_cfg = self.config.get("training_args", {})
        self.output_dir = self.config.get("output_dir", "./outputs") + "_binary"

        self.training_args = TrainingArguments(
            per_device_train_batch_size=train_args_cfg.get(
                "per_device_train_batch_size", 1
            ),
            per_device_eval_batch_size=train_args_cfg.get(
                "per_device_eval_batch_size", 1
            ),
            gradient_accumulation_steps=train_args_cfg.get(
                "gradient_accumulation_steps", 2
            ),
            warmup_steps=train_args_cfg.get("warmup_steps", 200),
            max_steps=train_args_cfg.get("max_steps", 10000),
            learning_rate=train_args_cfg.get("learning_rate", 5e-5),
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=train_args_cfg.get("logging_steps", 50),
            optim=train_args_cfg.get("optim", "adamw_8bit"),
            weight_decay=train_args_cfg.get("weight_decay", 0.1),
            lr_scheduler_type=train_args_cfg.get("lr_scheduler_type", "cosine"),
            seed=self.seed,
            eval_strategy=train_args_cfg.get("eval_strategy", "steps"),
            eval_steps=train_args_cfg.get("eval_steps", 500),
            output_dir=self.output_dir,
            report_to=train_args_cfg.get("report_to", "wandb"),
            save_strategy="steps",
            save_steps=train_args_cfg.get("save_steps", 500),
            save_total_limit=train_args_cfg.get("save_total_limit", 2),
            load_best_model_at_end=str_to_bool(
                train_args_cfg.get("load_best_model_at_end", True), True
            ),
            metric_for_best_model=train_args_cfg.get(
                "metric_for_best_model", "eval_auc"
            ),
            greater_is_better=str_to_bool(
                train_args_cfg.get("greater_is_better", True), True
            ),
            eval_accumulation_steps=train_args_cfg.get("eval_accumulation_steps", 4),
            dataloader_pin_memory=str_to_bool(
                train_args_cfg.get("dataloader_pin_memory", False), False
            ),
            bf16_full_eval=str_to_bool(
                train_args_cfg.get("bf16_full_eval", False), False
            ),
        )

    def configure_trainer(self):
        """Instantiate the SFT trainer."""
        if "train" not in self.dataset:
            raise ValueError("Dataset must contain a 'train' split for fine-tuning.")

        trainer_kwargs = {
            "model": self.model,
            "args": self.training_args,
            "train_dataset": self.dataset["train"],
            "data_collator": self.data_collator,
            "compute_metrics": lambda eval_pred: compute_metrics(
                eval_pred, self.tokenizer
            ),
            "preprocess_logits_for_metrics": lambda logits, labels: preprocess_logits_for_metrics(
                logits, labels, self.tokenizer
            ),
            "callbacks": [
                EarlyStoppingCallback(
                    early_stopping_patience=self.config.get(
                        "early_stopping_patience", 3
                    ),
                )
            ],
        }

        if "validation" in self.dataset:
            trainer_kwargs["eval_dataset"] = self.dataset["validation"]

        self.trainer = UnslothFriendlySFTTrainer(**trainer_kwargs)

    def train(self):
        print("Starting training...")
        self.trainer.train()

    def save_model(self):
        print("Saving model...")
        save_dir = os.path.join(self.output_dir, "final_model")
        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

    def evaluate_validation(self):
        if "validation" not in self.dataset:
            print("No validation split found – skipping validation evaluation.")
            return
        print("Running evaluation on validation split...")
        eval_results = self.trainer.evaluate()
        for key, value in eval_results.items():
            print(f"{key}: {value}")

    def evaluate_test(self):
        if "test" not in self.dataset:
            print("No test split found – skipping test evaluation.")
            return
        print("Running evaluation on test split...")
        test_results = self.trainer.evaluate(
            eval_dataset=self.dataset["test"], metric_key_prefix="test"
        )
        for key, value in test_results.items():
            print(f"{key}: {value}")


def main():
    parser = argparse.ArgumentParser(description="Raw NTKT finetuning without custom tokens.")
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file.")
    parser.add_argument("--seed", type=int, help="Override random seed from config.")
    parser.add_argument(
        "--debug-limit",
        type=int,
        default=None,
        help="Optional number of samples per split to keep for quick debugging.",
    )
    parser.add_argument(
        "--loss-scheme",
        choices=["masked", "full"],
        default="masked",
        help="Use masked loss (only <cr> spans) or full loss.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as cfg_file:
        config = json.load(cfg_file)

    seed = args.seed if args.seed is not None else int(config.get("seed", 42))

    finetuner = NTKTUnslothRaw(
        config=config,
        seed=seed,
        loss_scheme=args.loss_scheme,
        debug_limit=args.debug_limit,
    )

    finetuner.train()
    finetuner.save_model()
    finetuner.evaluate_validation()
    finetuner.evaluate_test()


if __name__ == "__main__":
    main()
