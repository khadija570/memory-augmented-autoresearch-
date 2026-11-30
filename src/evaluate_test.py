import argparse
import json
import math
import os
from pathlib import Path

import torch

from src.model import MiniGPT


TEST_SEED = 2029
EVAL_BATCHES = 20


def load_checkpoint(checkpoint_path, device):
    """Reconstruct a trained MiniGPT model."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    required_keys = {
        "model_state_dict",
        "config",
        "step",
        "val_loss",
    }

    missing = required_keys - checkpoint.keys()

    if missing:
        raise ValueError(
            f"Missing checkpoint keys: {missing}"
        )

    config = checkpoint["config"]

    model = MiniGPT(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_layer=config["n_layer"],
        dropout=config["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint


@torch.no_grad()
def evaluate_loss(
    model,
    data,
    batch_size,
    block_size,
    device,
    eval_batches=EVAL_BATCHES,
    seed=TEST_SEED,
):
    """Evaluate using reproducible next-token batches."""

    if len(data) <= block_size:
        raise ValueError("Evaluation dataset is too short")

    if eval_batches <= 0:
        raise ValueError("eval_batches must be positive")

    model.eval()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    offsets = torch.arange(block_size)

    losses = []

    for _ in range(eval_batches):

        positions = torch.randint(
            0,
            len(data) - block_size,
            (batch_size,),
            generator=generator,
        )

        x = data[
            positions[:, None] + offsets
        ].to(device)

        y = data[
            positions[:, None] + offsets + 1
        ].to(device)

        _, loss = model(x, y)

        value = loss.item()

        if not math.isfinite(value):
            raise ValueError(
                "Non-finite evaluation loss"
            )

        losses.append(value)

    return sum(losses) / len(losses)


def evaluate_checkpoint(
    checkpoint_path,
    test_data_path="data/test.pt",
    device=None,
):
    """Evaluate a saved model on held-out data."""

    os.environ.setdefault(
        "CUBLAS_WORKSPACE_CONFIG",
        ":4096:8",
    )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    config = checkpoint["config"]

    test_data = torch.load(
        test_data_path,
        map_location="cpu",
        weights_only=True,
    )

    test_loss = evaluate_loss(
        model=model,
        data=test_data,
        batch_size=config["batch_size"],
        block_size=config["block_size"],
        device=device,
    )

    validation_loss = float(
        checkpoint["val_loss"]
    )

    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint["step"],
        "validation_loss": validation_loss,
        "test_loss": test_loss,
        "test_perplexity": math.exp(test_loss),
        "validation_test_gap": (
            test_loss - validation_loss
        ),
        "test_seed": TEST_SEED,
        "eval_batches": EVAL_BATCHES,
        "batch_size": config["batch_size"],
        "block_size": config["block_size"],
        "device": str(device),
        "parameters": {
            "learning_rate": config["learning_rate"],
            "dropout": config["dropout"],
            "weight_decay": config.get(
                "weight_decay", 0.01
            ),
        },
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--test-data",
        default="data/test.pt",
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        test_data_path=args.test_data,
    )

    print(json.dumps(
        result,
        indent=2,
        allow_nan=False,
    ))

    if args.output:

        output_path = Path(args.output)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print("Results saved:", output_path)


if __name__ == "__main__":
    main()