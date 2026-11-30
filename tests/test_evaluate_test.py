import math
import tempfile
from pathlib import Path

import torch

from src.model import MiniGPT
from src.evaluate_test import (
    load_checkpoint,
    evaluate_loss,
    evaluate_checkpoint,
)


def main():

    torch.manual_seed(42)

    config = {
        "vocab_size": 32,
        "block_size": 8,
        "n_embd": 16,
        "n_head": 2,
        "n_layer": 1,
        "dropout": 0.1,
        "batch_size": 4,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "seed": 42,
    }

    model = MiniGPT(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_layer=config["n_layer"],
        dropout=config["dropout"],
    )

    data = torch.randint(
        0,
        config["vocab_size"],
        (256,),
    )

    with tempfile.TemporaryDirectory() as tmp:

        directory = Path(tmp)

        checkpoint_path = directory / "best_model.pt"
        data_path = directory / "synthetic_test.pt"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config,
                "step": 300,
                "val_loss": 3.5,
            },
            checkpoint_path,
        )

        torch.save(data, data_path)

        # Test 1: checkpoint loading

        loaded_model, checkpoint = load_checkpoint(
            checkpoint_path,
            "cpu",
        )

        assert checkpoint["step"] == 300
        assert not loaded_model.training

        print("PASS: Checkpoint loading")

        # Test 2: identical model weights

        for name, tensor in model.state_dict().items():

            assert torch.equal(
                tensor,
                loaded_model.state_dict()[name],
            )

        print("PASS: Model weights restored")

        # Test 3: deterministic evaluation

        loss1 = evaluate_loss(
            loaded_model,
            data,
            batch_size=4,
            block_size=8,
            device="cpu",
            eval_batches=3,
        )

        loss2 = evaluate_loss(
            loaded_model,
            data,
            batch_size=4,
            block_size=8,
            device="cpu",
            eval_batches=3,
        )

        assert math.isclose(
            loss1,
            loss2,
            rel_tol=0,
            abs_tol=1e-7,
        )

        print("PASS: Deterministic evaluation")

        # Test 4: complete evaluation pipeline

        result = evaluate_checkpoint(
            checkpoint_path,
            test_data_path=data_path,
            device="cpu",
        )

        assert math.isfinite(result["test_loss"])
        assert result["test_loss"] >= 0

        assert math.isclose(
            result["test_perplexity"],
            math.exp(result["test_loss"]),
        )

        assert math.isclose(
            result["validation_test_gap"],
            result["test_loss"] - 3.5,
        )

        print("PASS: Evaluation metrics")

        # Test 5: no weight modification

        evaluate_loss(
            loaded_model,
            data,
            batch_size=4,
            block_size=8,
            device="cpu",
            eval_batches=3,
        )

        for name, tensor in model.state_dict().items():

            assert torch.equal(
                tensor,
                loaded_model.state_dict()[name],
            )

        print("PASS: No weight updates")

    print("\nAll evaluation tests passed!")


if __name__ == "__main__":
    main()