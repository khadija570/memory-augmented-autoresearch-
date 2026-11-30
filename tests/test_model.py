
import torch
from src.model import MiniGPT


def test_forward():
    model = MiniGPT()

    x = torch.randint(0, 257, (2, 16))
    y = torch.randint(0, 257, (2, 16))

    logits, loss = model(x, y)

    assert logits.shape == (2, 16, 257)
    assert torch.isfinite(loss)

    print("MiniGPT forward test passed!")


if __name__ == "__main__":
    test_forward()
