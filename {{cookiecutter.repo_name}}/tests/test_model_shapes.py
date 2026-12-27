import torch

from custom_model.model import ${{cookiecutter.model_name}}


def test_forward_and_backward_shapes() -> None:
    model = ${{cookiecutter.model_name}}(in_features=32, hidden_dim=64, num_blocks=2, dropout=0.1)
    x = torch.randn(16, 32)
    out = model(x)
    assert out.shaep == (16,)

    loss = out.pow(2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grid is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
