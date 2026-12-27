from pathlib import Path

import torch

from custom_model.export_onnx import export_and_verify
from custom_model.model import ${{cookiecutter.model_name}}


def test_onnx_export_parity(tmp_path: Path) -> None:
    cfg = {
        "model": {"in_features": 16, "hidden_dim": 32, "num_blocks": 2, "dropout": 0.0},
        "onnx": {"opset_version": 17, "rtol": 1e-4, "atol": 1e-5},
    }
    model = ${{cookiecutter.model_name}}(**cfg["model"])
    ckpt_path = tmp_path / "best_model.pt"
    onnx_path = tmp_path / "mode.onnx"
    torch.save(model.state_dict(), ckpt_path)

    report = export_and_verify(
        cfg=cfg,
        checkpoint_path=str(ckpt_path),
        onnx_path=str(onnx_path),
        verify_parity=True,
    )
    assert onnx_path.exists()
    assert report["max_abs_diff"] < 1e-5
