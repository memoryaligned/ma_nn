import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from custom_model.model import {{cookiecutter.model_name}}
from custom_model.train import load_config


def export_and_verify(
    cfg: dict,
    checkpoint_path: str,
    onnx_path: str,
    verify_parity: bool = True,
) -> dict:
    model = {{cookiecutter.model_name}}(**cfg["model"]).cpu().eval()
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    in_features = int(cfg["model"]["in_features"])
    opset = int(cfg["onnx"]["opset_version"])
    dummy_input = torch.randn(2, in_features, dtype=torch.float32)

    Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    report = {"onnx_path": onnx_path, "opset_version": opset, "parity_checked": verify_parity}
    if verify_parity:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        rtol = float(cfg["onnx"]["rtol"])
        atol = float(cfg["onnx"]["atol"])
        max_abs_diff = 0.0

        for batch_size in (1, 16, 64):
            sample = torch.randn(batch_size, in_features, dtype=torch.float32)
            with torch.inference_mode():
                pt_out = model(sample).numpy()
            ort_out = session.run(["logits"], {"features": sample.numpy()})[0]
            np.testing.assert_allclose(ort_out, pt_out, rtol=rtol, atol=atol)
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(ort_out - pt_out))))

        report["max_abs_diff"] = max_abs_diff
        report["rtol"] = rtol
        report["atol"] = atol
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--verify-parity", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = export_and_verify(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        onnx_path=args.output,
        verify_parity=args.verify_parity,
    )

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
