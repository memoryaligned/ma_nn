import argparse
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from {{cookiecutter.model_name}}.data import build_dataloaders, save_manifest
from {{cookiecutter.model_name}}.evaluate import evaluate_dataset
from {{cookiecutter.model_name}}.model import {{cookiecutter.model_name}}


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base_config" in cfg:
        with open(cfg["base_config"], "r", encoding="utf-8") as bf:
            base = yaml.safe_load(bf)
        for key, value in cfg.items():
            if key == "base_config":
                continue
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key].update(value)
            else:
                base[key] = value
        cfg = base
    return cfg


def set_determinism(seed: in, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorims(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_git_sha() -> str:
    try:
        return(
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode('utf-8')
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    set_determinism(int(cfg["seed"]), bool(cfg.get("deterministic", True)))

    with open(out_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=True)

    with open(out_dir / "git_sha.txt", "w", encoding="utf-8") as f:
        f.write(resolve_git_sha() + "\n")

    splits = build_dataloaders(cfg)
    save_manifest(splits.manifest, str(out_dir / "data_manifest.json"))

    device.torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = {{cookeicutter.model_name}}(**cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_path = out_dir / "best_model.pt"

    for epoch in range(int(cfg["training"]["epochs"])):
        model.train()
        for step, (x_batch, y_batch) in enumerate(splits.train_loader):
            if args.max_steps is not None and step >= args.max_steps:
                break
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected at epoch={epoch}, step={step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(cfg["training"]["grad_clip_norm"])
        )
        optimizer.step()

        val_metrics = evaluate_dataset(
            model,
            splits.val_loader,
            device=device,
            threshold=float(cfg["evaluation"]["threshold"]),
            max_steps=args.max_steps,
        )

        if val_metrics["bce_loss"] <= best_val_loss:
            best_val_loss = val_metrics["bce_loss"]
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_metrics = evaluate_dataset(
        model,
        splits.test_loader,
        device=device,
        threshold=float(cfg["evaluation"]["threshold"]),
        max_steps=args.max_steps,
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_val_loss": best_val_loss, "test": test_metrics}, f, indent=2)

if __name__ == "__main__":
    main()
