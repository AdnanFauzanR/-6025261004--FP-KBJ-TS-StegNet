"""Terminal CLI for TSS-StegNet training, testing, and single-image inference.

Reads defaults from ``hyperparameters.yaml`` and overrides them with CLI flags.
Notebooks in ``src/Exp/`` configure parameters inline and do not read YAML.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from tss_engine import (
    make_config,
    predict_single_image,
    resolve_experiment_dir,
    run_curriculum,
    run_cv,
    run_stage,
    test_checkpoint,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _yaml_to_base_config(raw: dict[str, Any]) -> dict[str, Any]:
    exp = raw.get("experiment", {})
    tr = raw.get("training", {})
    mod = raw.get("model", {})
    return dict(
        dataset_variant=exp.get("dataset_variant", "256x256"),
        backend=exp.get("backend", "matlab"),
        split_mode=exp.get("split_mode", "holdout"),
        split_file=exp.get("split_file", "auto"),
        cv_folds=exp.get("cv_folds", 5),
        seed=exp.get("seed", 2026),
        config_name=exp.get("config_name", "auto"),
        existing_action=exp.get("existing_action", "continue"),
        init_from=exp.get("init_from"),
        **tr,
        model=mod,
    )


def main(argv: Iterable[str] | None = None):
    here = Path(__file__).resolve().parent
    default_yaml = here / "hyperparameters.yaml"

    parser = argparse.ArgumentParser(description="TSS-StegNet Training & Inference CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # train subcommand
    p_tr = sub.add_parser("train", help="Train TSS-StegNet using hyperparameters.yaml + CLI overrides")
    p_tr.add_argument("--config", type=Path, default=default_yaml)
    p_tr.add_argument("--mode", choices=["independent", "curriculum", "cv"], default=None)
    p_tr.add_argument("--algorithm", type=str, default=None)
    p_tr.add_argument("--payload", type=float, default=None)
    p_tr.add_argument("--variant", type=str, default=None)
    p_tr.add_argument("--backend", choices=["matlab", "python"], default=None)
    p_tr.add_argument("--seed", type=int, default=None)
    p_tr.add_argument("--config-name", type=str, default=None)
    p_tr.add_argument("--existing-action", choices=["continue", "restart", "new_config", "ask"], default=None)
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--optimizer", type=str, default=None)
    p_tr.add_argument("--scheduler", type=str, default=None)
    p_tr.add_argument("--warmup-epochs", type=int, default=None)
    p_tr.add_argument("--es-skip", type=int, default=None)
    p_tr.add_argument("--es-patience", type=int, default=None)
    p_tr.add_argument(
        "--srm-init",
        choices=["srm", "random"],
        default=None,
        help="SRM front-end initialization: 'srm' (30 SRM kernels) or 'random'",
    )
    p_tr.add_argument("--select-metric", choices=["roc_auc", "accuracy", "loss"], default=None)
    p_tr.add_argument("--result-root", type=Path, default=None)
    p_tr.add_argument("--dataset-root", type=Path, default=None)
    p_tr.add_argument("--max-train-pairs", type=int, default=None)
    p_tr.add_argument("--max-eval-pairs", type=int, default=None)
    p_tr.add_argument("--train-eval-pairs", type=int, default=None)
    p_tr.add_argument("--no-test", action="store_true")

    # test subcommand
    p_te = sub.add_parser("test", help="Evaluate an experiment folder or checkpoint on held-out test set")
    p_te.add_argument("--experiment", type=Path, required=True, help="Path to Result/TS-StegNet-... folder or .pt file")
    p_te.add_argument("--checkpoint", type=str, default="auto", help="auto | best_roc-auc.pt | best_acc.pt | best_loss.pt | last.pt")
    p_te.add_argument("--dataset-root", type=Path, default=None)
    p_te.add_argument("--algorithm", type=str, default=None)
    p_te.add_argument("--payload", type=float, default=None)
    p_te.add_argument("--limit", type=int, default=None)
    p_te.add_argument("--overwrite", action="store_true")

    # predict subcommand
    p_pr = sub.add_parser("predict", help="Predict Cover/Stego probability on a single image")
    p_pr.add_argument("--checkpoint", type=Path, required=True)
    p_pr.add_argument("--image", type=Path, required=True)
    p_pr.add_argument("--device", type=str, default="auto")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "train":
        raw = _load_yaml(args.config)
        exp = raw.get("experiment", {})
        testing_cfg = raw.get("testing", {})
        base = _yaml_to_base_config(raw)

        if args.variant:
            base["dataset_variant"] = args.variant
        if args.backend:
            base["backend"] = args.backend
        if args.seed is not None:
            base["seed"] = args.seed
        if args.config_name:
            base["config_name"] = args.config_name
        if args.existing_action:
            base["existing_action"] = args.existing_action
        if args.epochs is not None:
            base["epochs"] = args.epochs
        if args.batch_size is not None:
            base["batch_size"] = args.batch_size
        if args.lr is not None:
            base["lr"] = args.lr
        if args.optimizer:
            base["optimizer"] = args.optimizer
        if args.scheduler:
            base["lr_scheduler"] = args.scheduler
        if args.warmup_epochs is not None:
            base["warmup_epochs"] = args.warmup_epochs
        if args.es_skip is not None:
            base["early_stopping_skip_epochs"] = args.es_skip
        if args.es_patience is not None:
            base["early_stopping_patience"] = args.es_patience
        if args.select_metric:
            base["select_metric"] = args.select_metric
        if args.dataset_root is not None:
            base["dataset_root"] = str(args.dataset_root)
        if args.result_root is not None:
            base["result_root"] = str(args.result_root)
        if args.max_train_pairs is not None:
            base["max_train_pairs"] = args.max_train_pairs
        if args.max_eval_pairs is not None:
            base["max_eval_pairs"] = args.max_eval_pairs
        if args.train_eval_pairs is not None:
            base["train_eval_pairs"] = args.train_eval_pairs
        if args.srm_init:
            base["model"] = {**base.get("model", {}), "srm_init": args.srm_init}

        mode = args.mode or exp.get("mode", "independent")
        algos = [args.algorithm] if args.algorithm else list(exp.get("algorithms", ["S-UNIWARD"]))
        payloads = [args.payload] if args.payload is not None else list(exp.get("payloads", [0.1]))
        run_test = bool(testing_cfg.get("run_after_train", True)) and not args.no_test
        ckpt_sel = testing_cfg.get("checkpoint_selection", "auto")

        for algo in algos:
            if mode == "independent":
                for p in payloads:
                    cfg = make_config(**{**base, "algorithm": algo, "payload": float(p)})
                    exp_dir = resolve_experiment_dir(cfg)
                    run_stage(cfg, exp_dir)
                    if run_test:
                        res = test_checkpoint(exp_dir, checkpoint_selection=ckpt_sel, overwrite=True)
                        print("[TEST]", json.dumps(res["threshold_0_5"], indent=2))
            elif mode == "curriculum":
                stages = raw.get("curriculum_stages", [])
                res_list = run_curriculum({**base, "algorithm": algo}, stages)
                if run_test:
                    for item in res_list:
                        t_res = test_checkpoint(item["experiment_dir"], checkpoint_selection=ckpt_sel, overwrite=True)
                        print("[TEST]", item["payload"], t_res["threshold_0_5"]["accuracy"], t_res["threshold_0_5"]["roc_auc"])
            elif mode == "cv":
                for p in payloads:
                    cv_res = run_cv(
                        {**base, "algorithm": algo, "payload": float(p)},
                        folds=int(exp.get("cv_folds", 5)),
                        with_val=bool(exp.get("cv_with_val", False)),
                        checkpoint_selection=ckpt_sel,
                    )
                    print("[CV OOF]", json.dumps(cv_res["oof_metrics"], indent=2))

    elif args.command == "test":
        res = test_checkpoint(
            args.experiment,
            checkpoint_selection=args.checkpoint,
            dataset_root=args.dataset_root,
            algorithm=args.algorithm,
            payload=args.payload,
            limit=args.limit,
            overwrite=args.overwrite,
        )
        print(json.dumps(res, indent=2))

    elif args.command == "predict":
        out = predict_single_image(args.checkpoint, args.image, device=args.device)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
