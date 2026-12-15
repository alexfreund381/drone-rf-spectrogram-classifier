"""Training/evaluation subcommands (registered by ``cli.py``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def cmd_train(args: argparse.Namespace) -> int:
    from .train import load_config, train_run

    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    run_dir = train_run(cfg)
    print(f"run directory: {run_dir}")
    print((run_dir / "meta.json").read_text(encoding="utf-8"))
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    from .baselines import run_baselines
    from .train import load_config

    results = run_baselines(load_config(args.config), args.split, args.n_boot)
    for name, report in results.items():
        m = report["per_image"]
        print(f"{name:10s} {args.split}: accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} n={m['n']}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .train import evaluate_checkpoint

    report = evaluate_checkpoint(args.checkpoint, args.split, args.snr, args.n_boot, args.name, args.all_snr)
    print(json.dumps({k: report[k] for k in ("split", "n_images", "n_groups", "per_image", "per_group")}, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from .experiments import compare_runs, to_markdown

    table = compare_runs(args.runs, args.split)
    if not len(table):
        print("no finished runs found")
        return 1
    print(table.to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        out.with_suffix(".md").write_text(to_markdown(table), encoding="utf-8")
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    import pandas as pd

    from .visualization import plot_confusion, plot_error_gallery, plot_metric_by_snr, plot_training_curves

    out = Path(args.out)
    reports = {}
    for run in sorted(Path(args.runs).iterdir()):
        metrics = run / f"metrics_{args.split}.json"
        if not metrics.exists():
            continue
        report = json.loads(metrics.read_text(encoding="utf-8"))
        reports[run.name] = report
        note = f"{args.note} {run.name} split={args.split} hash={report.get('split_hash', '')}".strip()
        plot_confusion(
            report["confusion_matrix_rows_true_cols_pred"], out / f"{run.name}_confusion_{args.split}.png", run.name, note
        )
        if (run / "epochs.jsonl").exists():
            plot_training_curves(run, out / f"{run.name}_curves.png", note)
        pred_path = run / f"predictions_{args.split}.csv"
        if args.image_dir and pred_path.exists():
            plot_error_gallery(
                pd.read_csv(pred_path), args.image_dir, out / f"{run.name}_errors_{args.split}.png", note=note
            )
    if reports:
        for metric in ("accuracy", "recall_drone", "false_positive_rate"):
            plot_metric_by_snr(reports, out / f"snr_{metric}_{args.split}.png", metric, f"{args.note} split={args.split}")
    print(f"figures for {len(reports)} runs written to {out}")
    return 0


def cmd_confound_check(args: argparse.Namespace) -> int:
    from .confounds import intensity_by_class_and_snr, masked_box_eval
    from .dataset import filter_rows
    from .manifest import read_manifest
    from .train import load_checkpoint

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _, ckpt = load_checkpoint(args.checkpoint)
    dcfg = ckpt["config"]["data"]
    name = Path(args.checkpoint).parent.name
    rows = filter_rows(read_manifest(dcfg["splits_csv"]), "train", None, dcfg["image_dir"], dcfg["require_files"])
    intensity_by_class_and_snr(rows, dcfg["image_dir"], dcfg["size"]).to_csv(
        out / "intensity_by_class_and_snr_train.csv", index=False
    )
    result = masked_box_eval(args.checkpoint, args.label_text, args.split, all_snr=args.all_snr)
    suffix = "all_snr" if args.all_snr else "eval_snr"
    (out / f"masked_bursts_{name}_{args.split}_{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_snr"}, indent=2))
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    from .infer import predict_image

    print(json.dumps(predict_image(args.checkpoint, args.image), indent=2))
    return 0


def cmd_download_models(args: argparse.Namespace) -> int:
    """Fetch the two final checkpoints (and the demo images) from the GitHub Release and check SHA-256."""
    from .release import ChecksumError, download_release

    try:
        download_release(args.out, args.images_out, not args.no_demo_images, args.repo, args.tag)
    except ChecksumError as exc:
        print(f"refused: {exc}")
        return 1
    print(f"done; try: python -m drone_rf.cli demo   (models in {args.out}, demo images in {args.images_out})")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Classify a few prepared spectrogram PNGs and print one readable block per image."""
    from .demo import collect_images, run_demo

    missing = [p for p in [args.checkpoint, *args.images] if not Path(p).exists()]
    if missing:
        print(f"not found: {', '.join(map(str, missing))}\nrun first: python -m drone_rf.cli download-models")
        return 2
    images = collect_images(args.images)
    if not images:
        print(f"no .png images in {', '.join(args.images)}")
        return 2
    if args.show or args.step or args.open or args.blocks or args.graphics != "auto":
        from .demo_view import run_demo_view

        try:
            run_demo_view(args.checkpoint, images, step=args.step, open_images=args.open, blocks=args.blocks,
                          graphics=args.graphics, picture_width=args.image_width)
        except (KeyboardInterrupt, EOFError):
            print()
            return 130
    else:
        run_demo(args.checkpoint, images)
    return 0


def cmd_model_summary(args: argparse.Namespace) -> int:
    from .models import ResNet18Classifier, ScratchCNN, count_parameters

    cnn = ScratchCNN()
    print("ScratchCNN (random init)")
    for name, shape in cnn.describe(args.size):
        print(f"  {name:16s} {shape}")
    print(f"  parameters: {count_parameters(cnn)}")
    resnet = ResNet18Classifier(pretrained=False)
    print(f"ResNet18Classifier (architecture only, weights not loaded here)\n  parameters: {count_parameters(resnet)}")
    resnet.freeze_backbone(True)
    print(f"  with frozen backbone: {count_parameters(resnet)}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    """Run one or more named tuning sets; every run becomes a row in the experiments log."""
    from .tuning import load_sets, run_set

    sets = load_sets(args.sets_file)
    unknown = [name for name in args.set if name not in sets]
    if unknown:
        print(f"unknown set(s) {unknown}; available: {', '.join(sets)}")
        return 2
    failed = 0
    for name in args.set:
        print(f"== set '{name}': {sets[name].description}")
        try:
            rows = run_set(
                sets[name],
                args.log,
                args.csv or None,
                skip_existing=args.skip_existing,
                output_dir=args.output_dir,
                copy_to=args.copy_to,
                dry_run=args.dry_run,
            )
        except KeyboardInterrupt:
            print("stopped by the user; the interrupted run is logged")
            return 130  # the usual exit code for Ctrl-C
        failed += sum(r["Status"] != "finished" for r in rows)
    if not args.dry_run:
        print(f"log: {args.log}" + (f" and {args.csv}" if args.csv else ""))
    return 1 if failed else 0


def cmd_error_gallery(args: argparse.Namespace) -> int:
    """Misclassified validation images of one run, grouped by SNR level and error kind."""
    import yaml

    from .error_gallery import load_predictions, write_error_gallery

    run = Path(args.run)
    image_dir = args.image_dir
    if image_dir is None:  # default: the image folder the run was trained with
        image_dir = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["data"]["image_dir"]
    pred = load_predictions(run, args.name)
    out = Path(args.out) / f"{run.name}_{args.name}"
    note = f"{args.note} run={run.name} predictions={args.name}".strip()
    summary = write_error_gallery(pred, image_dir, out, run.name, args.max_per_kind, args.thumb_size, note)
    print(json.dumps(summary, indent=2))
    print(f"open {out / 'index.md'}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser("train", help="train one model from a YAML config")
    s.add_argument("--config", required=True)
    s.add_argument("--run-name", help="override run_name from the config")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("baselines", help="fit majority/brightness/energy baselines (run A0)")
    s.add_argument("--config", required=True, help="a training config; its data section is reused")
    s.add_argument("--split", default="val", choices=["val", "test"])
    s.add_argument("--n-boot", type=int, default=1000)
    s.set_defaults(func=cmd_baselines)

    s = sub.add_parser("evaluate", help="evaluate a checkpoint on a split")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--snr", type=int, nargs="+", help="restrict to these SNR levels")
    s.add_argument("--all-snr", action="store_true", help="ignore the config's eval_snr and use every SNR level")
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--name", help="suffix of the output files (default: split name)")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("compare", help="table of all finished runs")
    s.add_argument("--runs", default="runs")
    s.add_argument("--split", default="val")
    s.add_argument("--out", help="write CSV (and .md) here")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("figures", help="confusion matrices, curves, SNR plots and error galleries")
    s.add_argument("--runs", default="runs")
    s.add_argument("--split", default="val")
    s.add_argument("--out", default="artifacts/figures")
    s.add_argument("--image-dir", help="needed for error galleries")
    s.add_argument("--note", default="", help="text stamped on every figure, e.g. SYNTHETIC")
    s.set_defaults(func=cmd_figures)

    s = sub.add_parser("confound-check", help="brightness-by-class table and hidden-burst test")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--label-text", default="data/manifest/label_text.csv", help="CSV from index-labels --boxes-out")
    s.add_argument("--split", default="val", choices=["val", "test"])
    s.add_argument("--all-snr", action="store_true")
    s.add_argument("--out", default="artifacts/confounds")
    s.set_defaults(func=cmd_confound_check)

    s = sub.add_parser("infer", help="classify one prepared spectrogram PNG")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--image", required=True)
    s.set_defaults(func=cmd_infer)

    from .release import DEFAULT_CHECKPOINT, DEMO_DIR, MODELS_DIR, REPO, TAG

    s = sub.add_parser("download-models", help="fetch the final C1/C1b checkpoints and demo images from the GitHub Release")
    s.add_argument("--out", default=MODELS_DIR, help="folder for the checkpoints (git-ignored)")
    s.add_argument("--images-out", default=DEMO_DIR, help="folder for the three demo spectrograms (git-ignored)")
    s.add_argument("--no-demo-images", action="store_true", help="fetch only the two checkpoints")
    s.add_argument("--repo", default=REPO)
    s.add_argument("--tag", default=TAG)
    s.set_defaults(func=cmd_download_models)

    s = sub.add_parser("demo", help="live demo: classify prepared spectrogram PNGs with readable output")
    s.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="default: the downloaded pretrained ResNet18 (C1b)")
    s.add_argument("--images", nargs="+", default=[DEMO_DIR], help="PNG files and/or folders of PNGs")
    s.add_argument("--show", action="store_true", help="presentation view: draw each spectrogram in the terminal, in colour")
    s.add_argument("--step", action="store_true", help="with the view: wait for Enter before each image and each answer")
    s.add_argument("--open", action="store_true", help="with the view: also open each original PNG in an image viewer")
    s.add_argument("--graphics", choices=["auto", "kitty", "iterm", "blocks"], default="auto",
                   help="with the view: how to draw the picture; auto reads TERM_PROGRAM/TERM (kitty: Ghostty, kitty, "
                        "Rex; iterm: iTerm2, WezTerm; blocks: half-block preview, works everywhere)")
    s.add_argument("--blocks", action="store_true", help="with the view: same as --graphics blocks")
    s.add_argument("--image-width", type=int, default=None, metavar="N",
                   help="with the view: picture width in character cells (at least 12); default: up to 80 cells "
                        "and about half the window height")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("model-summary", help="print layer shapes and parameter counts")
    s.add_argument("--size", type=int, default=224)
    s.set_defaults(func=cmd_model_summary)

    s = sub.add_parser("tune", help="run a named set of configs in sequence and log each run in docs/EXPERIMENTS.md")
    s.add_argument("--set", required=True, action="append", help="set name from the sets file; repeat for several")
    s.add_argument("--sets-file", default="configs/tuning/sets.yaml")
    s.add_argument("--log", default="docs/EXPERIMENTS.md", help="Markdown file whose table gets one row per run")
    s.add_argument("--csv", default="artifacts/results/tuning_log.csv", help="CSV copy of the log ('' to skip)")
    s.add_argument("--skip-existing", action="store_true", help="skip runs that already have a finished meta.json")
    s.add_argument("--output-dir", help="override every config's output_dir (where run folders go)")
    s.add_argument("--copy-to", help="copy each run folder and the logs here when it ends (e.g. Google Drive)")
    s.add_argument("--dry-run", action="store_true", help="only list the runs and their changes; train nothing")
    s.set_defaults(func=cmd_tune)

    s = sub.add_parser("error-gallery", help="misclassified validation images of one run, grouped by SNR level")
    s.add_argument("--run", required=True, help="run directory, e.g. runs/c1_scratch_cnn_all_snr")
    s.add_argument("--name", default="val", help="which predictions_<name>.csv to read (validation only)")
    s.add_argument("--image-dir", help="image folder (default: the one in the run's config.yaml)")
    s.add_argument("--out", default="artifacts/figures/errors")
    s.add_argument("--max-per-kind", type=int, default=8, help="images drawn per SNR level and error kind")
    s.add_argument("--thumb-size", type=int, default=160, help="pixel size of the drawn images")
    s.add_argument("--note", default="", help="text stamped on every figure, e.g. SYNTHETIC")
    s.set_defaults(func=cmd_error_gallery)
