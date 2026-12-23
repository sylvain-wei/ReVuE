#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os

os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"
import subprocess
import sys
from pathlib import Path

from run_thyme_rl_baseline_scriptgeom_segmented_internvl import (
    BETA,
    GRAD_ACCUM,
    MAX_PIXELS,
    NUM_GENERATIONS,
    NUM_GPUS,
    NUM_TRAIN_EPOCHS,
    SAVE_STEPS,
    THYME_REPO_ROOT,
    build_train_cmd,
    latest_checkpoint,
)


DEFAULT_FULL_MAX_STEPS = int(os.environ.get("SCRIPTGEOM_FULL_MAX_STEPS", "2760"))


def sanitize_wandb_service_env(env: dict[str, str]) -> dict[str, str]:
    sanitized = env.copy()
    sanitized.pop("WANDB_SERVICE", None)
    return sanitized


def checkpoint_ready(ckpt: Path, expected_step: int) -> bool:
    required = [
        ckpt / "trainer_state.json",
        ckpt / "model.safetensors.index.json",
        ckpt / "config.json",
    ]
    if not all(path.exists() for path in required):
        return False
    try:
        state = json.loads((ckpt / "trainer_state.json").read_text())
    except Exception:
        return False
    return int(state.get("global_step", -1)) >= expected_step


def checkpoint_for_step(out_dir: Path, step: int) -> Path | None:
    for ckpt in out_dir.rglob(f"checkpoint-{step}"):
        if ckpt.is_dir() and checkpoint_ready(ckpt, step):
            return ckpt
    return None


def run_training_until_checkpoint(
    *,
    out_dir: Path,
    full_max_steps: int,
    resume_ckpt: Path | None,
    env: dict[str, str],
) -> tuple[int, Path]:
    existing = checkpoint_for_step(out_dir, full_max_steps)
    if existing is not None:
        print(f"[scriptgeom-monitor] checkpoint-{full_max_steps} already exists: {existing}", flush=True)
        return full_max_steps, existing

    print(
        f"\n[scriptgeom-monitor] === train toward checkpoint-{full_max_steps} "
        f"(resume={resume_ckpt}) ===",
        flush=True,
    )
    cmd = build_train_cmd(out_dir, full_max_steps, resume_ckpt)
    train_log_path = out_dir / f"train_step_{full_max_steps}.log"
    env = sanitize_wandb_service_env(env)
    env.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("TQDM_DISABLE", "1")
    print(f"[scriptgeom-monitor] train log: {train_log_path}", flush=True)
    with open(train_log_path, "a", encoding="utf-8") as train_log:
        train_log.write(
            f"\n[scriptgeom-monitor] === train toward checkpoint-{full_max_steps} "
            f"(resume={resume_ckpt}) ===\n"
        )
        train_log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(THYME_REPO_ROOT),
            env=env,
            stdout=train_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        rc = proc.wait()
        if rc != 0:
            print(f"[scriptgeom-monitor] FATAL: final training exited {rc}", flush=True)
            sys.exit(rc)
        ckpt = checkpoint_for_step(out_dir, full_max_steps)
        if ckpt is None:
            latest = latest_checkpoint(out_dir)
            if latest is None:
                print("[scriptgeom-monitor] FATAL: no checkpoint found after final training", flush=True)
                sys.exit(5)
            print(
                f"[scriptgeom-monitor] final checkpoint-{full_max_steps} not found; using latest {latest[1]}",
                flush=True,
            )
            return latest
        return full_max_steps, ckpt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--eval-every", type=int, help=argparse.SUPPRESS)
    p.add_argument("--full-max-steps", type=int, default=DEFAULT_FULL_MAX_STEPS)
    p.add_argument("--wandb-run-id", default="internvl35_thyme_grpo_baseline")
    p.add_argument("--wandb-project", default="anonymous-reproduction")
    p.add_argument("--wandb-entity", default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.eval_every is not None:
        print("Ignoring --eval-every. Training no longer runs benchmarks.", file=sys.stderr)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    use_wandb = (not args.no_wandb
                 and os.environ.get("WANDB_DISABLED", "true").lower() in {"false", "0", "no"}
                 and os.environ.get("WANDB_MODE", "disabled") != "disabled")
    if not use_wandb:
        os.environ["WANDB_DISABLED"] = "true"
        os.environ["WANDB_MODE"] = "disabled"
    print("[scriptgeom-monitor] resolved config:", flush=True)
    for key, value in [
        ("NUM_GPUS", NUM_GPUS),
        ("GRAD_ACCUM", GRAD_ACCUM),
        ("NUM_GENERATIONS", NUM_GENERATIONS),
        ("BETA", BETA),
        ("MAX_PIXELS", MAX_PIXELS),
        ("SAVE_STEPS", SAVE_STEPS),
        ("NUM_TRAIN_EPOCHS", NUM_TRAIN_EPOCHS),
        ("FULL_MAX_STEPS", args.full_max_steps),
    ]:
        print(f"[scriptgeom-monitor]   {key}={value}", flush=True)
    print(f"[scriptgeom-monitor] out_dir={out_dir}", flush=True)

    if args.dry_run:
        cmd = build_train_cmd(out_dir, args.full_max_steps, None)
        print("[scriptgeom-monitor] dry-run train command:")
        print(" ".join(cmd))
        return

    prev = latest_checkpoint(out_dir)
    resume_ckpt = prev[1] if prev else None
    env = os.environ.copy()
    env["WANDB_RUN_ID"] = f"{args.wandb_run_id}_seg{args.full_max_steps}"
    env["WANDB_NAME"] = f"{args.wandb_run_id}_seg{args.full_max_steps}"
    env["WANDB_RUN_GROUP"] = args.wandb_run_id
    env["WANDB_RESUME"] = "allow"

    run_training_until_checkpoint(
        out_dir=out_dir,
        full_max_steps=args.full_max_steps,
        resume_ckpt=resume_ckpt,
        env=env,
    )

    print("\n[scriptgeom-monitor] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
