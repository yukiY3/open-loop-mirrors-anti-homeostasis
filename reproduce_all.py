#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-platform reproduction & release-integrity runner for
open-loop-mirrors-anti-homeostasis.

Usage:
    python reproduce_all.py --verify-only   # Verify existing JSON, PNG/PDF figures & docs (<2s)
    python reproduce_all.py --ode-only      # Re-run analytical/ODE modules (B, C, Boss 2, Boss 4)
    python reproduce_all.py --full          # Re-run all 7 modules + integrity audit
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ODE_SCRIPTS = [
    "experiments/sandbox_b_slow_fast_bifurcation.py",
    "experiments/sandbox_c_blind_symmetry_and_corridor.py",
    "experiments/boss2_poison_corridor.py",
    "experiments/boss4_sisyphus_and_protocol.py",
]

NN_SCRIPTS = [
    "experiments/sandbox_a_prefix_reversal.py",
    "experiments/boss1_window_noise.py",
    "experiments/boss3_hero_diary_distillation.py",
]

ALL_SCRIPTS = [
    "experiments/sandbox_a_prefix_reversal.py",
    "experiments/sandbox_b_slow_fast_bifurcation.py",
    "experiments/sandbox_c_blind_symmetry_and_corridor.py",
    "experiments/boss1_window_noise.py",
    "experiments/boss2_poison_corridor.py",
    "experiments/boss3_hero_diary_distillation.py",
    "experiments/boss4_sisyphus_and_protocol.py",
]

EXPECTED_DATA = [
    "outputs/data/sandbox_a_results.json",
    "outputs/data/sandbox_b_results.json",
    "outputs/data/sandbox_c_results.json",
    "outputs/data/boss1_window_noise.json",
    "outputs/data/boss2_poison_corridor.json",
    "outputs/data/boss3_hero_diary_distillation.json",
    "outputs/data/boss4_sisyphus_and_protocol.json",
]

EXPECTED_FIGURE_STEMS = [
    "sandbox_a_scaling_and_delta",
    "sandbox_b_evolution_and_phase",
    "sandbox_b_bifurcation",
    "sandbox_c_blind_and_corridor",
    "sandbox_c_multigen_relay",
    "fig_boss1_heatmap",
    "fig_boss1_noise_curves",
    "fig_boss2_three_zone_phase",
    "fig_boss2_trajectories",
    "fig_boss3_breakthrough_comparison",
    "fig_boss3_failure_mode",
    "fig_boss4_sisyphus_limit_cycle",
    "fig_boss4_protocol_tradeoff",
]

DOCS_TO_AUDIT = [
    "README.md",
    "README_zh.md",
    "REPORT_en.md",
    "REPORT_zh.md",
    "PAPER.md",
    "RELEASE_NOTES_v1.0.0.md",
    "MASTER_PLAN.md",
    "outputs/MORNING_REPORT.md",
]


def _check_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj!r}")


def verify_release() -> bool:
    errors = []

    for rel in EXPECTED_DATA:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty data file: {rel}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            _check_finite(data, rel)
        except Exception as exc:
            errors.append(f"Invalid JSON or non-finite values in {rel}: {exc}")

    for fig_dir in ("outputs/figures", "outputs/figures_en"):
        for stem in EXPECTED_FIGURE_STEMS:
            for ext in (".png", ".pdf"):
                rel = f"{fig_dir}/{stem}{ext}"
                p = ROOT / rel
                if not p.exists() or p.stat().st_size == 0:
                    errors.append(f"Missing or empty figure: {rel}")

    banned_paths = ("C:/Users", "C:\\Users", "file:///")
    for rel in DOCS_TO_AUDIT:
        doc = ROOT / rel
        if not doc.exists():
            errors.append(f"Missing doc: {rel}")
            continue
        txt = doc.read_text(encoding="utf-8")
        for bp in banned_paths:
            if bp in txt:
                errors.append(f"Local absolute path '{bp}' found in {rel}")
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#")):
                continue
            target = (doc.parent / href).resolve()
            if not target.exists() or target.stat().st_size == 0:
                errors.append(f"Broken relative link '{href}' in {rel}")

    if errors:
        print("INTEGRITY CHECK FAILED:")
        for e in errors:
            print("  -", e)
        return False

    print(
        f"INTEGRITY CHECK PASSED: {len(EXPECTED_DATA)} finite JSON files, "
        f"{len(EXPECTED_FIGURE_STEMS)} ZH + {len(EXPECTED_FIGURE_STEMS)} EN PNG+PDF figure pairs, "
        f"and {len(DOCS_TO_AUDIT)} clean relative-link Markdown documents verified."
    )
    return True


def run_scripts(scripts: list[str]) -> None:
    t0 = time.perf_counter()
    for rel in scripts:
        print(f"\n{'=' * 78}\nRunning: {rel}\n{'=' * 78}")
        st = time.perf_counter()
        res = subprocess.run([sys.executable, str(ROOT / rel)], cwd=str(ROOT))
        if res.returncode != 0:
            raise SystemExit(f"Script failed ({res.returncode}): {rel}")
        print(f"Finished {rel} in {time.perf_counter() - st:.1f}s")
    print(f"\nAll {len(scripts)} requested scripts finished in {time.perf_counter() - t0:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce and verify open-loop-mirrors-anti-homeostasis.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", help="Only verify existing outputs and docs.")
    group.add_argument("--ode-only", action="store_true", help="Run analytical/ODE scripts (B, C, Boss 2, Boss 4).")
    group.add_argument("--full", action="store_true", help="Run all 7 experiment scripts (default).")
    args = parser.parse_args()

    if args.verify_only:
        ok = verify_release()
        raise SystemExit(0 if ok else 1)

    scripts = ODE_SCRIPTS if args.ode_only else ALL_SCRIPTS
    run_scripts(scripts)
    ok = verify_release()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
