"""Multi-run reliability evaluation suite for LiteArm SE + LiteGrip moving-belt cookie sorting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from conveyor_sorting.paths import OUTPUTS_DIR
from conveyor_sorting.simulation.scene_builder import CookieSpec, SceneConfig, build_sorting_scene
from conveyor_sorting.control.litearm_controller import LiteArmCookieSorter, apply_param_overrides, load_controller_params


def build_scenarios() -> list[tuple[str, SceneConfig]]:
    scenarios: list[tuple[str, SceneConfig]] = []

    # 1. Nominal (matching workstation default)
    scenarios.append(("nominal_photo2", SceneConfig(robot="litearm")))

    # 2. Alternating orange/brown at faster belt (0.060 m/s) with lateral offsets & yaw perturbations
    scenarios.append((
        "fast_belt_alternating",
        SceneConfig(
            robot="litearm",
            belt_speed_y=-0.060,
            cookies=(
                CookieSpec("cookie_orange_0", "orange", 0.348, 0.10, 0.12),
                CookieSpec("cookie_brown_0", "brown", 0.372, 0.24, -0.15),
                CookieSpec("cookie_orange_1", "orange", 0.355, 0.38, 0.08),
                CookieSpec("cookie_brown_1", "brown", 0.368, 0.51, -0.10),
            ),
        ),
    ))

    # 3. Brown first, slower belt (0.045 m/s), tighter spacing
    scenarios.append((
        "brown_first_tight_slow",
        SceneConfig(
            robot="litearm",
            belt_speed_y=-0.045,
            cookies=(
                CookieSpec("cookie_brown_0", "brown", 0.365, 0.09, -0.12),
                CookieSpec("cookie_orange_0", "orange", 0.352, 0.23, 0.14),
                CookieSpec("cookie_orange_1", "orange", 0.364, 0.37, -0.09),
                CookieSpec("cookie_brown_1", "brown", 0.355, 0.51, 0.10),
            ),
        ),
    ))

    # 4. Grouped same-kind cookies, larger yaw perturbations (+-0.24 rad)
    scenarios.append((
        "grouped_yaw_perturb",
        SceneConfig(
            robot="litearm",
            belt_speed_y=-0.052,
            cookies=(
                CookieSpec("cookie_orange_0", "orange", 0.350, 0.12, 0.24),
                CookieSpec("cookie_orange_1", "orange", 0.370, 0.27, -0.22),
                CookieSpec("cookie_brown_0", "brown", 0.352, 0.42, 0.20),
                CookieSpec("cookie_brown_1", "brown", 0.368, 0.56, -0.24),
            ),
        ),
    ))

    # 5. Reversed grouped (brown-brown-orange-orange) at 0.055 m/s
    scenarios.append((
        "reversed_grouped_mid_fast",
        SceneConfig(
            robot="litearm",
            belt_speed_y=-0.055,
            cookies=(
                CookieSpec("cookie_brown_0", "brown", 0.368, 0.10, 0.15),
                CookieSpec("cookie_brown_1", "brown", 0.352, 0.25, -0.18),
                CookieSpec("cookie_orange_0", "orange", 0.366, 0.40, 0.11),
                CookieSpec("cookie_orange_1", "orange", 0.354, 0.54, -0.14),
            ),
        ),
    ))

    # 6. Randomized trial with 5 cookies (3 orange, 2 brown)
    rng = np.random.default_rng(2026)
    kinds = ["brown", "orange", "brown", "orange", "orange"]
    y0 = 0.05
    ck_list = []
    counts = {"orange": 0, "brown": 0}
    for k in kinds:
        idx = counts[k]
        counts[k] += 1
        ck_list.append(
            CookieSpec(
                f"cookie_{k}_{idx}",
                k,
                float(0.36 + rng.uniform(-0.014, 0.014)),
                float(y0),
                float(rng.uniform(-0.20, 0.20)),
            )
        )
        y0 += 0.125
    scenarios.append((
        "five_cookies_randomized",
        SceneConfig(robot="litearm", belt_speed_y=-0.050, cookies=tuple(ck_list)),
    ))

    # 7. High-count 8-cookie batch (4 orange, 4 brown) on extended belt
    cookies_8 = (
        CookieSpec("cookie_orange_0", "orange", 0.355, 0.02, 0.03),
        CookieSpec("cookie_brown_0", "brown", 0.365, 0.125, -0.05),
        CookieSpec("cookie_brown_1", "brown", 0.352, 0.23, 0.06),
        CookieSpec("cookie_orange_1", "orange", 0.366, 0.335, -0.04),
        CookieSpec("cookie_orange_2", "orange", 0.356, 0.44, 0.05),
        CookieSpec("cookie_brown_2", "brown", 0.364, 0.545, -0.04),
        CookieSpec("cookie_brown_3", "brown", 0.354, 0.65, 0.03),
        CookieSpec("cookie_orange_3", "orange", 0.365, 0.755, -0.03),
    )
    scenarios.append((
        "eight_cookies_high_count",
        SceneConfig(robot="litearm", conveyor_half_len_y=0.82, belt_speed_y=-0.048, cookies=cookies_8),
    ))

    return scenarios


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=None, help="Path to litearm_controller_params.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override param section.key=val")
    parser.add_argument("--scenario", type=str, default=None, help="Run only matching scenario name")
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval_litearm_results.json")
    args = parser.parse_args()

    params = load_controller_params(args.params)
    if args.overrides:
        params = apply_param_overrides(params, args.overrides)
    scenarios = build_scenarios()
    if args.scenario:
        scenarios = [(n, c) for n, c in scenarios if n == args.scenario]
        if not scenarios:
            print(f"Unknown scenario: {args.scenario}")
            return 2

    results = []
    passed = 0

    for name, cfg in scenarios:
        spec, cfg = build_sorting_scene(cfg)
        model = spec.compile()
        data = mujoco.MjData(model)
        sorter = LiteArmCookieSorter(model, data, cfg, params=params)
        res = sorter.run_episode(max_time_s=38.0)
        ok = res.success
        if ok:
            passed += 1
        row = {
            "scenario": name,
            "belt_speed_y": cfg.belt_speed_y,
            "belt_vy_est_mps": round(res.belt_vy_est_mps, 4),
            "placed": f"{res.placed_cookies}/{res.total_cookies}",
            "pick_attempts": res.pick_attempts,
            "missed_picks": res.missed_picks,
            "success": ok,
            "sim_duration_s": round(res.sim_duration_s, 2),
            "details": res.details,
        }
        results.append(row)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name:26s} | {row['placed']} | "
            f"attempts={res.pick_attempts} missed={res.missed_picks} | "
            f"belt={cfg.belt_speed_y:.3f} (est {row['belt_vy_est_mps']:.4f}) | t={row['sim_duration_s']:.1f}s",
            flush=True,
        )
        if not ok:
            for dt in res.details:
                if not dt["in_expected_box"]:
                    print(f"    MISS {dt['name']} ({dt['expected_box']}): pos={dt['final_pos']} vs box={dt['target_box_xy']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"passed": passed, "total": len(scenarios), "runs": results}, indent=2))
    print(f"\nSummary: {passed}/{len(scenarios)} runs passed. Saved to {args.out}")
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    raise SystemExit(main())
