"""Multi-run reliability evaluation suite for YAM Pro moving-belt cookie sorting."""

from __future__ import annotations

import json
import mujoco
import numpy as np

from conveyor_sorting.paths import OUTPUTS_DIR
from conveyor_sorting.simulation.scene_builder import CookieSpec, SceneConfig, build_sorting_scene
from conveyor_sorting.control.yam_controller import MovingBeltSorter, YamIk


def build_scenarios() -> list[tuple[str, SceneConfig]]:
    scenarios: list[tuple[str, SceneConfig]] = []

    # 1. Nominal (matching reference Photo 2 sequence)
    scenarios.append(("nominal_photo2", SceneConfig()))

    # 2. Alternating orange/brown at faster belt (0.060 m/s) with lateral offsets & yaw perturbations
    scenarios.append((
        "fast_belt_alternating",
        SceneConfig(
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
            belt_speed_y=-0.045,
            cookies=(
                CookieSpec("cookie_brown_0", "brown", 0.365, 0.09, -0.12),
                CookieSpec("cookie_orange_0", "orange", 0.352, 0.23, 0.14),
                CookieSpec("cookie_orange_1", "orange", 0.364, 0.37, -0.09),
                CookieSpec("cookie_brown_1", "brown", 0.355, 0.51, 0.10),
            ),
        ),
    ))

    # 4. Grouped same-kind cookies, larger yaw perturbations (+-0.25 rad)
    scenarios.append((
        "grouped_yaw_perturb",
        SceneConfig(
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
        SceneConfig(belt_speed_y=-0.050, cookies=tuple(ck_list)),
    ))

    return scenarios


def main() -> int:
    ik = YamIk(arm_type="yam_pro", gripper_type="linear_4310")
    scenarios = build_scenarios()
    results = []
    passed = 0

    for name, cfg in scenarios:
        spec, cfg = build_sorting_scene(cfg)
        model = spec.compile()
        data = mujoco.MjData(model)
        sorter = MovingBeltSorter(model, data, cfg, ik=ik)
        res = sorter.run_episode(max_time_s=28.0)
        ok = res.success
        if ok:
            passed += 1
        row = {
            "scenario": name,
            "belt_speed_y": cfg.belt_speed_y,
            "belt_vy_est_mps": round(res.belt_vy_est_mps, 4),
            "placed": f"{res.placed_cookies}/{res.total_cookies}",
            "success": ok,
            "sim_duration_s": round(res.sim_duration_s, 2),
            "details": res.details,
        }
        results.append(row)
        print(f"[{ 'PASS' if ok else 'FAIL' }] {name:26s} | {row['placed']} | belt={cfg.belt_speed_y:.3f} (est {row['belt_vy_est_mps']:.4f}) | t={row['sim_duration_s']:.1f}s")
        if not ok:
            for dt in res.details:
                if not dt["in_matching_box"]:
                    print(f"    MISS {dt['name']}: pos={dt['final_pos']} vs box={dt['target_box']}")

    out_path = OUTPUTS_DIR / "eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"passed": passed, "total": len(scenarios), "runs": results}, indent=2))
    print(f"\nSummary: {passed}/{len(scenarios)} runs passed. Saved to {out_path}")
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    raise SystemExit(main())
