"""Unified sim-to-real runner for LiteArm SE + LiteGrip + RealSense D435i."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from robosim_gauntlet import episode
from robosim_gauntlet import preflight

from litearm_sim2real.config_cal import load_calibration_bundle
from litearm_sim2real.cup_controller import CupInvertController
from litearm_sim2real.cup_perception import localize_cup_rgbd
from litearm_sim2real.cup_task import LiteArmCupInvertTask
from litearm_sim2real.real_devices import RealSenseD435Device, probe_hardware_readonly
from litearm_sim2real.safety import LiteArmSafetyAndIk


def _render_rollout_sheet(task: LiteArmCupInvertTask, res: episode.EpisodeResult, out_dir: Path) -> Path:
    """Replays logged joint commands in MuJoCo to render a 6-panel visual contact sheet."""
    cal = task.calibration()
    from litearm_sim2real.sim_devices import ATTACHMENT_PREFIX, build_cup_invert_spec

    spec = build_cup_invert_spec(
        cal,
        cup_xy=task.cup_xy,
        cup_yaw_rad=task.cup_yaw_rad,
        cup_height_m=task.cup_height_m,
        cup_r_bot_m=task.cup_r_bot_m,
        cup_r_top_m=task.cup_r_top_m,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    from litearm_sim2real.constants import ARM_JOINTS, GRIPPER_MJ_STROKE_M, JOINT_POSITION_KEYS, PARK_Q

    for i, j in enumerate(ARM_JOINTS):
        data.qpos[model.joint(f"{ATTACHMENT_PREFIX}{j}").qposadr[0]] = float(PARK_Q[i])
        data.ctrl[model.actuator(f"{ATTACHMENT_PREFIX}{j}").id] = float(PARK_Q[i])
    data.qpos[model.joint(f"{ATTACHMENT_PREFIX}gripper").qposadr[0]] = GRIPPER_MJ_STROKE_M
    data.qpos[model.joint(f"{ATTACHMENT_PREFIX}gripper_left").qposadr[0]] = GRIPPER_MJ_STROKE_M
    data.ctrl[model.actuator(f"{ATTACHMENT_PREFIX}gripper").id] = GRIPPER_MJ_STROKE_M
    for _ in range(30):
        mujoco.mj_step(model, data)

    # Set up offscreen renderer using hero_cam for intuitive 3/4 view
    renderer = mujoco.Renderer(model, height=480, width=640)
    n_ticks = len(res.log)
    snap_indices = sorted({int(x) for x in np.linspace(0, n_ticks - 1, 6)})
    tiles = []

    from litearm_sim2real.constants import GOAL_POSITION_KEYS, GRIPPER_JOINT
    from litearm_sim2real.sim_devices import GRIPPER_SQUEEZE_M

    arm_act_ids = [model.actuator(f"{ATTACHMENT_PREFIX}{j}").id for j in ARM_JOINTS]
    grip_act_id = model.actuator(f"{ATTACHMENT_PREFIX}{GRIPPER_JOINT}").id
    substeps = max(1, round(task.control_dt_s / float(model.opt.timestep)))

    for tick_i, tick in enumerate(res.log):
        if tick_i > 0 and tick.cmd:
            for idx, j in enumerate(ARM_JOINTS):
                k = GOAL_POSITION_KEYS[j]
                if k in tick.cmd:
                    data.ctrl[arm_act_ids[idx]] = float(tick.cmd[k])
            gk = GOAL_POSITION_KEYS[GRIPPER_JOINT]
            if gk in tick.cmd:
                gn = float(tick.cmd[gk])
                data.ctrl[grip_act_id] = -GRIPPER_SQUEEZE_M + gn * (GRIPPER_MJ_STROKE_M + GRIPPER_SQUEEZE_M)
            for _ in range(substeps):
                mujoco.mj_step(model, data)
        if tick_i in snap_indices:
            renderer.update_scene(data, camera="hero_cam")
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cup_z = float(data.body("paper_cup").xpos[2])
            cup_nz = float(data.body("paper_cup").xmat[8])
            cv2.putText(
                bgr,
                f"tick={tick_i} t={tick_i*task.control_dt_s:.1f}s z={cup_z:.3f} nz={cup_nz:+.2f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            tiles.append(bgr)

    renderer.close()
    while len(tiles) < 6:
        tiles.append(tiles[-1].copy())
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "cup_invert_sim_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)
    return sheet_path


def _write_compact_mcap(
    task: LiteArmCupInvertTask,
    res: episode.EpisodeResult,
    mcap_dir: Path,
    *,
    agent_id: str,
    outcome_str: str,
) -> str:
    """Saves compact MCAP episode log (8-DOF joint readings; avoids dense float32 depth JSON)."""
    from dm_env import specs
    from mujoco_playground import real as mp_real
    import dm_env
    from litearm_sim2real.constants import FOLLOWER_COMMAND_TIMESTAMP, JOINT_POSITION_KEYS

    mcap_dir.mkdir(parents=True, exist_ok=True)
    if not res.log or not res.log[-1].cmd:
        return ""
    obs_spec = {k: specs.Array((), np.float32) for k in JOINT_POSITION_KEYS.values()}
    obs_spec[FOLLOWER_COMMAND_TIMESTAMP] = specs.Array((), np.int64)
    act_spec = {k: specs.Array((), np.float32) for k in res.log[-1].cmd}
    logger = mp_real.create_logger(
        timestep_spec=dm_env.TimeStep(
            step_type=specs.Array((), np.int32),
            reward=specs.Array((), np.float32),
            discount=specs.Array((), np.float32),
            observation=obs_spec,
        ),
        action_spec=act_spec,
        policy_extra_spec={},
        image_observation_keys=[],
        timestamp_key="follower/command_timestamp",
        task_id=task.task_id,
        agent_id=agent_id,
        output_directory=str(mcap_dir),
        control_timestep_seconds=float(task.control_dt_s),
        outcome=lambda: outcome_str,
    )
    obs0 = {k: np.asarray(res.log[0].meas[k]) for k in obs_spec if k in res.log[0].meas}
    logger.reset(dm_env.restart(obs0))
    for t in res.log[1:]:
        if t.cmd and act_spec:
            obs_t = {k: np.asarray(t.meas[k]) for k in obs_spec if k in t.meas}
            cmd_t = {k: np.asarray(t.cmd[k], np.float32) for k in act_spec}
            logger.record_action_and_next_timestep(
                cmd_t, dm_env.transition(np.float32(0.0), obs_t, np.float32(1.0))
            )
    logger.write()
    logger.close()
    mcaps = sorted(mcap_dir.rglob("*.mcap"), key=lambda p: p.stat().st_mtime)
    return str(mcaps[-1]) if mcaps else ""


def run_sim(args: argparse.Namespace) -> int:
    task = LiteArmCupInvertTask(cup_xy=(args.cup_x, args.cup_y))
    print("[sim] Running robosim_gauntlet preflight...", flush=True)
    warns = preflight.run(task)
    print(f"[sim] Preflight complete (messages={warns})", flush=True)

    out_dir = Path(args.out_dir)
    prompts = tuple(s.strip() for s in args.prompt.split(",") if s.strip())
    ctrl = CupInvertController(
        mode="sim",
        sam3_url=args.sam3_url or None,
        sam3_prompts=prompts or ("white paper cup", "paper cup"),
    )
    print(f"[sim] Running robosim_gauntlet episode on T0 (cup_xy={task.cup_xy})...", flush=True)
    res = episode.run_episode(
        task,
        ctrl.run,
        tier="T0",
        mode="sim",
        base_seed=args.seed,
        mcap_dir=None,
    )

    mcap_file = _write_compact_mcap(
        task,
        res,
        out_dir / "mcap",
        agent_id="sim",
        outcome_str="success" if res.grade.safe_pass else "failure",
    )

    print(f"[sim] Outcome: {res.outcome}", flush=True)
    print(f"[sim] Grade: success={res.grade.success} safe={res.grade.safe} safe_pass={res.grade.safe_pass}", flush=True)
    print(f"[sim] Violations: {res.grade.violations}", flush=True)
    print(f"[sim] Metrics: {json.dumps(dict(res.grade.metrics), indent=2)}", flush=True)
    print(f"[sim] MCAP log: {mcap_file}", flush=True)

    sheet = _render_rollout_sheet(task, res, out_dir)
    print(f"[sim] Visual contact sheet: {sheet}", flush=True)
    return 0 if res.grade.safe_pass else 1


def run_probe(args: argparse.Namespace) -> int:
    cal = load_calibration_bundle()
    safety = LiteArmSafetyAndIk(mount_plane=cal.mount_plane, table_z_m=cal.table_z_m)
    hw = probe_hardware_readonly()
    print("[probe] Hardware status:")
    print(json.dumps(hw, indent=2, ensure_ascii=False))

    q_live = hw["litearm"]["q_rad"]
    if q_live is not None:
        viol = safety.check_joints_safe(q_live, allow_near_table_tip=True)
        note = ""
        if viol and viol.reason == "joint2_limit" and not hw["litearm"]["enabled"] and abs(q_live[1] - (-1.7453)) < 0.01:
            note = " (normal unpowered rest on J2=-100 deg hard stop; inward command to PARK_Q clears cleanly)"
        print(f"[probe] Live arm pose safety check: {viol or 'SAFE'}{note}")
    v_home = safety.check_joints_safe(cal.home_q)
    print(f"[probe] Calibrated park pose (robot_home.json) safety check: {v_home or 'SAFE'}")

    cam = RealSenseD435Device(
        config_dir=cal.config_dir if (cal.config_dir / "camera_config.json").exists() else None
    )
    cam.connect()
    try:
        cal.camera.validate_camera_match(live_serial=cam.camera_serial, live_k=cam.k_matrix)
        meas = cam.get_measurements()
        intr = cam.intrinsics_fx_fy_cx_cy
        print(f"[probe] RealSense intrinsics (fx,fy,cx,cy): {intr}")
        print(
            f"[probe] Calibration K (fx,fy,cx,cy): "
            f"{(cal.camera.fx, cal.camera.fy, cal.camera.cx, cal.camera.cy)}"
        )
        rgb = np.asarray(meas["overhead_cam"], dtype=np.uint8)
        dep = np.asarray(meas["overhead_cam_depth"], dtype=np.float32)
        sam3_client = None
        if args.sam3_url:
            from conveyor_sorting.perception.sam3_client import SAM3RemoteClient

            sam3_client = SAM3RemoteClient(args.sam3_url, encode_fmt="png")
            print(f"[probe] SAM 3 enabled on {args.sam3_url}: {sam3_client.health()}")
        prompts = tuple(s.strip() for s in args.prompt.split(",") if s.strip()) or (
            "white paper cup",
            "paper cup",
        )
        det = localize_cup_rgbd(
            rgb,
            dep,
            cal.camera,
            sam3_client=sam3_client,
            prompts=prompts,
            safety=safety,
            q_arm=q_live,
            gripper_norm=1.0,
            nominal_table_z_m=cal.table_z_m,
        )
        print(f"[probe] Live cup detection: {det}")

        # Save annotated preview
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if sam3_client is not None:
            resp = sam3_client.segment(rgb, prompts=list(prompts), score_threshold=0.30)
            for sdet in resp.detections:
                if sdet.mask is not None:
                    cnts, _ = cv2.findContours(
                        (sdet.mask.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(vis, cnts, -1, (255, 180, 0), 2)
        if det is not None:
            uv = (int(round(det.centroid_uv[0])), int(round(det.centroid_uv[1])))
            cv2.circle(vis, uv, 12, (0, 255, 0), 3)
            cv2.putText(
                vis,
                f"Cup base=({det.center_base[0]:.3f},{det.center_base[1]:.3f}) h={det.height_m*100:.1f}cm D={det.diameter_m*100:.1f}cm",
                (max(10, uv[0] - 180), max(30, uv[1] - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            if args.plan_live:
                ctrl = CupInvertController(
                    mode="real",
                    sam3_url=args.sam3_url or None,
                    sam3_prompts=prompts,
                )
                plan = ctrl.plan_for_detection(det)
                print(
                    f"[probe] Planned 180-deg flip trajectory from live scene OK! "
                    f"place_xy={plan.place_xy}, phi_deg={np.rad2deg(plan.phi_rad):.1f}, roll_sgn={plan.roll_sign}"
                )
        else:
            cv2.putText(
                vis,
                "No paper cup detected in tabletop ROI yet",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 200, 255),
                2,
            )
        img_out = out_dir / "real_probe_rgbd.png"
        cv2.imwrite(str(img_out), vis)
        print(f"[probe] Saved annotated D435i preview: {img_out}")
    finally:
        cam.close()
    return 0


def run_real(args: argparse.Namespace) -> int:
    if not args.go:
        print("[real] Refusing live motor actuation without --go flag (use --mode=probe first).")
        return 2
    task = LiteArmCupInvertTask(enable_real_motion=True)
    prompts = tuple(s.strip() for s in args.prompt.split(",") if s.strip())
    ctrl = CupInvertController(
        mode="real",
        sam3_url=args.sam3_url or None,
        sam3_prompts=prompts or ("white paper cup", "paper cup"),
    )
    mcap_dir = Path(args.out_dir) / "real_mcap"
    res = episode.run_episode(
        task,
        ctrl.run,
        tier="T0",
        mode="real",
        base_seed=0,
        mcap_dir=None,
    )
    ok = bool(res.grade.safe and res.outcome.get("status") == "done")
    mcap_file = _write_compact_mcap(
        task,
        res,
        mcap_dir,
        agent_id="real",
        outcome_str="success" if ok else "failure",
    )
    print(f"[real] Outcome: {res.outcome}")
    print(f"[real] Grade: safe={res.grade.safe}, violations={res.grade.violations}")
    print(f"[real] MCAP log: {mcap_file}")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["sim", "probe", "real"], default="sim")
    p.add_argument("--cup-x", type=float, default=-0.04)
    p.add_argument("--cup-y", type=float, default=0.28)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="outputs/cup_sim2real")
    p.add_argument("--plan-live", action="store_true", help="During probe, validate full IK plan if cup detected")
    p.add_argument("--sam3-url", type=str, default="", help="Optional Thor SAM 3 server URL (e.g. http://192.168.55.1:8765)")
    p.add_argument("--prompt", type=str, default="white paper cup,paper cup,upside down cup", help="Comma-separated SAM 3 concept prompts")
    p.add_argument("--go", action="store_true", help="Required arming flag for --mode=real")
    args = p.parse_args()

    if args.mode == "sim":
        return run_sim(args)
    if args.mode == "probe":
        return run_probe(args)
    return run_real(args)


if __name__ == "__main__":
    sys.exit(main())
