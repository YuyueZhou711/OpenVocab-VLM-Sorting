#!/usr/bin/env python3
"""Add the LiteArm cookie sorting viewer scene to a local PAOS LiteArm Skill."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
import yaml


PROFILE = "mujoco-litearm-cookie-sorting"
BASE_PROFILE = "mujoco-litearm-stack-blocks"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOT = Path("assets/robots/litearm")
SCENE = ROBOT / "mjcf/cookie_sorting/litearm_cookie_sorting.mjb"
# MJCF camera names from the viewer, followed by PAOS camera IDs and frame rates.
CAMERAS = {
    "main_camera": ("main", 10),
    "overhead_camera": ("overhead", 10),
    "hero_camera": ("hero", 5),
    "litearm_hand": ("hand", 10),
}


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def write_yaml(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True))


def export_scene(source: Path, output: Path) -> tuple[dict, list[str]]:
    # Build the same model as the viewer. MJB retains its compiled textures,
    # lighting and camera precision and carries every asset in one file.
    sys.path.insert(0, str(source))
    if (source / "conveyor_sorting").is_dir():
        from conveyor_sorting.simulation.scene_builder import (
            LITEARM_COOKIE_HOME_QPOS as HOME_QPOS,
            SceneConfig,
            build_sorting_scene,
        )
    else:
        # Accept checkouts with the original flat layout via --scene-source.
        from scene_builder import SceneConfig, build_sorting_scene
        from viewer_conveyor_litearm import HOME_QPOS

    with TemporaryDirectory(prefix="cookie-sorting-meshes-") as temp:
        spec, config = build_sorting_scene(SceneConfig(robot="litearm", assets_dir=Path(temp)))
        model = spec.compile()
        output.mkdir(parents=True)
        mujoco.mj_saveModel(model, str(output / SCENE.name))
    attribution = source / "assets/real/SOURCES.md"
    if attribution.is_file():
        shutil.copyfile(attribution, output / "TEXTURE_SOURCES.md")

    home = {name.removeprefix("litearm_"): value for name, value in HOME_QPOS.items()}
    targets = [cookie.name for cookie in config.cookies] + ["box_orange", "box_brown"]
    return home, targets


def bundle_simulator(source: Path, profile: Path) -> None:
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    if project["name"] != "mujoco-sim" or project["version"] != "1.1.1":
        raise ValueError("Expected operator-simulator-mujoco source v1.1.1 for Dora 0.4.1")
    with ZipFile(profile / "mujoco_sim_v1.zip", "w", ZIP_DEFLATED) as archive:
        code = source / "src"
        for path in sorted((code / "mujoco_sim").glob("*.py")):
            archive.write(path, path.relative_to(code).as_posix())
        for name in ("LICENSE", "NOTICE"):
            if (source / name).is_file():
                archive.write(source / name, name)
    shutil.copyfile(Path(__file__).with_name("cookie_sorting_runtime.py"), profile / "cookie_sorting_runtime.py")


def install_profile(skill: Path, source: Path, runtime_python: Path, simulator_source: Path,
                    belt_speed: float = 0.0) -> None:
    manifest = read_yaml(skill / "skill.yaml")
    if manifest["name"] != "robot-control-sim-litearm":
        raise ValueError("Expected the robot-control-sim-litearm Skill directory")
    profile_path = skill / "profiles" / PROFILE
    scene_path = skill / SCENE.parent
    if PROFILE in manifest["profiles"] or profile_path.exists() or scene_path.exists():
        raise FileExistsError(f"{PROFILE} already exists in {skill}")

    with TemporaryDirectory(prefix="cookie-sorting-", dir=skill) as temp:
        staging = Path(temp)
        home, targets = export_scene(source, staging / "scene")
        # MuJoCo binary models must be loaded by the same engine version.
        subprocess.run([
            str(runtime_python), "-c",
            "import dora, forge_common, forge_msgs, cv2, mujoco, sys; "
            "assert mujoco.__version__ == sys.argv[1]; mujoco.MjModel.from_binary_path(sys.argv[2])",
            mujoco.__version__, str(staging / "scene" / SCENE.name),
        ], check=True)

        profile = staging / "profile"
        shutil.copytree(skill / "profiles" / BASE_PROFILE, profile, ignore=shutil.ignore_patterns("out"))
        bundle_simulator(simulator_source, profile)
        simulator = read_yaml(profile / "simulator.yaml")
        simulator["model_path"] = f"../../{SCENE.as_posix()}"
        simulator["image_format"] = "png"
        # The second finger is coupled in MJCF and has no PAOS actuator.
        controlled_home = {joint["name"]: home[joint["name"]] for joint in simulator["joints"]}
        simulator["initial_state"]["joint_positions"] = controlled_home
        simulator["image_forward"] = {
            camera: {"output": f"image/{name}", "fps": fps, "width": 640, "height": 480}
            for camera, (name, fps) in CAMERAS.items()
        }
        simulator["pose_targets"] = {name: name for name in targets}
        write_yaml(profile / "simulator.yaml", simulator)

        descriptor = read_yaml(skill / ROBOT / "robot.yaml")
        if descriptor["initial_qpos"] != controlled_home:
            raise ValueError("Scene home pose differs from the PAOS reset contract")
        descriptor.update(model=SCENE.relative_to(ROBOT).as_posix(),
                          notes=descriptor["notes"] + " Cookie sorting conveyor scene.")
        write_yaml(profile / "robot.yaml", descriptor)
        control = read_yaml(profile / "sim_control_policy.yaml")
        control["robot_descriptor_path"] = "robot.yaml"
        write_yaml(profile / "sim_control_policy.yaml", control)

        image_ids = [f"image/{name}" for name, _fps in CAMERAS.values()]
        gateway = read_yaml(profile / "gateway.yaml")
        gateway["image_input_ids"] = image_ids
        write_yaml(profile / "gateway.yaml", gateway)
        dataflow = read_yaml(profile / "dataflow.yaml")
        nodes = {node["id"]: node for node in dataflow["nodes"]}
        gateway_inputs = nodes["gateway"]["inputs"]
        nodes["gateway"]["inputs"] = {key: value for key, value in gateway_inputs.items()
                                         if not key.startswith("image/")}
        nodes["gateway"]["inputs"].update({camera: f"mujoco/{camera}" for camera in image_ids})
        simulator_node = nodes["mujoco"]
        # Dora resolves the executable path. Invoke through env so the venv's
        # Python symlink is used as-is and retains its own site-packages.
        simulator_node["path"] = "/usr/bin/env"
        simulator_node["args"] = shlex.join([
            str(runtime_python.absolute()), "cookie_sorting_runtime.py", "--config", "simulator.yaml",
        ])
        outputs = simulator_node["outputs"]
        simulator_node["outputs"] = [value for value in outputs if not value.startswith("image/")] + image_ids
        if belt_speed:
            simulator_node.setdefault("env", {})["PAOS_COOKIE_BELT_SPEED_MPS"] = str(belt_speed)
            simulator_node["outputs"].append("cookie_scene_state")
        write_yaml(profile / "dataflow.yaml", dataflow)

        profile_manifest = dict(manifest["profiles"][BASE_PROFILE])
        profile_manifest["dataflow"] = f"profiles/{PROFILE}/dataflow.yaml"
        profile_manifest["required_binaries"] = [
            binary for binary in profile_manifest["required_binaries"] if binary != "mujoco_sim"
        ]
        profile_manifest["required_assets"] = [str(ROBOT / "litearm_with_gripper.urdf"), str(SCENE)]
        manifest["profiles"][PROFILE] = profile_manifest
        write_yaml(staging / "skill.yaml", manifest)
        (staging / "scene").rename(scene_path)
        profile.rename(profile_path)
        os.replace(staging / "skill.yaml", skill / "skill.yaml")
    print(f"Installed {PROFILE} in {skill}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-dir", type=Path, required=True)
    parser.add_argument("--scene-source", type=Path, default=PROJECT_ROOT,
                        help="conveyor project directory (defaults to this project)")
    parser.add_argument("--runtime-python", type=Path, required=True,
                        help="Python with the viewer's MuJoCo version and Forge v1 dependencies")
    parser.add_argument("--simulator-source", type=Path, required=True,
                        help="operator-simulator-mujoco source tree v1.1.1")
    parser.add_argument("--belt-speed-mps", type=float, default=0.0,
                        help="Signed belt velocity after entering pickup zone, e.g. -0.001")
    args = parser.parse_args()
    if not -0.05 <= args.belt_speed_mps <= 0.05:
        parser.error("belt speed must be finite and within ±0.05 m/s")
    install_profile(args.skill_dir.resolve(), args.scene_source.resolve(), args.runtime_python,
                    args.simulator_source.resolve(), args.belt_speed_mps)


if __name__ == "__main__":
    main()
