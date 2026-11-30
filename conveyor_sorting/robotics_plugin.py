"""Locate the local Robotics plugin skill scripts used by the controllers."""

import os
from pathlib import Path
import sys


def add_skill_scripts(skill: str, script: str) -> None:
    configured_dir = os.environ.get("ROBOTICS_PLUGIN_DIR")
    plugin_dir = (
        Path(configured_dir).expanduser()
        if configured_dir
        else Path.home() / ".gemini/config/plugins/robotics"
    )
    scripts = plugin_dir.resolve() / "skills" / skill / "scripts"
    if not (scripts / script).is_file():
        raise ModuleNotFoundError(
            f"Robotics plugin script missing: {scripts / script}. "
            "Set ROBOTICS_PLUGIN_DIR to the plugin directory that contains skills/."
        )
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
