"""Viewer-side Studio plugin with Free Camera note and interactive scene controls."""

from __future__ import annotations

from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

from integrations.mujoco_studio import messages as user_messages

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
    """Interactive Dear ImGui control panel for multi-item sorting scene inspection."""

    seed: int = 42
    num_items: int = 4
    force_mode: int = 0
    belt_speed_y: float = 0.0
    hold_park: bool = True
    telemetry: user_messages.ConveyorTelemetry = user_messages.ConveyorTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.ConveyorTelemetry) -> None:
        self.telemetry = snapshot

    def _send_params(self) -> None:
        self.viewer.send_to_sim(
            user_messages.SceneParamsConfig(
                seed=int(self.seed),
                num_items=int(self.num_items),
                force_mode=int(self.force_mode),
                belt_speed_y=float(self.belt_speed_y),
                hold_park=bool(self.hold_park),
            )
        )

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "Conveyor Sorting Scene###ConveyorSortingWindow", self.window_open
        )
        try:
            if not expanded:
                return
            imgui.TextUnformatted("Camera: Free Camera (LMB Orbit / RMB Pan / Scroll Zoom)")
            imgui.TextUnformatted(f"Sim Time: {self.telemetry.sim_time:.2f} s")
            imgui.Separator()

            changed = False
            s_ch, new_seed = imgui.InputInt("Random Seed", self.seed)
            if s_ch:
                self.seed = max(0, int(new_seed))
                changed = True

            n_ch, new_n = imgui.SliderInt("Items Count", self.num_items, 1, 5)
            if n_ch:
                self.num_items = int(new_n)
                changed = True

            # Orientation mode buttons
            imgui.TextUnformatted("Orientation:")
            for idx, lbl in enumerate(("Mixed", "Front-Up", "Back-Up")):
                imgui.SameLine()
                if imgui.RadioButton(lbl, self.force_mode == idx):
                    self.force_mode = idx
                    changed = True

            b_ch, new_vy = imgui.SliderFloat("Belt Speed (m/s)", self.belt_speed_y, -0.06, 0.0)
            if b_ch:
                self.belt_speed_y = float(new_vy)
                changed = True

            h_ch, new_hold = imgui.Checkbox("Hold LiteArm Park Pose", self.hold_park)
            if h_ch:
                self.hold_park = bool(new_hold)
                changed = True

            if changed:
                self._send_params()

            if imgui.Button("Reset / Respawn Scene"):
                self.viewer.send_to_sim(user_messages.ResetSceneEvent())

            imgui.Separator()
            imgui.TextUnformatted(f"Spawned Items (seed={self.telemetry.seed}):")
            for row in self.telemetry.items:
                side = "FRONT (Label)" if row.front_up else "BACK (Blank)"
                imgui.BulletText(
                    f"{row.item_type} | {side} | {row.label_id} -> {row.sorting_zone}"
                )
        finally:
            imgui.End()
