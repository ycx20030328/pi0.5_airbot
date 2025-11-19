from typing import Any

from pydantic import BaseModel


class RobotConfig(BaseModel):
    """Configuration for the AIRBOT robot."""

    robot_type: str = "play"
    robot_groups: list[str] = ["left", "right"]
    robot_ports: list[int] = [50051, 50053]
    #cytham:注意修改相机名称
    #camera_names: list[str] = ["top_camera_0_rgb", "front_camera_0_rgb","left_wrist_0_rgb", "right_wrist_0_rgb"]
    camera_names: list[str] = ["base_0_rgb","left_wrist_0_rgb", "right_wrist_0_rgb"]
    #["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
    camera_index: list[int | str] = [4, 8, 6, 0]

    def model_post_init(self, __context: Any) -> None:
        for _ in range(len(self.camera_names) - len(self.camera_index)):
            self.camera_names.pop()



class RobotAHConfig(BaseModel):
    """Configuration for the AIRBOT robot."""

    robot_type: str = "play"

    robot_groups: list[str] = ["left", "right"]
    robot_interface: list[str] = ["can_left", "can_right"]

    #cytham:注意修改相机名称
    camera_names: list[str] = ["base_0_rgb","left_wrist_0_rgb", "right_wrist_0_rgb"]
    
    #["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"]
    camera_index: list[int | str] = [2, 4, 6]

    init_pos: list[list[float]] = [[
        -0.06,
        -1.12,
        0.92,
        1.36,
        -1.02,
        -1.34,
        0.0,],
        [0.06,
        -1.12,
        0.92,
        -1.36,
        1.02,
        1.34,
        0.0,
    ]]

    def model_post_init(self, __context: Any) -> None:
        for _ in range(len(self.camera_names) - len(self.camera_index)):
            self.camera_names.pop()