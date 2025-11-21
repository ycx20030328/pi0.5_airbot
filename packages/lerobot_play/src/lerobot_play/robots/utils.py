"""
Copyright: qiuzhi.tech
Author: hanyang
Date: 2025-09-10 17:34:34
LastEditTime: 2025-09-10 17:55:52
"""
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot


def make_robot_from_config(config: RobotConfig) -> Robot:
    
    if config.type == "airbot_play_follower":
        from .airbot_play_follower import AirbotPlayFollower

        return AirbotPlayFollower(config)

    elif config.type == "airbot_PTK_follower":
        from .airbot_ptk_follower import AirbotPTKFollower

        return AirbotPTKFollower(config)

    elif config.type == "airbot_PTK_follower_LPS":
     
        
        from .airbot_ptk_follower import AirbotPTKFollowerLPS

        return AirbotPTKFollowerLPS(config)

    else:
        raise ValueError(config.type)
