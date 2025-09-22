
# from airbot_data_collection.airbot.robots.airbot_play_mock import AIRBOTPlayMock as AIRBOTPlay

from airbot_data_collection.airbot.sensors.cameras.v4l2 import BsonV4L2Camera
from airbot_data_collection.airbot.sensors.cameras.v4l2 import V4L2CameraConfig

from airbot_arm import AIRBOTArm, SpeedProfile

from robot_config import RobotAHConfig
import pdb

class RobotAH:
    """Robot class for the AIRBOT Play robot."""

    def __init__(self, config: RobotAHConfig):
        self.config = config
        print("self.config",self.config)
        #initialize the robots and camares
        self.robots = {
            name: AIRBOTArm(interface=interface)
            for name, interface \
                in zip(self.config.robot_groups, self.config.robot_interface, strict=True)
        }
        self.cameras = {
            name: BsonV4L2Camera(V4L2CameraConfig(camera_index=index))
            for name, index in zip(self.config.camera_names, self.config.camera_index, strict=True)
        }

        self.camera_keys = list(self.cameras.keys())
        self.camera_values = list(self.cameras.values())

        self.robot_keys = list(self.robots.keys())
        self.robot_values = list(self.robots.values())

        for key, value in zip(self.robot_keys, self.robot_values, strict=True):
            if not value.connect():
                raise RuntimeError(f"Failed to configure {key}.")

        for key, value in zip(self.camera_keys, self.camera_values, strict=True):
            if not value.configure():
                raise RuntimeError(f"Failed to configure {key}.")

    def set_speed_profile(self, speed_profile:SpeedProfile):
        for robot in self.robot_values:
            robot.set_speed_profile(speed_profile)

    def switch_mode(self, mode):
        """Switch the mode of the robot."""
        for robot in self.robots.values():
            robot.switch_mode(mode)

    def capture_observation(self) -> dict:
        """Capture the current observation from the camera."""
        obs = {}

        for name, ins in zip(self.camera_keys, self.camera_values, strict=True):
            #返还的obs，{机器人名相机名/部件名}：值
            for key, value in ins.capture_observation().items():
                obs[f"{name}/{key}"] = value

        for name, ins in zip(self.robot_keys, self.robot_values, strict=True):
            for component in ["pos", "vel", "eff"]:
                data = getattr(ins, f"get_arm_{component}")()
                obs[f"{name}/arm/joint_state/{component}"]= data[:6]
                obs[f"{name}/eef/joint_state/{component}"] = data[-1:]
        return obs
    


    def send_action(self, action):
        """Send the action to the robot."""
        #根据机器人数量拆分
        for index, (_group, robot) in enumerate(self.robots.items()):
            robot.servo_arm_pos(list(action[index * 7 : (index + 1) * 7]))

    def get_qpos(self, obs: dict) -> list[float]:
        """Get the joint positions of the robot."""
        #获取的是关节位置信息
        qpos = []
        for group in self.config.robot_groups:
            qpos.extend(obs[f"{group}/arm/joint_state/pos"])
            qpos.extend(obs[f"{group}/eef/joint_state/pos"])
        return qpos

    def shutdown(self) -> bool:
        """Shutdown the robot."""
        for robot in self.robots.values():
            robot.disconnect()
        for camera in self.cameras.values():
            camera.shutdown()
        return True

    def move_to_joint_pos(self, action):
        for index, (_group, robot) in enumerate(self.robots.items()):
            robot.move_to_joint_pos(list(action[index * 7 : (index + 1) * 7]))


if __name__ == "__main__":

    import math
    import time

    config = RobotAHConfig(        
        camera_names = [],
        camera_index =[],
        robot_groups = ["left","right"],
        robot_interface = ["can_left","can_right"]
        )
    
    arm = RobotAH(config)

    obs = arm.capture_observation()
    print(obs)
    qpos = arm.get_qpos(obs)
    print(qpos)


    reset_action = [
        -0.001618136651813984,
        -1.0361113548278809,
        0.8421794176101685,
        1.6158959865570068,
        -0.6345375776290894,
        -1.6957406997680664,
        0.0,
        0.1323927342891693,
        -1.2208569049835205,
        1.0429750680923462,
        -2.0076663494110107,
        0.840582549571991,
        2.0390350818634033,
        0.0,
    ]
    
    arm.set_speed_profile("fast")

    #arm.send_action(reset_action)



    start_time = time.time()
    while True:
        arm.send_action(
            [math.sin(time.time() - start_time), 0, 0, 0, 0, 0, 0.07 * 0.5 * (1 - math.sin(time.time() - start_time))]*2
        )
        # print("pos:", arm.state().pos)
        # print("is_valid:", arm.state().is_valid)
        time.sleep(0.004)


    time.sleep(2)


    arm.shutdown()
