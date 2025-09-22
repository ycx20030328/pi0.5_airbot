
from typing import List, Optional
from enum import Enum
from interpolate import Interpolate
import numpy as np
import time
from logging import getLogger
from threading import Thread
import airbot_hardware_py as ah

import threading
from collections import deque

import math
import pdb


class bcolors:
    MAGENTA = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


class MotorControlMode(int, Enum):
    INVALID = 0x00
    MIT = 0x01  # MIT mode
    CSP = 0x02  # Cyclic Synchronous Position mode
    CSV = 0x03  # Cyclic Synchronous Velocity mode
    PVT = 0x04  # Cyclic Synchronous Position mode with Current Threshold


class SpeedProfile:
    FAST = "fast"
    SLOW = "slow"


class RobotMode:
    GRAVITY_COMP = "gravity_comp"
    PLANNING_POS = "planning_pos"
    SERVO_JOINT_POS = "servo_joint_pos"


class AIRBOTArm:
    def __init__(
        self, interface: str, 
        motor_types: List=[ 
        ah.MotorType.OD,
        ah.MotorType.OD,
        ah.MotorType.OD,
        ah.MotorType.DM,
        ah.MotorType.DM,
        ah.MotorType.DM,
        ah.EEFType.G2, 
        ah.MotorType.DM,
        ], 
        frequency: int = 250, 
        num_thread:int = 8,
        max_queue_len=None
    ):
        '''
        创建一个7自由度的机械臂，有效参数如下
        arm = ah.PlayWithEEF.create(
        ah.MotorType.OD,
        ah.MotorType.OD,
        ah.MotorType.OD,
        ah.MotorType.DM,
        ah.MotorType.DM,
        ah.MotorType.DM,
        ah.EEFType.G2, 
        ah.MotorType.DM,
        )
        '''

        assert len(motor_types) == 8, (
            "Inaccurate motor parameters for the AIRBOT arm with eef."
        )


        self._motors = []
        self._executors = None
        self.get_logger().info(
            bcolors.OKBLUE
            + f"Connecting to AIRBOT arm at {interface} with frequency {frequency}Hz."
        )
        #create an arm instance
        self.arm = ah.PlayWithEEF.create(*motor_types)
        self.arm_joints_num = 6

        #create gRPC stub
        self.executor = ah.create_asio_executor(num_thread)

        #attributes
        self.interface = interface
        self.frequency = frequency
        self._motor_types = motor_types
        self._freq = frequency
        self._is_connected = False
        self._eef_types = "G2"
        self._max_eff = [10, 10, 10, 10, 10, 10, 3]


        self.get_logger().info("Initialization Done!")




    def connect(self) -> bool:

      
        self.get_logger().info(
                bcolors.OKBLUE
                + f"Connecting to arm of motor type {self._motor_types}."
            )
        
        if self._is_connected:
             raise RuntimeError(f"{self} already connected")
        #init the arm
        if not self.arm.init(self.executor.get_io_context(), self.interface, self.frequency):
            raise RuntimeError("Failed to initialize arm")
        
        #configure the arm
        if self.configure():
            self._is_connected = True
        else:
            raise RuntimeError("Failed to configure arm")
        
        #set initial pos
        self._target_pos_cmd = self.get_arm_pos()

        #Start the control loop
        self._motor_thread = Thread(target=self._control_loop, daemon=True)
        self._motor_thread.start()
        self.get_logger().info(bcolors.OKGREEN + "Connected to AIRBOT arm.")
  
        return True

    def configure(self)-> bool:
        #enable motors
        if not self.arm.enable():
            return False


        #set PVT control mode
        if not self._set_control_mode("PVT"):
            return False

        #set the speed
        self._speed_profile = SpeedProfile.SLOW
        self.set_speed_profile(self._speed_profile)

        #pos is valid or set to zero
        
        pos = [0]* (self.arm_joints_num + 1) 
        vel = [math.pi/3]* (self.arm_joints_num + 1) 
        current =  [10.0] * self.arm_joints_num + [3.0]

        while True:
            if not self.arm.state().is_valid or not self.is_arm_arrive(pos,self.arm.state().pos):
                self.arm.pvt(pos,vel,current)
                time.sleep(0.004)
            else:
                break
        
        return True

    def is_arm_arrive(self, target, pose, tolerance_arm=0.02, tolerance_eef = 0.005)-> bool:
        return all(
            abs(target- pose) <= tolerance_arm
            for target, pose in zip(target[:6], pose[:6])
        ) and abs(target[0] - pose[0]) <= tolerance_eef


    def reset(self):
        self._return_to_zero()

    def _return_to_zero(self):
        # Return to zero
        pos = [0]* (self.arm_joints_num + 1) 
        while True:
            if not self.is_arm_arrive(pos,self.arm.state().pos):
                self.servo_arm_pos(pos)
                time.sleep(0.004)
            else:
                break



    def _set_control_mode(self, mode: str) -> bool:
        #设置控制模式
        mode_value = getattr(ah.MotorControlMode, mode.upper())
        
        self.arm.set_param("arm.control_mode", mode_value)
        self.arm.set_param("eef.control_mode", mode_value)
        self.get_logger().info(
            bcolors.OKBLUE
            + f"Set control mode {mode} ({ah.MotorControlMode.PVT})."
        )
        return True


    def _control_loop(self):
        period = 1 / self._freq
        start = time.monotonic()
        while self._is_connected:
            #print("print(self._target_pos_cmd):", self._target_pos_cmd)
            self._servo_arm_pos(self._target_pos_cmd)
            sleep_time = period - (time.monotonic() - start)
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                self.get_logger().warning(
                    f"Control loop is taking too long (exceeds {-sleep_time}s), skipping sleep."
                )
                #pass
            start = time.monotonic()
        self.get_logger().info("Exited control loop")


    def _safe_shutdown(self, timeout: float = 10.0):
        self.get_logger().info("Starting safe shutdown procedure...")
        self.arm.disable()
        self.arm.uninit()
        self.get_logger().info("Motors disabled and uninitialized")
        self._motor_thread.join()


    def disconnect(self) -> bool:
        if not self._is_connected:
            raise RuntimeError(f"{self} is not connected.")
        try:
            self._safe_shutdown()
        except Exception as e:
            self.get_logger().error(f"Safe shutdown failed: {e}")
            self.disable_motors()
            self.arm.uninit()
            self.eef.uninit()
            self._motor_thread.join()
        self._is_connected = False
        self.get_logger().info(f"{self} safely disconnected.")
        return True

 
    def switch_mode(self, mode: RobotMode)-> bool:
        self._current_mode = mode
        return True

    def get_control_mode(self):
        return self._current_mode

    def set_speed_profile(self, speed_profile: SpeedProfile):
        if speed_profile==SpeedProfile.SLOW:
            self._speed = [math.pi/3, math.pi/3, math.pi/3, math.pi/3, math.pi/3, math.pi/3, 15]
        elif speed_profile==SpeedProfile.FAST:
            self._speed = [math.pi, math.pi, math.pi, math.pi, math.pi, math.pi, 30]


    def servo_arm_pos(self, position):   
        self._target_pos_cmd = position

       

    def _servo_arm_pos(self, position):
        return self._perform_state("pvt", position)


    def move_to_joint_pos(self, position):
        duration = 2
        way_points = Interpolate.way_points_interpolate(
            (self.get_arm_pos(), position), np.array([0, duration]), freq=self._freq
        )
        start = time.monotonic()
        period = 1 / self._freq
        self.get_logger().info(f"{way_points[0]}")
        self.get_logger().info(f"{way_points[-1]}")
        self.get_logger().info(f"number of way_points: {len(way_points)}")

        for way_point in way_points:
            self.servo_arm_pos(way_point)
            sleep_time = period - (time.monotonic() - start)
            if sleep_time > 0:
                time.sleep(sleep_time)
        print(f"Move to joint position completed in {time.monotonic() - start}s.")



    def get_product_info(self):
        return {
            "product_type": "play",
            "eef_types": ["G2"], #“E2B”
            "arm_joint_names": [f"joint{i}" for i in range(1, 7)],
            "eef_joint_names": ["arm_eef_gripper_joint"],
        }
    

    def get_arm_pos(self):
        return self._perform_state("pos")

    def get_arm_vel(self):
        return self._perform_state("vel")
    
    def get_arm_eff(self):
        return self._perform_state("eff")



    def get_logger(self):
        return getLogger(self.__class__.__name__)

    def _perform_state(
        self, field: str = "", cmd: Optional[float] = None
    ) -> List[float]:

        #field包括（pos,vel,eff,is_valid）
        if cmd is None:
            return getattr(self.arm.state(), field)#[slc]
        else:
            #发送动作指令
            getattr(self.arm, field)(
                pos = cmd, 
                max_vel = self._speed, max_eff = self._max_eff)



if __name__ == "__main__":
    from airbot_data_collection.utils import init_logging
    import logging
    import pdb

    init_logging(logging.INFO)


    # executor = ah.create_asio_executor(8)
    # io_ctx = executor.get_io_context()

    # arm = ah.PlayWithEEF.create(
    #     ah.MotorType.OD,
    #     ah.MotorType.OD,
    #     ah.MotorType.OD,
    #     ah.MotorType.DM,
    #     ah.MotorType.DM,
    #     ah.MotorType.DM,
    #     ah.EEFType.G2,
    #     ah.MotorType.DM,#?
    # )
    # pdb.set_trace()  
    # arm.init(io_ctx, "can_right", 250)
    # arm.enable()
    # exit()

    arm = AIRBOTArm(
        interface="can_right",
        motor_types=[
        ah.MotorType.OD,
        ah.MotorType.OD,
        ah.MotorType.OD,
        ah.MotorType.DM,
        ah.MotorType.DM,
        ah.MotorType.DM,
        ah.EEFType.G2,
        ah.MotorType.DM,],
        frequency=250,
    )

    pdb.set_trace()

    # connect to the arm
    if not arm.connect():
        raise RuntimeError("Failed to connect to the AIRBOT arm.")
    


    # get current state
    print(arm.arm.state().is_valid)
    print("Arm pos:",arm.get_arm_pos())
    print("Arm vel:",arm.get_arm_vel())
    print("Arm eff:",arm.get_arm_eff())

    print(arm.arm.state().is_valid)

    # set speed profile
    #arm.set_speed_profile(SpeedProfile.FAST)

    # set eef pos
    #arm.servo_arm_pos([-1.79])
    input("Press Enter to continue...")
    #pdb.set_trace()
    #arm.servo_arm_pos([0.0]*6+[0.072])



    

    # set planning position cmd
    arm.switch_mode(RobotMode.PLANNING_POS)
    # arm.move_to_joint_pos([
    #         0.0,
    #         -1.1840663267948965,
    #         1.1840663267948965,
    #         -90 / 360.0 * 2 * math.pi,
    #         90 / 360.0 * 2 * math.pi,
    #         0.0,
    #         0.0])

    # time.sleep(2)

    start_time = time.time()
    while True:
        arm.servo_arm_pos(
            [math.sin(time.time() - start_time), 0, 0, 0, 0, 0, 0.07 * 0.5 * (1 - math.sin(time.time() - start_time))]
        )
        # print("pos:", arm.state().pos)
        # print("is_valid:", arm.state().is_valid)
        time.sleep(0.004)

    # set servo position cmd
    # arm.switch_mode(RobotMode.SERVO_JOINT_POS)
    # arm.servo_joint_pos([0.0] * 6)

    # disconnect from the arm
    # print("Disconnecting from the AIRBOT arm...")
    # arm.disconnect()
