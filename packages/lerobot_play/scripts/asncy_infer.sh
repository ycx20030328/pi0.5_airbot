python3 -m lerobot_play.infer \
    --policy openpi_pi05 \
    --task_description "pick the blocks" \
    --model_path "/home/cytham/workspace/gitlab/openpi/checkpoints/fold_t/17000/"\
    --config_path "/home/cytham/workspace/gitlab/openpi/data/fold_clothes_pi05/"\
    --async_infer \
    --server_address "localhost:8080" \
    --robot.type=airbot_PTK_follower_LPS \
    --robot.left_arm_port=can_left \
    --robot.right_arm_port=can_right \
    --robot.id=PTK_follower \
    --robot.cameras='{
        "left_wrist_0_rgb": {"type": "opencv", "index_or_path": "/dev/video4", "width": 640, "height": 480, "fps": 25},
        "right_wrist_0_rgb": {"type": "opencv","index_or_path": "/dev/video6", "width": 640, "height": 480, "fps": 25},
        "base_0_rgb": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 25}
    }' \
    --num_episodes=1 \
    --episode_time_sec=100 \
    --fps=30