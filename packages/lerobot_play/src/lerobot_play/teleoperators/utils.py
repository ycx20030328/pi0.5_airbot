from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator


def make_teleoperator_from_config(config: TeleoperatorConfig) -> Teleoperator:
    if config.type == "airbot_replay":
        from .airbot_replay import AirbotReplay

        return AirbotReplay(config)

    elif config.type == "airbot_PTK_leader":
        from .airbot_ptk_leader import AirbotPTKLeader

        return AirbotPTKLeader(config)

    else:
        raise ValueError(config.type)
