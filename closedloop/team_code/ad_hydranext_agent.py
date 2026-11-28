"""AD_env closed-loop agent: Hydra-NeXt + switchable trajectory tracker.

Only valid in the `b2d-hydranext` service, where Bench2DriveZoo/ -> the Hydra-NeXt tree.
TEAM_AGENT=leaderboard/team_code/ad_hydranext_agent.py
TEAM_CONFIG=Bench2DriveZoo/adzoo/vad/configs/hydra_next/hydra_next_eval.py+<ckpt>

Note: Hydra-NeXt averages four control proposals (trajectory+PID, direct control head, and two
dynamics-prior proposals). B2D_CONTROLLER replaces only the trajectory branch (1 of 4), so the
effect of the tracker is diluted compared with UniAD/VAD.
"""
from hydra_next_agent import HydraNextAgent
from ad_agent_base import ADAgentMixin


def get_entry_point():
    return "ADHydraNextAgent"


class ADHydraNextAgent(ADAgentMixin, HydraNextAgent):
    pass
