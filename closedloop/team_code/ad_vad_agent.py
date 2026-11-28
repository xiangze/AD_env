"""AD_env closed-loop agent: Bench2DriveZoo VAD + switchable trajectory tracker.

TEAM_AGENT=leaderboard/team_code/ad_vad_agent.py
TEAM_CONFIG=Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py+<ckpt>
Controller: B2D_CONTROLLER=pid|lqr|simple|acados (see trajectory_tracker.py)
"""
from Bench2DriveZoo.team_code.vad_b2d_agent import VadAgent
from ad_agent_base import ADAgentMixin


def get_entry_point():
    return "ADVadAgent"


class ADVadAgent(ADAgentMixin, VadAgent):
    pass
