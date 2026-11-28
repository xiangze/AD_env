"""AD_env closed-loop agent: Bench2DriveZoo UniAD + switchable trajectory tracker.

TEAM_AGENT=leaderboard/team_code/ad_uniad_agent.py
TEAM_CONFIG=Bench2DriveZoo/adzoo/uniad/configs/stage2_e2e/{base,tiny}_e2e_b2d.py+<ckpt>
Controller: B2D_CONTROLLER=pid|lqr|simple|acados (see trajectory_tracker.py)
"""
from Bench2DriveZoo.team_code.uniad_b2d_agent import UniadAgent
from ad_agent_base import ADAgentMixin


def get_entry_point():
    return "ADUniadAgent"


class ADUniadAgent(ADAgentMixin, UniadAgent):
    pass
