"""RoboLab GR00T N1.7 DROID evaluation with end-effector state."""

_base_ = './droid.py'

themis = dict(
    evaluation=dict(
        environment=dict(extra_state_fields=dict(ee_pos=3, ee_quat=4)),
        episodes_per_task=40,
        execute_horizon=8),
    transport=dict(state_keys=['states', 'ee_pos', 'ee_quat']))
