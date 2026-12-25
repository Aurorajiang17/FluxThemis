"""PEAR single-scene evaluation with an absolute-IK controller."""

_base_ = './droid.py'

themis = dict(
    evaluation=dict(
        environment=dict(
            control_mode='abs_ik',
            control_backend=(
                'fluxthemis.environments.sim.pear.PearRoboLabController'),
            reuse_task_environment=False),
        policy_client=dict(accept_policy_stop=True),
        episodes_per_task=1,
        execute_horizon=1),
    transport=dict(unnorm_key='robolab_pear', request_timeout_s=1500))
