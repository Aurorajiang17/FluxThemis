"""Lightweight simulator integration for the official PEAR controller."""

import numpy as np

from .motion_controller import MotionController


class _NativeStepRecorder:

    def __init__(self, environment):
        self.environment = environment
        self.result = None
        self.steps = 0

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def step(self, action):
        self.result = self.environment.step(action)
        self.steps += 1
        return self.result


class PearRoboLabController:
    """Execute PEAR decisions inside the single-environment simulator."""

    def __init__(self, environment, observation):
        from robolab.core.world.world_state import WorldState

        if environment.num_envs != 1:
            raise ValueError('PEAR RoboLab needs one environment per worker')
        corners, _ = WorldState(environment).get_bbox('table', env_id=0)
        root_z = (
            environment.scene['robot'].data.root_pos_w[0, 2] -
            environment.scene.env_origins[0, 2])
        table_z = max(float(corner[2]) for corner in corners)
        self._native = _NativeStepRecorder(environment)
        self._motion = MotionController(self._native, observation,
                                        table_z - float(root_z))

    def observe(self):
        state = self._motion.state()
        return np.asarray([
            state[part][name]
            for part, fields in MotionController.SCHEMA.items()
            for name in fields
        ],
                          dtype=np.float64)

    def step(self, action):
        if isinstance(action, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_)) for value in action):
            raise ValueError('Expected seven finite PEAR action values')
        values = np.asarray(action)
        width = sum(map(len, MotionController.SCHEMA.values()))
        if (values.shape != (width, ) or values.dtype.kind not in 'fiu'
                or not np.isfinite(values).all()):
            raise ValueError('Expected seven finite PEAR action values')
        values_iter = iter(values)
        command = {
            part: {
                name: float(next(values_iter))
                for name in fields
            }
            for part, fields in MotionController.SCHEMA.items()
        }
        self._native.result = None
        self._native.steps = 0
        outcome = self._motion.move(command)
        if outcome == 'diverged':
            from fluxthemis.environments.sim.robolab import \
                RoboLabControlFailure

            return RoboLabControlFailure('physics_diverged',
                                         self._native.steps)
        if self._native.result is None:
            raise RuntimeError('RoboLab controller took no native step')
        return self._native.result, self._native.steps
