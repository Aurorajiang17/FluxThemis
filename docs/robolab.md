# RoboLab remote evaluation

## 1. Prerequisites and installation

RoboLab requires an NVIDIA RTX GPU and recommends at least 48 GB VRAM.
See [RoboLab requirements](https://github.com/NVlabs/RoboLab#requirements);
memory usage also depends on the model and recording settings.
Prepare Git, Git LFS, uv, NVIDIA/Vulkan drivers and simulator assets.
The [installer](../scripts/install_robolab.sh) selects RoboLab's locked
Python 3.11 / Isaac Sim 5.0 / IsaacLab 2.2 stack.
Prepare the model service separately using a matching
[FluxVLA](https://github.com/FluxVLA/FluxVLA) checkout. For DROID policies,
follow `docs/robolab_remote_evaluation.md` in that checkout. For PEAR, use
the [PEAR preset](#pear) instead. Verify that the corresponding guide and
config are present before starting the service.

Run the following installer from the FluxThemis checkout:

```bash
export ROBOLAB_ROOT=/path/to/RoboLab
bash scripts/install_robolab.sh --robolab-root "$ROBOLAB_ROOT"
export ROBOLAB_PYTHON="$ROBOLAB_ROOT/.venv/bin/python"
export FLUXTHEMIS_PYTHON="$ROBOLAB_PYTHON"
# After accepting NVIDIA's license, set this for headless evaluation:
export OMNI_KIT_ACCEPT_EULA=YES
```

See [NVIDIA's headless license requirement](https://docs.isaacsim.omniverse.nvidia.com/5.0.0/installation/install_python.html).
The installer does not accept the license or start simulation. It reconciles
Isaac kernel dependency requirements before checking the environment.
Use --env-path for a separate environment, or --python to install into an
existing compatible one. Static preflight cannot prove rendering or physics.

## 2. Configuration and execution

Start the matching model service independently, following its RoboLab guide.
Copy [remote.yaml](../configs/robolab/remote.yaml) and set the simulator
interpreter/root, model endpoint, GPU, worker count and output directory.
The default [droid.py](../configs/robolab/droid.py) runs every task for ten
serial episodes with one simulator worker and one dedicated model service.
FluxThemis connects to that service through the shared launcher.
Set `themis.evaluation.environment.num_envs` in the Python configuration to
run multiple scenes of one task per worker (default: 1). Use
`--cfg-options themis.evaluation.environment.num_envs=3` to override it from
`run_evaluation.sh`. Increase `--episode-timeout-s` with `num_envs`: the
timeout covers the whole assignment, and FluxThemis requests model actions
separately for each slot. See RoboLab's
[VRAM guide](https://github.com/NVlabs/RoboLab/blob/main/docs/env_vram_size_guide.md)
when selecting a scene count.

For N GPUs, the companion FluxVLA guide provides a fixed_worker service and
the corresponding frozen YAML. Set the same GPU list on both sides,
workers_per_gpu: 1, scheduling: fixed and model.expected_workers: N.
Each GPU runs one simulator worker and one persistent model instance.
GPU IDs or full GPU UUIDs may be used. Use the guide's common launch procedure
for this mode; the commands below use the default single-worker YAML.

```bash
bash scripts/run_evaluation.sh --config configs/robolab/remote.yaml --dry-run
bash scripts/run_evaluation.sh --config configs/robolab/remote.yaml --smoke
# Start a fresh model service before full evaluation.
bash scripts/run_evaluation.sh --config configs/robolab/remote.yaml --full
```

Smoke selects BananaInBowlTask and one episode per scene; full selects all tasks.
Without either mode flag, the default YAML selects all tasks and ten episodes.
episodes: null preserves the Python-configured episode quota.
The base config accepts the entire returned action chunk. Set
`themis.evaluation.execute_horizon` in the matching model configuration for
the desired replanning interval. An H32 model can execute all 32 returned
actions with `execute_horizon=32`. Choose both prediction and execution
lengths from the model's exported action definition and deployment protocol.
See the [shared evaluation guide](../guides/evaluation.md) for networking,
monitoring and launcher overrides. Direct
[distributed_eval.py](../scripts/distributed_eval.py) use requires
--simulator-restart-limit 0 for RoboLab.

### Camera presets and proprioceptive fields

Select an optional native camera preset in the environment configuration.
In a Python config alongside droid.py, for example:

```python
_base_ = ['droid.py']
themis = dict(
    evaluation=dict(
        environment=dict(
            camera_preset='WRIST_LEFT_RIGHT_HEAD',
            camera_keys=dict(
                over_shoulder_left_camera='over_shoulder_left_camera',
                over_shoulder_right_camera='over_shoulder_right_camera',
                wrist_cam='wrist_cam'))),
    transport=dict(image_keys=[
        'over_shoulder_left_camera', 'over_shoulder_right_camera', 'wrist_cam'
    ]))
```

camera_preset selects the cameras created during native registration.
camera_keys selects and names the images returned by the environment;
transport.image_keys must match the policy's requested views and order.
Setting camera_keys alone does not create a missing camera.
WRIST_LEFT_RIGHT_HEAD creates left, right, head and wrist cameras; this
example sends only left, right and wrist images to the policy. Other native
presets include WRIST_LEFT_RIGHT. Omitting camera_preset preserves native
registration defaults. Unknown presets fail setup and close the application.
The preset does not change action format, execution horizon or success rules.

Map native `proprio_obs` field names to positive integer vector widths in
`themis.evaluation.environment.extra_state_fields`. Each extra key must
appear in both that mapping and `themis.transport.state_keys`. Include
`states` (the default key) to send the joint and gripper vector. The loaders
reject mismatches and extra keys that reuse `states`, `task_description` or
camera output names before simulator startup, including during `--dry-run`
and after applying `--cfg-options`.

Camera mappings use `{output_name: native_camera_name}`. When a camera is
renamed, its native name can identify a separate state field. Extra state
vectors keep their native names. The model's input adapter handles renaming.

### GR00T N1.7

For GR00T N1.7 DROID, use the [model preset](../configs/robolab/gr00t_n17.py).
It declares `ee_pos: 3`, `ee_quat: 4`, sends both alongside `states`, executes
eight actions before replanning and sets forty episodes per task for full
evaluation. The companion FluxVLA model predicts forty actions.
Set `ROBOLAB_ROOT` and `FLUXTHEMIS_PYTHON` as shown in
[installation](#1-prerequisites-and-installation) so the launcher and
simulator use the RoboLab environment.

```bash
bash scripts/run_evaluation.sh --config configs/robolab/gr00t_n17.py --smoke
```

### PEAR

Start the token service following `docs/pear.md` in the companion FluxVLA
checkout. The [preset](../configs/robolab/pear.py) requires one scene per
worker and a RoboLab checkout with DROID absolute IK. Set `MODEL_HOST` to
the server host. Inspect the plan before starting the simulator:

```bash
bash scripts/run_evaluation.sh --config configs/robolab/pear.py \
  --server-endpoint "tcp://$MODEL_HOST:15555" --gpu-ids 0 \
  --output work_dirs/pear-smoke --smoke --dry-run
```

Remove `--dry-run` for one `BananaInBowlTask` episode. For all 120 tasks,
replace `--smoke` with `--full` and use a fresh output directory. Increase
`--episode-timeout-s` if needed: the assignment includes multiple model
requests, each with a 1,500-second timeout. The preset runs one episode per
task by default. It creates a fresh environment per
episode and keeps the two native resets. The two RGB views accompany seven
state values: position in cm, roll/pitch/yaw in radians and gripper width
in cm. One seven-value decision commands relative motion and the gripper.
The [PEAR controller](../fluxthemis/environments/sim/pear/motion_controller.py)
converts it to native absolute-IK targets. It is adapted from MIT Han Lab
PEAR `88675f7f` (`pear/envs/robolab/controller.py`, Apache-2.0).

`steps` counts executed native controls; `wrapper_steps` counts decisions.
`native_control_steps` describes the last decision, not the episode total.
The outer step budget is checked after each decision (up to 100 controls).
Only the native simulator can establish success. In PEAR, an exhausted
response budget, an invalid action or physics divergence ends the episode
as a failure. These count toward success rate even without a native result.
An interrupted run is incomplete. The native HDF5 Score is a separate metric.

## 3. Evaluation protocol and limitations

Each worker runs `num_envs` RoboLab scenes in one Isaac application; an
assignment contains episodes of one task. The assigned slot affects an
episode's initial state, as in native RoboLab multi-environment evaluation.
By default, a task reuses its native environment for the episodes
assigned to that worker, then closes it. Fixed assignment uses global task-major
episode numbers: (episode_number - 1) % N, starting at one. Quotas are global
per task, not multiplied by N; each task may have one instance per worker.
Native instance_episode counts local assignments; it can differ from episode_index.
Reused environments clear evaluation state. Each assignment calls two native resets.
The creation seed is retained; episode seed metadata does not reseed layouts.
Finished and unused slots are frozen while the remaining slots continue.
Native termination within the first two steps resets that scene as a physics
artifact; it does not produce an episode result or extend the native step budget.

By default, observations contain RGB images under over_shoulder_left_camera and wrist_cam,
and states: seven joint positions followed by the gripper position. When
`extra_state_fields` is configured, each slot also copies its own finite numeric
vectors of the declared widths from native `proprio_obs` under separate keys,
alongside `states`.
The prompt is the native task instruction. The default model returns finite numeric
[T,8] DROID joint-position actions; the shared client has no fixed chunk length.
Ordinary request metadata is used; no caller RNG state is transmitted.

The companion continuous service keeps models alive across episodes and tasks.
Readiness checks do not invoke inference. Each evaluation requires a fresh
model deployment and audit file; see the FluxVLA guide for the service contract.
Video is disabled by default. Technical retries are zero, including idle
failures; resume is unsupported. Technical errors make the run incomplete.
An ordinary unsuccessful task remains completed and counts in the results.
Do not rerun normal failures or repair invalid actions.
Changing scene count, GPU count or task order changes the sampling recipe and may
change actions and scores. Keep these settings fixed when comparing models.
The shared launcher skips unreadable or vanished /proc/<pid>/stat entries.
It cleans up owned processes and reports termination or reaping failures.
Restricted process visibility can limit descendant tracking.

## 4. Results

The shared launcher prints the run directory and retains progress and logs.
FluxVLA reporting stores the authoritative evaluation journal and summary.
Native recordings remain under the environment output path in separate
worker/task directories as run_<episode>.hdf5.
Native frozen success, duration and terminal results remain authoritative.
The native HDF5-derived Score is separate from the success rate.

Missing, malformed or interrupted artifacts remain incomplete errors.
Match the model audit's completed request IDs with the episode journal's
prediction_metadata. An accepted request without completion identifies an
interrupted prediction, even if some task artifacts exist.
In fixed mode, compare each rank's continuous request count and model instance
as well. Requests can finish in a different order across ranks; one worker
finishing its quota does not end the entire run.
