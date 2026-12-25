"""Check the public launcher and recovery path outside package-only tests."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mmengine import Config

from fluxthemis.engines.runners.assignment import (EpisodeAssignment,
                                                   ExecutionPolicy)
from fluxthemis.engines.runners.episode import (build_episode_jobs,
                                                execute_assignment)
from fluxthemis.engines.runners.evaluation import (EvaluationRun,
                                                   EvaluationSettings,
                                                   EvaluationStatus, utc_now)
from fluxthemis.environments import MockVectorEnvironment
from fluxthemis.evaluators import SuccessRateEvaluator
from fluxthemis.model_clients import MockPolicyClient
from fluxthemis.reporters import MockEvaluationReporter
from fluxthemis.structures import TaskSpec

ROOT = Path(__file__).resolve().parents[1]


def _load_robolab_entrypoint(path, loader, monkeypatch, overrides=None):
    if loader == 'runner':
        from fluxthemis.engines.runners.config import \
            load_distributed_evaluation_config
        return load_distributed_evaluation_config(str(path), overrides)
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    launcher = importlib.import_module('evaluation.config')
    plan = launcher.load_config(
        path,
        mode='smoke',
        overrides=dict(cfg_options=overrides or {}, gpu_ids='0'))
    return plan['config'].themis.evaluation


@pytest.mark.parametrize('loader', ['runner', 'launcher'])
@pytest.mark.parametrize('overrides,message', [
    ({
        'themis.transport.state_keys': ['states', 'ee_pos']
    }, 'transport.state_keys are unavailable'),
    ({
        'themis.evaluation.environment.extra_state_fields.ee_pos': 3
    }, 'extra_state_fields are missing from'),
])
def test_robolab_state_transport_mismatch_fails_before_runtime(
        tmp_path, monkeypatch, loader, overrides, message):
    monkeypatch.setenv('ROBOLAB_ROOT', str(tmp_path))
    with pytest.raises(ValueError, match=message):
        _load_robolab_entrypoint(ROOT / 'configs/robolab/droid.py', loader,
                                 monkeypatch, overrides)


@pytest.mark.parametrize('loader', ['runner', 'launcher'])
def test_robolab_state_transport_accepts_effective_cli_overrides(
        tmp_path, monkeypatch, loader):
    overrides = {
        'themis.evaluation.environment.robolab_root': str(tmp_path),
        'themis.evaluation.environment.camera_keys': {
            'output_cam': 'native_cam'
        },
        'themis.evaluation.environment.extra_state_fields.native_cam': 3,
        'themis.transport.state_keys': ['states', 'native_cam']
    }
    evaluation = _load_robolab_entrypoint(ROOT / 'configs/robolab/droid.py',
                                          loader, monkeypatch, overrides)
    assert evaluation['environment']['extra_state_fields'] == dict(
        native_cam=3)


@pytest.mark.parametrize('loader', ['runner', 'launcher'])
@pytest.mark.parametrize('field,camera_keys', [('states', None),
                                               ('task_description', None),
                                               ('wrist_cam', None),
                                               ('output_cam', {
                                                   'output_cam': 'native_cam'
                                               })])
def test_robolab_extra_state_fields_cannot_reuse_observation_keys(
        tmp_path, monkeypatch, loader, field, camera_keys):
    path = ROOT / 'configs/robolab/droid.py'
    overrides = {
        'themis.evaluation.environment.camera_keys': camera_keys,
        'themis.evaluation.environment.extra_state_fields': {
            field: 3
        },
        'themis.evaluation.environment.robolab_root': str(tmp_path),
        'themis.transport.state_keys': [field]
    }
    with pytest.raises(ValueError, match=f'extra_state_fields.*{field}'):
        _load_robolab_entrypoint(path, loader, monkeypatch, overrides)


def test_gr00t_preset_is_consumed_by_distributed_runner(monkeypatch):
    evaluation = _load_robolab_entrypoint(
        ROOT / 'configs/robolab/gr00t_n17.py', 'runner', monkeypatch)
    assert evaluation['environment']['extra_state_fields'] == dict(
        ee_pos=3, ee_quat=4)
    assert evaluation['execute_horizon'] == 8
    assert evaluation['episodes_per_task'] == 40
    assert evaluation['policy_client']['transport']['state_keys'] == [
        'states', 'ee_pos', 'ee_quat'
    ]


@pytest.mark.parametrize('loader', ['runner', 'launcher'])
@pytest.mark.parametrize('key,value,message', [
    ('control_mode', 'unknown', 'control mode'),
    ('control_backend', None, 'requires a control backend'),
    ('control_backend', 'bad-path', 'dotted import path'),
    ('reuse_task_environment', 1, 'must be a boolean'),
    ('num_envs', 2, 'num_envs=1'),
])
def test_pear_overrides_fail_before_simulation(tmp_path, monkeypatch, loader,
                                               key, value, message):
    monkeypatch.setenv('ROBOLAB_ROOT', str(tmp_path))
    with pytest.raises((TypeError, ValueError), match=message):
        _load_robolab_entrypoint(
            ROOT / 'configs/robolab/pear.py', loader, monkeypatch,
            {f'themis.evaluation.environment.{key}': value})


@pytest.fixture
def robolab_smoke_dry_run(tmp_path):
    runtime_env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        ROBOLAB_ROOT=str(tmp_path),
        ROBOLAB_PYTHON=sys.executable,
        FLUXTHEMIS_PYTHON=sys.executable)
    runtime_env.pop('CUDA_VISIBLE_DEVICES', None)

    def run(*args, preset='gr00t_n17'):
        command = [
            'bash',
            str(ROOT / 'scripts/run_evaluation.sh'), '--config',
            str(ROOT / f'configs/robolab/{preset}.py'), '--dry-run', '--smoke',
            '--gpu-ids', '0', '--output',
            str(tmp_path / 'output'), '--result-pointer',
            str(tmp_path / 'result-pointer.json')
        ]
        return subprocess.run([*command, *args],
                              env=runtime_env,
                              capture_output=True,
                              text=True,
                              timeout=15)

    return run


def test_pear_smoke_freezes_single_scene(tmp_path, robolab_smoke_dry_run):
    result = robolab_smoke_dry_run(preset='pear')
    assert result.returncode == 0, result.stdout + result.stderr
    pointer = tmp_path / 'result-pointer.json'
    output = Path(json.loads(pointer.read_text())['directory'])
    config = Config.fromfile(str(output / 'config_snapshot.py')).themis
    assert config.evaluation.environment.num_envs == 1
    assert config.evaluation.environment.control_mode == 'abs_ik'
    assert config.evaluation.episodes_per_task == 1
    assert config.evaluation.execute_horizon == 1
    assert not (output / 'simulator.log').exists()


def test_gr00t_smoke_dry_run_rejects_camera_key_override(
        tmp_path, robolab_smoke_dry_run):
    result = robolab_smoke_dry_run(
        '--cfg-options',
        'themis.evaluation.environment.extra_state_fields.wrist_cam=3',
        'themis.transport.state_keys=[states,ee_pos,ee_quat,wrist_cam]')
    diagnostics = result.stdout + result.stderr
    assert result.returncode == 1, diagnostics
    assert "Invalid extra_state_fields name: 'wrist_cam'" in diagnostics
    assert not (tmp_path / 'output').exists()


def test_gr00t_preset_real_cli_dry_run_freezes_state_transport(
        tmp_path, robolab_smoke_dry_run):
    result = robolab_smoke_dry_run()
    assert result.returncode == 0, result.stdout + result.stderr
    pointer = tmp_path / 'result-pointer.json'
    output = Path(json.loads(pointer.read_text())['directory'])
    plan = json.loads((output / 'plan.json').read_text())
    assert plan['local']['python'] == sys.executable
    assert plan['local']['task'] == 'BananaInBowlTask'
    assert plan['local']['episodes'] == 1
    frozen = Config.fromfile(str(output / 'config_snapshot.py'))
    assert frozen.themis.evaluation.environment.extra_state_fields == dict(
        ee_pos=3, ee_quat=4)
    assert frozen.themis.evaluation.environment.robolab_root == str(tmp_path)
    assert frozen.themis.evaluation.execute_horizon == 8
    assert frozen.themis.transport.state_keys == [
        'states', 'ee_pos', 'ee_quat'
    ]
    assert not (output / 'simulator.log').exists()


@pytest.mark.parametrize('loader', ['runner', 'launcher'])
@pytest.mark.parametrize('preset', [
    'configs/robolab/droid.py', 'configs/robolab/pear.py',
    'configs/robodojo/vpp2.py'
])
def test_robolab_state_transport_preserves_other_presets(
        preset, loader, tmp_path, monkeypatch):
    import mmengine.config.config as config_module

    builtin_module = config_module._is_builtin_module
    # Python 3.12 reports os as frozen; MMEngine misclassifies that origin.
    monkeypatch.setattr(
        config_module, '_is_builtin_module', lambda name: False
        if name == 'os' else builtin_module(name))
    monkeypatch.setenv('ROBODOJO_EVAL_SEED', '17')
    overrides = ({
        'themis.evaluation.environment.robolab_root': str(tmp_path)
    } if preset.startswith('configs/robolab') else None)
    evaluation = _load_robolab_entrypoint(ROOT / preset, loader, monkeypatch,
                                          overrides)
    if preset.startswith('configs/robolab'):
        if loader == 'runner':
            assert evaluation['policy_client']['transport']['state_keys'] == [
                'states'
            ]
        assert 'extra_state_fields' not in evaluation['environment']
    else:
        if loader == 'runner':
            assert evaluation['policy_client']['transport']['state_keys'] == [
                'left_ee_pose', 'left_gripper_qpos', 'right_ee_pose',
                'right_gripper_qpos'
            ]
        assert evaluation['environment']['seed'] == 17
        assert evaluation['execute_horizon'] == 24


@pytest.fixture
def resume(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    return importlib.import_module('evaluation.resume')


def _config(capacity):
    evaluation = dict(
        environment=dict(type='MockVectorEnvironment', num_envs=capacity),
        policy_client=dict(type='FluxVLAPolicyClient'),
        reporter=dict(type='FluxVLAEvaluationReporter'),
        evaluator=dict(type='SuccessRateEvaluator'),
        episodes_per_task=2,
        max_episode_steps=5)
    return Config(
        dict(
            themis=dict(
                evaluation=evaluation,
                transport=dict(image_keys=['image'], state_keys=['state']))))


@pytest.mark.parametrize('dry_run', [False, True])
def test_launcher_accepts_environment_capacity_configuration(
        tmp_path, dry_run):
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT)
    env.pop('CUDA_VISIBLE_DEVICES', None)
    command = [sys.executable, str(ROOT / 'scripts/run_evaluation.py')]
    if dry_run:
        path = tmp_path / 'evaluation.py'
        _config(2).dump(str(path))
        pointer = tmp_path / 'result_pointer.json'
        command += [
            '--dry-run', '--config',
            str(path), '--gpu-ids', '0', '--server-endpoint',
            'tcp://127.0.0.1:15555', '--output',
            str(tmp_path / 'output'), '--result-pointer',
            str(pointer)
        ]
    else:
        command += ['--help']
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    if dry_run:
        output = Path(json.loads(pointer.read_text())['directory'])
        frozen = Config.fromfile(str(output / 'config_snapshot.py'))
        assert frozen.themis.evaluation.environment.num_envs == 2
        assert not (output / 'simulator.log').exists()


@pytest.mark.parametrize('config_format', ['py', 'yaml'])
@pytest.mark.parametrize('timeout_s', [None, 7200.5])
def test_launcher_forwards_assignment_timeout(tmp_path, monkeypatch,
                                              config_format, timeout_s):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    launcher = importlib.import_module('run_evaluation')
    distributed = importlib.import_module('distributed_eval')
    config = tmp_path / 'evaluation.py'
    _config(8).dump(str(config))
    if config_format == 'yaml':
        config = tmp_path / 'launch.yaml'
        config.write_text('simulator:\n  config: evaluation.py\n')
    pointer = tmp_path / 'result_pointer.json'
    command = [
        'bash',
        str(ROOT / 'scripts/run_evaluation.sh'), '--config',
        str(config), '--dry-run', '--gpu-ids', '0', '--output',
        str(tmp_path / 'output'), '--result-pointer',
        str(pointer)
    ]
    if timeout_s is not None:
        command += ['--episode-timeout-s', str(timeout_s)]
    env = dict(
        os.environ, PYTHONPATH=str(ROOT), FLUXTHEMIS_PYTHON=sys.executable)
    env.pop('CUDA_VISIBLE_DEVICES', None)
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    output = Path(json.loads(pointer.read_text())['directory'])
    plan = json.loads((output / 'plan.json').read_text())
    assert plan['local']['episode_timeout_s'] == (3600 if timeout_s is None
                                                  else timeout_s)
    arguments = launcher.simulator_arguments(plan)
    assert arguments.count('--episode-timeout-s') == 1
    index = arguments.index('--episode-timeout-s')
    timeout_arguments = arguments[index:index + 2]
    parsed = distributed.parse_args(
        ['--config', plan['local']['frozen_config'], *timeout_arguments])
    assert parsed.episode_timeout_s == (3600.0
                                        if timeout_s is None else timeout_s)
    assert not (output / 'simulator.log').exists()


@pytest.mark.parametrize('capacity', [None, 1, 3])
def test_smoke_episode_count_uses_environment_capacity(monkeypatch, capacity):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    launcher = importlib.import_module('evaluation.config')
    options = {} if capacity is None else {
        'themis.evaluation.environment.num_envs': capacity
    }
    plan = launcher.load_config(
        ROOT / 'configs/robodojo/arx_x5.py',
        mode='smoke',
        overrides=dict(gpu_ids='0,1', workers_per_gpu=2, cfg_options=options))
    assert plan['simulator_workers'] == 4
    assert plan['local']['episodes'] == 4 * (capacity or 1)
    evaluation = plan['config'].themis.evaluation
    assert evaluation['episodes_per_task'] == plan['local']['episodes']
    assert evaluation.episodes_per_task_overrides[
        'put_bottles_into_dustbin'] == plan['local']['episodes']


@pytest.mark.parametrize('capacity,legacy_handson,native_output', [
    (1, False, None),
    (2, False, None),
    (1, True, None),
    (1, True, 'same'),
    (1, True, 'different'),
])
def test_prepare_resume_preserves_slot_results(tmp_path, capacity, resume,
                                               legacy_handson, native_output):
    source = tmp_path / 'stopped_run'
    source.mkdir()
    cfg = _config(capacity)
    if legacy_handson:
        cfg.themis.evaluation.environment = dict(
            type='HandsOnEnvironment', output_dir=str(source / 'native'))
    snapshot = source / 'config_snapshot.py'
    cfg.dump(str(snapshot))
    local = dict(task='task', episodes=2)
    (source / 'plan.json').write_text(json.dumps(dict(local=local)))
    (source / 'recovery_manifest.json').write_text(
        json.dumps(
            dict(schema_version=2, config_sha256=resume.file_hash(snapshot))))
    reporter = MockEvaluationReporter()
    tasks = [TaskSpec('task')]
    jobs = build_episode_jobs(tasks, 2, 7, reporter.run_session_id)
    with EvaluationRun(
            EvaluationSettings(episodes_per_task=2), SuccessRateEvaluator(),
            reporter) as run:
        run.start(tasks, 2)
        environment = MockVectorEnvironment(capacity, success_after=1)
        environment.setup()
        result = execute_assignment(
            environment, [MockPolicyClient() for _ in range(capacity)],
            EpisodeAssignment([jobs[0]]),
            5,
            None,
            True,
            execution_policy=ExecutionPolicy.from_environment(environment),
            on_episode_started=lambda job: run.on_episode_start(
                job.episode_start_payload(utc_now())))[0]
        if legacy_handson:
            result.steps = 32
            result.info['native_steps'] = 21
        run.on_episode_end(result, jobs[0].episode_id)
        run.fail(EvaluationStatus.INTERRUPTED, None, result,
                 dict(error_type='KeyboardInterrupt', message='interrupted'))
    rows = [
        dict(
            event_type=kind,
            payload=body,
            sequence=index,
            run_session_id=reporter.run_session_id,
            recorded_at=utc_now())
        for index, (kind, body) in enumerate(reporter.events, 1)
    ]
    (source / 'events.jsonl').write_text(''.join(
        json.dumps(row) + '\n' for row in rows))
    if legacy_handson:
        cfg.themis.evaluation.evaluator.type = 'HandsOnSuccessRateEvaluator'
        cfg.themis.evaluation.environment.pop('output_dir')
        if native_output is not None:
            directory = (
                source / 'native' if native_output == 'same' else tmp_path /
                'empty_native')
            cfg.themis.evaluation.environment.output_dir = str(directory)
    settings = dict(
        config=cfg,
        local=local,
        simulator_workers=1,
        output_root=str(tmp_path))
    if native_output == 'different':
        with pytest.raises(ValueError, match='HandsOn resume.*output_dir'):
            resume.prepare_resume(source, settings)
        assert not list(tmp_path.glob('evaluation_resume_*'))
        return
    plan, lock = resume.prepare_resume(source, settings)
    try:
        bundle = resume.recovery.read_bundle(
            Path(plan['output']) / 'resume_input.json')
        assert len(bundle['completed']) == 1
        assert bundle['completed'][0]['end']['policy_seed'] == 7
        if legacy_handson:
            assert bundle['completed'][0]['end']['steps'] == 21
            frozen = Config.fromfile(Path(plan['local']['frozen_config']))
            evaluator = frozen.themis.evaluation.evaluator
            assert evaluator.type == 'HandsOnSuccessRateEvaluator'
            assert frozen.themis.evaluation.environment.output_dir == str(
                source / 'native')
        assert [job['policy_seed'] for job in bundle['jobs']] == [7, 8]
        assert [job['environment_case_index']
                for job in bundle['jobs']] == [0, 1]
    finally:
        lock.close()
