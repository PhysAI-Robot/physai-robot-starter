import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tests.conftest import requires_assets

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import _common_args  # noqa: E402
import eval_policy  # noqa: E402


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("squeeze_grip=False", ("squeeze_grip", False)),
        ("grasp_offset_xy=(0.0, -0.006)", ("grasp_offset_xy", (0.0, -0.006))),
        ("kp=2", ("kp", 2)),
        ("camera=wrist", ("camera", "wrist")),
    ],
)
def test_policy_arg_reads_python_literals_and_keeps_bare_words(text, expected):
    assert _common_args.parse_policy_arg(text) == expected


@pytest.mark.parametrize("text", ["no_equals", "=1"])
def test_policy_arg_rejects_a_missing_key_or_separator(text):
    with pytest.raises(argparse.ArgumentTypeError):
        _common_args.parse_policy_arg(text)


def test_seed_list_parses_distinct_integers():
    assert eval_policy._parse_seed_list("5,13, 28") == [5, 13, 28]


@pytest.mark.parametrize("text", ["5,x", "5,5"])
def test_seed_list_rejects_bad_input(text):
    with pytest.raises(argparse.ArgumentTypeError):
        eval_policy._parse_seed_list(text)


def test_policy_kwargs_merge_policy_args_and_pass_a_checkpoint_when_given():
    args = argparse.Namespace(policy_arg=[("kp", 2)], checkpoint=None)
    assert _common_args.policy_kwargs(args) == {"kp": 2}
    args.checkpoint = Path("ckpt")
    assert _common_args.policy_kwargs(args) == {"kp": 2, "checkpoint": Path("ckpt")}


def test_seed_overlap_warns_with_the_count_the_first_seeds_and_a_safe_start():
    assert eval_policy._seed_overlap_warning(set(), [0, 1, 2]) is None
    assert eval_policy._seed_overlap_warning({10, 11}, [0, 1, 2]) is None

    warning = eval_policy._seed_overlap_warning({1, 2, 99}, [0, 1, 2, 3])
    assert "2/4 evaluation seeds" in warning
    assert "[1, 2]" in warning and "..." not in warning
    assert "Pick a --seed beyond 99." in warning

    many = eval_policy._seed_overlap_warning(set(range(20)), list(range(20)))
    assert "20/20" in many and "[0, 1, 2, 3, 4, 5, 6, 7]..." in many


def test_a_policys_episode_metrics_join_the_row_and_a_violation_replaces_its_reason():
    class WithMetrics:
        def episode_metrics(self):
            return {"phase": "LIFT", "failure_reason": "grasp_failed"}

    class Plain:
        def episode_metrics(self):
            return {}

    assert eval_policy._policy_metrics(WithMetrics(), None) == {
        "phase": "LIFT",
        "failure_reason": "grasp_failed",
    }
    assert (
        eval_policy._policy_metrics(WithMetrics(), "joint limit")["failure_reason"]
        == "joint limit"
    )
    assert eval_policy._policy_metrics(Plain(), "joint limit") == {}


@pytest.mark.parametrize("sim", ["isaac", "newton"])
def test_cube_start_is_refused_off_mujoco(monkeypatch, tmp_path, sim):
    start = tmp_path / "start.json"
    start.write_text('{"offset_xy": [0, 0]}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_policy.py", "--sim", sim, "--cube-start", str(start), "--episodes", "1"],
    )
    with pytest.raises(SystemExit) as exc:
        eval_policy.main()
    assert exc.value.code == 2


def test_cube_start_needs_an_existing_file(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_policy.py",
            "--cube-start",
            str(tmp_path / "missing.json"),
            "--episodes",
            "1",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        eval_policy.main()
    assert exc.value.code == 2


def test_episode_trace_falls_back_to_forward_kinematics_without_an_ee_pose():
    """An engine that sends no ee_pose (Isaac Sim) is traced from the joint angles, so first_move_step exists for it."""
    import mujoco
    import numpy as np

    from physai.contracts import JointState, Observation
    from physai.robots.description import load_robot_description
    from physai.robots.so101.contracts import ARM_JOINT_NAMES
    from physai.robots.so101.isaac_env import _DESCRIPTION_PATH, REPO_ROOT
    from physai.robots.so101.kinematics import ArmKinematics

    description = load_robot_description(_DESCRIPTION_PATH)
    model = mujoco.MjModel.from_xml_path(
        str(REPO_ROOT / "assets" / "so101" / description.mjcf)
    )
    kin = ArmKinematics(model)
    robot = type("Robot", (), {"kin": kin, "cfg": type("Cfg", (), {"control_hz": 30})})
    trace = eval_policy._EpisodeTrace(robot)
    home = np.array([0.0, -1.05, 1.25, 0.75, 0.0])
    for shoulder_pan in (0.0, 0.0, 0.2):  # the arm turns by 0.2 rad: far more than 1 cm
        q = home.copy()
        q[0] = shoulder_pan
        trace.on_reset(
            Observation(joint_state=JointState(name=ARM_JOINT_NAMES, position=q))
        )
    assert trace.metrics()["first_move_step"] == 2


@requires_assets
def test_replay_hold_steps_extend_the_episode_and_hold_the_last_action(env):
    from physai.policy import ReplayPolicy
    from physai.runtime import EpisodeObserver, run_episode

    start = env.reset(seed=2).joint_state.position[:5]
    recorded = np.tile(np.append(start, env.gripper_to_joint(0.5)), (8, 1))
    recorded[:, 0] += np.linspace(0.0, 0.1, 8)  # distinct rows, so a repeat is visible

    class Spy(EpisodeObserver):
        def __init__(self):
            self.arm = []

        def before_step(self, observation, action, info):
            self.arm.append(action.joint_position.copy())

    def run(hold):
        policy = ReplayPolicy(env, eval_policy._hold_last_action(recorded, hold))

        def reset(seed):
            observation = env.reset(seed=seed)
            policy.reset(observation)
            return observation

        runtime = SimpleNamespace(
            policy=policy, robot=env.robot, reset=reset, step=env.step
        )
        spy = Spy()
        return run_episode(runtime, 2, (spy,)).steps, spy.arm

    steps, _ = run(0)
    held_steps, arm = run(5)
    assert (steps, held_steps) == (8, 13)
    for held in arm[8:]:
        np.testing.assert_allclose(held, recorded[-1][:5])
