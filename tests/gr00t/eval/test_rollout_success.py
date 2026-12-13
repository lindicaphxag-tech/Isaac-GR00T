# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real rollout loop without importing a model or simulator."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from tqdm import tqdm


def _collector():
    path = Path(__file__).resolve().parents[3] / "gr00t" / "eval" / "rollout_policy.py"
    names = {
        "_vector_info_value",
        "_episode_step_info_value",
        "_rollout_step_success",
        "_macro_step_env_steps",
        "_collect_rollout_episodes",
    }
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {
        "BasePolicy": object,
        "np": np,
        "defaultdict": defaultdict,
        "tqdm": tqdm,
        "_MAX_CONSECUTIVE_INVALID_EPISODES": 100,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_collect_rollout_episodes"]


class ScriptedEnv:
    def __init__(self, steps, n_envs):
        self.steps = steps
        self.n_envs = n_envs

    def reset(self, seed=None):
        self.cursor = 0
        return np.zeros((self.n_envs, 1)), {}

    def step(self, actions):
        terminated, info = self.steps[self.cursor]
        self.cursor += 1
        return (
            np.zeros((self.n_envs, 1)),
            np.ones(self.n_envs),
            np.asarray(terminated),
            np.zeros(self.n_envs, dtype=bool),
            info,
        )


class Policy:
    def reset(self):
        pass

    def get_action(self, obs):
        return obs, {}


@pytest.mark.parametrize(
    "first, final, expected",
    [
        ({"success": [True]}, {}, True),
        ({}, {"success": np.array([True], dtype=bool)}, True),
        ({}, {"success": [True], "_success": [False]}, False),
        ({}, {"success": [True], "final_info": [{"success": [False]}]}, False),
        ({}, {"final_info": [{"success": True}]}, True),
        ({"success": [True]}, {"final_info": [{}]}, True),
        ({}, {"success": [True], "final_info": [None]}, True),
        ({}, {"success": [True], "final_info": {"success": [False]}, "_final_info": [True]}, False),
        ({}, {"success": [False], "final_info": {"success": [True]}, "_final_info": [True]}, True),
    ],
)
def test_episode_success_uses_only_observed_signals(first, final, expected):
    first = {**first, "n_env_steps": [2]}
    final = {**final, "n_env_steps": [3]}
    final_info = final.get("final_info")
    if isinstance(final_info, dict):
        final_info = {**final_info, "n_env_steps": [3]}
        final["final_info"] = final_info
    elif final_info and final_info[0] is not None:
        final["final_info"] = [{**final_info[0], "n_env_steps": 3}]
    env = ScriptedEnv([([False], first), ([True], final)], 1)
    success, length, reward, _ = _collector()(env, Policy(), 1, 1, None)
    assert success == [expected]
    assert length == [5]
    assert reward == [2.0]


def test_two_envs_do_not_mix_reset_success_or_lose_previous_success():
    steps = [
        ([False, True], {
            "success": [True, True],
            "n_env_steps": [2, 99],
            "final_info": [None, {"success": [False], "n_env_steps": 1}],
            "_final_info": [False, True],
        }),
        ([True, True], {"n_env_steps": [3, 1]}),
    ]
    success, length, reward, _ = _collector()(ScriptedEnv(steps, 2), Policy(), 2, 2, 0)
    assert success == [False, True]
    assert length == [1, 5]
    assert reward == [1.0, 2.0]


def _validity_step(valid=None, **extra):
    info = {"n_env_steps": [1], **extra}
    if valid is not None:
        info["valid"] = valid
    return [True], info


def _collect_validity(steps, n_episodes=1, n_envs=1):
    successes, lengths, rewards, infos = _collector()(
        ScriptedEnv(steps, n_envs), Policy(), n_episodes, n_envs, None
    )
    assert len(successes) == len(lengths) == len(rewards)
    assert all(len(values) == len(successes) for values in infos.values())
    return infos


@pytest.mark.parametrize(
    "final_info",
    [
        [{"valid": [False], "n_env_steps": 1}],
        {"valid": [[False]], "n_env_steps": [1]},
    ],
)
def test_terminal_validity_over_reset_validity(final_info):
    infos = _collect_validity(
        [_validity_step([[True]], final_info=final_info), _validity_step([[True]])]
    )
    assert infos["valid"] == [False, True]


def test_missing_validity_after_invalid_is_not_stale():
    infos = _collect_validity([_validity_step([[False]]), _validity_step()])
    assert infos["valid"] == [False, True]


def test_late_first_validity_backfills_earlier_rows():
    infos = _collect_validity(
        [_validity_step(), _validity_step([[False]]), _validity_step([[True]])],
        n_episodes=2,
    )
    assert infos["valid"] == [True, False, True]


def test_masked_validity_placeholder_is_missing():
    infos = _collect_validity([_validity_step([[False]], _valid=[False])])
    assert "valid" not in infos


def test_scalar_validity_flag():
    infos = _collect_validity([_validity_step([np.bool_(True)])])
    assert infos["valid"] == [True]


def test_missing_terminal_validity_does_not_use_reset_validity():
    infos = _collect_validity(
        [_validity_step([[False]], final_info=[{"n_env_steps": 1}])]
    )
    assert "valid" not in infos


def test_no_validity_still_omits_key():
    infos = _collect_validity([_validity_step(), _validity_step()], n_episodes=2)
    assert "valid" not in infos


def test_invalid_sibling_does_not_poison_missing_sibling():
    steps = [
        ([True, True], {"n_env_steps": [1, 1], "valid": [[False], [False]],
                        "_valid": [True, False]}),
        ([True, True], {"n_env_steps": [1, 1], "valid": [[True], [False]]}),
    ]
    infos = _collect_validity(steps, n_episodes=2, n_envs=2)
    assert infos["valid"] == [False, True, True]


def test_explicit_invalid_guard_unchanged():
    with pytest.raises(RuntimeError, match="100 invalid"):
        _collect_validity([_validity_step([[False]])] * 100)
