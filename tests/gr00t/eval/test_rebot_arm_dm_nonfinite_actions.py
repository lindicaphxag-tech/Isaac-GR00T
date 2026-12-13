# SPDX-License-Identifier: Apache-2.0
"""Reject non-finite ReBot Arm DM policy targets before robot dispatch."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("draccus")
pytest.importorskip("lerobot")

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODULE_PATH = _REPO_ROOT / "examples" / "rebot-arm-dm" / "eval_rebot_arm_dm.py"
_SPEC = importlib.util.spec_from_file_location("eval_rebot_arm_dm", _MODULE_PATH)
if _SPEC is None or _SPEC.loader is None:
    pytest.skip("Could not load the ReBot Arm DM evaluation adapter", allow_module_level=True)
_MODULE = importlib.util.module_from_spec(_SPEC)
try:
    _SPEC.loader.exec_module(_MODULE)
except ImportError as error:
    pytest.skip(f"ReBot Arm DM robot dependencies are unavailable: {error}", allow_module_level=True)

ACTION_KEYS = _MODULE.DEFAULT_ACTION_OUTPUT_KEYS
NONFINITE_VALUES = [
    float("nan"),
    float("inf"),
    float("-inf"),
]


def _adapter():
    return _MODULE.RebotArmDMAdapter(policy_client=None)


def _chunk(arm_dof, joint_idx, value):
    single_arm = np.zeros((1, 1, arm_dof), dtype=np.float32)
    gripper = np.zeros((1, 1, 1), dtype=np.float32)
    if joint_idx < arm_dof:
        single_arm[0, 0, joint_idx] = value
    else:
        gripper[0, 0, 0] = value
    return {"single_arm": single_arm, "gripper": gripper}


@pytest.mark.parametrize("joint_idx", range(len(ACTION_KEYS)), ids=ACTION_KEYS)
@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
    ids=["nan", "positive_inf", "negative_inf"],
)
def test_decode_action_chunk_rejects_nonfinite_values(joint_idx, value):
    adapter = _adapter()
    chunk = _chunk(adapter.arm_dof, joint_idx, value)

    with pytest.raises(ValueError, match="non-finite action at timestep 0"):
        adapter.decode_action_chunk(chunk, 0)


def test_decode_action_chunk_preserves_finite_values():
    adapter = _adapter()
    values = np.arange(1, len(ACTION_KEYS) + 1, dtype=np.float32)
    chunk = {
        "single_arm": values[:-1].reshape(1, 1, adapter.arm_dof),
        "gripper": values[-1:].reshape(1, 1, 1),
    }

    action = adapter.decode_action_chunk(chunk, 0)

    assert list(action) == ACTION_KEYS
    assert list(action.values()) == values.tolist()
