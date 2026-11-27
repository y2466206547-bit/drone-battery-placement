"""Read historical and explicit-direction hand-eye results without hardware."""
import json
from pathlib import Path
import numpy as np


def validate_transform(matrix):
    T = np.asarray(matrix, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('Expected a finite 4x4 transform')
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError('Invalid homogeneous last row')
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-3):
        raise ValueError('Invalid rotation matrix')
    return T


def load_camera_to_gripper(path, *, legacy_key_is_camera_to_gripper=True):
    """Return X such that p_gripper = X @ p_camera.

    The original project's T_gripper_to_camera JSON key is reversed in name
    only: its stored matrix maps camera into gripper. Original files are kept
    untouched. Set the flag False for external files with a literal inverse key.
    """
    path = Path(path)
    if path.suffix.lower() in {'.yaml', '.yml'}:
        import yaml
        data = yaml.safe_load(path.read_text())
    else:
        data = json.loads(path.read_text())
    if not data.get('eye_in_hand', True) or data.get('stage') == 'exterior_eye_to_hand':
        raise ValueError('Fixed-camera result is not a camera-to-gripper calibration')
    if 'T_camera_to_gripper' in data:
        T = data['T_camera_to_gripper']
    elif 'T_tcp_wrist_camera' in data:
        T = data['T_tcp_wrist_camera']
    elif 'T_gripper_to_camera' in data:
        T = validate_transform(data['T_gripper_to_camera'])
        if not legacy_key_is_camera_to_gripper:
            T = np.linalg.inv(T)
    else:
        raise KeyError('No supported camera-to-gripper result')
    return validate_transform(T)


def load_camera_to_reference(path):
    """Load fixed-camera results into their declared base/world reference frame."""
    path = Path(path)
    if path.suffix.lower() in {'.yaml', '.yml'}:
        import yaml
        data = yaml.safe_load(path.read_text())
    else:
        data = json.loads(path.read_text())
    for key in ('T_camera_to_reference', 'T_base_exterior_camera'):
        if key in data:
            return validate_transform(data[key])
    raise KeyError('No supported fixed-camera result')
