import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
import calibrate
import capture
import calibration_io
import utils

class CalibrationTests(unittest.TestCase):
    def test_legacy_and_explicit_direction_match(self):
        T = np.eye(4); T[:3,3] = [.1,.2,.3]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json'
            for key in ('T_gripper_to_camera','T_camera_to_gripper'):
                p.write_text(json.dumps({key:T.tolist()}))
                np.testing.assert_allclose(calibration_io.load_camera_to_gripper(p),T)
            p.write_text(json.dumps({'T_gripper_to_camera':T.tolist()}))
            np.testing.assert_allclose(calibration_io.load_camera_to_gripper(p,legacy_key_is_camera_to_gripper=False),np.linalg.inv(T))

    def test_capture_world_schema_and_roundtrip(self):
        robot=Mock(); robot.get_state.return_value={'O_T_EE':np.eye(4).reshape(-1,order='F'),'q':[0]*7}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(3):
                capture.save_sample(root,i,np.zeros((32,32,3),np.uint8),np.zeros(3),np.array([0.,0.,1.]),robot,'flexiv')
            sample=json.loads((root/'pose_000.json').read_text())
            self.assertEqual(sample['reference_frame'],'world')
            self.assertNotIn('T_base_to_gripper',sample)
            R,t,Rb,tb,files=calibrate.load_pairs(root,True)
            np.testing.assert_allclose(tb[0],[0,0,1])
            sample['reference_frame']='base'; (root/'pose_001.json').write_text(json.dumps(sample))
            with self.assertRaisesRegex(ValueError,'mix reference'):
                calibrate.load_pairs(root,True)

    def test_read_only_flexiv_arguments(self):
        import sys
        from types import SimpleNamespace
        factory=Mock()
        with patch.dict(sys.modules,{'robot_interface':SimpleNamespace(create_robot=factory)}):
            utils.create_calibration_robot(robot_sn='Rizon4-test',local_ip='192.168.2.104')
        factory.assert_called_once_with('flexiv',robot_sn='Rizon4-test',local_ip='192.168.2.104',gripper=None,enable_on_connect=False)

    def test_invalid_matrix_rejected(self):
        T=np.eye(4); T[0,0]=2
        with self.assertRaises(ValueError): calibration_io.validate_transform(T)

    def test_synthetic_handeye_recovers_known_transform(self):
        import cv2
        rng=np.random.default_rng(3)
        def pose():
            T=np.eye(4); T[:3,:3]=cv2.Rodrigues(rng.normal(size=3)*.6)[0]; T[:3,3]=rng.normal(size=3)*.1; return T
        X=pose(); fixed=pose()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(15):
                G=pose(); B=np.linalg.inv(X)@np.linalg.inv(G)@fixed
                (root/f'pose_{i:03d}.json').write_text(json.dumps({'T_gripper_to_reference':G.tolist(),'T_board_to_camera':B.tolist(),'reference_frame':'world'}))
            R,t,Rb,tb,_=calibrate.load_pairs(root,True)
            rx,tx=cv2.calibrateHandEye(R,t,Rb,tb,method=cv2.CALIB_HAND_EYE_PARK)
            np.testing.assert_allclose(rx,X[:3,:3],atol=1e-8)
            np.testing.assert_allclose(tx.ravel(),X[:3,3],atol=1e-8)
