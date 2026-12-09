#!/usr/bin/env python3
"""Build an expanded Robotiq 2F-85 URDF from the downloaded ROS-Industrial meshes.

This is intentionally small and deterministic because the workstation does not
currently provide the ROS `xacro` command.  The generated URDF keeps the same
link/joint layout and mesh files used by:

  ros-industrial/robotiq
  robotiq_2f_85_gripper_visualization/urdf/robotiq_arg2f_85_model*.xacro

The output is used as an Isaac Sim import probe before replacing the simplified
gripper proxy in the main battery-swap simulation.
"""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets_sources" / "ros_industrial_robotiq" / "robotiq_2f_85_gripper_visualization"
OUT_DIR = ROOT / "assets" / "robotiq_2f85" / "urdf"
OUT_PATH = OUT_DIR / "robotiq_arg2f_85_expanded.urdf"


def mesh_path(kind: str, name: str) -> str:
    return str((SOURCE / "meshes" / kind / name).resolve())


def link_with_mesh(name: str, visual_mesh: str, collision_mesh: str, color: str = "0.1 0.1 0.1 1") -> str:
    return f"""
  <link name="{name}">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{visual_mesh}" scale="0.001 0.001 0.001"/>
      </geometry>
      <material name="{name}_mat">
        <color rgba="{color}"/>
      </material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{collision_mesh}" scale="0.001 0.001 0.001"/>
      </geometry>
    </collision>
  </link>"""


def finger_links(prefix: str) -> str:
    return "\n".join(
        [
            link_with_mesh(
                f"{prefix}_outer_knuckle",
                mesh_path("visual", "robotiq_arg2f_85_outer_knuckle.dae"),
                mesh_path("collision", "robotiq_arg2f_85_outer_knuckle.dae"),
                "0.792 0.820 0.933 1",
            ),
            link_with_mesh(
                f"{prefix}_outer_finger",
                mesh_path("visual", "robotiq_arg2f_85_outer_finger.dae"),
                mesh_path("collision", "robotiq_arg2f_85_outer_finger.dae"),
            ),
            link_with_mesh(
                f"{prefix}_inner_finger",
                mesh_path("visual", "robotiq_arg2f_85_inner_finger.dae"),
                mesh_path("collision", "robotiq_arg2f_85_inner_finger.dae"),
            ),
            f"""
  <link name="{prefix}_inner_finger_pad">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.00635 0.0375"/></geometry>
      <material name="{prefix}_pad_mat"><color rgba="0.9 0.9 0.9 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.00635 0.0375"/></geometry>
    </collision>
  </link>""",
            link_with_mesh(
                f"{prefix}_inner_knuckle",
                mesh_path("visual", "robotiq_arg2f_85_inner_knuckle.dae"),
                mesh_path("collision", "robotiq_arg2f_85_inner_knuckle.dae"),
            ),
        ]
    )


def finger_joints(prefix: str, reflect: float) -> str:
    mimic = "" if prefix == "left" else '<mimic joint="finger_joint" multiplier="1" offset="0"/>'
    parent_joint_name = "finger_joint" if prefix == "left" else "right_outer_knuckle_joint"
    parent_origin = 'xyz="0 -0.0306011 0.054904" rpy="0 0 3.141592653589793"' if prefix == "left" else 'xyz="0 0.0306011 0.054904" rpy="0 0 0"'
    return f"""
  <joint name="{parent_joint_name}" type="revolute">
    <origin {parent_origin}/>
    <parent link="robotiq_arg2f_base_link"/>
    <child link="{prefix}_outer_knuckle"/>
    <axis xyz="1 0 0"/>
    <limit lower="0" upper="0.8" velocity="2.0" effort="1000"/>
    {mimic}
  </joint>

  <joint name="{prefix}_outer_finger_joint" type="fixed">
    <origin xyz="0 0.0315 -0.0041" rpy="0 0 0"/>
    <parent link="{prefix}_outer_knuckle"/>
    <child link="{prefix}_outer_finger"/>
  </joint>

  <joint name="{prefix}_inner_knuckle_joint" type="revolute">
    <origin xyz="0 {reflect * -0.0127:.7f} 0.06142" rpy="0 0 {(1 + reflect) * 3.141592653589793 / 2:.15f}"/>
    <parent link="robotiq_arg2f_base_link"/>
    <child link="{prefix}_inner_knuckle"/>
    <axis xyz="1 0 0"/>
    <limit lower="0" upper="0.8757" velocity="2.0" effort="1000"/>
    <mimic joint="finger_joint" multiplier="1" offset="0"/>
  </joint>

  <joint name="{prefix}_inner_finger_joint" type="revolute">
    <origin xyz="0 0.0061 0.0471" rpy="0 0 0"/>
    <parent link="{prefix}_outer_finger"/>
    <child link="{prefix}_inner_finger"/>
    <axis xyz="1 0 0"/>
    <limit lower="0" upper="0.8757" velocity="2.0" effort="1000"/>
    <mimic joint="finger_joint" multiplier="-1" offset="0"/>
  </joint>

  <joint name="{prefix}_inner_finger_pad_joint" type="fixed">
    <origin xyz="0 -0.0220203446692936 0.03242" rpy="0 0 0"/>
    <parent link="{prefix}_inner_finger"/>
    <child link="{prefix}_inner_finger_pad"/>
  </joint>"""


def build_urdf() -> str:
    base_visual = mesh_path("visual", "robotiq_arg2f_85_base_link.dae")
    # The upstream xacro collision references robotiq_arg2f_base_link.stl.
    # The repository also contains robotiq_arg2f_85_base_link.stl; using the
    # 85-specific collision mesh keeps the generated model self-consistent.
    base_collision = mesh_path("collision", "robotiq_arg2f_85_base_link.stl")
    return f"""<?xml version="1.0"?>
<robot name="robotiq_arg2f_85_expanded">
  <link name="robotiq_arg2f_base_link">
    <inertial>
      <origin xyz="8.625E-08 -4.6583E-06 0.03145" rpy="0 0 0"/>
      <mass value="0.22652"/>
      <inertia ixx="0.00020005" ixy="-4.2442E-10" ixz="-2.9069E-10" iyy="0.00017832" iyz="-3.4402E-08" izz="0.00013478"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{base_visual}" scale="0.001 0.001 0.001"/></geometry>
      <material name="base_mat"><color rgba="0.1 0.1 0.1 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="{base_collision}" scale="0.001 0.001 0.001"/></geometry>
    </collision>
  </link>
{finger_links("left")}
{finger_links("right")}
{finger_joints("left", 1.0)}
{finger_joints("right", -1.0)}
  <transmission name="finger_joint_trans">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="finger_joint">
      <hardwareInterface>PositionJointInterface</hardwareInterface>
    </joint>
    <actuator name="finger_joint_motor">
      <mechanicalReduction>1</mechanicalReduction>
    </actuator>
  </transmission>
</robot>
"""


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Downloaded source not found: {SOURCE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(build_urdf(), encoding="utf-8")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
