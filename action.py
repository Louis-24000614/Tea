#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
action.py (真机安全调优版 - 定向抓取 + 可视化确认)
"""
from pathlib import Path
import re
import time
import math
import numpy as np
from typing import Dict, List, Optional
from scipy.spatial.transform import Rotation as R

from dmp.api import TrajectoryAPI

PROJECT_ROOT = Path(__file__).resolve().parent

class ActionExecutor:
    def __init__(self, arm_api, gripper_controller, processor_3d=None, anygrasp_cfg=None, gripper_length_offset=0.0):
        self.arm = arm_api
        self.gripper = gripper_controller
        self.processor_3d = processor_3d
        self.anygrasp_cfg = anygrasp_cfg or {}
        self.gripper_length_offset = gripper_length_offset  # 夹爪长度补偿 (单位：米)
        self.traj_api = TrajectoryAPI(model_dir=str(PROJECT_ROOT / "dmp" / "traj_models"))
        self._actions = {
            'move_arm_to': self._move_arm_to,
            'grasp': self._grasp,
            'move_arm_above': self._move_arm_above,
            'pour': self._pour, 'pour_new': self._pour_new, 'pour_new2': self._pour_new2,
        }
        print(f"✅ ActionExecutor 初始化完成 | 夹爪长度补偿: {gripper_length_offset}m")

    def dispatch(self, action_str: str, context: Dict) -> bool:
        """
        支持两种动作格式：

        1. 单参数动作：
           grasp(teapot1)
           move_arm_to(teacup1)

        2. 双参数倒水动作：
           pour(teacup1, 1.0)

        pour 的第二个参数是倒水系数：
        - 不再用于 DMP；
        - 只用于传统倒水动作中的停留时间缩放。
        """
        match = re.match(r'(\w+)\((.*)\)', action_str.strip())
        if not match:
            print(f"❌ 动作字符串格式错误: {action_str}")
            return False

        name, arg_str = match.groups()

        if name not in self._actions:
            print(f"❌ 未知动作: {name}")
            return False

        # 解析括号内参数
        args = [a.strip() for a in arg_str.split(",") if a.strip()]
        if len(args) < 1:
            print(f"❌ 动作缺少目标对象: {action_str}")
            return False

        obj_key = args[0]

        try:
            data = context.get(obj_key, {})
            T_cam2world = context.get('T_cam2world')
            pts_cam = data.get('pts_cam')

            # 计算世界系点云，主要给 grasp 用
            pts_world = None
            if pts_cam is not None and T_cam2world is not None:
                N = len(pts_cam)
                pts_hom = np.hstack([pts_cam, np.ones((N, 1))])
                pts_world = (T_cam2world @ pts_hom.T).T[:, :3]

            # ================= grasp =================
            if name == 'grasp':
                return self._actions[name](
                    obj_name=obj_key,
                    position=data.get('center_3d'),
                    pts_cam=pts_cam,
                    colors_cam=data.get('colors_cam'),
                    T_cam2world=T_cam2world,
                    pts_world=pts_world,
                    anygrasp_cfg=self.anygrasp_cfg
                )

            # ================= pour：双参数 =================
            # ================= pour_new：三杯坐标画圆 =================
            if name == 'pour_new':
                if len(args) < 3:
                    print(f"❌ pour_new 参数不足，应使用: pour_new(teacup1, teacup2, teacup3)")
                    return False

                cup_keys = args[:3]
                cup_positions = []

                for cup_key in cup_keys:
                    cup_data = context.get(cup_key, {})
                    cup_pos = cup_data.get("center_3d")

                    if cup_pos is None:
                        print(f"❌ pour_new 找不到 {cup_key} 的 center_3d")
                        return False

                    cup_pos = np.asarray(cup_pos, dtype=float).reshape(-1)[:3]
                    cup_positions.append(cup_pos)

                return self._actions[name](
                    obj_names=cup_keys,
                    cup_positions=cup_positions,
                    context=context
                )

            # ================= pour / pour_new2：普通双参数倒水 =================
            if name in ['pour', 'pour_new2']:
                pour_coef = 1.0

                if len(args) >= 2:
                    try:
                        pour_coef = float(args[1])
                    except Exception:
                        print(f"   ⚠️ pour 系数解析失败: {args[1]}，默认使用 1.0")
                        pour_coef = 1.0

                return self._actions[name](
                    obj_name=obj_key,
                    position=data.get('center_3d'),
                    pour_coef=pour_coef,
                    **data
                )

            # ================= 其他普通动作 =================
            return self._actions[name](
                obj_name=obj_key,
                position=data.get('center_3d'),
                **data
            )

        except Exception as e:
            print(f"❌ {name}({obj_key}) 执行失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _apply_gripper_offset(self, x, y, z, rx, ry, rz):
        """
        将 AnyGrasp/视觉给出的 tip 目标点，转换成机械臂实际要到达的法兰目标点。

        约定：
        - 输入 (x, y, z) 是希望夹爪 tip / 抓取中心到达的位置；
        - 法兰指向 tip 的方向 = 末端工具朝向；
        - gripper_length_offset 是法兰到 tip 的距离，单位 m。

        几何关系：
            tip_world = flange_world + tool_dir_world * L
            flange_world = tip_world - tool_dir_world * L
        """
        tip_world = np.array([x, y, z], dtype=float)

        if abs(self.gripper_length_offset) < 1e-9:
            return float(x), float(y), float(z)

        # 当前末端姿态：法兰坐标系 -> 世界坐标系
        R_mat = R.from_euler('xyz', [rx, ry, rz]).as_matrix()

        # 关键：法兰指向 tip 的方向就是末端朝向。
        tool_dir_local = np.array([0.0, 0.0, 1.0], dtype=float)

        tool_dir_world = R_mat @ tool_dir_local
        tool_dir_world = tool_dir_world / max(np.linalg.norm(tool_dir_world), 1e-9)

        # 法兰目标点 = tip 目标点 - 法兰到 tip 的方向向量 * 夹爪长度
        flange_world = tip_world - tool_dir_world * self.gripper_length_offset

        print(
            "    🔎 夹爪长度补偿 | "
            f"tool_dir_world={tool_dir_world.round(4).tolist()} | "
            f"tip={tip_world.round(4).tolist()} -> "
            f"flange={flange_world.round(4).tolist()} | "
            f"L={self.gripper_length_offset:.4f}m"
        )

        return float(flange_world[0]), float(flange_world[1]), float(flange_world[2])

    def execute_sequence(self, actions: List[str], context: Dict) -> List[bool]:
        results = []
        for i, act in enumerate(actions):
            print(f"\n{'='*20} 准备执行动作 [{i+1}/{len(actions)}]: {act} {'='*20}")
            res = self.dispatch(act, context)
            results.append(res)
        return results

    # ================= 核心底层通信 =================
    def _move_arm_to_pose(self, x, y, z, rx, ry, rz, speed=5, is_pre_grasp=False):
        task_name = "预抓取点" if is_pre_grasp else "目标点"
        print(f"   🦾 发送 Movel 指令 -> {task_name}: [{x:.3f}, {y:.3f}, {z:.3f}] | 姿态[rx:{rx:.2f}, ry:{ry:.2f}, rz:{rz:.2f}] | 速度: {speed}")
        
        try:
            quat = R.from_euler('xyz', [rx, ry, rz]).as_quat()
            qx, qy, qz, qw = quat
            success = self.arm.movel(x, y, z, qx, qy, qz, qw, speed=speed, timeout=30.0)
            if not success:
                print(f"   ❌ 机械臂运动失败或超时")
            return success
        except Exception as e:
            print(f"   ❌ 机械臂异常: {e}")
            return False

    # ================= 动作实现区 =================
    def _move_arm_to(self, obj_name, position, **kwargs) -> bool:
        if position is None:
            print(f"   ⚠️ move_arm_to({obj_name}) 缺少主程序传入的 position / center_3d")
            return False

        try:
            target_tip_pos = np.asarray(position, dtype=float).reshape(-1)[:3]
            x_tip, y_tip, z_tip = target_tip_pos.tolist()
        except Exception as e:
            print(f"   ❌ move_arm_to({obj_name}) 解析 position 失败: {e}")
            return False

        print(
            f"\n   🦾 move_arm_to({obj_name}) 传统 Movel 方式"
            f" | 主程序传入 tip/target=[{x_tip:.4f}, {y_tip:.4f}, {z_tip:.4f}]"
        )

        try:
            current_pose_obj = self.arm.get_current_pose()

            current_quat = np.asarray([
                float(current_pose_obj.qx),
                float(current_pose_obj.qy),
                float(current_pose_obj.qz),
                float(current_pose_obj.qw)
            ], dtype=float)
            current_quat = current_quat / max(np.linalg.norm(current_quat), 1e-9)
            current_euler = R.from_quat(current_quat).as_euler("xyz").tolist()

            print(
                f"   📍 当前末端 link 位姿: "
                f"pos=[{current_pose_obj.x:.4f}, {current_pose_obj.y:.4f}, {current_pose_obj.z:.4f}], "
                f"quat=[{current_quat[0]:.4f}, {current_quat[1]:.4f}, {current_quat[2]:.4f}, {current_quat[3]:.4f}]"
            )
            print(
                f"   🔒 move_arm_to 姿态保持当前姿态: "
                f"euler=[{current_euler[0]:.4f}, {current_euler[1]:.4f}, {current_euler[2]:.4f}]"
            )

            x_link, y_link, z_link = self._apply_gripper_offset(
                x_tip, y_tip, z_tip,
                current_euler[0], current_euler[1], current_euler[2]
            )

            move_offset = kwargs.get("move_offset_xyz", [-0.015, 0.07, 0.1])
            move_offset = np.asarray(move_offset, dtype=float).reshape(-1)[:3]

            end_pos = np.asarray([x_link, y_link, z_link], dtype=float) + move_offset

            print(
                f"   🔧 夹爪补偿后末端 link 目标点: "
                f"[{end_pos[0]:.4f}, {end_pos[1]:.4f}, {end_pos[2]:.4f}]"
            )
            if np.linalg.norm(move_offset) > 1e-9:
                print(f"   🔧 额外 move_offset_xyz: {move_offset.round(4).tolist()}")

            speed = float(kwargs.get("speed", 15))
            timeout = float(kwargs.get("timeout", 30.0))

            print(f"   📉 发送传统 Movel | speed={speed}, timeout={timeout}")

            success = self.arm.movel(
                float(end_pos[0]), float(end_pos[1]), float(end_pos[2]),
                float(current_quat[0]), float(current_quat[1]), float(current_quat[2]), float(current_quat[3]),
                speed=speed,
                timeout=timeout
            )

            if not success:
                print(f"   ❌ move_arm_to({obj_name}) movel 失败或超时")
                return False

            print(f"   ✅ move_arm_to({obj_name}) 完成")
            time.sleep(0.3)
            return True

        except Exception as e:
            print(f"   ❌ move_arm_to({obj_name}) 执行异常: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _move_arm_above(self, obj_name: str, position: np.ndarray, **kwargs) -> bool:
        if position is None:
            print(f"   ⚠️ move_arm_above({obj_name}) 缺少 position / center_3d")
            return False

        above_offset = float(kwargs.get("above_offset", 0.12))
        try:
            pos = np.asarray(position, dtype=float).reshape(-1)[:3].copy()
            pos[2] += above_offset
        except Exception as e:
            print(f"   ❌ move_arm_above({obj_name}) 解析 position 失败: {e}")
            return False

        print(
            f"\n   🦾 move_arm_above({obj_name}) | "
            f"目标上方 tip=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] | "
            f"above_offset={above_offset:.3f}m"
        )

        return self._move_arm_to(
            obj_name=obj_name,
            position=pos,
            speed=float(kwargs.get("speed", 20)),
            timeout=float(kwargs.get("timeout", 30.0)),
            move_offset_xyz=kwargs.get("move_offset_xyz", [0.0, 0.0, 0.0])
        )

    def _grasp(self, obj_name: str,
               position=None,
               pts_cam: Optional[np.ndarray] = None,
               colors_cam: Optional[np.ndarray] = None,
               T_cam2world: Optional[np.ndarray] = None,
               pts_world: Optional[np.ndarray] = None,
               anygrasp_cfg: Dict = None,
               **kwargs) -> bool:
        try:
            success, msg = self.gripper.open(speed=0.5)
            print(f"   ✅ 夹爪开启: {msg}")
        except Exception as e:
            print(f"   ❌ 夹爪开启失败: {e}")

        if position is None and pts_world is None:
            print(f"   ⚠️ {obj_name} 缺少 position 或 pts_world，无法计算抓取中心")
            return False

        # 1. 计算抓取目标 tip 点
        try:
            if position is not None:
                center = np.asarray(position, dtype=float).reshape(-1)[:3]
                print(f"    ✅ 使用 context 中的 center_3d 作为抓取中心: {center.tolist()}")
            else:
                pts_world_np = np.asarray(pts_world, dtype=float)
                if pts_world_np.ndim != 2 or pts_world_np.shape[1] < 3 or len(pts_world_np) == 0:
                    print(f"   ⚠️ {obj_name} 的 pts_world 数据无效，无法计算中心")
                    return False

                xyz_min = np.min(pts_world_np[:, :3], axis=0)
                xyz_max = np.max(pts_world_np[:, :3], axis=0)
                center = (xyz_min + xyz_max) / 2.0
                print(f"    ✅ 根据 pts_world 包围盒计算抓取中心: {center.tolist()}")

            x_tip, y_tip, z_tip = center.tolist()
            print(f"    🎯 抓取目标 tip: {[x_tip, y_tip, z_tip]}")

        except Exception as e:
            print(f"   ❌ 抓取中心计算失败: {e}")
            return False

        # 2. 固定抓取姿态
        rx_final = float(kwargs.get("rx", 3.14))
        ry_final = float(kwargs.get("ry", 0.30))
        rz_final = float(kwargs.get("rz", 1.57))
        print(f"    🎯 传统抓取固定姿态: rx={rx_final:.2f}, ry={ry_final:.2f}, rz={rz_final:.2f}")

        # 3. 夹爪长度补偿：tip 点 -> 末端 link 目标点
        try:
            x_link, y_link, z_link = self._apply_gripper_offset(
                x_tip, y_tip, z_tip,
                rx_final, ry_final, rz_final
            )

            grasp_offset = kwargs.get("grasp_offset_xyz", [-0.023, 0.01, -0.03])
            grasp_offset = np.asarray(grasp_offset, dtype=float).reshape(-1)[:3]

            grasp_link_pos = np.asarray([x_link, y_link, z_link], dtype=float) + grasp_offset
            pre_grasp_lift = float(kwargs.get("pre_grasp_lift", 0.08))
            pre_grasp_pos = grasp_link_pos.copy()
            pre_grasp_pos[2] += pre_grasp_lift

            print(f"    🔧 抓取末端 link 目标点: {grasp_link_pos.round(4).tolist()}")
            print(f"    🔧 预抓取点: {pre_grasp_pos.round(4).tolist()} | lift={pre_grasp_lift:.3f}m")
            print(f"    🔧 grasp_offset_xyz: {grasp_offset.round(4).tolist()}")

        except Exception as e:
            print(f"   ❌ 抓取夹爪补偿失败: {e}")
            return False

        # 4. 传统 Movel：先到预抓取点，再下探
        print("\n   📉 [传统抓取 1/3] 移动到预抓取点")
        ok = self._move_arm_to_pose(
            float(pre_grasp_pos[0]), float(pre_grasp_pos[1]), float(pre_grasp_pos[2]),
            rx_final, ry_final, rz_final,
            speed=float(kwargs.get("pre_grasp_speed", 20)),
            is_pre_grasp=True
        )
        if not ok:
            return False

        time.sleep(0.3)

        print("\n   📉 [传统抓取 2/3] 直线下探到抓取点")
        ok = self._move_arm_to_pose(
            float(grasp_link_pos[0]), float(grasp_link_pos[1]), float(grasp_link_pos[2]),
            rx_final, ry_final, rz_final,
            speed=float(kwargs.get("grasp_speed", 20)),
            is_pre_grasp=False
        )
        if not ok:
            return False

        time.sleep(0.2)

        # 5. 闭合夹爪
        print("\n   ✊ [传统抓取 3/3] 闭合夹爪")
        try:
            success, msg = self.gripper.close(
                force=float(kwargs.get("gripper_force", 0.5)),
                speed=float(kwargs.get("gripper_speed", 0.5))
            )
            print(f"   ✅ 夹爪闭合: {msg}")
        except Exception as e:
            print(f"   ❌ 夹爪闭合失败: {e}")
            return False

        # 6. 可选：抓取后抬起一点
        lift_after_grasp = float(kwargs.get("lift_after_grasp", 0.05))
        if lift_after_grasp > 1e-6:
            lift_pos = grasp_link_pos.copy()
            lift_pos[2] += lift_after_grasp
            print(f"\n   📉 抓取后抬起 {lift_after_grasp:.3f}m")
            ok = self._move_arm_to_pose(
                float(lift_pos[0]), float(lift_pos[1]), float(lift_pos[2]),
                rx_final, ry_final, rz_final,
                speed=float(kwargs.get("lift_speed", 20)),
                is_pre_grasp=False
            )
            if not ok:
                return False

        print(f"\n   ✅ 抓取 {obj_name} 完成")
        return True

    def _pour(self, obj_name: str, position=None, pour_coef: float = 1.0, **kwargs) -> bool:
        print(f"\n   🍵 开始传统倒水动作: pour({obj_name}, {pour_coef})")
        print("   📌 不使用 DMP：前移+下移+倾斜 -> 停留 -> 回到原位")

        try:
            raw_coef = float(pour_coef)
        except Exception:
            print(f"   ⚠️ 倒水系数无法转成 float，当前值={pour_coef}，默认使用 1.0")
            raw_coef = 1.0

        min_coef = float(kwargs.get("min_pour_coef", 0.2))
        max_coef = float(kwargs.get("max_pour_coef", 3.0))
        pour_coef = max(min_coef, min(max_coef, raw_coef))
        if abs(raw_coef - pour_coef) > 1e-9:
            print(f"   ⚠️ 倒水系数超出安全范围，已限制: {raw_coef:.3f} -> {pour_coef:.3f}")

        base_hold_time = float(kwargs.get("base_hold_time", 1))
        hold_time = base_hold_time * pour_coef

        try:
            current_pose_obj = self.arm.get_current_pose()
            cur_pos = np.asarray([
                float(current_pose_obj.x),
                float(current_pose_obj.y),
                float(current_pose_obj.z)
            ], dtype=float)

            cur_quat = np.asarray([
                float(current_pose_obj.qx),
                float(current_pose_obj.qy),
                float(current_pose_obj.qz),
                float(current_pose_obj.qw)
            ], dtype=float)
            cur_quat = cur_quat / max(np.linalg.norm(cur_quat), 1e-9)

            cur_rot = R.from_quat(cur_quat)
            cur_euler = cur_rot.as_euler("xyz")

            print(
                f"   📍 当前末端 link 位姿: "
                f"pos=[{cur_pos[0]:.4f}, {cur_pos[1]:.4f}, {cur_pos[2]:.4f}], "
                f"euler=[{cur_euler[0]:.4f}, {cur_euler[1]:.4f}, {cur_euler[2]:.4f}]"
            )
        except Exception as e:
            print(f"   ❌ 获取当前机械臂位姿失败: {e}")
            return False

        pour_axis = str(kwargs.get("pour_axis", "y")).lower()
        pour_angle_deg = float(kwargs.get("pour_angle_deg", -40.0))
        pour_angle_rad = math.radians(pour_angle_deg)

        axis_to_index = {"x": 0, "rx": 0, "y": 1, "ry": 1, "z": 2, "rz": 2}
        if pour_axis not in axis_to_index:
            print(f"   ⚠️ pour_axis={pour_axis} 无效，默认改为 y")
            pour_axis = "y"

        pour_euler = cur_euler.copy()
        pour_euler[axis_to_index[pour_axis]] += pour_angle_rad

        pour_quat = R.from_euler("xyz", pour_euler).as_quat()
        pour_quat = pour_quat / max(np.linalg.norm(pour_quat), 1e-9)

        forward_distance = float(kwargs.get("pour_forward_distance", 0.10))
        down_distance = float(kwargs.get("pour_down_distance", 0.025))

        forward_axis = str(kwargs.get("pour_forward_axis", "-y")).lower()

        def _axis_vector(axis_name: str) -> np.ndarray:
            sign = 1.0
            name = axis_name.strip().lower()
            if name.startswith("-"):
                sign = -1.0
                name = name[1:]
            if name in ["x", "world_x", "base_x"]:
                return sign * np.array([1.0, 0.0, 0.0], dtype=float)
            if name in ["y", "world_y", "base_y"]:
                return sign * np.array([0.0, 1.0, 0.0], dtype=float)
            if name in ["z", "world_z", "base_z"]:
                return sign * np.array([0.0, 0.0, 1.0], dtype=float)
            R_mat = cur_rot.as_matrix()
            if name in ["local_x", "tool_x", "ee_x"]:
                return sign * R_mat[:, 0]
            if name in ["local_y", "tool_y", "ee_y"]:
                return sign * R_mat[:, 1]
            if name in ["local_z", "tool_z", "ee_z"]:
                return sign * R_mat[:, 2]
            print(f"   ⚠️ pour_forward_axis={axis_name} 无效，默认使用 base/world +X")
            return np.array([1.0, 0.0, 0.0], dtype=float)

        forward_vec = _axis_vector(forward_axis)
        forward_vec = forward_vec / max(np.linalg.norm(forward_vec), 1e-9)

        print(f"   🔎 实际前移方向 forward_vec={forward_vec.round(4).tolist()}")

        pour_pos = cur_pos + forward_vec * forward_distance
        pour_pos[2] -= down_distance

        min_pour_z = kwargs.get("min_pour_z", None)
        if min_pour_z is not None:
            min_pour_z = float(min_pour_z)
            if pour_pos[2] < min_pour_z:
                print(f"   ⚠️ 下移后 z={pour_pos[2]:.4f} 低于 min_pour_z={min_pour_z:.4f}，已截断")
                pour_pos[2] = min_pour_z

        tilt_speed = float(kwargs.get("tilt_speed", 20))
        return_speed = float(kwargs.get("return_speed", 20.0))
        tilt_timeout = float(kwargs.get("tilt_timeout", 20.0))

        print(f"   🔄 倒水轴: {pour_axis} | 倾斜角度: {pour_angle_deg:.1f}°")
        print(
            f"   ➡️ 前移: axis={forward_axis}, "
            f"distance={forward_distance:.3f}m | ⬇️ 下移: {down_distance:.3f}m"
        )
        print(
            f"   🎯 倒水位 pos: "
            f"[{pour_pos[0]:.4f}, {pour_pos[1]:.4f}, {pour_pos[2]:.4f}]"
        )
        print(
            f"   🎯 倒水姿态 euler: "
            f"[{pour_euler[0]:.4f}, {pour_euler[1]:.4f}, {pour_euler[2]:.4f}]"
        )
        print(f"   ⏱️ 基础停留: {base_hold_time:.2f}s | 系数: {pour_coef:.3f} | 实际停留: {hold_time:.2f}s")

        try:
            print("\n   📉 [传统倒水 1/3] 前移 + 下移 + 倾斜茶壶")
            success = self.arm.movel(
                float(pour_pos[0]), float(pour_pos[1]), float(pour_pos[2]),
                float(pour_quat[0]), float(pour_quat[1]), float(pour_quat[2]), float(pour_quat[3]),
                speed=tilt_speed,
                timeout=tilt_timeout
            )
            if not success:
                print("   ❌ 前移/下移/倾斜茶壶失败或超时")
                return False

            print(f"\n   ⏱️ [传统倒水 2/3] 保持倒水姿态 {hold_time:.2f}s")
            time.sleep(max(0.0, hold_time))

            print("\n   📉 [传统倒水 3/3] 回正 + 后退 + 上移回原位")
            success = self.arm.movel(
                float(cur_pos[0]), float(cur_pos[1]), float(cur_pos[2]),
                float(cur_quat[0]), float(cur_quat[1]), float(cur_quat[2]), float(cur_quat[3]),
                speed=return_speed,
                timeout=tilt_timeout
            )
            if not success:
                print("   ❌ 回正茶壶失败或超时")
                return False

        except Exception as e:
            print(f"   ❌ 传统倒水动作异常: {e}")
            import traceback
            traceback.print_exc()
            return False

        print(f"   ✅ pour({obj_name}, {pour_coef:.3f}) 传统倒水完成")
        time.sleep(0.3)
        return True

    def _pour_new(self, obj_names=None, cup_positions=None, context=None, **kwargs) -> bool:
        print("\n   🌸 开始执行 pour_new：三杯类圆花样轨迹")
        print("   📌 不使用 DMP：三杯偏移点拟合类圆 + 末端补偿 + 下移前倾 + 回正")

        if obj_names is None or cup_positions is None:
            print("   ❌ pour_new 缺少 obj_names 或 cup_positions")
            return False

        if len(cup_positions) < 3:
            print("   ❌ pour_new 至少需要三个水杯坐标")
            return False

        try:
            raw_pts = np.vstack([
                np.asarray(cup_positions[0], dtype=float).reshape(-1)[:3],
                np.asarray(cup_positions[1], dtype=float).reshape(-1)[:3],
                np.asarray(cup_positions[2], dtype=float).reshape(-1)[:3],
            ])
        except Exception as e:
            print(f"   ❌ pour_new 解析水杯坐标失败: {e}")
            return False

        move_offset = np.asarray(
            kwargs.get("move_offset_xyz", [-0.015, 0.09, 0.10]),
            dtype=float
        ).reshape(-1)[:3]

        move_pts = raw_pts + move_offset

        print(f"   🔧 每个杯点统一偏移 move_offset_xyz={move_offset.round(4).tolist()}")
        for i in range(3):
            name = obj_names[i] if i < len(obj_names) else f"cup{i+1}"
            print(
                f"   🥤 {name}: "
                f"raw={raw_pts[i].round(4).tolist()} -> "
                f"tip_ref={move_pts[i].round(4).tolist()}"
            )

        try:
            current_pose_obj = self.arm.get_current_pose()
            cur_pos = np.asarray([
                float(current_pose_obj.x),
                float(current_pose_obj.y),
                float(current_pose_obj.z)
            ], dtype=float)
            cur_quat = np.asarray([
                float(current_pose_obj.qx),
                float(current_pose_obj.qy),
                float(current_pose_obj.qz),
                float(current_pose_obj.qw)
            ], dtype=float)
            cur_quat = cur_quat / max(np.linalg.norm(cur_quat), 1e-9)
            cur_rot = R.from_quat(cur_quat)
            cur_euler = cur_rot.as_euler("xyz")

            print(
                f"   📍 当前末端 link 位姿: "
                f"pos=[{cur_pos[0]:.4f}, {cur_pos[1]:.4f}, {cur_pos[2]:.4f}], "
                f"euler=[{cur_euler[0]:.4f}, {cur_euler[1]:.4f}, {cur_euler[2]:.4f}]"
            )
        except Exception as e:
            print(f"   ❌ 获取当前机械臂位姿失败: {e}")
            return False

        def _tip_points_to_link_points(points_tip: np.ndarray, euler_xyz, label: str) -> np.ndarray:
            pts_tip = np.asarray(points_tip, dtype=float).reshape(-1, 3)
            if abs(self.gripper_length_offset) < 1e-9:
                print(f"   🔧 {label}: gripper_length_offset=0，不做末端补偿")
                return pts_tip.copy()
            R_mat = R.from_euler("xyz", euler_xyz).as_matrix()
            tool_dir_local = np.array([0.0, 0.0, 1.0], dtype=float)
            tool_dir_world = R_mat @ tool_dir_local
            tool_dir_world = tool_dir_world / max(np.linalg.norm(tool_dir_world), 1e-9)
            pts_link = pts_tip - tool_dir_world.reshape(1, 3) * float(self.gripper_length_offset)
            print(
                f"   🔧 {label} 末端补偿 | "
                f"tool_dir_world={tool_dir_world.round(4).tolist()} | "
                f"L={self.gripper_length_offset:.4f}m"
            )
            print(
                f"      示例: tip={pts_tip[0].round(4).tolist()} -> "
                f"link={pts_link[0].round(4).tolist()}"
            )
            return pts_link

        def _fit_circle_xy(a: np.ndarray, b: np.ndarray, c: np.ndarray):
            x1, y1 = float(a[0]), float(a[1])
            x2, y2 = float(b[0]), float(b[1])
            x3, y3 = float(c[0]), float(c[1])
            A = np.array([
                [2.0 * (x2 - x1), 2.0 * (y2 - y1)],
                [2.0 * (x3 - x1), 2.0 * (y3 - y1)]
            ], dtype=float)
            B = np.array([
                x2 * x2 + y2 * y2 - x1 * x1 - y1 * y1,
                x3 * x3 + y3 * y3 - x1 * x1 - y1 * y1
            ], dtype=float)
            det = np.linalg.det(A)
            if abs(det) < 1e-8:
                pts_xy = np.array([[x1, y1], [x2, y2], [x3, y3]], dtype=float)
                center = np.mean(pts_xy, axis=0)
                radius = max(np.linalg.norm(pts_xy[i] - center) for i in range(3))
                return center, float(radius), False
            center = np.linalg.solve(A, B)
            radius = np.linalg.norm(np.array([x1, y1], dtype=float) - center)
            return center, float(radius), True

        center_xy, radius, circle_ok = _fit_circle_xy(move_pts[0], move_pts[1], move_pts[2])

        min_radius = float(kwargs.get("circle_min_radius", 0.025))
        max_radius = float(kwargs.get("circle_max_radius", 0.25))
        raw_radius = radius
        radius = max(min_radius, min(max_radius, radius))
        if abs(raw_radius - radius) > 1e-9:
            print(f"   ⚠️ 类圆半径已限制: {raw_radius:.4f} -> {radius:.4f}")

        if circle_ok:
            print("   ✅ 三个偏移点非共线，使用三点确定圆轨迹")
        else:
            print("   ⚠️ 三个偏移点接近共线，使用类圆兜底轨迹")

        print(
            f"   ⭕ 类圆圆心 XY=[{center_xy[0]:.4f}, {center_xy[1]:.4f}] | "
            f"半径={radius:.4f}m"
        )

        circle_z = float(kwargs.get("circle_z", float(np.mean(move_pts[:, 2]))))

        safe_start_cup_index = int(kwargs.get("safe_start_cup_index", 0))
        safe_start_cup_index = max(0, min(2, safe_start_cup_index))
        safe_start_ref = move_pts[safe_start_cup_index]
        start_angle = math.atan2(
            float(safe_start_ref[1] - center_xy[1]),
            float(safe_start_ref[0] - center_xy[0])
        )

        print(
            f"   🟢 安全圆起点绑定到 {obj_names[safe_start_cup_index]} "
            f"| raw={raw_pts[safe_start_cup_index].round(4).tolist()} "
            f"| tip_ref={safe_start_ref.round(4).tolist()} "
            f"| start_angle={math.degrees(start_angle):.1f}°"
        )

        circle_direction = float(kwargs.get("circle_direction", 1.0))
        circle_direction = 1.0 if circle_direction >= 0 else -1.0
        loops = float(kwargs.get("circle_loops", 3.0))
        n_points = int(kwargs.get("circle_points", int(180 * loops)))
        n_points = max(60, n_points)
        total_angle = circle_direction * 2.0 * math.pi * loops
        angles = np.linspace(start_angle, start_angle + total_angle, n_points)

        safe_traj_tip_pos = np.zeros((n_points, 3), dtype=float)
        safe_traj_tip_pos[:, 0] = center_xy[0] + radius * np.cos(angles)
        safe_traj_tip_pos[:, 1] = center_xy[1] + radius * np.sin(angles)
        safe_traj_tip_pos[:, 2] = circle_z
        safe_start_tip_pos = safe_traj_tip_pos[0]

        print(
            f"   🟢 安全圆 tip 起点: "
            f"[{safe_start_tip_pos[0]:.4f}, {safe_start_tip_pos[1]:.4f}, {safe_start_tip_pos[2]:.4f}]"
        )
        print(
            f"   🔁 圈数={loops:.2f} | 点数={n_points} | "
            f"方向={'逆时针' if circle_direction > 0 else '顺时针'}"
        )

        down_distance = float(kwargs.get("circle_down_distance", 0.025))
        circle_forward_distance = float(kwargs.get("circle_forward_distance", 0.04))
        circle_forward_axis = str(kwargs.get("circle_forward_axis", "-y")).lower()

        def _axis_vector(axis_name: str) -> np.ndarray:
            sign = 1.0
            name = axis_name.strip().lower()
            if name.startswith("-"):
                sign = -1.0
                name = name[1:]
            if name in ["x", "world_x", "base_x"]:
                return sign * np.array([1.0, 0.0, 0.0], dtype=float)
            if name in ["y", "world_y", "base_y"]:
                return sign * np.array([0.0, 1.0, 0.0], dtype=float)
            if name in ["z", "world_z", "base_z"]:
                return sign * np.array([0.0, 0.0, 1.0], dtype=float)
            R_mat = cur_rot.as_matrix()
            if name in ["local_x", "tool_x", "ee_x"]:
                return sign * R_mat[:, 0]
            if name in ["local_y", "tool_y", "ee_y"]:
                return sign * R_mat[:, 1]
            if name in ["local_z", "tool_z", "ee_z"]:
                return sign * R_mat[:, 2]
            print(f"   ⚠️ circle_forward_axis={axis_name} 无效，默认使用 -Y")
            return np.array([0.0, -1.0, 0.0], dtype=float)

        forward_vec = _axis_vector(circle_forward_axis)
        forward_vec = forward_vec / max(np.linalg.norm(forward_vec), 1e-9)

        pour_traj_tip_pos = safe_traj_tip_pos.copy()
        pour_traj_tip_pos += forward_vec.reshape(1, 3) * circle_forward_distance
        pour_traj_tip_pos[:, 2] -= down_distance

        tilt_axis = str(kwargs.get("circle_tilt_axis", "y")).lower()
        tilt_angle_deg = float(kwargs.get("circle_tilt_angle_deg", -50.0))
        tilt_angle_rad = math.radians(tilt_angle_deg)

        axis_to_index = {"x": 0, "rx": 0, "y": 1, "ry": 1, "z": 2, "rz": 2}
        if tilt_axis not in axis_to_index:
            print(f"   ⚠️ circle_tilt_axis={tilt_axis} 无效，默认改为 y")
            tilt_axis = "y"

        tilt_euler = cur_euler.copy()
        tilt_euler[axis_to_index[tilt_axis]] += tilt_angle_rad
        tilt_quat = R.from_euler("xyz", tilt_euler).as_quat()
        tilt_quat = tilt_quat / max(np.linalg.norm(tilt_quat), 1e-9)
        traj_quat = np.tile(tilt_quat.reshape(1, 4), (n_points, 1))

        print(
            f"   ⬇️ 画圈下移 circle_down_distance={down_distance:.3f}m | "
            f"额外前移 axis={circle_forward_axis}, distance={circle_forward_distance:.3f}m"
        )
        print(f"   🔎 额外前移方向 forward_vec={forward_vec.round(4).tolist()}")
        print(
            f"   🔄 前倾轴={tilt_axis} | 前倾角={tilt_angle_deg:.1f}° | "
            f"tilt_euler={tilt_euler.round(4).tolist()}"
        )

        safe_start_link_pos = _tip_points_to_link_points(
            safe_start_tip_pos.reshape(1, 3),
            cur_euler,
            "safe_start"
        )[0]
        pour_traj_link_pos = _tip_points_to_link_points(
            pour_traj_tip_pos,
            tilt_euler,
            "pour_new circle"
        )
        first_pour_link_pos = pour_traj_link_pos[0]

        print(
            f"   🟢 安全起点 tip: {safe_start_tip_pos.round(4).tolist()} -> "
            f"link: {safe_start_link_pos.round(4).tolist()}"
        )
        print(
            f"   🎯 花样圆起点 tip: {pour_traj_tip_pos[0].round(4).tolist()} -> "
            f"link: {first_pour_link_pos.round(4).tolist()}"
        )

        try:
            approach_speed = float(kwargs.get("circle_approach_speed", 20))
            tilt_speed = float(kwargs.get("circle_tilt_speed", 20))
            return_speed = float(kwargs.get("circle_return_speed", 20))
            draw_dt = float(kwargs.get("circle_dt", 0.02))
            draw_timeout = int(kwargs.get("circle_timeout", 1000))

            print("\n   📍 [pour_new 1/4] 移动到类圆安全起点，使用末端 link 补偿点")
            success = self.arm.movel(
                float(safe_start_link_pos[0]), float(safe_start_link_pos[1]), float(safe_start_link_pos[2]),
                float(cur_quat[0]), float(cur_quat[1]), float(cur_quat[2]), float(cur_quat[3]),
                speed=approach_speed,
                timeout=30.0
            )
            if not success:
                print("   ❌ 移动到类圆安全起点失败")
                return False

            print("\n   📉 [pour_new 2/4] 下移 + 前倾，进入花样姿态，使用末端 link 补偿点")
            success = self.arm.movel(
                float(first_pour_link_pos[0]), float(first_pour_link_pos[1]), float(first_pour_link_pos[2]),
                float(tilt_quat[0]), float(tilt_quat[1]), float(tilt_quat[2]), float(tilt_quat[3]),
                speed=tilt_speed,
                timeout=30.0
            )
            if not success:
                print("   ❌ 下移前倾失败")
                return False

            print("\n   🔁 [pour_new 3/4] 保持前倾姿态沿三杯类圆轨迹画圈")
            poses = np.hstack([pour_traj_link_pos, traj_quat]).tolist()
            success = self.arm.movep_canfd_custom(
                poses=poses,
                dt=draw_dt,
                follow=True,
                trajectory_mode=0,
                radio=50,
                warmup_time=1.0,
                timeout=draw_timeout
            )
            if not success:
                print("   ❌ pour_new 类圆轨迹执行失败")
                return False

            print("\n   📉 [pour_new 4/4] 回正并回到安全高度，使用末端 link 补偿点")
            success = self.arm.movel(
                float(safe_start_link_pos[0]), float(safe_start_link_pos[1]), float(safe_start_link_pos[2]),
                float(cur_quat[0]), float(cur_quat[1]), float(cur_quat[2]), float(cur_quat[3]),
                speed=return_speed,
                timeout=30.0
            )
            if not success:
                print("   ❌ 回正到安全高度失败")
                return False

        except Exception as e:
            print(f"   ❌ pour_new 执行异常: {e}")
            import traceback
            traceback.print_exc()
            return False

        print("   ✅ pour_new 三杯花样类圆轨迹完成")
        time.sleep(0.3)
        return True

    def _pour_new2(self, obj_name: str, position=None, pour_coef: float = 1.0, **kwargs) -> bool:
        print(f"\n   🌸 开始执行最后花样动作: pour_new2({obj_name})")
        print("   📌 使用 DMP 模型: phonx")
        print("   📌 先执行类似 pour 的前移 + 下移 + 前倾，再进入 phonx DMP")
        print("   📌 参数只需要传一个 teacup，例如 pour_new2(teacup1)")

        if position is None:
            print(f"   ❌ pour_new2({obj_name}) 缺少 position / center_3d")
            return False

        try:
            cup_center = np.asarray(position, dtype=float).reshape(-1)[:3]
        except Exception as e:
            print(f"   ❌ pour_new2({obj_name}) 解析杯子坐标失败: {e}")
            return False

        print(f"   🥤 目标杯子 {obj_name} center_3d: {cup_center.round(4).tolist()}")

        move_offset = np.asarray(
            kwargs.get("move_offset_xyz", [-0.015, 0.08, 0.10]),
            dtype=float
        ).reshape(-1)[:3]
        target_tip_pos = cup_center + move_offset

        print(f"   🔧 move_offset_xyz: {move_offset.round(4).tolist()}")
        print(f"   🎯 期望 tip / 壶嘴目标点: {target_tip_pos.round(4).tolist()}")

        try:
            current_pose_obj = self.arm.get_current_pose()
            current_pos = np.asarray([
                float(current_pose_obj.x),
                float(current_pose_obj.y),
                float(current_pose_obj.z)
            ], dtype=float)
            current_quat = np.asarray([
                float(current_pose_obj.qx),
                float(current_pose_obj.qy),
                float(current_pose_obj.qz),
                float(current_pose_obj.qw)
            ], dtype=float)
            current_quat = current_quat / max(np.linalg.norm(current_quat), 1e-9)
            current_rot = R.from_quat(current_quat)
            current_euler = current_rot.as_euler("xyz")

            print(
                f"   📍 当前末端 link 原始位姿: "
                f"pos=[{current_pos[0]:.4f}, {current_pos[1]:.4f}, {current_pos[2]:.4f}], "
                f"euler=[{current_euler[0]:.4f}, {current_euler[1]:.4f}, {current_euler[2]:.4f}]"
            )

            phonx_forward_distance = float(kwargs.get(
                "phonx_forward_distance",
                kwargs.get("pour_forward_distance", 0.10)
            ))
            phonx_down_distance = float(kwargs.get(
                "phonx_down_distance",
                kwargs.get("pour_down_distance", 0.025)
            ))
            phonx_forward_axis = str(kwargs.get(
                "phonx_forward_axis",
                kwargs.get("pour_forward_axis", "-y")
            )).lower()

            def _axis_vector(axis_name: str) -> np.ndarray:
                sign = 1.0
                name = axis_name.strip().lower()
                if name.startswith("-"):
                    sign = -1.0
                    name = name[1:]
                if name in ["x", "world_x", "base_x"]:
                    return sign * np.array([1.0, 0.0, 0.0], dtype=float)
                if name in ["y", "world_y", "base_y"]:
                    return sign * np.array([0.0, 1.0, 0.0], dtype=float)
                if name in ["z", "world_z", "base_z"]:
                    return sign * np.array([0.0, 0.0, 1.0], dtype=float)
                R_mat = current_rot.as_matrix()
                if name in ["local_x", "tool_x", "ee_x"]:
                    return sign * R_mat[:, 0]
                if name in ["local_y", "tool_y", "ee_y"]:
                    return sign * R_mat[:, 1]
                if name in ["local_z", "tool_z", "ee_z"]:
                    return sign * R_mat[:, 2]
                print(f"   ⚠️ phonx_forward_axis={axis_name} 无效，默认使用 -Y")
                return np.array([0.0, -1.0, 0.0], dtype=float)

            phonx_forward_vec = _axis_vector(phonx_forward_axis)
            phonx_forward_vec = phonx_forward_vec / max(np.linalg.norm(phonx_forward_vec), 1e-9)

            start_pos = current_pos + phonx_forward_vec * phonx_forward_distance
            start_pos[2] -= phonx_down_distance

            min_pour_z = kwargs.get("min_pour_z", kwargs.get("phonx_min_pour_z", None))
            if min_pour_z is not None:
                min_pour_z = float(min_pour_z)
                if start_pos[2] < min_pour_z:
                    print(f"   ⚠️ pour_new2 下移后 z={start_pos[2]:.4f} 低于 min_pour_z={min_pour_z:.4f}，已截断")
                    start_pos[2] = min_pour_z

            phonx_tilt_axis = str(kwargs.get(
                "phonx_tilt_axis",
                kwargs.get("pour_axis", "y")
            )).lower()
            phonx_tilt_angle_deg = float(kwargs.get(
                "phonx_tilt_angle_deg",
                kwargs.get("pour_angle_deg", -40.0)
            ))
            phonx_tilt_angle_rad = math.radians(phonx_tilt_angle_deg)

            axis_to_index = {"x": 0, "rx": 0, "y": 1, "ry": 1, "z": 2, "rz": 2}
            if phonx_tilt_axis not in axis_to_index:
                print(f"   ⚠️ phonx_tilt_axis={phonx_tilt_axis} 无效，默认改为 y")
                phonx_tilt_axis = "y"

            start_euler = current_euler.copy()
            start_euler[axis_to_index[phonx_tilt_axis]] += phonx_tilt_angle_rad
            start_quat = R.from_euler("xyz", start_euler).as_quat()
            start_quat = start_quat / max(np.linalg.norm(start_quat), 1e-9)

            print(f"   🔎 pour_new2 实际前移方向 phonx_forward_vec={phonx_forward_vec.round(4).tolist()}")
            print(
                f"   ➡️ pour_new2 前移: axis={phonx_forward_axis}, "
                f"distance={phonx_forward_distance:.3f}m | ⬇️ 下移: {phonx_down_distance:.3f}m"
            )
            print(
                f"   🔄 pour_new2 前倾轴={phonx_tilt_axis} | 前倾角={phonx_tilt_angle_deg:.1f}° | "
                f"start_euler={start_euler.round(4).tolist()}"
            )
            print(
                f"   🎯 pour_new2 DMP 起点: "
                f"pos=[{start_pos[0]:.4f}, {start_pos[1]:.4f}, {start_pos[2]:.4f}], "
                f"quat=[{start_quat[0]:.4f}, {start_quat[1]:.4f}, {start_quat[2]:.4f}, {start_quat[3]:.4f}]"
            )

        except Exception as e:
            print(f"   ❌ 获取当前机械臂位姿或生成下压前倾起点失败: {e}")
            import traceback
            traceback.print_exc()
            return False

        try:
            x_link, y_link, z_link = self._apply_gripper_offset(
                float(target_tip_pos[0]),
                float(target_tip_pos[1]),
                float(target_tip_pos[2]),
                float(start_euler[0]),
                float(start_euler[1]),
                float(start_euler[2])
            )
            end_pos = np.asarray([x_link, y_link, z_link], dtype=float)
            print(
                f"   🔧 末端 link DMP 参考终点(按前倾姿态补偿): "
                f"[{end_pos[0]:.4f}, {end_pos[1]:.4f}, {end_pos[2]:.4f}]"
            )
        except Exception as e:
            print(f"   ❌ pour_new2 末端补偿失败: {e}")
            return False

        target_euler = kwargs.get("target_euler", None)
        if target_euler is None:
            end_quat = start_quat.copy()
            print("   🔒 DMP 参考终点姿态为当前末端姿态")
        else:
            try:
                target_euler = np.asarray(target_euler, dtype=float).reshape(-1)[:3]
                end_quat = R.from_euler("xyz", target_euler).as_quat()
                end_quat = end_quat / max(np.linalg.norm(end_quat), 1e-9)
                print(f"   🎯 使用外部传入 target_euler 作为参考终点姿态: {target_euler.round(4).tolist()}")
            except Exception as e:
                print(f"   ❌ target_euler 解析失败: {e}")
                return False

        print("\n   🚀 正在使用 DMP 模型 phonx 生成最后动作轨迹...")
        try:
            traj_data = self.traj_api.infer(
                model_name="phonx",
                start_pos=start_pos.tolist(),
                start_quat_xyzw=start_quat.tolist(),
                end_pos=end_pos.tolist(),
                end_quat_xyzw=end_quat.tolist(),
                n_steps=int(kwargs.get("n_steps", 500))
            )
            print(f"   ✅ phonx DMP 轨迹生成成功，共 {len(traj_data['t'])} 个点")
        except Exception as e:
            err_msg = str(e)
            print(f"   ⚠️ 原 TrajectoryAPI 加载 phonx 失败: {e}")
            if ("dict" not in err_msg) or ("mean_trajectory" not in err_msg):
                print("   ❌ 不是模型 dict 格式问题，停止执行")
                return False

            print("   🔧 检测到 phonx.pkl 是 dict 模型包，改用 pour_new2 内部兼容加载")
            try:
                import pickle
                model_path = PROJECT_ROOT / "dmp" / "traj_models" / "phonx.pkl"
                if not model_path.exists():
                    print(f"   ❌ 找不到 phonx 模型文件: {model_path}")
                    return False
                with open(model_path, "rb") as f:
                    model_obj = pickle.load(f)
                if isinstance(model_obj, dict):
                    promp = model_obj.get("promp", None)
                    if promp is None:
                        promp = model_obj.get("model", None)
                    meta = model_obj.get("meta", {})
                    if promp is None:
                        print(f"   ❌ phonx.pkl 是 dict，但里面没有 promp/model 字段，keys={list(model_obj.keys())}")
                        return False
                    print(f"   ✅ 已从 dict 中取出 ProMP，meta keys={list(meta.keys())}")
                else:
                    promp = model_obj
                    meta = {}
                    print("   ✅ phonx.pkl 是原始 ProMP 对象")

                n_steps = int(kwargs.get("n_steps", 500))
                t_arr = np.linspace(0.0, 1.0, n_steps)
                Y = promp.mean_trajectory(t_arr)
                if isinstance(Y, tuple) or isinstance(Y, list):
                    Y = Y[0]
                Y = np.asarray(Y, dtype=float)
                if Y.ndim != 2:
                    print(f"   ❌ phonx mean_trajectory 输出维度异常: {Y.shape}")
                    return False
                if Y.shape[0] != n_steps and Y.shape[1] == n_steps:
                    Y = Y.T
                if Y.shape[0] != n_steps:
                    print(f"   ⚠️ phonx 输出点数 {Y.shape[0]} 与 n_steps={n_steps} 不一致，按实际点数继续")
                    t_arr = np.linspace(0.0, 1.0, Y.shape[0])
                if Y.shape[1] < 6:
                    print(f"   ❌ phonx 输出维度不足，期望至少 6 维 xyz+rotvec，实际 shape={Y.shape}")
                    return False

                demo_pos = Y[:, :3].copy()
                traj_pos = start_pos.reshape(1, 3) + (demo_pos - demo_pos[0].reshape(1, 3))
                print("   ✅ phonx 位置采用相对示教形状：start_pos + (demo_pos - demo_pos[0])")

                if Y.shape[1] == 6:
                    rotvec = Y[:, 3:6].copy()
                    if isinstance(meta, dict) and "q_ref_xyzw" in meta:
                        q_ref = np.asarray(meta["q_ref_xyzw"], dtype=float)
                        q_ref = q_ref / max(np.linalg.norm(q_ref), 1e-9)
                        R_ref_model = R.from_quat(q_ref)
                        demo_rot = R_ref_model * R.from_rotvec(rotvec)
                        print("   ✅ phonx 姿态格式: xyz + relative rotvec，并使用 meta['q_ref_xyzw'] 还原")
                    else:
                        demo_rot = R.from_quat(start_quat) * R.from_rotvec(rotvec)
                        print("   ⚠️ phonx 没有 q_ref_xyzw，rotvec 按当前 start_quat 的相对姿态处理")
                    demo_quat = demo_rot.as_quat()
                elif Y.shape[1] >= 7:
                    demo_quat = Y[:, 3:7].copy()
                    print("   ✅ phonx 姿态格式: xyz + quat_xyzw")
                else:
                    print(f"   ❌ 无法识别 phonx 姿态格式，Y.shape={Y.shape}")
                    return False

                demo_quat = demo_quat / np.maximum(np.linalg.norm(demo_quat, axis=1, keepdims=True), 1e-9)
                for i in range(1, len(demo_quat)):
                    if np.dot(demo_quat[i - 1], demo_quat[i]) < 0:
                        demo_quat[i] = -demo_quat[i]

                R_demo0 = R.from_quat(demo_quat[0])
                R_start = R.from_quat(start_quat)
                R_align = R_start * R_demo0.inv()
                R_demo_seq = R.from_quat(demo_quat)
                R_aligned_seq = R_align * R_demo_seq
                traj_quat = R_aligned_seq.as_quat()
                traj_quat = traj_quat / np.maximum(np.linalg.norm(traj_quat, axis=1, keepdims=True), 1e-9)
                for i in range(1, len(traj_quat)):
                    if np.dot(traj_quat[i - 1], traj_quat[i]) < 0:
                        traj_quat[i] = -traj_quat[i]
                traj_quat[0] = start_quat
                print("   ✅ phonx 姿态采用 learned 姿态变化，仅对齐起点，不强制终点")

                traj_data = {
                    "t": t_arr,
                    "pos": traj_pos,
                    "quat_xyzw": traj_quat
                }
                print(f"   ✅ phonx dict 模型兼容生成成功，共 {len(t_arr)} 个点")
            except Exception as e2:
                print(f"   ❌ phonx dict 模型兼容生成失败: {e2}")
                import traceback
                traceback.print_exc()
                return False

        try:
            traj_pos = np.asarray(traj_data["pos"], dtype=float)
            traj_quat_raw = np.asarray(traj_data["quat_xyzw"], dtype=float)
            if traj_pos.ndim != 2 or traj_pos.shape[1] != 3:
                print(f"   ❌ phonx DMP pos 维度异常: {traj_pos.shape}")
                return False
            if traj_quat_raw.ndim != 2 or traj_quat_raw.shape[1] != 4:
                print(f"   ❌ phonx DMP quat_xyzw 维度异常: {traj_quat_raw.shape}")
                return False
            if len(traj_pos) != len(traj_quat_raw):
                print(f"   ❌ phonx DMP pos 和 quat 点数不一致")
                return False

            n_traj = len(traj_pos)
            traj_pos[0] = start_pos

            force_end_pos = bool(kwargs.get("phonx_force_end_pos", False))
            if force_end_pos:
                blend_points = int(kwargs.get("phonx_end_blend_points", 60))
                blend_points = max(5, min(blend_points, n_traj))
                old_end = traj_pos[-1].copy()
                drift = end_pos - old_end
                alpha = np.linspace(0.0, 1.0, blend_points).reshape(-1, 1)
                alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                traj_pos[-blend_points:] = traj_pos[-blend_points:] + alpha * drift
                traj_pos[-1] = end_pos
                print(f"   🔧 phonx_force_end_pos=True：已平滑融合到 end_pos")
            else:
                print(f"   ✅ phonx_force_end_pos=False：不强制末端位置")

            traj_quat_raw = traj_quat_raw / np.maximum(np.linalg.norm(traj_quat_raw, axis=1, keepdims=True), 1e-9)
            for i in range(1, n_traj):
                if np.dot(traj_quat_raw[i - 1], traj_quat_raw[i]) < 0:
                    traj_quat_raw[i] = -traj_quat_raw[i]
            traj_quat_raw[0] = start_quat

            force_end_quat = bool(kwargs.get("phonx_force_end_quat", False))
            if force_end_quat:
                traj_quat_raw[-1] = end_quat
                print("   🔧 phonx_force_end_quat=True：原始姿态末帧设为 end_quat")
            else:
                print("   ✅ phonx_force_end_quat=False：不强制末端姿态")

            for i in range(1, n_traj):
                if np.dot(traj_quat_raw[i - 1], traj_quat_raw[i]) < 0:
                    traj_quat_raw[i] = -traj_quat_raw[i]

            smooth_passes = int(kwargs.get("phonx_quat_smooth_passes", 2))
            smooth_kernel = np.array([1, 2, 3, 2, 1], dtype=float)
            smooth_kernel = smooth_kernel / smooth_kernel.sum()

            R_seq = R.from_quat(traj_quat_raw)
            R_ref = R.from_quat(start_quat)
            R_rel = R_ref.inv() * R_seq
            rotvec = R_rel.as_rotvec()
            rotvec_smooth = rotvec.copy()

            if smooth_passes > 0 and n_traj >= 7:
                for _ in range(smooth_passes):
                    for dim in range(3):
                        padded = np.pad(rotvec_smooth[:, dim], (2, 2), mode="edge")
                        rotvec_smooth[:, dim] = np.convolve(padded, smooth_kernel, mode="valid")
                rotvec_smooth[0] = np.zeros(3, dtype=float)
                if force_end_quat:
                    rotvec_smooth[-1] = (R_ref.inv() * R.from_quat(end_quat)).as_rotvec()
                    print("   🔧 phonx_force_end_quat=True：平滑后末端姿态约束到 end_quat")
                else:
                    print("   ✅ 平滑姿态时不强制末端姿态")
                print(f"   ✅ 已在李代数空间平滑 learned 姿态，passes={smooth_passes}")
            else:
                print("   ℹ️ 未启用姿态平滑，直接使用 learned 姿态")

            traj_quat_smooth = (R_ref * R.from_rotvec(rotvec_smooth)).as_quat()
            traj_quat_smooth = traj_quat_smooth / np.maximum(np.linalg.norm(traj_quat_smooth, axis=1, keepdims=True), 1e-9)
            for i in range(1, n_traj):
                if np.dot(traj_quat_smooth[i - 1], traj_quat_smooth[i]) < 0:
                    traj_quat_smooth[i] = -traj_quat_smooth[i]
            traj_quat_smooth[0] = start_quat
            if force_end_quat:
                traj_quat_smooth[-1] = end_quat

            max_angle_deg_per_step = float(kwargs.get("phonx_max_angle_deg_per_step", 1.5))
            max_angle_rad = math.radians(max_angle_deg_per_step)
            traj_quat_fixed = traj_quat_smooth.copy()
            limited_count = 0
            for i in range(1, n_traj):
                q_prev = traj_quat_fixed[i - 1]
                q_des = traj_quat_fixed[i]
                R_prev = R.from_quat(q_prev)
                R_des = R.from_quat(q_des)
                R_delta = R_prev.inv() * R_des
                delta_rotvec = R_delta.as_rotvec()
                delta_angle = float(np.linalg.norm(delta_rotvec))
                if delta_angle > max_angle_rad:
                    axis = delta_rotvec / max(delta_angle, 1e-9)
                    R_limited = R_prev * R.from_rotvec(axis * max_angle_rad)
                    traj_quat_fixed[i] = R_limited.as_quat()
                    limited_count += 1

            traj_quat_fixed = traj_quat_fixed / np.maximum(np.linalg.norm(traj_quat_fixed, axis=1, keepdims=True), 1e-9)
            for i in range(1, n_traj):
                if np.dot(traj_quat_fixed[i - 1], traj_quat_fixed[i]) < 0:
                    traj_quat_fixed[i] = -traj_quat_fixed[i]
            traj_quat_fixed[0] = start_quat
            if force_end_quat:
                traj_quat_fixed[-1] = end_quat
                print("   🔧 phonx_force_end_quat=True：最终执行姿态末帧已设为 end_quat")
            else:
                print("   ✅ 最终执行姿态不强制末帧")

            traj_quat = traj_quat_fixed

            step_dist = np.linalg.norm(np.diff(traj_pos, axis=0), axis=1)
            max_step = float(kwargs.get("phonx_max_step", 0.015))
            print(f"   🔍 phonx DMP 单步最大位移: {np.max(step_dist):.6f} m")
            if np.max(step_dist) > max_step:
                print(f"   ❌ phonx 位置轨迹存在跳变，禁止真机执行！")
                return False

            def _quat_step_angles_deg(quats):
                angles = []
                for j in range(1, len(quats)):
                    q0 = quats[j - 1]
                    q1 = quats[j]
                    if np.dot(q0, q1) < 0:
                        q1 = -q1
                    R0 = R.from_quat(q0)
                    R1 = R.from_quat(q1)
                    angle = np.linalg.norm((R0.inv() * R1).as_rotvec())
                    angles.append(math.degrees(angle))
                return np.asarray(angles, dtype=float)

            fixed_step_angles = _quat_step_angles_deg(traj_quat)
            print(f"   🔍 限幅后姿态单步最大角度: {np.max(fixed_step_angles):.3f}°")
            print(f"   🔧 姿态限幅触发次数: {limited_count}/{n_traj - 1}")
            print("   ✅ 真机执行将使用 learned 姿态的平滑限幅版本")

        except Exception as e:
            print(f"   ❌ phonx DMP 姿态平滑/限幅检查失败: {e}")
            import traceback
            traceback.print_exc()
            return False

        print("\n   📉 正在执行 pour_new2(teacup): 前移 + 下移 + 前倾 -> phonx DMP...")
        try:
            approach_speed = float(kwargs.get("phonx_approach_speed", kwargs.get("tilt_speed", 20)))
            return_speed = float(kwargs.get("phonx_return_speed", kwargs.get("return_speed", 20.0)))
            tilt_timeout = float(kwargs.get("phonx_tilt_timeout", kwargs.get("tilt_timeout", 20.0)))

            print("\n   📉 [pour_new2 1/3] 前移 + 下移 + 前倾，进入 phonx DMP 起点")
            success = self.arm.movel(
                float(start_pos[0]), float(start_pos[1]), float(start_pos[2]),
                float(start_quat[0]), float(start_quat[1]), float(start_quat[2]), float(start_quat[3]),
                speed=approach_speed,
                timeout=tilt_timeout
            )
            if not success:
                print("   ❌ pour_new2 前移/下移/前倾失败或超时")
                return False

            print("\n   🔁 [pour_new2 2/3] 从下压前倾位姿开始执行 phonx DMP 轨迹")
            poses = np.hstack([traj_pos, traj_quat]).tolist()
            success = self.arm.movep_canfd_custom(
                poses=poses,
                dt=float(kwargs.get("dt", 0.04)),
                follow=True,
                trajectory_mode=int(kwargs.get("trajectory_mode", 0)),
                radio=int(kwargs.get("radio", 50)),
                warmup_time=float(kwargs.get("warmup_time", 1.0)),
                timeout=int(kwargs.get("timeout", 1000))
            )
            if not success:
                print("   ❌ pour_new2 phonx DMP 轨迹执行失败")
                return False

            print("\n   ✅ phonx DMP 轨迹执行完成")
            phonx_return_after = bool(kwargs.get("phonx_return_after", True))
            if phonx_return_after:
                print("\n   📉 [pour_new2 3/3] 回正 + 后退 + 上移回到下压前倾前位姿")
                success = self.arm.movel(
                    float(current_pos[0]), float(current_pos[1]), float(current_pos[2]),
                    float(current_quat[0]), float(current_quat[1]), float(current_quat[2]), float(current_quat[3]),
                    speed=return_speed,
                    timeout=tilt_timeout
                )
                if not success:
                    print("   ❌ pour_new2 回正回原位失败或超时")
                    return False
            else:
                print("\n   ℹ️ [pour_new2 3/3] phonx_return_after=False，不执行回正回原位")

        except Exception as e:
            print(f"   ❌ pour_new2 下压前倾 + phonx DMP 执行异常: {e}")
            import traceback
            traceback.print_exc()
            return False

        print("   ✅ pour_new2(teacup) 下压前倾 + phonx DMP 最后动作完成")
        time.sleep(0.3)
        return True