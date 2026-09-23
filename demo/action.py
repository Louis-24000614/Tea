#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
action.py (真机安全调优版 - 定向抓取 + 可视化确认)
"""
from pathlib import Path
import sys
import re
import time
import math
import numpy as np
from typing import Dict, List, Optional
from scipy.spatial.transform import Rotation as R

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dmp.api import TrajectoryAPI
class ActionExecutor:
    def __init__(self, arm_api, gripper_controller, processor_3d=None, anygrasp_cfg=None, gripper_length_offset=0.0):
        self.arm = arm_api
        self.gripper = gripper_controller
        self.processor_3d = processor_3d
        self.anygrasp_cfg = anygrasp_cfg or {}
        self.gripper_length_offset = gripper_length_offset # 🌟 新增：夹爪长度补偿 (单位：米)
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
        move_arm_to(teapot1)

        2. 双参数倒水动作：
        pour(teacup1, 1.0)

        pour 的第二个参数是倒水系数，用来缩放 DMP 执行时间。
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
            if name in ['pour', 'pour_new', 'pour_new2']:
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
        # 对你现在 rx=3.14, ry=0, rz=1.57 这种从上往下抓的姿态，
        # 通常 local +Z 会被旋转到世界 -Z，也就是朝向物体。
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
            try:
                input("⚠️ 手放急停按钮上！按 [Enter] 继续执行，或按 [Ctrl+C] 终止程序...")
            except KeyboardInterrupt:
                print("\n🛑 用户触发急停，终止动作序列！")
                break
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
            print(f"   ❌ 机械臂运动异常: {e}")
            return False

    # ================= 动作实现区 =================
    def _move_arm_to(self, obj_name, position, **kwargs) -> bool:
        """
        move_arm_to 实现逻辑：

        - xyz：全部使用主程序传进来的 position，也就是 exec_context[obj_id]["center_3d"]
        - 姿态：完全使用当前 arm.get_current_pose() 的姿态，不重新指定姿态
        - 补偿：arm.get_current_pose() 获取的是末端 link 位姿，不是夹爪尖端位置，
                所以目标 xyz 需要通过 gripper_length_offset 转成末端 link 目标点
        - teapot1：使用 DMP 模型 movecup.pkl
        - 其他物体：直接 movel 到补偿后的末端 link 目标点
        - 可视化：保存 DMP 轨迹图和 npz 调试数据
        """

        # ============================================================
        # 0. 检查主程序传入的 xyz
        # ============================================================
        if position is None:
            print(f"   ⚠️ move_arm_to({obj_name}) 缺少主程序传入的 position / center_3d")
            return False

        try:
            # 这个就是主程序传进来的 xyz，不再写死任何目标点
            target_tip_pos = np.asarray(position, dtype=float).reshape(-1)[:3]
            x_tip, y_tip, z_tip = target_tip_pos.tolist()
        except Exception as e:
            print(f"   ❌ move_arm_to({obj_name}) 解析 position 失败: {e}")
            return False

        print(
            f"\n   🦾 move_arm_to({obj_name}) 使用主程序传入 xyz: "
            f"tip/target=[{x_tip:.4f}, {y_tip:.4f}, {z_tip:.4f}]"
        )

        # ============================================================
        # 1. 获取当前末端 link 位姿
        # ============================================================
        try:
            current_pose_obj = self.arm.get_current_pose()

            # 注意：这里是末端 link 当前位姿，不是夹爪尖端
            start_pos = [
                float(current_pose_obj.x),
                float(current_pose_obj.y),
                float(current_pose_obj.z)
            ]

            start_quat = [
                float(current_pose_obj.qx),
                float(current_pose_obj.qy),
                float(current_pose_obj.qz),
                float(current_pose_obj.qw)
            ]

            # 归一化四元数，防止数值误差
            q_norm = max(np.linalg.norm(start_quat), 1e-9)
            start_quat = (np.asarray(start_quat, dtype=float) / q_norm).tolist()

            # 姿态就是当前姿态，不再额外指定
            end_quat = start_quat.copy()

            # 仅用于 _apply_gripper_offset 计算方向
            current_euler = R.from_quat(start_quat).as_euler("xyz").tolist()

            print(
                f"   📍 当前末端 link 位姿: "
                f"pos=[{start_pos[0]:.4f}, {start_pos[1]:.4f}, {start_pos[2]:.4f}], "
                f"quat=[{start_quat[0]:.4f}, {start_quat[1]:.4f}, {start_quat[2]:.4f}, {start_quat[3]:.4f}]"
            )
            print(
                f"   🔒 move_arm_to 姿态保持当前姿态: "
                f"euler=[{current_euler[0]:.4f}, {current_euler[1]:.4f}, {current_euler[2]:.4f}]"
            )

        except Exception as e:
            print(f"   ❌ 获取当前末端 link 位姿失败: {e}")
            return False

        # ============================================================
        # 2. 夹爪长度补偿：目标 tip xyz -> 末端 link 目标 xyz
        # ============================================================
        try:
            # _apply_gripper_offset 内部用当前姿态计算工具方向：
            # link_target = target_tip - tool_dir_world * gripper_length_offset
            #
            # 这里传入 current_euler，本质上是用“当前末端姿态”做补偿。
            x_link, y_link, z_link = self._apply_gripper_offset(
                x_tip, y_tip, z_tip,
                current_euler[0],
                current_euler[1],
                current_euler[2]
            )

            end_pos = [
                float(x_link),
                float(y_link+0.04),
                float(z_link+0.1)
            ]

            print(
                f"   🔧 夹爪长度补偿后末端 link 目标点: "
                f"[{end_pos[0]:.4f}, {end_pos[1]:.4f}, {end_pos[2]:.4f}]"
            )

        except Exception as e:
            print(f"   ❌ move_arm_to({obj_name}) 夹爪长度补偿失败: {e}")
            return False

        # ============================================================
        # 3. teapot1：特殊动作，使用 DMP 模型 movecup.pkl
        # ============================================================
        if obj_name == "teacup1":
            print("\n   🍵 teacup1 特殊移动：使用 DMP 模型 movecup.pkl")
            print("   ✅ DMP 起点：当前末端 link 位姿")
            print("   ✅ DMP 终点：主程序传入 xyz 经夹爪补偿后的末端 link 目标点")
            print("   ✅ DMP 姿态：当前姿态，起点终点四元数保持一致")

            # --------------------------------------------------------
            # 3.1 DMP 生成轨迹
            # --------------------------------------------------------
            try:
                traj_data = self.traj_api.infer(
                    model_name="movecup",
                    start_pos=start_pos,
                    start_quat_xyzw=start_quat,
                    end_pos=end_pos,
                    end_quat_xyzw=end_quat,
                    n_steps=300
                )

                print(f"   ✅ movecup.pkl DMP 轨迹生成成功，共 {len(traj_data['t'])} 个点")

            except Exception as e:
                print(f"   ❌ movecup.pkl DMP 轨迹规划失败: {e}")
                return False

            # --------------------------------------------------------
            # 3.2 检查轨迹数据
            # --------------------------------------------------------
            try:
                traj_pos = np.asarray(traj_data["pos"], dtype=float)
                traj_quat = np.asarray(traj_data["quat_xyzw"], dtype=float)

                if traj_pos.ndim != 2 or traj_pos.shape[1] != 3:
                    print(f"   ❌ DMP pos 维度异常: {traj_pos.shape}")
                    return False

                if traj_quat.ndim != 2 or traj_quat.shape[1] != 4:
                    print(f"   ❌ DMP quat_xyzw 维度异常: {traj_quat.shape}")
                    return False

                if len(traj_pos) != len(traj_quat):
                    print(
                        f"   ❌ DMP pos 和 quat 点数不一致: "
                        f"{len(traj_pos)} vs {len(traj_quat)}"
                    )
                    return False

                # 四元数归一化，避免底层控制异常
                quat_norm = np.linalg.norm(traj_quat, axis=1, keepdims=True)
                quat_norm = np.maximum(quat_norm, 1e-9)
                traj_quat = traj_quat / quat_norm

            except Exception as e:
                print(f"   ❌ DMP 轨迹数据检查失败: {e}")
                return False

            # --------------------------------------------------------
            # 3.3 保存可视化调试图和轨迹数据
            # --------------------------------------------------------
            try:
                import matplotlib.pyplot as plt

                print("\n   🖼️ 正在可视化 move_arm_to(teapot1) 的 DMP 轨迹... (关闭窗口以继续)")

                fig = plt.figure(figsize=(10, 8))
                ax = fig.add_subplot(111, projection="3d")

                # DMP 轨迹：末端 link 的运动轨迹
                ax.plot(
                    traj_pos[:, 0],
                    traj_pos[:, 1],
                    traj_pos[:, 2],
                    "b-",
                    linewidth=2,
                    label="DMP trajectory of end link"
                )

                # 起点：当前末端 link
                ax.scatter(
                    start_pos[0], start_pos[1], start_pos[2],
                    c="green",
                    s=100,
                    marker="o",
                    edgecolors="k",
                    label="Start: current end link",
                    depthshade=False
                )

                # 终点：补偿后的末端 link 目标点
                ax.scatter(
                    end_pos[0], end_pos[1], end_pos[2],
                    c="red",
                    s=150,
                    marker="*",
                    edgecolors="k",
                    label="End: compensated end link target",
                    depthshade=False
                )

                # 主程序传入的原始 xyz
                ax.scatter(
                    x_tip, y_tip, z_tip,
                    c="orange",
                    s=120,
                    marker="D",
                    edgecolors="k",
                    label="Input xyz from main program",
                    depthshade=False
                )

                # 补偿线：末端 link 目标点 -> 主程序传入 xyz
                ax.plot(
                    [end_pos[0], x_tip],
                    [end_pos[1], y_tip],
                    [end_pos[2], z_tip],
                    "k--",
                    linewidth=2,
                    label=f"gripper offset = {self.gripper_length_offset:.3f} m"
                )

                ax.set_xlabel("X (m)")
                ax.set_ylabel("Y (m)")
                ax.set_zlabel("Z (m)")
                ax.set_title("move_arm_to(teapot1) DMP trajectory - movecup.pkl")
                ax.legend()

                plt.show()

            except Exception as e:
                print(f"   ⚠️ DMP 可视化失败: {e}")
            # --------------------------------------------------------
            # 3.4 执行前人工确认
            # --------------------------------------------------------
            print("\n   ⏸️ === move_arm_to(teapot1) 执行前确认 ===")
            print("   1. 请检查保存的 DMP 轨迹图是否平滑。")
            print("   2. 请确认橙色点是主程序传入 xyz。")
            print("   3. 请确认红色点是补偿后的末端 link 目标点。")
            print("   4. 手放急停按钮上。")

            try:
                input("   确认无误后按 Enter 执行 DMP；按 Ctrl+C 终止...")
            except KeyboardInterrupt:
                print("\n   🛑 用户终止 move_arm_to(teapot1)")
                return False

            # --------------------------------------------------------
            # 3.5 CANFD 执行 DMP 轨迹
            # --------------------------------------------------------
            print("\n   📉 正在执行 move_arm_to(teapot1) DMP 轨迹...")
            print("   ⚠️ 手请放在急停按钮上！")

            try:
                poses = np.hstack([traj_pos, traj_quat]).tolist()

                success = self.arm.movep_canfd_custom(
                    poses=poses,
                    dt=float(kwargs.get("dt", 0.04)),
                    follow=True,
                    trajectory_mode=0,
                    radio=50,
                    warmup_time=float(kwargs.get("warmup_time", 1.0)),
                    timeout=int(kwargs.get("timeout", 1000))
                )

                if not success:
                    print("   ❌ move_arm_to(teapot1) DMP 轨迹执行失败")
                    return False

            except Exception as e:
                print(f"   ❌ move_arm_to(teapot1) DMP 轨迹执行异常: {e}")
                return False

            print("   ✅ move_arm_to(teapot1) DMP 执行完成")
            time.sleep(0.5)
            return True

        # ============================================================
        # 4. 其他物体：不用 DMP，直接用当前姿态 movel 到补偿后的 link 目标点
        # ============================================================
        print(f"\n   🦾 move_arm_to({obj_name}) 非 teapot1：直接 movel")
        print("   ✅ xyz 使用主程序传入位置")
        print("   ✅ 姿态保持当前四元数")
        print("   ✅ 目标点已做夹爪长度补偿")

        try:
            success = self.arm.movel(
                end_pos[0], end_pos[1], end_pos[2],
                end_quat[0], end_quat[1], end_quat[2], end_quat[3],
                speed=float(kwargs.get("speed", 5)),
                timeout=float(kwargs.get("timeout", 30.0))
            )

            if not success:
                print(f"   ❌ move_arm_to({obj_name}) movel 失败或超时")
                return False

            print(f"   ✅ move_arm_to({obj_name}) movel 完成")
            time.sleep(0.5)
            return True

        except Exception as e:
            print(f"   ❌ move_arm_to({obj_name}) movel 异常: {e}")
            return False
        
    def _move_arm_above(self, obj_name: str, position: np.ndarray, **_) -> bool:
        print("   ⚠️ 倾倒动作待真机适配"); return True

    def _grasp(self, obj_name: str, 
               position=None,  
               pts_cam: Optional[np.ndarray] = None, 
               colors_cam: Optional[np.ndarray] = None,
               T_cam2world: Optional[np.ndarray] = None,
               pts_world: Optional[np.ndarray] = None,
               anygrasp_cfg: Dict = None) -> bool:
        """ 🌟 演示版：AnyGrasp 定位置 + 固定姿态 + DMP 轨迹规划抓取 """
        try:
            success, msg = self.gripper.open( speed=0.5)
            print(f"   ✅ 夹爪开启: {msg}")
        except Exception as e:
            print(f"   ❌ 夹爪失败: {e}")
        # 0. 参数检查
        if pts_cam is None or T_cam2world is None:
            print(f"   ⚠️ {obj_name} 缺少必要参数"); return False
        
        #        # 1.  AnyGrasp 推理：获取抓取位置
        # print(f"    grasp: 启动 AnyGrasp 推理 (仅获取位置) | 目标: {obj_name}")
        # inference_result = run_anygrasp_inference(
        #     pts_cam=pts_cam, colors_cam=colors_cam, T_cam2world=T_cam2world,
        #     anygrasp_cfg=anygrasp_cfg,
        #     target_approach_dir=np.array([0.0, 0.0, -1.0]), 
        #     lims_cam=[-0.4, 0.6, -0.6, 0.4, 0.0, 1.0],
        #     collision_detection=True
        # )
        
        # if not inference_result['success']:
        #     print(f"   ⚠️ 推理失败: {inference_result['error']}"); return False
        
        # # 🌟 区分“指尖位置”和“法兰位置”
        # x_tip, y_tip, z_tip = inference_result['target_pose'][:3]
        # grasp_tip_pos = [x_tip, y_tip, z_tip]
        # print(f"    ✅ AnyGrasp 推荐指尖位置 (应在物体上): {grasp_tip_pos}")
        # 0. 参数检查：暂时不使用 AnyGrasp，只使用点云中心
        if position is None and pts_world is None:
            print(f"   ⚠️ {obj_name} 缺少 position 或 pts_world，无法计算点云中心")
            return False

        # 1. 暂时关闭 AnyGrasp / GraspNet，直接使用点云中心作为抓取目标点
        print(f"    grasp: 暂时跳过 AnyGrasp，直接使用点云中心作为抓取位置 | 目标: {obj_name}")

        try:
            if position is not None:
                # 优先使用上层已经算好的 center_3d
                center = np.asarray(position, dtype=float).reshape(-1)[:3]
                print(f"    ✅ 使用 context 中的 center_3d 作为点云中心: {center.tolist()}")

            else:
                # 如果没有 center_3d，就从世界坐标点云 pts_world 里重新计算中心
                pts_world_np = np.asarray(pts_world, dtype=float)

                if pts_world_np.ndim != 2 or pts_world_np.shape[1] < 3 or len(pts_world_np) == 0:
                    print(f"   ⚠️ {obj_name} 的 pts_world 数据无效，无法计算中心")
                    return False

                # 推荐用 bbox 中心，比普通 mean 更不容易被点云密度偏差影响
                xyz_min = np.min(pts_world_np[:, :3], axis=0)
                xyz_max = np.max(pts_world_np[:, :3], axis=0)
                center = (xyz_min + xyz_max) / 2.0

                print(f"    ✅ 根据 pts_world 包围盒计算点云中心: {center.tolist()}")

            # 暂时把点云中心当作“希望夹爪 tip 到达的位置”
            x_tip, y_tip, z_tip = center.tolist()
            grasp_tip_pos = [x_tip, y_tip, z_tip]

            print(f"    🎯 当前抓取目标点 tip = 点云中心: {grasp_tip_pos}")

        except Exception as e:
            print(f"   ❌ 点云中心计算失败: {e}")
            return False
        # 2. 🎯 固定抓取姿态
        rx_final = 3.14
        ry_final = 0.3  
        rz_final = 1.57  
        print(f"    🎯 使用固定姿态: rx={rx_final:.2f}, ry={ry_final:.2f}, rz={rz_final:.2f}")

        # 3. 应用夹爪长度补偿 (计算法兰位置)
        x_flange, y_flange, z_flange = self._apply_gripper_offset(x_tip, y_tip, z_tip, rx_final, ry_final, rz_final)
        grasp_flange_pos = [x_flange-0.04, y_flange+0.02, z_flange-0.02]
        if self.gripper_length_offset > 0:
            print(f"    🔧 应用夹爪长度补偿 ({self.gripper_length_offset}m) -> 法兰目标位置 (DMP终点): {grasp_flange_pos}")
    
        # 4. 接入 DMP/ProMP 轨迹规划
        print(f"\n   🚀 [阶段 1/4] 正在使用 DMP 规划抓取轨迹...")
        
        # 获取当前机械臂位姿 (Start Pose)
        try:
            current_pose_obj = self.arm.get_current_pose()
            start_pos = [current_pose_obj.x, current_pose_obj.y, current_pose_obj.z]
            start_quat = [current_pose_obj.qx, current_pose_obj.qy, current_pose_obj.qz, current_pose_obj.qw]
        except Exception as e:
            print(f"   ❌ 获取当前位姿失败: {e}"); return False
            
        # 🌟 目标位姿 (End Pose) - 注意：DMP 规划的目标是【法兰位置】！
        end_pos = grasp_flange_pos 
        end_quat = R.from_euler('xyz', [rx_final, ry_final, rz_final]).as_quat().tolist()
        
        # 调用 API 生成轨迹
        try:
            traj_data = self.traj_api.infer(
                model_name="grasp",
                start_pos=start_pos, start_quat_xyzw=start_quat,
                end_pos=end_pos, end_quat_xyzw=end_quat,
                n_steps=500 
            )
            print(f"    ✅ 轨迹生成成功！共 {len(traj_data['t'])} 个点。")
        except Exception as e:
            print(f"   ❌ 轨迹规划失败: {e}"); return False

        # 🌟 4.5 可视化规划出的 DMP 轨迹 (包含夹爪补偿示意)
        print(f"\n   🖼️ [阶段 2/4] 正在可视化 DMP 规划轨迹... (关闭窗口以继续)")
        try:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            # 绘制 DMP 轨迹 (蓝色实线，这是法兰的运动轨迹)
            ax.plot(traj_data['pos'][:, 0], traj_data['pos'][:, 1], traj_data['pos'][:, 2], 
                    'b-', linewidth=2, label='DMP Trajectory (Flange)')
            
            # 🌟 标记三个关键点
            ax.scatter(*start_pos, c='green', s=100, marker='o', edgecolors='k', label='Start (Current Flange)', depthshade=False)
            ax.scatter(*grasp_tip_pos, c='orange', s=150, marker='D', edgecolors='k', label='Target Tip (On Object)', depthshade=False)
            ax.scatter(*grasp_flange_pos, c='red', s=150, marker='*', edgecolors='k', label='Target Flange (DMP End)', depthshade=False)
            
            # 🌟 画出夹爪的示意线 (从法兰到指尖，黑色虚线)
            ax.plot([grasp_flange_pos[0], grasp_tip_pos[0]], 
                    [grasp_flange_pos[1], grasp_tip_pos[1]], 
                    [grasp_flange_pos[2], grasp_tip_pos[2]], 'k--', linewidth=3, label=f'Gripper Offset ({self.gripper_length_offset}m)')
            
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_title('DMP Trajectory with Gripper Offset (Close window to continue)')
            ax.legend()
            plt.show() 
        except Exception as e:
            print(f"   ⚠️ 可视化失败: {e}")
        # 5. ⏸️ 人工确认
        print("\n   ⏸️ === 暂停：请观察机械臂姿态 ===")
        print("   1. 确认 3D 轨迹曲线平滑且无干涉。")
        print("   2. 按 [Enter] 开始执行 DMP 轨迹；按 [Ctrl+C] 终止！")
        
        try:
            input("    确认无误后，按 Enter 继续...")
        except KeyboardInterrupt:
            print("\n   🛑 用户终止！")
            return False

        # 6. 📉 执行 DMP/ProMP 轨迹：CANFD 连续透传版
        print(f"\n   📉 [阶段 3/4] 正在执行 DMP 抓取轨迹 (CANFD 高跟随)...")
        print("   ⚠️ 手请放在急停按钮上！")

        try:
            # 拼成 [[x, y, z, qx, qy, qz, qw], ...]
            poses = np.hstack([
                traj_data["pos"],
                traj_data["quat_xyzw"]
            ]).tolist()

            # 第一版先保守：50Hz，曲线拟合，平滑系数 30
            # 如果动作太慢，可以改 dt=0.01；如果太抖，radio 提高到 50~80
            success = self.arm.movep_canfd_custom(
                poses=poses,
                dt=0.02,
                follow=True,
                trajectory_mode=0,   # 先用完全透传测试，确认是否还会“卡一会儿才动”
                radio=50,
                warmup_time=1.0,     # 新增：先原地发送 1 秒当前位姿
                timeout=1000
            )

            if not success:
                print("   ❌ CANFD 轨迹执行失败！")
                return False

        except Exception as e:
            print(f"   ❌ CANFD 轨迹执行异常: {e}")
            return False

        print("   ✅ DMP 轨迹 CANFD 连续执行完毕！")
        time.sleep(0.5) 
        
        # 7. ✊ 闭合夹爪
        print(f"\n   ✊ [阶段 4/4] 闭合夹爪")
        try:
            success, msg = self.gripper.close(force=0.5, speed=0.5)
            print(f"   ✅ 夹爪闭合: {msg}")
        except Exception as e:
            print(f"   ❌ 夹爪失败: {e}")
            
        print(f"\n    抓取 {obj_name} 完成！")
        return True

    def _pour(self, obj_name: str, position=None, pour_coef: float = 1.0, **kwargs) -> bool:
        """
        倒水动作 pour(obj_name, pour_coef)

        参数：
        - obj_name：目标杯子，例如 teacup1
        - pour_coef：倒水系数，用来缩放 DMP 执行时间

        核心逻辑：
        - 使用当前机械臂末端 link 位姿作为 DMP 起点
        - 倒水 DMP 模型名称：pour
        - 空间轨迹不根据系数放大缩小
        - 只通过 dt = base_dt * pour_coef 改变执行时间
        - 系数越大，动作越慢，倾倒持续时间越长，倒水更多
        """

        print(f"\n   🍵 开始执行倒水动作: pour({obj_name}, {pour_coef})")
        print("   📌 DMP 模型名称: pour")
        print("   📌 倒水系数只用于缩放 DMP 执行时间，不改变轨迹空间形状")

        # ============================================================
        # 0. 倒水系数安全处理
        # ============================================================
        try:
            pour_coef = float(pour_coef)
        except Exception:
            print(f"   ⚠️ 倒水系数无法转成 float，当前值={pour_coef}，默认改为 1.0")
            pour_coef = 1.0

        # 防止太快导致机械臂猛动，也防止太慢导致倒水时间过长
        min_coef = float(kwargs.get("min_pour_coef", 0.3))
        max_coef = float(kwargs.get("max_pour_coef", 3.0))

        raw_coef = pour_coef
        pour_coef = max(min_coef, min(max_coef, pour_coef))

        if abs(raw_coef - pour_coef) > 1e-9:
            print(
                f"   ⚠️ 倒水系数超出安全范围，已限制: "
                f"{raw_coef:.3f} -> {pour_coef:.3f}"
            )

        # 基础 dt。最终执行时间 = 轨迹点数 * base_dt * pour_coef
        base_dt = float(kwargs.get("base_dt", 0.04))
        exec_dt = base_dt * pour_coef

        print(f"   ⏱️ 基础 dt: {base_dt:.4f}s")
        print(f"   ⏱️ 倒水系数: {pour_coef:.3f}")
        print(f"   ⏱️ 实际执行 dt: {exec_dt:.4f}s")

        # ============================================================
        # 1. 获取当前末端 link 位姿
        # ============================================================
        try:
            current_pose_obj = self.arm.get_current_pose()

            start_pos = [
                float(current_pose_obj.x),
                float(current_pose_obj.y),
                float(current_pose_obj.z)
            ]

            start_quat = np.asarray([
                float(current_pose_obj.qx),
                float(current_pose_obj.qy),
                float(current_pose_obj.qz),
                float(current_pose_obj.qw)
            ], dtype=float)

            # 四元数归一化
            start_quat = start_quat / max(np.linalg.norm(start_quat), 1e-9)
            start_quat = start_quat.tolist()

            print(
                f"   📍 当前末端 link 位姿: "
                f"pos=[{start_pos[0]:.4f}, {start_pos[1]:.4f}, {start_pos[2]:.4f}], "
                f"quat=[{start_quat[0]:.4f}, {start_quat[1]:.4f}, {start_quat[2]:.4f}, {start_quat[3]:.4f}]"
            )

        except Exception as e:
            print(f"   ❌ 获取当前机械臂位姿失败: {e}")
            return False

        # ============================================================
        # 2. 倒水 DMP 的起点和终点
        # ============================================================
        # 倒水动作不再根据目标杯子 xyz 去移动。
        # 它默认认为机械臂已经通过 move_arm_to 到达杯子上方/倒水准备位。
        #
        # 对 pour 这种动作，DMP 模型本身应该包含“倾斜 / 回正”的形状。
        # 因此这里起点和终点都设置为当前末端位姿。
        #
        # 如果你的 pour 模型是“倾斜后不回正”的模型，
        # 后面可以再单独设置 end_quat，但现在按你说的“其他不要管”处理。
        end_pos = start_pos.copy()
        end_quat = start_quat.copy()

        # ============================================================
        # 3. 调用 DMP 模型 pour 生成轨迹
        # ============================================================
        print("\n   🚀 正在使用 DMP 规划倒水轨迹...")

        try:
            traj_data = self.traj_api.infer(
                model_name="pour",
                start_pos=start_pos,
                start_quat_xyzw=start_quat,
                end_pos=end_pos,
                end_quat_xyzw=end_quat,
                n_steps=int(kwargs.get("n_steps", 500))
            )

            print(f"   ✅ pour DMP 轨迹生成成功，共 {len(traj_data['t'])} 个点")

        except Exception as e:
            print(f"   ❌ pour DMP 轨迹规划失败: {e}")
            return False

        # ============================================================
        # 4. 检查轨迹数据
        # ============================================================
        try:
            traj_pos = np.asarray(traj_data["pos"], dtype=float)
            traj_quat = np.asarray(traj_data["quat_xyzw"], dtype=float)

            if traj_pos.ndim != 2 or traj_pos.shape[1] != 3:
                print(f"   ❌ pour DMP pos 维度异常: {traj_pos.shape}")
                return False

            if traj_quat.ndim != 2 or traj_quat.shape[1] != 4:
                print(f"   ❌ pour DMP quat_xyzw 维度异常: {traj_quat.shape}")
                return False

            if len(traj_pos) != len(traj_quat):
                print(
                    f"   ❌ pour DMP pos 和 quat 点数不一致: "
                    f"{len(traj_pos)} vs {len(traj_quat)}"
                )
                return False

            # 起点、终点强制对齐当前位姿，防止第一帧跳变
            traj_pos[0] = np.asarray(start_pos, dtype=float)
            traj_quat[0] = np.asarray(start_quat, dtype=float)

            # 如果 pour 模型是完整“倾倒-回正”动作，终点也应该回到当前姿态
            traj_pos[-1] = np.asarray(end_pos, dtype=float)
            traj_quat[-1] = np.asarray(end_quat, dtype=float)

            # 四元数符号连续性修正，避免 q 和 -q 跳变造成姿态抖动
            for i in range(1, len(traj_quat)):
                if np.dot(traj_quat[i - 1], traj_quat[i]) < 0:
                    traj_quat[i] = -traj_quat[i]

            # 四元数归一化
            quat_norm = np.linalg.norm(traj_quat, axis=1, keepdims=True)
            quat_norm = np.maximum(quat_norm, 1e-9)
            traj_quat = traj_quat / quat_norm

            # 打印轨迹检查信息
            step_dist = np.linalg.norm(np.diff(traj_pos, axis=0), axis=1)
            print(f"   🔍 pour DMP 单步最大位移: {np.max(step_dist):.6f} m")
            print(f"   🔍 pour DMP 单步平均位移: {np.mean(step_dist):.6f} m")
            print(f"   🔍 pour DMP 预计总执行时间: {len(traj_pos) * exec_dt:.2f} s")

        except Exception as e:
            print(f"   ❌ pour DMP 轨迹数据检查失败: {e}")
            return False

        # ============================================================
        # 5. 可视化轨迹，仅用于确认，不保存文件
        # ============================================================
        print("\n   🖼️ 正在可视化 pour DMP 轨迹... (关闭窗口以继续)")

        try:
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")

            ax.plot(
                traj_pos[:, 0],
                traj_pos[:, 1],
                traj_pos[:, 2],
                "b-",
                linewidth=2,
                label="Pour DMP trajectory"
            )

            ax.scatter(
                start_pos[0],
                start_pos[1],
                start_pos[2],
                c="green",
                s=120,
                marker="o",
                edgecolors="k",
                label="Start / current end link",
                depthshade=False
            )

            ax.scatter(
                traj_pos[-1, 0],
                traj_pos[-1, 1],
                traj_pos[-1, 2],
                c="red",
                s=150,
                marker="*",
                edgecolors="k",
                label="End / after pour",
                depthshade=False
            )

            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.set_title(
                f"Pour DMP trajectory | coef={pour_coef:.2f}, "
                f"dt={exec_dt:.3f}s, total={len(traj_pos) * exec_dt:.2f}s"
            )
            ax.legend()

            plt.show()

        except Exception as e:
            print(f"   ⚠️ pour DMP 可视化失败: {e}")

        # ============================================================
        # 6. 执行前人工确认
        # ============================================================
        print("\n   ⏸️ === pour 执行前确认 ===")
        print("   1. 请确认机械臂已经移动到杯子上方或倒水准备位。")
        print("   2. 请确认 DMP 轨迹正常，没有明显突变。")
        print(f"   3. 当前倒水系数为 {pour_coef:.3f}，预计执行时间 {len(traj_pos) * exec_dt:.2f}s。")
        print("   4. 手放急停按钮上。")

        try:
            input("   确认无误后按 Enter 执行倒水 DMP；按 Ctrl+C 终止...")
        except KeyboardInterrupt:
            print("\n   🛑 用户终止 pour 动作")
            return False

        # ============================================================
        # 7. 执行 DMP 轨迹
        # ============================================================
        print("\n   📉 正在执行 pour DMP 倒水轨迹...")
        print(f"   ⏱️ 使用 dt={exec_dt:.4f}s，倒水系数={pour_coef:.3f}")
        print("   ⚠️ 手请放在急停按钮上！")

        try:
            poses = np.hstack([traj_pos, traj_quat]).tolist()

            success = self.arm.movep_canfd_custom(
                poses=poses,
                dt=exec_dt,
                follow=True,
                trajectory_mode=0,
                radio=50,
                warmup_time=1,
                timeout=int(kwargs.get("timeout", 1000))
            )

            if not success:
                print("   ❌ pour DMP 轨迹执行失败")
                return False

        except Exception as e:
            print(f"   ❌ pour DMP 轨迹执行异常: {e}")
            return False

        print(f"   ✅ pour({obj_name}, {pour_coef:.3f}) 倒水动作执行完成")
        time.sleep(0.5)
        return True
    def _pour_new(self, *args, **kwargs): print("   ⚠️ 倾倒动作待真机适配"); return True
    def _pour_new2(self, *args, **kwargs): print("   ⚠️ 倾倒动作待真机适配"); return True