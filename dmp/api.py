import os
import pickle

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


class TrajectoryAPI:
    def __init__(self, model_dir="traj_models"):
        self.model_dir = model_dir
        self.models = {}
        self._load_all_models()

    def _load_all_models(self):
        """启动时自动加载 traj_models 目录下的所有 pkl 模型。"""
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            print(f"[Warning] 模型目录 {self.model_dir} 不存在，已自动创建。请先使用 train.py 训练模型。")
            return

        for file in os.listdir(self.model_dir):
            if file.endswith(".pkl"):
                name = os.path.splitext(file)[0]
                with open(os.path.join(self.model_dir, file), "rb") as f:
                    self.models[name] = pickle.load(f)

        print(f"[Info] 成功加载 {len(self.models)} 个轨迹模型: {list(self.models.keys())}")

    @staticmethod
    def _as_vector(value, dim, name):
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.shape[0] != dim:
            raise ValueError(f"{name} 必须是长度为 {dim} 的数组，当前形状为 {arr.shape}")
        return arr

    @staticmethod
    def _normalize_quat_xyzw(quat, name):
        quat = TrajectoryAPI._as_vector(quat, 4, name)
        norm = np.linalg.norm(quat)
        if norm < 1e-12:
            raise ValueError(f"{name} 四元数模长接近 0，无法归一化")
        return quat / norm

    @staticmethod
    def _smooth_alpha(t):
        """
        三次 smoothstep: alpha(0)=0, alpha(1)=1，且两端导数为 0。
        比线性 alpha 更不容易在起点/终点附近产生突兀速度变化。
        """
        return 3.0 * t ** 2 - 2.0 * t ** 3

    def infer(self, model_name, start_pos, start_quat_xyzw, end_pos, end_quat_xyzw, n_steps=200):
        """
        核心 API：根据新的初末位姿生成单条示教轨迹的平滑变形版本。

        重要说明：
        - 当前每个动作只有一条示教轨迹，因此这里不再使用 via_points()。
        - via_points() 更适合多条示教形成分布后的条件化；单条示教时容易出现
          “中间贴着 demo，末端突然直线拉到新终点”的问题。
        - 本函数采用“形状保持 + 首尾平滑校正”的方式：
          位置轨迹整体从新起点平滑变形到新终点；
          姿态轨迹用旋转校正 Slerp，使首末姿态严格等于输入四元数。

        :param model_name: 模型名称，对应 pkl 文件名，不带后缀
        :param start_pos: 新起点位置 [x, y, z]，单位: 米
        :param start_quat_xyzw: 新起点姿态四元数 [x, y, z, w]
        :param end_pos: 新终点位置 [x, y, z]，单位: 米
        :param end_quat_xyzw: 新终点姿态四元数 [x, y, z, w]
        :param n_steps: 生成的轨迹点数
        :return: dict，包含 't', 'pos', 'quat_xyzw', 'vel_linear', 'vel_angular'
        """
        if model_name not in self.models:
            raise ValueError(f"模型 '{model_name}' 不存在! 可用模型: {list(self.models.keys())}")

        n_steps = int(n_steps)
        if n_steps < 2:
            raise ValueError("n_steps 至少要为 2")

        start_pos = self._as_vector(start_pos, 3, "start_pos")
        end_pos = self._as_vector(end_pos, 3, "end_pos")
        start_quat_xyzw = self._normalize_quat_xyzw(start_quat_xyzw, "start_quat_xyzw")
        end_quat_xyzw = self._normalize_quat_xyzw(end_quat_xyzw, "end_quat_xyzw")

        promp = self.models[model_name]

        # 1. 先从单条 ProMP 模型中取出原始 demo 的平滑均值轨迹
        T_rep = np.linspace(0.0, 1.0, n_steps)
        mean_lie = promp.mean_trajectory(T_rep)
        mean_pos = mean_lie[:, :3]
        mean_rotvec = mean_lie[:, 3:]
        mean_rot = R.from_rotvec(mean_rotvec)

        # 2. 位置轨迹：形状保持 + 首尾平滑偏移
        #    保证 pos_gen[0] == start_pos，pos_gen[-1] == end_pos。
        delta_start = start_pos - mean_pos[0]
        delta_end = end_pos - mean_pos[-1]
        alpha = self._smooth_alpha(T_rep).reshape(-1, 1)
        pos_gen = mean_pos + (1.0 - alpha) * delta_start + alpha * delta_end

        # 数值误差下仍强制首末点精确等于输入目标，避免控制器后面再补线。
        pos_gen[0] = start_pos
        pos_gen[-1] = end_pos

        # 3. 姿态轨迹：对原始姿态轨迹施加首尾旋转校正。
        #    C_start * demo_start_rot = new_start_rot
        #    C_end   * demo_end_rot   = new_end_rot
        #    中间的校正由 Slerp 平滑过渡。
        target_start_rot = R.from_quat(start_quat_xyzw)
        target_end_rot = R.from_quat(end_quat_xyzw)

        correction_start = target_start_rot * mean_rot[0].inv()
        correction_end = target_end_rot * mean_rot[-1].inv()

        correction_slerp = Slerp([0.0, 1.0], R.concatenate([correction_start, correction_end]))
        correction_rot = correction_slerp(T_rep)
        rot_gen = correction_rot * mean_rot
        quat_xyzw = rot_gen.as_quat()

        # 数值误差下同样强制首末姿态等于输入目标。
        quat_xyzw[0] = start_quat_xyzw
        quat_xyzw[-1] = end_quat_xyzw

        # 4. 速度：由于轨迹已经被我们重新变形，不能再直接用 promp.mean_velocities。
        #    这里用数值差分估计，单位是“相对于归一化时间 t 的速度”。
        edge_order = 2 if n_steps >= 3 else 1
        vel_linear = np.gradient(pos_gen, T_rep, axis=0, edge_order=edge_order)
        rotvec_gen = R.from_quat(quat_xyzw).as_rotvec()
        vel_angular = np.gradient(rotvec_gen, T_rep, axis=0, edge_order=edge_order)

        return {
            "t": T_rep,                    # 归一化时间 [0, 1]
            "pos": pos_gen,                # 位置序列 (N, 3)
            "quat_xyzw": quat_xyzw,        # 四元数序列 (N, 4)，顺序为 [x, y, z, w]
            "vel_linear": vel_linear,      # 线速度序列 (N, 3)，相对归一化时间
            "vel_angular": vel_angular     # 角速度近似 (N, 3)，rotvec 数值差分
        }


# ==========================================
# 外部调用示例：如果在另一个脚本中，直接 import TrajectoryAPI 即可
# ==========================================
if __name__ == "__main__":
    api = TrajectoryAPI()

    # 对应 traj_models/1_cleaned.pkl
    target_model = "1_cleaned"

    new_start_pos = [-0.15, 0.0, 0.40]
    new_start_quat = [0.0, 0.0, 0.0, 1.0]

    new_end_pos = [-0.35, 0.0, 0.15]
    new_end_quat = [0.0, 0.0, 0.0, 1.0]

    print(f"\n--- [Inference] 正在为模型 '{target_model}' 生成泛化轨迹...")
    try:
        traj_data = api.infer(
            model_name=target_model,
            start_pos=new_start_pos,
            start_quat_xyzw=new_start_quat,
            end_pos=new_end_pos,
            end_quat_xyzw=new_end_quat,
            n_steps=300
        )

        print("[Success] 轨迹生成完毕！")
        print(f" - 轨迹点数: {len(traj_data['t'])}")
        print(f" - 规划起点: {traj_data['pos'][0]}")
        print(f" - 规划终点: {traj_data['pos'][-1]}")
        print(f" - 起点误差: {np.linalg.norm(traj_data['pos'][0] - np.asarray(new_start_pos, dtype=float)):.9f}")
        print(f" - 终点误差: {np.linalg.norm(traj_data['pos'][-1] - np.asarray(new_end_pos, dtype=float)):.9f}")
        print(f" - 起点四元数模长: {np.linalg.norm(traj_data['quat_xyzw'][0]):.6f}")
        print(f" - 终点四元数模长: {np.linalg.norm(traj_data['quat_xyzw'][-1]):.6f}")

        # 实际工程中可以直接遍历发送给机械臂：
        # for i in range(len(traj_data['t'])):
        #     robot.move_to(traj_data['pos'][i], traj_data['quat_xyzw'][i])

    except ValueError as e:
        print(f"[Error] {e}")
