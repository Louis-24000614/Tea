import os
import numpy as np
import pandas as pd
import pickle
from scipy.spatial.transform import Rotation as R
from movement_primitives.promp import ProMP


class TrajectoryLearner:
    def __init__(self, traj_dir="traj", model_dir="traj_models", euler_degrees=False):
        self.traj_dir = traj_dir
        self.model_dir = model_dir
        self.euler_degrees = euler_degrees

        os.makedirs(self.traj_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

    @staticmethod
    def _make_quat_continuous(quats_xyzw: np.ndarray) -> np.ndarray:
        """
        四元数符号连续化。

        q 和 -q 表示同一个姿态，但数值相反。
        如果不处理，后续转 rotvec / 插值时容易出现姿态跳变。
        """
        quats = np.asarray(quats_xyzw, dtype=float).copy()

        for i in range(1, len(quats)):
            if np.dot(quats[i - 1], quats[i]) < 0:
                quats[i] = -quats[i]

        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        quats = quats / np.maximum(norms, 1e-9)
        return quats

    @staticmethod
    def _unwrap_rotvec_sequence(rotvecs: np.ndarray) -> np.ndarray:
        """
        对 rotvec 做简单连续化。

        Rotation.as_rotvec() 的输出默认在主值范围内。
        如果姿态接近 pi，rotvec 也可能出现数值跳变。
        这里通过 ±2π 选择距离上一帧最近的等价表示。
        """
        rotvecs = np.asarray(rotvecs, dtype=float).copy()

        if len(rotvecs) <= 1:
            return rotvecs

        out = np.zeros_like(rotvecs)
        out[0] = rotvecs[0]

        for i in range(1, len(rotvecs)):
            v = rotvecs[i]
            norm_v = np.linalg.norm(v)

            if norm_v < 1e-9:
                out[i] = v
                continue

            axis = v / norm_v

            candidates = [
                v,
                v + 2.0 * np.pi * axis,
                v - 2.0 * np.pi * axis,
            ]

            prev = out[i - 1]
            best = min(candidates, key=lambda c: np.linalg.norm(c - prev))
            out[i] = best

        return out

    def _preprocess_csv(self, csv_path):
        """
        读取 CSV，并转换为 ProMP 需要的李代数空间格式。

        输出：
            T: 时间，归一化到 [0, 1]
            Y_lie: 6维轨迹 [x, y, z, wx, wy, wz]
                   其中 wx, wy, wz 是相对于第一帧姿态的 so(3) 李代数 rotvec
            meta: 反解姿态时需要的参考信息
        """
        df = pd.read_csv(csv_path)

        required_cols = ["timestamp_sec", "x", "y", "z", "rx", "ry", "rz"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"CSV 缺少必要列: {col}")

        # 1. 时间归一化到 [0, 1]
        timestamps = df["timestamp_sec"].values.astype(float)
        duration = timestamps[-1] - timestamps[0]

        if abs(duration) < 1e-9:
            raise ValueError("轨迹时间长度为 0，无法训练")

        T = (timestamps - timestamps[0]) / duration

        # 2. 位置
        pos = df[["x", "y", "z"]].values.astype(float)

        # 3. 欧拉角 -> Rotation
        euler_angles = df[["rx", "ry", "rz"]].values.astype(float)

        rotations_abs = R.from_euler(
            "xyz",
            euler_angles,
            degrees=self.euler_degrees
        )

        # 4. 四元数符号连续化
        quats_abs = rotations_abs.as_quat()  # xyzw
        quats_abs = self._make_quat_continuous(quats_abs)
        rotations_abs = R.from_quat(quats_abs)

        # 5. 选第一帧作为参考姿态 R0
        R0 = rotations_abs[0]
        q0_xyzw = R0.as_quat()

        # 6. 计算相对姿态：R_rel = R0.inv() * Rt
        rotations_rel = R0.inv() * rotations_abs

        # 7. 相对姿态取 log，进入 so(3) 李代数空间
        rotvecs_rel = rotations_rel.as_rotvec()

        # 8. rotvec 连续化，进一步减少跳变
        rotvecs_rel = self._unwrap_rotvec_sequence(rotvecs_rel)

        # 9. 拼接 6 维数据：xyz + so(3)
        Y_lie = np.hstack([pos, rotvecs_rel])

        meta = {
            "mode": "lie_so3_relative_to_first_frame",
            "q_ref_xyzw": q0_xyzw.tolist(),
            "pos_ref": pos[0].tolist(),
            "duration": float(duration),
            "euler_order": "xyz",
            "euler_degrees": bool(self.euler_degrees),
            "columns": ["x", "y", "z", "lie_wx", "lie_wy", "lie_wz"],
        }

        print("   ✅ 已转换到李代数空间")
        print(f"   参考姿态 q_ref_xyzw = {np.round(q0_xyzw, 6).tolist()}")
        print(f"   rotvec 范围 min = {np.round(rotvecs_rel.min(axis=0), 6).tolist()}")
        print(f"   rotvec 范围 max = {np.round(rotvecs_rel.max(axis=0), 6).tolist()}")

        return T, Y_lie, meta

    @staticmethod
    def lie_to_pose(Y_lie: np.ndarray, q_ref_xyzw):
        """
        把李代数空间生成结果反解回位置 + 四元数。

        输入：
            Y_lie: [N, 6]，前三维 xyz，后三维 relative rotvec
            q_ref_xyzw: 训练时保存的第一帧参考姿态

        输出：
            pos: [N, 3]
            quat_xyzw: [N, 4]
        """
        Y_lie = np.asarray(Y_lie, dtype=float)

        pos = Y_lie[:, :3]
        rotvec_rel = Y_lie[:, 3:6]

        R_ref = R.from_quat(np.asarray(q_ref_xyzw, dtype=float))
        R_rel = R.from_rotvec(rotvec_rel)

        R_abs = R_ref * R_rel
        quat_xyzw = R_abs.as_quat()

        # 四元数再次连续化
        quat_xyzw = TrajectoryLearner._make_quat_continuous(quat_xyzw)

        return pos, quat_xyzw

    def train_from_csv(self, csv_filename, model_name=None, n_weights=40):
        """
        从指定 CSV 文件学习轨迹并保存模型。

        保存格式：
            {
                "promp": promp,
                "meta": meta
            }

        注意：
        因为现在姿态是相对李代数 rotvec，所以必须保存 q_ref_xyzw。
        后续生成轨迹时需要用 q_ref_xyzw 反解回四元数。
        """
        csv_path = os.path.join(self.traj_dir, csv_filename)

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到轨迹文件: {csv_path}")

        if model_name is None:
            model_name = os.path.splitext(csv_filename)[0]

        print(f"\n--- [Train] 正在学习: {csv_filename} ---")

        T, Y_lie, meta = self._preprocess_csv(csv_path)

        promp = ProMP(
            n_dims=6,
            n_weights_per_dim=n_weights
        )

        promp.imitate([T], [Y_lie])

        model_pack = {
            "promp": promp,
            "meta": meta
        }

        save_path = os.path.join(self.model_dir, f"{model_name}.pkl")

        with open(save_path, "wb") as f:
            pickle.dump(model_pack, f)

        print(f"[Success] 李代数 ProMP 模型已保存至: {save_path}")
        print(f"[Info] 模型维度: 6 = xyz + relative rotvec")
        print(f"[Info] n_weights_per_dim = {n_weights}\n")

        return model_pack

    def train_all(self, n_weights=40):
        """批量学习 traj 目录下所有 CSV 文件"""
        csv_files = [f for f in os.listdir(self.traj_dir) if f.endswith(".csv")]

        if not csv_files:
            print(f"[Warning] 在 {self.traj_dir} 目录下未找到任何 CSV 文件。")
            return

        for csv_file in csv_files:
            self.train_from_csv(csv_file, n_weights=n_weights)


if __name__ == "__main__":
    learner = TrajectoryLearner(
        traj_dir="traj",
        model_dir="traj_models",
        euler_degrees=False
    )

    # 单个文件：
    learner.train_from_csv("5.csv", model_name="phonx", n_weights=50)

    # 批量训练：
    #learner.train_all(n_weights=50)
