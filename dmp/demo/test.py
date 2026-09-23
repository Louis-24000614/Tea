import os
import numpy as np
import pandas as pd
import pickle
from scipy.spatial.transform import Rotation as R
from movement_primitives.promp import ProMP, via_points

class CartesianTrajectoryPlanner:
    def __init__(self, model_dir="trajectory_models"):
        self.model_dir = model_dir
        self.models = {}
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        self._load_models()

    def _load_models(self):
        for file in os.listdir(self.model_dir):
            if file.endswith(".pkl"):
                name = os.path.splitext(file)[0]
                with open(os.path.join(self.model_dir, file), "rb") as f:
                    self.models[name] = pickle.load(f)
                print(f"[Info] 已加载模型: '{name}'")

    def plan(self, traj_name, start_xyz, end_xyz, 
             start_quat_xyzw=None, end_quat_xyzw=None, n_steps=200):
        if traj_name not in self.models:
            raise ValueError(f"模型 '{traj_name}' 不存在! 可用: {list(self.models.keys())}")

        promp = self.models[traj_name]
        
        # 1. 获取默认起终点姿态 (旋转矢量 rotvec)
        Y_orig = promp.mean_trajectory(np.array([0.0, 1.0]))
        rv_start_default, rv_end_default = Y_orig[0, 3:], Y_orig[-1, 3:]
        
        # 2. 构建李代数空间条件 [x, y, z, rx, ry, rz] (后三维为 rotvec)
        y_start = np.hstack((start_xyz, 
                             R.from_quat(start_quat_xyzw).as_rotvec() if start_quat_xyzw is not None else rv_start_default))
        y_end = np.hstack((end_xyz, 
                           R.from_quat(end_quat_xyzw).as_rotvec() if end_quat_xyzw is not None else rv_end_default))
        
        # 3. Via-point 条件化 (强制轨迹平滑地适应新的起点和终点)
        cond_promp = via_points(promp, ts=np.array([0.0, 1.0]), 
                                y_cond=np.vstack((y_start, y_end)))
        
        # 4. 预测泛化后的轨迹
        T_rep = np.linspace(0.0, 1.0, n_steps)
        pos_lie = cond_promp.mean_trajectory(T_rep)
        vel_lie = cond_promp.mean_velocities(T_rep)
        
        # 5. 旋转矢量 (rotvec) -> 四元数 (xyzw)，方便发送给真实机械臂
        quat_xyzw = R.from_rotvec(pos_lie[:, 3:]).as_quat()
        
        return {
            "t": T_rep,
            "pos": pos_lie[:, :3],
            "quat_xyzw": quat_xyzw,
            "vel_linear": vel_lie[:, :3],
            "vel_angular": vel_lie[:, 3:]  # 李代数空间的角速度 (rad/s)
        }


def train_from_csv(csv_path, model_name="real_robot_traj"):
    """从 CSV 文件读取真实轨迹并训练 ProMP"""
    print(f"--- [Train] 从 {csv_path} 读取真实轨迹数据 ---")
    
    # 1. 读取数据
    df = pd.read_csv(csv_path)
    
    # 2. 提取时间并归一化到 [0, 1]
    timestamps = df['timestamp_sec'].values
    T = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0])
    
    # 3. 提取位置 (x, y, z)
    pos = df[['x', 'y', 'z']].values
    
    # 4. 提取欧拉角 (rx, ry, rz) 并转换为旋转矢量 (rotvec)
    # 假设 CSV 中的 rx, ry, rz 是 'xyz' (Roll-Pitch-Yaw) 顺序的弧度值
    euler_angles = df[['rx', 'ry', 'rz']].values
    rotvecs = R.from_euler('xyz', euler_angles).as_rotvec()
    
    # 5. 拼接成 6 维李代数表示 [x, y, z, rx, ry, rz]
    Y_lie = np.hstack((pos, rotvecs))
    
    # 6. 训练 ProMP
    print("[Info] 正在训练 ProMP 模型 (这可能需要几秒钟)...")
    # n_weights_per_dim=40 提供了足够的灵活性来拟合复杂的真实轨迹
    promp = ProMP(n_dims=6, n_weights_per_dim=40)
    promp.imitate([T], [Y_lie])
    
    # 7. 保存模型
    save_path = os.path.join("trajectory_models", f"{model_name}.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(promp, f)
    print(f"[Success] 模型已保存: {save_path}\n")
    return promp


if __name__ == "__main__":
    csv_file = "./traj/1_cleaned.csv"
    model_name = "1"
    
    # ==========================================
    # 步骤 1: 从你的 CSV 文件学习轨迹
    # ==========================================
    if os.path.exists(csv_file):
        train_from_csv(csv_file, model_name=model_name)
    else:
        print(f"❌ 错误: 找不到文件 {csv_file}，请确保它与脚本在同一目录下。")
        exit(1)
        
    # ==========================================
    # 步骤 2: 加载规划器并进行泛化测试
    # ==========================================
    planner = CartesianTrajectoryPlanner()
    
    # 根据你的 CSV 数据，原始起点约为 [-0.15, 0.0, 0.34]，终点约为 [-0.35, 0.02, 0.22]
    # 我们故意设置一个【新的起点和终点】，测试 ProMP 能否平滑地拉伸/平移轨迹
    new_start_xyz = [-0.15, 0.0, 0.40]  # Z轴抬高 6cm 开始
    new_end_xyz = [-0.35, 0.02, 0.15]   # Z轴降低 7cm 结束
    
    print("\n--- [Plan] 开始生成泛化轨迹 ---")
    traj = planner.plan(
        traj_name=model_name,
        start_xyz=new_start_xyz,
        end_xyz=new_end_xyz,
        n_steps=300  # 生成 300 个插值点
    )
    
    print(f"✅ 轨迹生成完毕!")
    print(f"   - 轨迹点数: {len(traj['t'])}")
    print(f"   - 规划起点: {traj['pos'][0]} (目标: {new_start_xyz})")
    print(f"   - 规划终点: {traj['pos'][-1]} (目标: {new_end_xyz})")
    print(f"   - 线速度峰值: {np.max(np.linalg.norm(traj['vel_linear'], axis=1)):.3f} m/s")
    print(f"   - 角速度峰值: {np.max(np.linalg.norm(traj['vel_angular'], axis=1)):.3f} rad/s")
