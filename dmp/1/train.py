import os
import numpy as np
import pandas as pd
import pickle
from scipy.spatial.transform import Rotation as R
from movement_primitives.promp import ProMP

class TrajectoryLearner:
    def __init__(self, traj_dir="traj", model_dir="traj_models"):
        self.traj_dir = traj_dir
        self.model_dir = model_dir
        # 自动创建目录
        os.makedirs(self.traj_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

    def _preprocess_csv(self, csv_path):
        """读取CSV并转换为ProMP需要的李代数空间格式 (6维: xyz + rotvec)"""
        df = pd.read_csv(csv_path)
        
        # 1. 时间归一化到 [0, 1]
        timestamps = df['timestamp_sec'].values
        T = (timestamps - timestamps[0]) / (timestamps[-1] - timestamps[0])
        
        # 2. 提取位置 (x, y, z)
        pos = df[['x', 'y', 'z']].values
        
        # 3. 提取欧拉角 (rx, ry, rz) 并转换为旋转矢量 (rotvec)
        # 注意：假设CSV中的角度是弧度制。如果是角度制，请加上 degrees=True
        euler_angles = df[['rx', 'ry', 'rz']].values
        rotvecs = R.from_euler('xyz', euler_angles, degrees=False).as_rotvec()
        
        # 4. 拼接成 6 维数据
        Y_lie = np.hstack((pos, rotvecs))
        return T, Y_lie

    def train_from_csv(self, csv_filename, model_name=None, n_weights=40):
        """
        从指定的CSV文件学习轨迹并保存模型
        :param csv_filename: CSV文件名 (例如 '1_cleaned.csv')
        :param model_name: 保存的模型名 (不带后缀)。默认使用CSV文件名
        :param n_weights: ProMP基函数数量，轨迹越复杂需要越大
        """
        csv_path = os.path.join(self.traj_dir, csv_filename)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到轨迹文件: {csv_path}")

        if model_name is None:
            model_name = os.path.splitext(csv_filename)[0]

        print(f"--- [Train] 正在学习: {csv_filename} ---")
        T, Y_lie = self._preprocess_csv(csv_path)

        # 训练 ProMP
        promp = ProMP(n_dims=6, n_weights_per_dim=n_weights)
        promp.imitate([T], [Y_lie])

        # 保存模型
        save_path = os.path.join(self.model_dir, f"{model_name}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(promp, f)
            
        print(f"[Success] 模型已保存至: {save_path}\n")
        return promp

    def train_all(self, n_weights=40):
        """批量学习 traj 目录下的所有 CSV 文件"""
        csv_files = [f for f in os.listdir(self.traj_dir) if f.endswith('.csv')]
        if not csv_files:
            print(f"[Warning] 在 {self.traj_dir} 目录下未找到任何 CSV 文件。")
            return
            
        for csv_file in csv_files:
            self.train_from_csv(csv_file, n_weights=n_weights)


if __name__ == "__main__":
    # 使用示例
    learner = TrajectoryLearner()
    
    # 方式1：学习单个文件
    # learner.train_from_csv("1_cleaned.csv", model_name="my_custom_traj")
    
    # 方式2：批量学习 traj 目录下的所有CSV
    learner.train_all(n_weights=50)
