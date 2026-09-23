import os
import numpy as np
import pickle
from scipy.spatial.transform import Rotation as R
from movement_primitives.promp import ProMP, via_points

class TrajectoryAPI:
    def __init__(self, model_dir="traj_models"):
        self.model_dir = model_dir
        self.models = {}
        self._load_all_models()

    def _load_all_models(self):
        """启动时自动加载 traj_models 目录下的所有 pkl 模型"""
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            print(f"[Warning] 模型目录 {self.model_dir} 不存在，已自动创建。请先使用 trainer.py 训练模型。")
            return

        for file in os.listdir(self.model_dir):
            if file.endswith(".pkl"):
                name = os.path.splitext(file)[0]
                with open(os.path.join(self.model_dir, file), "rb") as f:
                    self.models[name] = pickle.load(f)
        print(f"[Info] 成功加载 {len(self.models)} 个轨迹模型: {list(self.models.keys())}")

    def infer(self, model_name, start_pos, start_quat_xyzw, end_pos, end_quat_xyzw, n_steps=200):
        """
        核心API：根据初末位姿生成泛化轨迹
        :param model_name: 模型名称 (对应 pkl 文件名，不带后缀)
        :param start_pos: 起点位置 [x, y, z] (单位: 米)
        :param start_quat_xyzw: 起点姿态 四元数 [x, y, z, w]
        :param end_pos: 终点位置 [x, y, z] (单位: 米)
        :param end_quat_xyzw: 终点姿态 四元数 [x, y, z, w]
        :param n_steps: 插值生成的轨迹点数
        :return: dict 包含 't', 'pos', 'quat_xyzw', 'vel_linear', 'vel_angular'
        """
        if model_name not in self.models:
            raise ValueError(f"模型 '{model_name}' 不存在! 可用模型: {list(self.models.keys())}")

        promp = self.models[model_name]
        
        # 1. 将外部传入的四元数转换为 ProMP 需要的旋转矢量 (rotvec)
        rv_start = R.from_quat(start_quat_xyzw).as_rotvec()
        rv_end = R.from_quat(end_quat_xyzw).as_rotvec()
        
        # 2. 构建 6 维李代数空间条件 [x, y, z, rx, ry, rz]
        y_start = np.hstack((start_pos, rv_start))
        y_end = np.hstack((end_pos, rv_end))
        
        # 3. 使用 via_points 进行贝叶斯条件化 (强制拉伸/平移轨迹以适应新起终点)
        cond_promp = via_points(promp, ts=np.array([0.0, 1.0]), 
                                y_cond=np.vstack((y_start, y_end)))
        
        # 4. 预测平滑轨迹
        T_rep = np.linspace(0.0, 1.0, n_steps)
        pos_lie = cond_promp.mean_trajectory(T_rep)
        vel_lie = cond_promp.mean_velocities(T_rep)
        
        # 5. 将旋转矢量 (rotvec) 转回四元数，方便发送给机械臂控制器
        quat_xyzw = R.from_rotvec(pos_lie[:, 3:]).as_quat()
        
        # 6. 组装返回结果
        return {
            "t": T_rep,                          # 归一化时间 [0, 1]
            "pos": pos_lie[:, :3],               # 位置序列 (N, 3)
            "quat_xyzw": quat_xyzw,              # 四元数序列 (N, 4)
            "vel_linear": vel_lie[:, :3],        # 线速度序列 (N, 3)
            "vel_angular": vel_lie[:, 3:]        # 角速度序列 (N, 3) - 李代数空间
        }

# ==========================================
# 外部调用示例 (如果你在另一个脚本中，直接 import 即可)
# ==========================================
if __name__ == "__main__":
    # 1. 初始化 API (会自动加载 traj_models 下的所有模型)
    api = TrajectoryAPI()
    
    # 2. 定义新的任务目标 (例如：把原来 Z=0.34->0.22 的轨迹，平移到 Z=0.40->0.15)
    target_model = "1_cleaned" # 对应 1_cleaned.pkl
    
    new_start_pos = [-0.15, 0.0, 0.40]
    new_start_quat = [0.0, 0.0, 0.0, 1.0] # 假设起始姿态为单位四元数 (或者从原CSV读取)
    
    new_end_pos = [-0.35, 0.0, 0.15]
    new_end_quat = [0.0, 0.0, 0.0, 1.0]   # 假设终点姿态
    
    # 3. 调用 API 生成轨迹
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
        
        print(f"[Success] 轨迹生成完毕！")
        print(f" - 轨迹点数: {len(traj_data['t'])}")
        print(f" - 规划起点: {traj_data['pos'][0]}")
        print(f" - 规划终点: {traj_data['pos'][-1]}")
        print(f" - 终点四元数验证 (模长应接近1): {np.linalg.norm(traj_data['quat_xyzw'][-1]):.6f}")
        
        # 在实际工程中，你可以直接遍历 traj_data['pos'] 和 traj_data['quat_xyzw'] 发送给机械臂
        # for i in range(len(traj_data['t'])):
        #     robot.move_to(traj_data['pos'][i], traj_data['quat_xyzw'][i])
        
    except ValueError as e:
        print(f"[Error] {e}")
