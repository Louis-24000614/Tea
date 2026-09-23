import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from movement_primitives.promp import via_points

# ==========================================
# 👇 只需要修改这两个路径！
# ==========================================
CSV_PATH = "traj/5.csv"   # 原始示教 CSV 文件路径
PKL_PATH = "traj_models/5.pkl" # 训练好的 ProMP pkl 文件路径
# ==========================================

def main():
    # 1. 读取 CSV (Demo 曲线)
    print(f"📂 正在读取 CSV Demo: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    
    # 自动适配 CSV 列名 (支持四元数或欧拉角)
    pos_demo = df[['x', 'y', 'z']].values
    if 'qw' in df.columns:
        quat_demo = df[['qx', 'qy', 'qz', 'qw']].values
        euler_demo = R.from_quat(quat_demo).as_euler('xyz', degrees=True)
    else:
        # 假设 csv 里是 rx, ry, rz (弧度)
        euler_demo = R.from_euler('xyz', df[['rx', 'ry', 'rz']].values).as_euler('xyz', degrees=True)
        
    t_demo = df['t'].values if 't' in df.columns else np.linspace(0, 1, len(df))

    # 2. 读取 PKL (ProMP 模型)
    print(f"📂 正在读取 PKL 模型: {PKL_PATH}")
    with open(PKL_PATH, 'rb') as f:
        promp = pickle.load(f)

    # 3. 使用 PKL 生成偏移后的泛化轨迹
    n_steps = 200
    T_gen = np.linspace(0.0, 1.0, n_steps)
    
    # 设定偏移量 (起点 X+5cm, 终点 Z-5cm)
    offset_start = np.array([0.05, 0.0, 0.0])
    offset_end = np.array([0.0, 0.0, -0.1])
    
    # 提取模型均值作为基准
    mean_lie = promp.mean_trajectory(T_gen)
    mean_pos = mean_lie[:, :3]
    mean_rv = mean_lie[:, 3:]
    mean_quat = R.from_rotvec(mean_rv).as_quat()
    
    # ==========================================
	# 单条 demo 的稳定变形生成方式
	# 不使用 via_points，避免末端突然直线拉到新终点
	# ==========================================

	# 设定新的起点和终点
    new_start_pos = mean_pos[0] + offset_start
    new_end_pos = mean_pos[-1] + offset_end

    # 计算首尾偏移
    delta_start = new_start_pos - mean_pos[0]
    delta_end = new_end_pos - mean_pos[-1]

    # alpha 从 0 到 1，用于让偏移从起点平滑过渡到终点
    alpha = np.linspace(0.0, 1.0, n_steps).reshape(-1, 1)

    # 对整条位置轨迹做平滑变形
    # 第一个点严格等于 new_start_pos
    # 最后一个点严格等于 new_end_pos
    pos_gen = mean_pos + (1.0 - alpha) * delta_start + alpha * delta_end

    # 姿态暂时保持原 ProMP 均值轨迹
    # 如果后续新任务需要改变末端姿态，再单独处理姿态插值
    euler_gen = R.from_rotvec(mean_rv).as_euler('xyz', degrees=True)

    # 检查起点终点是否正确
    print("demo_start:", mean_pos[0])
    print("demo_end:", mean_pos[-1])
    print("new_start_pos:", new_start_pos)
    print("new_end_pos:", new_end_pos)
    print("generated_start:", pos_gen[0])
    print("generated_end:", pos_gen[-1])
    print("start_error:", np.linalg.norm(pos_gen[0] - new_start_pos))
    print("end_error:", np.linalg.norm(pos_gen[-1] - new_end_pos))
    # ==========================================
    # 4. 绘制 3D 空间对比图
    # ==========================================
    fig_3d = plt.figure(figsize=(10, 8))
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    
    ax_3d.plot(pos_demo[:, 0], pos_demo[:, 1], pos_demo[:, 2], 'k--', linewidth=2, label='CSV Demo')
    ax_3d.plot(pos_gen[:, 0], pos_gen[:, 1], pos_gen[:, 2], 'r-', linewidth=2, label='PKL Generated (Offset)')
    
    ax_3d.scatter(*pos_demo[0], c='k', s=100, marker='o')
    ax_3d.scatter(*pos_demo[-1], c='k', s=100, marker='^')
    ax_3d.scatter(*pos_gen[0], c='r', s=150, marker='*')
    ax_3d.scatter(*pos_gen[-1], c='r', s=150, marker='X')
    
    ax_3d.set_xlabel('X (m)'); ax_3d.set_ylabel('Y (m)'); ax_3d.set_zlabel('Z (m)')
    ax_3d.set_title('3D Trajectory Comparison')
    ax_3d.legend()

    # ==========================================
    # 5. 绘制 6 维度曲线对比图
    # ==========================================
    fig_6d, axs = plt.subplots(6, 1, figsize=(12, 15), sharex=False)
    fig_6d.suptitle('6D Trajectory Comparison (CSV Demo vs PKL Generated)', fontsize=16, fontweight='bold')
    
    labels = ['X (m)', 'Y (m)', 'Z (m)', 'Roll (°)', 'Pitch (°)', 'Yaw (°)']
    
    for i in range(6):
        if i < 3:
            # 位置
            axs[i].plot(t_demo, pos_demo[:, i], 'k--', label='CSV Demo')
            axs[i].plot(T_gen, pos_gen[:, i], 'r-', label='PKL Generated')
        else:
            # 姿态
            axs[i].plot(t_demo, euler_demo[:, i-3], 'k--', label='CSV Demo')
            axs[i].plot(T_gen, euler_gen[:, i-3], 'r-', label='PKL Generated')
            
        axs[i].set_ylabel(labels[i])
        axs[i].grid(True)
        axs[i].legend(loc='upper right')

    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    
    print("✅ 绘图完成，请查看弹出的窗口。")
    plt.show()

if __name__ == "__main__":
    main()
