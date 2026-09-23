import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

# 导入你刚刚更新的 test.py 中的类和方法
# 注意：请确保你的 test.py 已经替换为包含 train_from_csv 的最新版本
from test import CartesianTrajectoryPlanner, train_from_csv 

def draw_pose_axes(ax, pos, quat_xyzw, scale=0.015, alpha=0.8):
    """在3D图中绘制姿态坐标轴 (R=X, G=Y, B=Z)"""
    rot = R.from_quat(quat_xyzw)
    axes = rot.as_matrix().T * scale  # 3x3 旋转矩阵的每一列是一个轴
    
    colors = ['r', 'g', 'b']
    for i in range(3):
        ax.quiver(*pos, *axes[i], color=colors[i], alpha=alpha, 
                  arrow_length_ratio=0.2, linewidth=1.5)

def visualize_real_trajectory():
    csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "traj"))
    model_name = "1111"
    
    # 1. 如果模型不存在，则自动从 CSV 训练
    if not os.path.exists(f"../traj_models/{model_name}.pkl"):
        if not os.path.exists(csv_path):
            print(f"❌ 错误: 找不到 {csv_path}，请确保数据文件与脚本在同一目录下。")
            return
        print("🔄 模型不存在，开始从 CSV 训练 ProMP...")
        train_from_csv(csv_path, model_name=model_name)
        
    # 2. 读取原始 CSV 数据，用于在图中作为 "Ground Truth" 对比
    df = pd.read_csv(csv_path)
    orig_pos = df[['x', 'y', 'z']].values
    orig_euler = df[['rx', 'ry', 'rz']].values
    # 使用与训练时相同的 'xyz' 顺序转换为四元数，保证对比一致
    orig_quat = R.from_euler('xyz', orig_euler).as_quat() 
    
    # 3. 加载规划器并生成【泛化】轨迹
    planner = CartesianTrajectoryPlanner()
    
    # 获取原始起终点
    orig_start = orig_pos[0]
    orig_end = orig_pos[-1]
    
    # 【关键】设置泛化条件：故意将起点和终点偏移，测试 ProMP 的空间拉伸能力
    # 根据 CSV 数据，X 范围约 [-0.35, -0.15]，Z 范围约 [0.22, 0.34]
    # 我们将起点向 +X, +Z 偏移 5cm，终点向 -X, -Z 偏移 5cm
    new_start_xyz = orig_start + np.array([0.05, 0.0, 0.05])
    new_end_xyz = orig_end + np.array([-0.05, 0.0, -0.05])
    
    print(f"📍 原始起点: {orig_start} \n   -> 泛化起点: {new_start_xyz}")
    print(f"🏁 原始终点: {orig_end} \n   -> 泛化终点: {new_end_xyz}")
    
    # 生成泛化轨迹 (姿态使用训练时的默认起终点姿态)
    traj_gen = planner.plan(
        model_name, 
        start_xyz=new_start_xyz, 
        end_xyz=new_end_xyz, 
        n_steps=300
    )
    
    # 4. 开始绘图 (1个3D图 + 2个2D时间序列图)
    fig = plt.figure(figsize=(16, 10))
    
    # ================= 图1: 3D 空间轨迹与姿态对比 =================
    ax1 = fig.add_subplot(221, projection='3d')
    
    # 绘制原始 CSV 轨迹 (黑色虚线)
    ax1.plot(orig_pos[:, 0], orig_pos[:, 1], orig_pos[:, 2], 
             'k--', linewidth=2, alpha=0.6, label='Original Demo (CSV)')
    
    # 绘制泛化后的 ProMP 轨迹 (彩色实线)
    sc = ax1.scatter(traj_gen['pos'][:, 0], traj_gen['pos'][:, 1], traj_gen['pos'][:, 2],
                     c=traj_gen['t'], cmap='viridis', s=15, alpha=0.8, label='ProMP Generalized')
    
    # 绘制泛化轨迹的姿态箭头 (每隔一段距离画一个，避免密集)
    step = max(1, len(traj_gen['t']) // 20)
    for i in range(0, len(traj_gen['t']), step):
        draw_pose_axes(ax1, traj_gen['pos'][i], traj_gen['quat_xyzw'][i], scale=0.015)
        
    # 标记新的起终点
    ax1.scatter(*new_start_xyz, c='green', s=150, marker='o', edgecolors='k', label='New Start', depthshade=False)
    ax1.scatter(*new_end_xyz, c='red', s=150, marker='*', edgecolors='k', label='New End', depthshade=False)
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D Trajectory & Orientation (Original vs Generalized)')
    ax1.legend(loc='upper left', fontsize=9)
    fig.colorbar(sc, ax=ax1, shrink=0.5, label='Normalized Time')
    ax1.view_init(elev=20, azim=-40) # 调整到一个能看清真实轨迹的视角
    
    # ================= 图2: 位置(XYZ)随时间变化曲线 =================
    ax2 = fig.add_subplot(222)
    t_orig_norm = np.linspace(0, 1, len(orig_pos))
    
    # 原始位置
    ax2.plot(t_orig_norm, orig_pos[:, 0], 'k--', label='Demo X')
    ax2.plot(t_orig_norm, orig_pos[:, 1], 'k--', label='Demo Y')
    ax2.plot(t_orig_norm, orig_pos[:, 2], 'k--', label='Demo Z')
    # 泛化位置
    ax2.plot(traj_gen['t'], traj_gen['pos'][:, 0], 'r-', linewidth=2, label='Gen X')
    ax2.plot(traj_gen['t'], traj_gen['pos'][:, 1], 'g-', linewidth=2, label='Gen Y')
    ax2.plot(traj_gen['t'], traj_gen['pos'][:, 2], 'b-', linewidth=2, label='Gen Z')
    
    ax2.set_title('Position vs Time')
    ax2.set_xlabel('Normalized Time')
    ax2.set_ylabel('Position (m)')
    ax2.legend(fontsize=9)
    ax2.grid(True)
    
    # ================= 图3: 姿态(四元数)随时间变化曲线 =================
    ax3 = fig.add_subplot(212) # 放在底部，占满宽度
    
    # 原始姿态 (半透明黑色虚线)
    ax3.plot(t_orig_norm, orig_quat[:, 0], 'k--', alpha=0.5, label='Demo qx')
    ax3.plot(t_orig_norm, orig_quat[:, 1], 'k--', alpha=0.5, label='Demo qy')
    ax3.plot(t_orig_norm, orig_quat[:, 2], 'k--', alpha=0.5, label='Demo qz')
    ax3.plot(t_orig_norm, orig_quat[:, 3], 'k--', alpha=0.5, label='Demo qw')
    # 泛化姿态 (彩色实线)
    ax3.plot(traj_gen['t'], traj_gen['quat_xyzw'][:, 0], 'r-', linewidth=2, label='Gen qx')
    ax3.plot(traj_gen['t'], traj_gen['quat_xyzw'][:, 1], 'g-', linewidth=2, label='Gen qy')
    ax3.plot(traj_gen['t'], traj_gen['quat_xyzw'][:, 2], 'b-', linewidth=2, label='Gen qz')
    ax3.plot(traj_gen['t'], traj_gen['quat_xyzw'][:, 3], 'c-', linewidth=2, label='Gen qw')
    
    ax3.set_title('Orientation (Quaternion) vs Time')
    ax3.set_xlabel('Normalized Time')
    ax3.set_ylabel('Quaternion Value')
    ax3.legend(fontsize=9, ncol=4, loc='upper right')
    ax3.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_real_trajectory()
