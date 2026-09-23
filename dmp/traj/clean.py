import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3D

# ================= 1. 数据清洗 =================
print("🔄 开始清洗数据...")
input_file = '5.csv' 
df_raw = pd.read_csv(input_file)

# 定义污染基准值
polluted_ref = np.array([-0.151039, 0.000064, 0.342998, -3.052278, 0.314559, 0.173615])
cols = ['x', 'y', 'z', 'rx', 'ry', 'rz']
data = df_raw[cols].values

# 剔除污染数据
pos_diff = np.linalg.norm(data[:, :3] - polluted_ref[:3], axis=1)
rot_diff = np.linalg.norm(data[:, 3:] - polluted_ref[3:], axis=1)
threshold = 1e-3 
mask = ~((pos_diff < threshold) & (rot_diff < threshold))

df_clean = df_raw[mask].reset_index(drop=True)
print(f"✅ 清洗后数据点数: {len(df_clean)}")

# ================= 2. 可视化 =================
print("🎨 开始可视化...")
df = df_clean

def euler_zyx_to_matrix(rz, ry, rx):
    cr, sr = np.cos(rx), np.sin(rx)
    cp, sp = np.cos(ry), np.sin(ry)
    cy, sy = np.cos(rz), np.sin(rz)
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr]
    ])
    return R

fig = plt.figure(figsize=(18, 5))

# ================= 图1：3D 立体主视图 =================
ax1 = fig.add_subplot(131, projection='3d')
# 轨迹线使用黑色
ax1.plot(df['x'], df['y'], df['z'], color='black', linewidth=1.5, label='Trajectory')
ax1.set_title('3D View with Direction\n(3D立体图：可用鼠标左键拖拽旋转)')
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')

# 设置等比例坐标轴
max_range = np.array([df['x'].max()-df['x'].min(), df['y'].max()-df['y'].min(), df['z'].max()-df['z'].min()]).max() / 2.0
mid_x = (df['x'].max()+df['x'].min()) * 0.5
mid_y = (df['y'].max()+df['y'].min()) * 0.5
mid_z = (df['z'].max()+df['z'].min()) * 0.5
ax1.set_xlim(mid_x - max_range, mid_x + max_range)
ax1.set_ylim(mid_y - max_range, mid_y + max_range)
ax1.set_zlim(mid_z - max_range, mid_z + max_range)

# 选取采样点
num_poses = 10 # 画10个方向箭头
indices = np.linspace(0, len(df)-1, num_poses, dtype=int)
arrow_length = max_range * 0.15 

for i in indices:
    x = df['x'].iloc[i]
    y = df['y'].iloc[i]
    z = df['z'].iloc[i]
    rx = df['rx'].iloc[i]
    ry = df['ry'].iloc[i]
    rz = df['rz'].iloc[i]
    
    R = euler_zyx_to_matrix(rz, ry, rx)
    
    # 【核心修改】：只绘制 Z轴 (红色) 代表末端朝向/方向
    # R[:, 2] 就是旋转矩阵的第三列，即Z轴的方向向量
    ax1.quiver(x, y, z, R[0,2]*arrow_length, R[1,2]*arrow_length, R[2,2]*arrow_length, 
               color='red', arrow_length_ratio=0.2, linewidth=2)

# 图例
legend_elements = [
    Line3D([0], [0], [0], color='black', lw=1.5, label='Trajectory'),
    Line3D([0], [0], [0], color='red', lw=2, label='Direction (Z-axis)')
]
ax1.legend(handles=legend_elements, loc='upper left')
ax1.view_init(elev=30, azim=-60) 

# ================= 图2 & 图3 保持不变 =================
ax2 = fig.add_subplot(132)
ax2.plot(df['x'], df['y'], color='r', linewidth=1.5)
ax2.set_title('Top View (X-Y Plane)\n(俯视图)')
ax2.set_xlabel('X (m)')
ax2.set_ylabel('Y (m)')
ax2.grid(True)
ax2.set_aspect('equal')

ax3 = fig.add_subplot(133)
ax3.plot(df['y'], df['z'], color='g', linewidth=1.5)
ax3.set_title('Side View (Y-Z Plane)\n(侧视图)')
ax3.set_xlabel('Y (m)')
ax3.set_ylabel('Z (m)')
ax3.grid(True)
ax3.set_aspect('equal')

plt.tight_layout()
plt.show()
