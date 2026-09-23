import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3D

def euler_zyx_to_matrix(rz, ry, rx):
    """
    将 ZYX 欧拉角 (Yaw, Pitch, Roll) 转换为 3x3 旋转矩阵
    """
    cr, sr = np.cos(rx), np.sin(rx)
    cp, sp = np.cos(ry), np.sin(ry)
    cy, sy = np.cos(rz), np.sin(rz)
    
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr]
    ])
    return R

def visualize_trajectory(csv_file):
    # 1. 读取 CSV 数据
    print(f"正在读取数据: {csv_file}")
    df = pd.read_csv(csv_file)
    
    # 2. 创建 3D 画布
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 3. 绘制连续的轨迹线 (使用青色 cyan 以便与 Z 轴区分)
    ax.plot(df['x'], df['y'], df['z'], color='cyan', alpha=0.7, linewidth=2, label='Trajectory')
    
    # 4. 计算坐标轴范围，保证 3D 视图比例一致 (防止某个轴被压扁)
    max_range = np.array([df['x'].max()-df['x'].min(), 
                          df['y'].max()-df['y'].min(), 
                          df['z'].max()-df['z'].min()]).max() / 2.0
    mid_x = (df['x'].max() + df['x'].min()) * 0.5
    mid_y = (df['y'].max() + df['y'].min()) * 0.5
    mid_z = (df['z'].max() + df['z'].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # 坐标轴箭头长度设为场景最大跨度的 12%
    axis_length = max_range * 0.12 
    
    # 5. 绘制 6D 姿态坐标系 (每隔 N 个点绘制一次，避免过于密集)
    step = max(1, len(df) // 40) 
    
    for i in range(0, len(df), step):
        x, y, z = df['x'].iloc[i], df['y'].iloc[i], df['z'].iloc[i]
        rx, ry, rz = df['rx'].iloc[i], df['ry'].iloc[i], df['rz'].iloc[i]
        
        # 计算旋转矩阵
        R_mat = euler_zyx_to_matrix(rz, ry, rx)
        
        # 绘制 X(红), Y(绿), Z(蓝) 轴
        ax.quiver(x, y, z, R_mat[0,0]*axis_length, R_mat[1,0]*axis_length, R_mat[2,0]*axis_length, 
                  color='red', arrow_length_ratio=0.2, linewidth=1.5)
        ax.quiver(x, y, z, R_mat[0,1]*axis_length, R_mat[1,1]*axis_length, R_mat[2,1]*axis_length, 
                  color='green', arrow_length_ratio=0.2, linewidth=1.5)
        ax.quiver(x, y, z, R_mat[0,2]*axis_length, R_mat[1,2]*axis_length, R_mat[2,2]*axis_length, 
                  color='blue', arrow_length_ratio=0.2, linewidth=1.5)
    
    # 6. 设置坐标轴标签和标题
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('6D Trajectory Visualization\n(Red: X, Green: Y, Blue: Z)')
    
    # 7. 修复后的图例 (注意 Line3D 需要传入三个 [0] 分别代表 x, y, z)
    legend_elements = [
        Line3D([0], [0], [0], color='cyan', lw=2, label='Trajectory'),
        Line3D([0], [0], [0], color='red', lw=1.5, label='X-axis'),
        Line3D([0], [0], [0], color='green', lw=1.5, label='Y-axis'),
        Line3D([0], [0], [0], color='blue', lw=1.5, label='Z-axis')
    ]
    ax.legend(handles=legend_elements, loc='upper left')
    
    # 8. 显示图形
    plt.tight_layout()
    print("渲染完成，正在显示窗口...")
    plt.show()

if __name__ == "__main__":
    visualize_trajectory('2.csv')
