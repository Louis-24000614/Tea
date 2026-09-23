import numpy as np
import matplotlib.pyplot as plt

class DMP:
    def __init__(self, n_bfs=50, K=100.0, alpha_s=5.0):
        """
        初始化 DMP
        :param n_bfs: 高斯基函数的数量
        :param K: 弹簧常数 (Spring constant)
        :param alpha_s: 相位变量的衰减率
        """
        self.n_bfs = n_bfs
        self.K = K
        self.D = 2 * np.sqrt(K)  # 临界阻尼 (Critical damping)
        self.alpha_s = alpha_s
        
        # 基函数中心均匀分布在 [0, 1]
        self.c = np.linspace(0, 1, n_bfs)
        # 基函数宽度，确保相邻基函数有约 1.5 倍的重叠
        self.h = np.ones(n_bfs) * (n_bfs - 1)**2 
        
        self.W = None      # 学习到的权重矩阵 (n_bfs, n_dims)
        self.y0 = None     # 初始状态
        self.g = None      # 目标状态
        self.tau = 1.0     # 时间缩放因子

    def train(self, t, y_demo, dy_demo, ddy_demo):
        """
        从演示数据中学习 DMP 权重
        """
        n_steps, n_dims = y_demo.shape
        self.y0 = y_demo[0]
        self.g = y_demo[-1]
        self.tau = t[-1]
        
        # 相位变量 s: 从 1 指数衰减到 0
        s = np.exp(-self.alpha_s * t / self.tau)
        
        # 【改进公式】目标强迫项 F_target (避免了除以 K*(g-y0) 导致的除零错误)
        # F_target = tau^2 * ddy + tau * D * dy - K * (g - y)
        F_target = (self.tau**2 * ddy_demo + 
                    self.tau * self.D * dy_demo - 
                    self.K * (self.g - y_demo))
        
        # 计算高斯基函数激活值 Psi: shape (n_steps, n_bfs)
        s_col = s[:, np.newaxis]
        c_row = self.c[np.newaxis, :]
        h_row = self.h[np.newaxis, :]
        Psi = np.exp(-h_row * (s_col - c_row)**2)
        
        # 归一化基函数
        Psi_sum = np.sum(Psi, axis=1, keepdims=True)
        
        # 强迫项公式包含一个乘数 s: F(s) = (sum(Psi_i * W_i) / sum(Psi_i)) * s
        # 因此我们需要拟合 F_target / s。防止 s=0 时除以零，设置一个极小值
        s_safe = np.where(s < 1e-4, 1e-4, s)
        F_target_scaled = F_target / s_safe[:, np.newaxis]
        
        # 使用局部加权回归 (Locally Weighted Regression) 求解权重 W
        self.W = np.zeros((self.n_bfs, n_dims))
        for j in range(self.n_bfs):
            psi_j = Psi[:, j]
            sum_psi_j = np.sum(psi_j)
            if sum_psi_j > 1e-10:
                for d in range(n_dims):
                    self.W[j, d] = np.sum(psi_j * F_target_scaled[:, d]) / sum_psi_j

    def run(self, duration, y0=None, g=None, tau=None, dt=0.01):
        """
        生成新的轨迹
        :param duration: 期望的执行总时间
        :param y0: 新的起点 (默认使用训练时的起点)
        :param g: 新的终点 (默认使用训练时的终点)
        :param tau: 时间缩放因子 (默认使用训练时的总时间)
        :param dt: 积分步长
        """
        if y0 is None: y0 = self.y0
        if g is None: g = self.g
        if tau is None: tau = self.tau
        
        n_steps = int(duration / dt) + 1
        t_eval = np.linspace(0, duration, n_steps)
        
        y = np.zeros((n_steps, len(y0)))
        v = np.zeros_like(y)
        y[0] = y0
        
        # 使用欧拉法进行数值积分
        for i in range(n_steps - 1):
            current_t = t_eval[i]
            s = np.exp(-self.alpha_s * current_t / tau)
            
            # 计算当前相位下的基函数激活值
            psi = np.exp(-self.h * (s - self.c)**2)
            psi_sum = np.sum(psi)
            
            if psi_sum < 1e-10:
                F_s = np.zeros_like(y0)
            else:
                # 计算非线性强迫项 F(s)
                F_s = (np.dot(psi, self.W) / psi_sum) * s
            
            # DMP 核心动力学方程
            # dv = (K * (g - y) - D * v + F_s) / tau
            # dy = v / tau
            dv = (self.K * (g - y[i]) - self.D * v[i] + F_s) / tau
            dy = v[i] / tau
            
            v[i+1] = v[i] + dv * dt
            y[i+1] = y[i] + dy * dt
            
        return t_eval, y


# ==========================================
# 1. 生成正弦曲线演示数据
# ==========================================
T_demo = 2.0          # 演示总时间 (秒)
dt = 0.01             # 时间步长
t = np.arange(0, T_demo + dt, dt)

# 假设 x 随时间线性变化，y 随时间呈正弦变化
x_demo = np.linspace(0, 2 * np.pi, len(t))
y_demo = np.sin(x_demo)

# 组合成 2D 轨迹 (N, 2)
y_demo_2d = np.vstack((x_demo, y_demo)).T

# 使用中心差分计算速度和加速度
dy_demo = np.gradient(y_demo_2d, dt, axis=0)
ddy_demo = np.gradient(dy_demo, dt, axis=0)


# ==========================================
# 2. 训练 DMP
# ==========================================
dmp = DMP(n_bfs=50, K=100.0)
dmp.train(t, y_demo_2d, dy_demo, ddy_demo)
print("DMP 训练完成！")


# ==========================================
# 3. 运行与泛化测试
# ==========================================
# 测试 1: 原始条件重现
t_orig, y_orig = dmp.run(duration=T_demo)

# 测试 2: 空间泛化 (改变起点和终点)
# 让 x 从 -1 走到 4*pi，y 从 -0.5 走到 0.5
new_y0 = np.array([-1.0, -0.5])
new_g = np.array([4 * np.pi, 0.5])
t_spatial, y_spatial = dmp.run(duration=T_demo, y0=new_y0, g=new_g)

# 测试 3: 时间泛化 (速度加快一倍，总时间缩短一半)
t_temporal, y_temporal = dmp.run(duration=T_demo / 2.0, tau=T_demo / 2.0)


# ==========================================
# 4. 可视化结果
# ==========================================
plt.figure(figsize=(14, 5))

# 图 1: XY 平面轨迹对比
plt.subplot(1, 3, 1)
plt.plot(y_demo_2d[:, 0], y_demo_2d[:, 1], 'k--', linewidth=2, label='Demo (Sine)')
plt.plot(y_orig[:, 0], y_orig[:, 1], 'b-', linewidth=2, label='DMP Original')
plt.plot(y_spatial[:, 0], y_spatial[:, 1], 'r-', linewidth=2, label='DMP New Start/Goal')
plt.plot(y_temporal[:, 0], y_temporal[:, 1], 'g-', linewidth=2, label='DMP Faster (0.5x Time)')
plt.scatter([y_demo_2d[0,0], y_demo_2d[-1,0]], [y_demo_2d[0,1], y_demo_2d[-1,1]], c='k', marker='o', s=50, zorder=5)
plt.scatter([new_y0[0], new_g[0]], [new_y0[1], new_g[1]], c='r', marker='x', s=50, zorder=5)
plt.title('XY Plane Trajectory')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)

# 图 2: X 随时间的变化
plt.subplot(1, 3, 2)
plt.plot(t, x_demo, 'k--', label='Demo X')
plt.plot(t_orig, y_orig[:, 0], 'b-', label='DMP X')
plt.plot(t_spatial, y_spatial[:, 0], 'r-', label='DMP X (New Goal)')
plt.plot(t_temporal, y_temporal[:, 0], 'g-', label='DMP X (Faster)')
plt.title('X vs Time')
plt.xlabel('Time (s)')
plt.ylabel('X')
plt.legend()
plt.grid(True)

# 图 3: Y 随时间的变化
plt.subplot(1, 3, 3)
plt.plot(t, y_demo, 'k--', label='Demo Y')
plt.plot(t_orig, y_orig[:, 1], 'b-', label='DMP Y')
plt.plot(t_spatial, y_spatial[:, 1], 'r-', label='DMP Y (New Goal)')
plt.plot(t_temporal, y_temporal[:, 1], 'g-', label='DMP Y (Faster)')
plt.title('Y vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Y')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
