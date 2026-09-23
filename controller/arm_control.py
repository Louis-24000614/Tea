#!/usr/bin/env python3
"""
机械臂高层控制 API (Conda 环境运行)
职责：提供 Pythonic、类型安全的 API，隐藏底层的 subprocess 和 JSON 通信细节。
"""
import subprocess
import json
import os
import uuid
import time
from dataclasses import dataclass
from typing import Optional

@dataclass
class Pose:
    """位姿数据结构，提供完美的 IDE 自动补全"""
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float

class ArmAPI:
    def __init__(self, daemon_script_path: str, system_python_path: str = "/usr/bin/python3"):
        """
        初始化 API，并自动在后台拉起守护进程。
        
        :param daemon_script_path: arm_daemon.py 的绝对路径
        :param system_python_path: 系统 Python 解释器路径 (必须包含 rclpy)
        """
        self.daemon_path = os.path.abspath(daemon_script_path)
        self.system_python = system_python_path
        
        # 启动子进程，建立 stdin/stdout 管道
        # stderr=subprocess.PIPE 确保底层日志不会污染当前终端，或者可以设为 subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [self.system_python, self.daemon_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, # 捕获底层日志，必要时可打印
            text=True,
            bufsize=1 # 行缓冲
        )
        
        # 等待底层发送 Ready 信号
        try:
            ready_line = self.proc.stdout.readline()
            res = json.loads(ready_line)
            if res.get("status") != "success":
                raise RuntimeError(f"机械臂守护进程启动失败: {res}")
        except json.JSONDecodeError:
            # 如果读到非 JSON，说明底层报错了，读取 stderr 看看
            err = self.proc.stderr.read()
            raise RuntimeError(f"守护进程输出异常，非 JSON 格式。底层错误:\n{err}")
            
        print("✅ 机械臂底层通信已建立 (Conda 环境纯净运行)")

    def _call(self, action: str, params: dict = None, timeout: float = 20.0) -> dict:
        """核心通信方法：发送 JSON 并阻塞等待匹配的响应"""
        req_id = str(uuid.uuid4())
        request = {
            "id": req_id,
            "action": action,
            "params": params or {}
        }
        
        # 1. 发送请求
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        
        # 2. 轮询读取响应，直到匹配到对应的 req_id
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("机械臂守护进程意外退出！")
                
            line = self.proc.stdout.readline()
            if not line:
                time.sleep(0.05)
                continue
                
            try:
                res = json.loads(line)
                if res.get("id") == req_id:
                    if res.get("status") == "error":
                        raise RuntimeError(f"底层执行失败: {res.get('error_msg')}")
                    return res.get("data")
                else:
                    # 收到了其他请求的响应或日志，忽略 (理论上不应发生，因为 daemon 保证了纯净)
                    continue
            except json.JSONDecodeError:
                print(f"[WARN] 收到非 JSON 响应: {line.strip()}")
                continue
                
        raise TimeoutError(f"等待动作 '{action}' 响应超时 ({timeout}s)")

    def get_current_pose(self) -> Pose:
        """获取当前机械臂末端位姿"""
        data = self._call("get_pose", timeout=5.0)
        return Pose(**data)

    def movel(
    self,
    x: float,
    y: float,
    z: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    speed: int = 20,
    trajectory_connect: int = 0,
    timeout: float = 15.0
    ) -> bool:
        """
        发送笛卡尔空间直线运动指令

        :param trajectory_connect:
            0：普通单段运动
            1：尝试开启轨迹连续/融合，是否真正生效取决于 arm_daemon.py 和底层机械臂 SDK 是否支持
        """
        params = {
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "qx": float(qx),
            "qy": float(qy),
            "qz": float(qz),
            "qw": float(qw),
            "speed": int(speed),
            "timeout": float(timeout),
            "trajectory_connect": int(trajectory_connect)
        }

        self._call("movel", params, timeout=timeout + 2.0)
        return True
    def movep_canfd_custom(
        self,
        poses,
        dt: float = 0.04,
        follow: bool = True,
        trajectory_mode: int = 0,
        radio: int = 0,
        warmup_time: float = 1.0,
        timeout: float = 1000.0
    ) -> bool:
        params = {
            "poses": [[float(v) for v in pose] for pose in poses],
            "dt": float(dt),
            "follow": bool(follow),
            "trajectory_mode": int(trajectory_mode),
            "radio": int(radio),
            "warmup_time": float(warmup_time),
        }

        total_time = len(poses) * dt + warmup_time
        self._call(
            "movep_canfd_custom",
            params,
            timeout=max(timeout, total_time + 5.0)
        )
        return True
    def close(self):
        """优雅关闭守护进程"""
        try:
            self._call("shutdown", timeout=2.0)
        except:
            pass # 忽略关闭时的任何错误
        
        self.proc.terminate()
        self.proc.wait(timeout=3.0)
        print("🔌 机械臂通信已安全关闭")

    # 支持 with 语法，确保异常时也能自动关闭
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ================= 独立运行测试 (在 Conda 环境中运行此文件) =================
if __name__ == '__main__':
    # 👇 替换为你实际的 arm_daemon.py 路径
    DAEMON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_daemon.py")
    
    # 使用 with 语句，确保即使代码报错或 Ctrl+C，底层进程也会被干净地杀掉
    with ArmAPI(DAEMON_PATH) as arm:
        print("\n1. 正在获取当前位姿...")
        current_pose = arm.get_current_pose()
        print(f"   当前位姿: x={current_pose.x:.4f}, y={current_pose.y:.4f}, z={current_pose.z:.4f}")
        
        print("\n2. 正在命令机械臂沿 X 轴前进 3cm (0.03m)...")
        try:
            success = arm.movel(
                x=current_pose.x + 0.03, 
                y=current_pose.y, 
                z=current_pose.z,
                qx=current_pose.qx, qy=current_pose.qy, qz=current_pose.qz, qw=current_pose.qw,
                speed=20
            )
            if success:
                print("   🎉 运动指令执行成功！")
        except Exception as e:
            print(f"   ❌ 运动失败: {e}")
