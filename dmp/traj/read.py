import math
import sys
import os
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

def quaternion_to_euler(x, y, z, w):
    """将四元数 (x, y, z, w) 转换为欧拉角 (roll, pitch, yaw)，单位为弧度"""
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)  # 使用 90 度防止越界
    else:
        pitch = math.asin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw

def extract_6dof_trajectory(bag_dir, output_csv):
    # 检查文件夹是否存在
    if not os.path.isdir(bag_dir):
        print(f"❌ 错误: 找不到文件夹 '{bag_dir}'。请确保传入的是包含 metadata.yaml 和 .db3 的文件夹路径。")
        return

    # 初始化 typestore (兼容大多数 ROS 2 版本，如 Humble/Foxy)
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    target_topic = '/rm_driver/udp_arm_position'

    print(f"📂 正在读取 bag 文件夹: {bag_dir}")
    with Reader(bag_dir) as reader:
        if target_topic not in reader.topics:
            print(f"❌ 错误: 在 bag 中未找到 topic '{target_topic}'")
            print(f"可用的 topics: {list(reader.topics.keys())}")
            return

        connections = [c for c in reader.connections if c.topic == target_topic]
        
        with open(output_csv, 'w') as f:
            # 写入 CSV 表头 (去掉了夹爪列)
            f.write("timestamp_sec,x,y,z,rx,ry,rz\n")
            
            msg_count = 0
            for connection, timestamp, rawdata in reader.messages(connections=connections):
                # 反序列化消息
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                
                # 1. 提取位置 (x, y, z)
                x = msg.position.x
                y = msg.position.y
                z = msg.position.z
                
                # 2. 提取姿态并转换为欧拉角 (rx, ry, rz)
                qx = msg.orientation.x
                qy = msg.orientation.y
                qz = msg.orientation.z
                qw = msg.orientation.w
                rx, ry, rz = quaternion_to_euler(qx, qy, qz, qw)
                
                # 3. 写入 CSV (时间戳从纳秒转换为秒，保留6位小数)
                f.write(f"{timestamp/1e9:.6f},{x:.6f},{y:.6f},{z:.6f},{rx:.6f},{ry:.6f},{rz:.6f}\n")
                msg_count += 1
                
    print(f"✅ 成功提取 {msg_count} 条 6 维位姿数据！")
    print(f"💾 已保存至: {os.path.abspath(output_csv)}")

if __name__ == "__main__":
    # 检查命令行参数
    if len(sys.argv) < 3:
        print("用法: python extract_6dof.py <bag文件夹路径> <输出csv路径>")
        print("示例: python extract_6dof.py ./rosbag2_2026_06_05-19_37_22_0 output.csv")
    else:
        bag_path = sys.argv[1]
        out_csv = sys.argv[2]
        extract_6dof_trajectory(bag_path, out_csv)
