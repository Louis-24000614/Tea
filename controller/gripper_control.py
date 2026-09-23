#!/usr/bin/env python3
"""
OmniPicker 夹爪纯 Python 控制库 (脱离 ROS 版)
依赖: pip install pyserial
"""

import serial
import time

class OmniPickerGripper:
    def __init__(self, port='/dev/ttyUSB0', baudrate=115200, node_id=0x01):
        """
        初始化夹爪控制器
        
        :param port: 【通信地址】串口设备路径 (如 Linux 的 '/dev/ttyUSB0' 或 Windows 的 'COM3')
        :param baudrate: 波特率，官方默认为 115200
        :param node_id: 夹爪的节点 ID，默认为 0x01
        """
        self.port = port
        self.baudrate = baudrate
        self.node_id = node_id
        
        # 业务阈值常量
        self.OPEN_POS_THRESHOLD = 220  # 0~255 标尺下，大于 220 认为“已张开”
        
        try:
            # 打开串口，设置超时时间防止死锁
            self.ser = serial.Serial(port=self.port, baudrate=self.baudrate, timeout=0.1)
            print(f"✅ 串口已就绪！通信地址: {self.port}")
        except serial.SerialException as e:
            print(f"❌ 串口打开失败 (地址: {self.port}): {e}")
            raise

    def _calc_checksum(self, data_bytes):
        """计算协议校验和"""
        return (~sum(data_bytes)) & 0xFF

    def _execute(self, target_pos, force, vel, acc, dec, timeout=8.0):
        """底层核心：打包协议、发送指令、轮询状态"""
        # 1. 浮点数映射到 0~255
        pos_hex = int(max(0.0, min(1.0, target_pos)) * 255)
        force_hex = int(max(0.0, min(1.0, force)) * 255)
        vel_hex = int(max(0.0, min(1.0, vel)) * 255)
        acc_hex = int(max(0.0, min(1.0, acc)) * 255)
        dec_hex = int(max(0.0, min(1.0, dec)) * 255)

        # 2. 组装 12 字节下行帧
        cmd = bytearray([
            0x41, 0x41, self.node_id, 0x00,
            pos_hex, force_hex, vel_hex, acc_hex, dec_hex,
            0x00, 0x00, 0x00
        ])
        cmd[11] = self._calc_checksum(cmd[2:11])

        is_closing = pos_hex < 128  # 判断意图：闭合还是张开

        # 3. 清空缓冲区并发送首次指令
        self.ser.reset_input_buffer()
        self.ser.write(cmd)
        time.sleep(0.1)  # 给夹爪 100ms 反应时间

        # 4. 轮询读取状态
        start_time = time.time()
        while (time.time() - start_time) < timeout:
            self.ser.write(cmd)  # 持续发包索要状态
            time.sleep(0.05)     # 等待 50ms

            if self.ser.in_waiting >= 12:
                raw = self.ser.read(self.ser.in_waiting)
                
                # 寻找帧头 0x41 0x41
                idx = raw.rfind(b'\x41\x41')
                if idx != -1 and (len(raw) - idx) >= 12:
                    frame = raw[idx:idx+12]
                    state = frame[4]  # 状态码
                    pos_fb = frame[5] # 当前位置反馈

                    # 判定逻辑
                    if state == 0x00:  # 到达目标
                        if is_closing and abs(pos_fb - pos_hex) <= 15:
                            return True, 'success'
                        if not is_closing and pos_fb >= self.OPEN_POS_THRESHOLD:
                            return True, 'open_success'
                            
                    elif state == 0x02:  # 堵转 (抓取成功)
                        if is_closing:
                            return True, 'grasped'
                        elif pos_fb >= self.OPEN_POS_THRESHOLD:
                            return True, 'open_success'
                            
                    elif state == 0x03:  # 掉落
                        return False, 'dropped'
                        
            time.sleep(0.03)

        # 超时容错
        if not is_closing:
            return True, 'open_timeout_pass'
        return False, 'timeout'

    # ================= 开放给业务层的 API =================

    def open(self, speed=0.8):
        """张开夹爪"""
        print("👉 命令夹爪：张开 🫱")
        return self._execute(target_pos=1.0, force=0.2, vel=speed, acc=0.5, dec=0.5)

    def close(self, force=0.5, speed=0.8):
        """闭合夹爪 (力控抓取)"""
        print(f"👉 命令夹爪：闭合抓取 ✊ (力度:{force})")
        return self._execute(target_pos=-0.4, force=force, vel=speed, acc=0.5, dec=0.5)

    def close_port(self):
        """安全关闭串口"""
        if hasattr(self, 'ser') and self.ser.is_open:
            self.ser.close()
            print("🔌 串口已关闭")


# ================= 独立运行测试 =================
# ================= 交互式运行测试 =================
if __name__ == '__main__':
    import sys
    
    # 兼容 Linux/Windows 的单字符读取函数
    def get_char():
        try:
            # Linux / MacOS
            import tty, termios
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setraw(sys.stdin.fileno())
                ch = sys.stdin.read(1)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            return ch
        except ImportError:
            # Windows
            import msvcrt
            return msvcrt.getch().decode('utf-8', errors='ignore')

    # 【注意】根据实际硬件修改通信地址！
    GRIPPER_PORT = '/dev/ttyUSB0' 
    
    try:
        gripper = OmniPickerGripper(port=GRIPPER_PORT)
        
        print("\n" + "="*40)
        print(" 🎮 OmniPicker 夹爪键盘控制模式就绪 🎮")
        print(" [o] : 张开夹爪 (Open)")
        print(" [c] : 闭合抓取 (Close)")
        print(" [q] : 退出程序 (Quit)")
        print("="*40 + "\n")

        while True:
            print("等待指令 >> ", end='', flush=True)
            char = get_char().lower()
            print(char) # 回显按下的键
            
            if char == 'o':
                print("\n--- 执行: 张开夹爪 ---")
                success, code = gripper.open(speed=0.5)
                print(f"结果: 成功={success}, 状态码={code}\n")
                
            elif char == 'c':
                print("\n--- 执行: 闭合抓取 ---")
                success, code = gripper.close(force=0.6, speed=0.5)
                print(f"结果: 成功={success}, 状态码={code}")
                if code == 'grasped':
                    print("🎉 完美！成功感知到物体并抓紧！")
                elif code == 'success':
                    print("⚠️ 夹爪完全闭合，未抓到任何物体 (空抓)。")
                print() # 换行
                
            elif char == 'q':
                print("\n👋 收到退出信号，正在安全退出...")
                break
                
            else:
                print("❌ 无效按键！请输入 'o', 'c' 或 'q'。\n")
                
    except Exception as e:
        print(f"\n💥 运行过程中发生异常: {e}")
        
    finally:
        gripper.close_port()
        print("🏁 程序已结束。")
