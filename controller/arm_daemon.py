#!/usr/bin/env python3
"""
机械臂底层控制守护进程 (Daemon)
新增：CANFD 透传执行接口，用于连续发送 DMP/ProMP 轨迹点，避免逐点 movel 停顿。
注意：严禁使用 print() 输出到 stdout，所有日志必须使用 sys.stderr 或 logging，保证 stdout 是纯净的 JSON 管道。
"""
import sys
import json
import logging
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Empty
from geometry_msgs.msg import Pose
import threading
import time

logging.basicConfig(level=logging.INFO, stream=sys.stderr, format='[DAEMON] %(message)s')
try:
    from rm_ros_interfaces.msg import (
        Movel,
        Armstate,
        Cartepos,
        Carteposcustom,
        Jointpos,
        Jointposcustom,
    )
except ImportError:
    logging.error("找不到 rm_ros_interfaces，请确保已 source install/setup.bash")
    sys.exit(1)


def _make_pose(x, y, z, qx, qy, qz, qw) -> Pose:
    msg_pose = Pose()
    msg_pose.position.x = float(x)
    msg_pose.position.y = float(y)
    msg_pose.position.z = float(z)
    msg_pose.orientation.x = float(qx)
    msg_pose.orientation.y = float(qy)
    msg_pose.orientation.z = float(qz)
    msg_pose.orientation.w = float(qw)
    return msg_pose


class ArmDaemonNode(Node):
    def __init__(self):
        super().__init__('arm_daemon_node')

        self._current_state = None
        self._state_event = threading.Event()
        self._movel_result = None
        self._movel_event = threading.Event()

        # 常规运动接口
        self.movel_pub = self.create_publisher(Movel, '/rm_driver/movel_cmd', 10)
        self.get_state_pub = self.create_publisher(Empty, '/rm_driver/get_current_arm_state_cmd', 10)
        self.movep_canfd_pub = self.create_publisher(Cartepos, '/rm_driver/movep_canfd_cmd', 10)
        self.movep_canfd_custom_pub = self.create_publisher(
            Carteposcustom,
            '/rm_driver/movep_canfd_custom_cmd',
            10
        )
        self.movej_canfd_pub = self.create_publisher(Jointpos, '/rm_driver/movej_canfd_cmd', 10)
        self.movej_canfd_custom_pub = self.create_publisher(
            Jointposcustom,
            '/rm_driver/movej_canfd_custom_cmd',
            10
        )
        self.create_subscription(Bool, '/rm_driver/movel_result', self._movel_cb, 10)
        self.create_subscription(Armstate, '/rm_driver/get_current_arm_state_result', self._state_cb, 10)

        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()
        logging.info("ROS2 节点初始化完成，等待指令...")
    def _spin_loop(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

    def _movel_cb(self, msg: Bool):
        self._movel_result = msg.data
        self._movel_event.set()

    def _state_cb(self, msg: Armstate):
        self._current_state = msg
        self._state_event.set()

    def handle_get_pose(self, params: dict) -> dict:
        """获取当前末端位姿。"""
        state = self.handle_get_state(params)
        return {
            "x": state["x"], "y": state["y"], "z": state["z"],
            "qx": state["qx"], "qy": state["qy"], "qz": state["qz"], "qw": state["qw"],
        }
    def _wait_for_subscriber(self, pub, topic_name: str, timeout: float = 3.0):
        """
        等待 rm_driver 订阅 CANFD topic。
        防止前几个轨迹点刚发出去时底层还没接上。
        """
        start = time.time()
        while time.time() - start < timeout:
            if pub.get_subscription_count() > 0:
                logging.info(f"{topic_name} 已检测到 subscriber，准备发送 CANFD 点流")
                return True
            time.sleep(0.05)

        logging.warning(f"{topic_name} 在 {timeout:.1f}s 内未检测到 subscriber，仍继续发送")
        return False

    def _publish_movep_canfd_pose(
        self,
        pose,
        follow: bool = True,
        trajectory_mode: int = 0,
        radio: int = 0
    ):
        """
        发布单个笛卡尔 CANFD 高跟随位姿点。

        pose: [x, y, z, qx, qy, qz, qw]
        trajectory_mode:
            0 = 完全透传
            1 = 曲线拟合
            2 = 滤波
        """
        if pose is None or len(pose) != 7:
            raise ValueError(f"CANFD pose 必须是 7 维 [x,y,z,qx,qy,qz,qw]，当前为: {pose}")

        x, y, z, qx, qy, qz, qw = [float(v) for v in pose]

        # 四元数归一化，避免底层因为数值误差拒绝
        q_norm = (qx*qx + qy*qy + qz*qz + qw*qw) ** 0.5
        if q_norm < 1e-9:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        else:
            qx, qy, qz, qw = qx / q_norm, qy / q_norm, qz / q_norm, qw / q_norm

        msg = Carteposcustom()
        msg.pose = Pose()

        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z

        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw

        msg.follow = bool(follow)
        msg.trajectory_mode = int(trajectory_mode)
        msg.radio = int(radio)

        self.movep_canfd_custom_pub.publish(msg)

    def handle_movep_canfd_custom(self, params: dict) -> bool:
        """
        连续发布笛卡尔 CANFD 高跟随轨迹。
        """
        poses = params.get("poses", [])
        if not poses:
            raise ValueError("movep_canfd_custom 的 poses 不能为空")

        dt = float(params.get("dt", 0.04))
        follow = bool(params.get("follow", True))
        trajectory_mode = int(params.get("trajectory_mode", 0))
        radio = int(params.get("radio", 0))
        warmup_time = float(params.get("warmup_time", 1.0))

        if dt <= 0:
            raise ValueError(f"dt 必须大于 0，当前 dt={dt}")

        # 1. 等待 rm_driver 接上订阅
        self._wait_for_subscriber(
            self.movep_canfd_custom_pub,
            "/rm_driver/movep_canfd_custom_cmd",
            timeout=3.0
        )

        # 2. warmup：先原地发送第一个点，让底层进入 CANFD 跟随状态
        first_pose = poses[0]
        warmup_count = max(1, int(warmup_time / dt))

        logging.info(
            f"CANFD warmup: 原地发送 {warmup_count} 个点 | "
            f"dt={dt:.3f}s | mode={trajectory_mode} | radio={radio}"
        )

        for _ in range(warmup_count):
            self._publish_movep_canfd_pose(
                first_pose,
                follow=follow,
                trajectory_mode=trajectory_mode,
                radio=radio
            )
            time.sleep(dt)

        # 3. 正式发送轨迹
        logging.info(
            f"CANFD trajectory: 开始发送真实轨迹 | "
            f"点数={len(poses)} | dt={dt:.3f}s | mode={trajectory_mode} | radio={radio}"
        )

        for pose in poses:
            self._publish_movep_canfd_pose(
                pose,
                follow=follow,
                trajectory_mode=trajectory_mode,
                radio=radio
            )
            time.sleep(dt)

        logging.info("CANFD trajectory: 轨迹点发送完成")
        return True
    def handle_get_state(self, params: dict) -> dict:
        """获取当前末端位姿 + 关节角，后续做关节 CANFD/IK 时会用到。"""
        self._state_event.clear()
        self.get_state_pub.publish(Empty())

        if self._state_event.wait(timeout=3.0):
            p = self._current_state.pose
            return {
                "x": p.position.x,
                "y": p.position.y,
                "z": p.position.z,
                "qx": p.orientation.x,
                "qy": p.orientation.y,
                "qz": p.orientation.z,
                "qw": p.orientation.w,

                # 这些字段不同版本 rm_ros_interfaces 可能不完全一致，所以必须用 getattr 防止崩溃
                "joint": list(getattr(self._current_state, "joint", [])),
                "dof": int(getattr(
                    self._current_state,
                    "dof",
                    len(getattr(self._current_state, "joint", []))
                )),
                "arm_err": int(getattr(self._current_state, "arm_err", 0)),
                "sys_err": int(getattr(self._current_state, "sys_err", 0)),
            }
        raise TimeoutError("获取机械臂状态超时，请检查 rm_driver 是否正常运行")

    def handle_movel(self, params: dict) -> bool:
        """处理普通 Movel 请求。适合少量目标点，不适合密集 DMP 点。"""
        self._movel_event.clear()

        msg = Movel()
        msg.pose = _make_pose(
            params["x"], params["y"], params["z"],
            params["qx"], params["qy"], params["qz"], params["qw"]
        )
        msg.speed = int(params.get("speed", 20))
        msg.block = bool(params.get("block", True))
        msg.trajectory_connect = int(params.get("trajectory_connect", 0))
        self.movel_pub.publish(msg)

        if msg.block:
            if not self._movel_event.wait(timeout=params.get("timeout", 15.0)):
                raise TimeoutError("Movel 运动执行超时")
            if not self._movel_result:
                raise RuntimeError("Movel 运动执行失败 (底层返回 False)")

        return True


    def handle_movej_canfd_custom(self, params: dict) -> bool:
        """
        关节角 CANFD 高跟随透传。
        params["joints"]: [[j1,...,j6/7], ...]，单位 rad。
        真正要复现示教速度且最稳，后续应优先使用这个接口，但前提是 controller 有 IK 或学习的是关节轨迹。
        """
        joints = params.get("joints", [])
        if len(joints) < 11:
            raise ValueError("CANFD 透传至少需要连续发送 10 个以上关节点")

        dt = float(params.get("dt", 0.02))
        if dt < 0.002:
            raise ValueError("dt 不能小于 0.002 秒；RealMan 文档要求周期至少 2ms")

        follow = bool(params.get("follow", True))
        expand = float(params.get("expand", 0.0))
        trajectory_mode = int(params.get("trajectory_mode", 1))
        radio = int(params.get("radio", 30))
        dof = int(params.get("dof", len(joints[0])))
        warmup_count = int(params.get("warmup_count", 3))

        logging.info(
            f"开始 movej_canfd_custom 透传: points={len(joints)}, dt={dt}, dof={dof}, "
            f"follow={follow}, mode={trajectory_mode}, radio={radio}"
        )

        send_list = [joints[0]] * max(0, warmup_count) + joints

        next_time = time.perf_counter()
        for joint in send_list:
            if len(joint) < dof:
                raise ValueError(f"关节角维度不足：期望 dof={dof}, 实际 len={len(joint)}")

            msg = Jointposcustom()
            msg.joint = [float(v) for v in joint[:dof]]
            msg.follow = follow
            msg.expand = expand
            msg.trajectory_mode = trajectory_mode
            msg.radio = radio
            msg.dof = dof
            self.movej_canfd_custom_pub.publish(msg)

            next_time += dt
            sleep_time = next_time - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)

        logging.info("movej_canfd_custom 透传发送完成")
        return True


def send_response(response_dict: dict):
    sys.stdout.write(json.dumps(response_dict) + "\n")
    sys.stdout.flush()


def main():
    rclpy.init()
    daemon = ArmDaemonNode()
    time.sleep(0.5)

    send_response({"id": "init", "status": "success", "data": {"msg": "Daemon Ready"}})
    logging.info("守护进程已就绪，开始监听 stdin...")

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            req = {"id": "unknown"}
            try:
                req = json.loads(line)
                req_id = req.get("id", "unknown")
                action = req.get("action")
                params = req.get("params", {})

                logging.info(f"收到指令: action={action}, id={req_id}")

                if action == "get_pose":
                    result = daemon.handle_get_pose(params)
                    send_response({"id": req_id, "status": "success", "data": result})

                elif action == "get_state":
                    result = daemon.handle_get_state(params)
                    send_response({"id": req_id, "status": "success", "data": result})

                elif action == "movel":
                    result = daemon.handle_movel(params)
                    send_response({"id": req_id, "status": "success", "data": result})

                elif action == "movep_canfd_custom":
                    result = daemon.handle_movep_canfd_custom(params)
                    send_response({"id": req_id, "status": "success", "data": result})

                elif action == "movej_canfd_custom":
                    result = daemon.handle_movej_canfd_custom(params)
                    send_response({"id": req_id, "status": "success", "data": result})

                elif action == "shutdown":
                    logging.info("收到 shutdown 指令，准备退出...")
                    send_response({"id": req_id, "status": "success", "data": {"msg": "Shutting down"}})
                    break
                else:
                    raise ValueError(f"未知的 action: {action}")

            except Exception as e:
                logging.error(f"处理指令失败: {str(e)}")
                send_response({
                    "id": req.get("id", "unknown"),
                    "status": "error",
                    "error_msg": str(e)
                })

    except KeyboardInterrupt:
        logging.info("收到 KeyboardInterrupt，准备退出...")
    finally:
        daemon.destroy_node()
        rclpy.shutdown()
        logging.info("守护进程已安全关闭")


if __name__ == '__main__':
    main()
