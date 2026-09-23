import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import re
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from controller.camera import Camera
from controller.gripper_control import OmniPickerGripper
from controller.arm_control import ArmAPI
from yolow.yoloworld import YOLOWorldPredictor
from vision_3d import Vision3DProcessor
from llm import LLMDecisionMaker
from action import ActionExecutor
from speech.asr_once_action import listen_and_transcribe_once
import time
import threading

def convert_llm_actions_to_main_actions(actions):
    """
    llm.py 输出一般是 teapot / cup1 / cup2 / cup3 / cup4。
    主程序执行器上下文里是 teapot1 / teacup1 / teacup2 ...
    所以这里统一做一次名称转换。
    """
    if not actions:
        return []

    replace_map = {
        "teapot": "teapot1",
        "cup1": "teacup1",
        "cup2": "teacup2",
        "cup3": "teacup3",
        "cup4": "teacup4",
    }

    converted = []

    for action in actions:
        line = str(action).strip().replace(" ", "")
        if not line:
            continue

        # 兼容用户口头说的 pour_new1：代码执行器里真实动作名是 pour_new。
        # 这里只做名称归一化，不改 action.py 的动作实现。
        line = re.sub(r"^pour_new1\(", "pour_new(", line)

        for old, new in replace_map.items():
            line = re.sub(rf"\b{old}\b", new, line)
        converted.append(line)

    return converted


def build_llm_object_records(object_records):
    """
    给 llm.py 使用的识别结果副本，不改变主程序执行用的 object_records / exec_context。

    原因：
    - 视觉模块类别叫 teacup，执行器用 teacup1。
    - 你的 llm.py 教师 Prompt 里叫 cup1/cup2/cup3/cup4。
    - 所以传给 llm.py 前，把 teacup1 临时映射成 cup1。
    """
    llm_records = []

    for obj in object_records:
        item = dict(obj)
        cls_name = item.get("cls", "")
        cls_id = item.get("cls_id", "")

        if cls_name == "teacup":
            item["cls"] = "cup"
            match = re.match(r"teacup(\d+)$", cls_id)
            if match:
                item["cls_id"] = f"cup{match.group(1)}"

        elif cls_name == "teapot":
            item["cls"] = "teapot"
            item["cls_id"] = "teapot"

        llm_records.append(item)

    return llm_records


def sort_teacups_left_to_right(object_records):
    """
    按左右顺序重新排列茶杯。

    语音/LLM 里默认：cup1、cup2、cup3、cup4 是从左到右。
    当前真机坐标里暂按 Y 轴排序：Y 小的一侧为左，Y 大的一侧为右。

    如果现场发现左右编号反了，把 reverse 改成 True。
    如果现场发现不是 Y 轴决定左右，把 axis 改成 0。
    """
    axis = 1
    reverse = False

    teacups = [obj for obj in object_records if obj.get("cls") == "teacup"]
    others = [obj for obj in object_records if obj.get("cls") != "teacup"]

    teacups = sorted(
        teacups,
        key=lambda obj: float(obj["center_3d"][axis]),
        reverse=reverse,
    )

    print("\n📌 茶杯左右编号结果：")
    for idx, obj in enumerate(teacups, start=1):
        print(f"   teacup{idx}: center_3d={obj['center_3d']}")

    return others + teacups


def get_rightmost_teacup_key(exec_context: dict) -> str:
    """
    根据当前执行上下文找到最右边茶杯的 key。

    约定：
    - sort_teacups_left_to_right() 已经按从左到右给茶杯编号；
    - 因此 teacup 编号最大的那个，就是当前场景中的最右边茶杯。

    这里只用于把凤凰三点头 pour_new2 的展示目标固定到最右边茶杯，
    不改变 action.py 中 pour_new2 的动作实现、函数定义和参数。
    """
    if not exec_context:
        return ""

    teacup_keys = []
    for key in exec_context.keys():
        match = re.match(r"^teacup(\d+)$", str(key))
        if match:
            teacup_keys.append((int(match.group(1)), str(key)))

    if not teacup_keys:
        return ""

    teacup_keys.sort(key=lambda item: item[0])
    return teacup_keys[-1][1]


def force_pour_new2_target_to_rightmost_teacup(actions, exec_context: dict):
    """
    将所有 pour_new2(...) 的目标茶杯统一修正为当前场景最右边茶杯。

    背景：
    - pour_new2 对应茶艺礼仪“凤凰三点头”；
    - 现场展示要求凤凰三点头固定在最右边茶杯上进行；
    - 这里仅在 LLM 输出动作序列之后做目标杯归一化，
      不修改原有 ActionExecutor / action.py 的任何动作逻辑。
    """
    if not actions:
        return []

    rightmost_teacup = get_rightmost_teacup_key(exec_context)
    if not rightmost_teacup:
        print("⚠️ 未找到 teacup 编号，无法固定 pour_new2 到最右边茶杯，保持 LLM 原输出。")
        return actions

    fixed_actions = []

    for action in actions:
        line = str(action).strip().replace(" ", "")
        match = re.match(r"^(pour_new2)\((.*)\)$", line)

        if not match:
            fixed_actions.append(line)
            continue

        name, arg_str = match.groups()
        args = [a.strip() for a in arg_str.split(",") if a.strip()]

        old_target = args[0] if args else ""
        if args:
            args[0] = rightmost_teacup
        else:
            args = [rightmost_teacup]

        fixed_line = f"{name}({','.join(args)})"

        if old_target != rightmost_teacup:
            print(
                "   🔧 凤凰三点头目标杯固定为最右边茶杯: "
                f"{old_target or '未指定'} -> {rightmost_teacup}"
            )

        fixed_actions.append(fixed_line)

    return fixed_actions


def ensure_move_above_before_pour_new2(actions):
    """
    确保执行凤凰三点头 pour_new2(...) 前，先移动到对应茶杯上方。

    说明：
    - 只在动作序列层面插入/补齐 move_arm_above(target)；
    - 不修改 action.py 中 pour_new2 的动作实现、函数定义和参数；
    - 如果 pour_new2 前一条已经是同一目标杯的 move_arm_above(target)，则不重复插入。
    """
    if not actions:
        return []

    fixed_actions = []

    for action in actions:
        line = str(action).strip().replace(" ", "")
        match = re.match(r"^pour_new2\((.*)\)$", line)

        if not match:
            fixed_actions.append(line)
            continue

        arg_str = match.group(1)
        args = [a.strip() for a in arg_str.split(",") if a.strip()]
        target = args[0] if args else ""

        if not target:
            fixed_actions.append(line)
            continue

        required_move = f"move_arm_above({target})"
        prev_action = fixed_actions[-1] if fixed_actions else ""

        if prev_action != required_move:
            print(
                "   🔧 凤凰三点头前置动作补齐: "
                f"先执行 {required_move}，再执行 {line}"
            )
            fixed_actions.append(required_move)

        fixed_actions.append(line)

    return fixed_actions


EXIT_COMMANDS = [
    "结束任务",
    "停止任务",
    "停止",
    "退出程序",
    "退出",
    "不用了",
    "结束",
]


def is_exit_command(user_demand: str) -> bool:
    """判断用户是否希望结束连续语音任务循环。"""
    text = str(user_demand or "").strip().replace(" ", "")
    if not text:
        return False
    return any(cmd in text for cmd in EXIT_COMMANDS)


def _main_obj_to_llm_obj_name(obj_name: str) -> str:
    """把主程序执行器里的 teacup1/teapot1 名称转成 LLM 更容易理解的 cup1/teapot。"""
    name = str(obj_name or "").strip()
    if name == "teapot1":
        return "teapot"
    match = re.match(r"teacup(\d+)$", name)
    if match:
        return f"cup{match.group(1)}"
    return name


def _parse_action_name_and_args(action_str: str):
    """轻量解析动作名和参数；只用于更新会话状态，不参与动作执行决策。"""
    match = re.match(r"(\w+)\((.*)\)", str(action_str or "").strip())
    if not match:
        return "", []
    name, arg_str = match.groups()
    args = [a.strip() for a in arg_str.split(",") if a.strip()]
    return name, args


def safe_get_arm_state_text(arm) -> str:
    """读取当前机械臂末端位姿，作为 LLM 的连续任务上下文。失败时不影响主流程。"""
    try:
        pose = arm.get_current_pose()
        quat = np.asarray([
            float(pose.qx), float(pose.qy), float(pose.qz), float(pose.qw)
        ], dtype=float)
        quat = quat / max(np.linalg.norm(quat), 1e-9)
        euler = R.from_quat(quat).as_euler("xyz")
        return (
            f"当前机械臂末端 link 位姿："
            f"pos=[{float(pose.x):.4f}, {float(pose.y):.4f}, {float(pose.z):.4f}], "
            f"quat=[{quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f}], "
            f"euler=[{euler[0]:.4f}, {euler[1]:.4f}, {euler[2]:.4f}]。"
        )
    except Exception as e:
        return f"当前机械臂末端位姿读取失败：{e}。"


def build_session_state_text(session_state: dict, arm_state_text: str) -> str:
    """把连续执行状态转成自然语言，交给 LLM 理解当前不是初始状态。"""
    round_idx = int(session_state.get("round_idx", 1))
    teapot_in_gripper = bool(session_state.get("teapot_in_gripper", False))
    last_user_demand = session_state.get("last_user_demand") or "无"
    last_target = session_state.get("last_target") or "无"
    successful_actions = session_state.get("successful_actions", [])[-12:]
    poured_records = session_state.get("poured_records", [])[-12:]

    if successful_actions:
        action_text = "\n".join([f"  - {a}" for a in successful_actions])
    else:
        action_text = "  - 暂无"

    if poured_records:
        poured_text = "\n".join([f"  - {r}" for r in poured_records])
    else:
        poured_text = "  - 暂无"

    held_text = "已抓取，茶壶仍在夹爪中" if teapot_in_gripper else "未抓取或未知"

    return f"""【连续任务当前状态】
这是第 {round_idx} 轮语音任务，不一定是初始状态。你必须结合这里的状态决定动作序列。
- 茶壶状态：{held_text}。
- 最近一次用户需求：{last_user_demand}
- 最近一次目标杯：{_main_obj_to_llm_obj_name(last_target)}
- {arm_state_text}
- 最近成功执行过的动作：
{action_text}
- 已完成的倒水/茶艺记录：
{poured_text}

重要约束：
1. 如果茶壶状态是“已抓取，茶壶仍在夹爪中”，且用户只是要求继续给某个杯子倒水或展示茶艺，就不要再次输出 move_arm_to(teapot) 和 grasp(teapot)。
2. 如果茶壶状态是“未抓取或未知”，而用户要求倒水或茶艺展示，则需要先输出 move_arm_to(teapot) 和 grasp(teapot)。
3. 你只负责根据当前状态输出下一步需要执行的动作序列，不要解释。"""


def update_session_state_after_actions(session_state: dict, actions, results, user_demand: str):
    """
    根据实际成功执行的动作更新连续任务状态。
    这里只记录状态，不改变 ActionExecutor 的任何执行逻辑。
    """
    session_state["last_user_demand"] = user_demand

    for action, ok in zip(actions, results):
        if not ok:
            continue

        action_clean = str(action).strip()
        session_state.setdefault("successful_actions", []).append(action_clean)
        session_state["successful_actions"] = session_state["successful_actions"][-30:]

        name, args = _parse_action_name_and_args(action_clean)
        if not name:
            continue

        obj = args[0] if args else ""
        obj_for_llm = _main_obj_to_llm_obj_name(obj)

        if name == "grasp" and obj in ["teapot1", "teapot"]:
            session_state["teapot_in_gripper"] = True
            session_state["last_target"] = obj

        elif name == "release":
            session_state["teapot_in_gripper"] = False
            session_state["last_target"] = obj

        elif name in ["move_arm_to", "move_arm_above"]:
            if obj:
                session_state["last_target"] = obj

        elif name == "pour":
            coef = "1.0"
            if len(args) >= 2:
                coef = args[1]
            session_state["last_target"] = obj
            session_state.setdefault("poured_records", []).append(
                f"已对 {obj_for_llm} 执行普通倒水 pour，倒水系数约为 {coef}"
            )

        elif name in ["pour_new", "pour_new1"]:
            cups = [_main_obj_to_llm_obj_name(a) for a in args]
            session_state["last_target"] = obj if obj else session_state.get("last_target")
            session_state.setdefault("poured_records", []).append(
                f"已执行茶艺动作：关公巡城 pour_new，涉及茶杯 {', '.join(cups)}"
            )

        elif name == "pour_new2":
            session_state["last_target"] = obj
            session_state.setdefault("poured_records", []).append(
                f"已执行茶艺动作：凤凰三点头 pour_new2，目标茶杯 {obj_for_llm}"
            )

        session_state["poured_records"] = session_state.get("poured_records", [])[-30:]
# 💡 1. 丢进去三个全局变量和一个简单预览函数
# 💡 改动 1：不用 global 变量，用一个共享列表传参，绕过 Python 的全局作用域锁
# 💡 共享列表现在准备 4 个坑位：[frame, depth, intrinsics, yolo_frame]
def _simple_preview(cam, share_list):
    cv2.namedWindow("Live Preview", cv2.WINDOW_AUTOSIZE)
    while True:
        try:
            f, d, i = cam.get_frames()
            if f is not None:
                share_list[0] = f
                share_list[1] = d
                share_list[2] = i
                cv2.imshow("Live Preview", share_list[0]) # 显示实时画面
                
            # 💡 由这个负责 GUI 的线程，统一把主线程画好的 YOLO 图片弹出来！绝对不死锁！
            if len(share_list) > 3 and share_list[3] is not None:
                cv2.imshow("YOLO Result", share_list[3])
                
            cv2.waitKey(10)
        except Exception:
            time.sleep(0.05)

def main():
    cam = None
    arm = None

    # ================= 1. 初始化硬件与算法模块 =================
    print("🚀 正在初始化真机硬件...")

    # 1.1 初始化 RealSense 相机
    cam = Camera(width=640, height=480, fps=30)
    intrinsics = cam.get_intrinsics()

    # 💡 创建一个带 3 个占位符的列表：[frame, depth, intrinsics]
    # 初始化占位：加上第4个坑位，专门给 YOLO 留着
    camera_data = [None, None, None, None] 
    threading.Thread(target=_simple_preview, args=(cam, camera_data), daemon=True).start()
    print("⏳ 等待摄像头画面就绪...")
    while camera_data[0] is None: 
        time.sleep(0.1)
    # 1.2 初始化机械臂 API
    project_root = Path(__file__).resolve().parent
    DAEMON_PATH = str(project_root / "controller" / "arm_daemon.py")
    arm = ArmAPI(DAEMON_PATH)

    
    
    # 1.3 初始化 AI 算法模块
    yolow = YOLOWorldPredictor()
    llm = LLMDecisionMaker()

    # ================= 2. 加载手眼标定矩阵 (Eye-in-Hand) =================
    CALIB_FILE = str(project_root / "charuco_eye_in_hand.json")
    try:
        with open(CALIB_FILE, "r") as f:
            calib_data = json.load(f)
        # 提取 PARK 方法的标定矩阵 (T_cam2ee: 相机系 -> 末端法兰系)
        T_cam2ee = np.array(calib_data["T_link6_camera"], dtype=np.float32)
        print(f"✅ 成功加载手眼标定矩阵 (PARK 方法):\n{T_cam2ee}")
    except Exception as e:
        print(f"❌ 加载标定文件失败: {e}")
        if arm is not None:
            arm.close()
        if cam is not None:
            cam.close()
        return -1

    # ================= 3. 采集 RGB & Depth (真机版) =================
    print("📸 正在采集 RGB-D 数据... (请确保机械臂处于拍照姿态)")
    frame = camera_data[0]
    depth_map = camera_data[1]
    real_intrinsics = camera_data[2]

    if frame is None or depth_map is None:
        print("❌ 相机获取数据失败")
        arm.close()
        cam.close()
        return -1

    print(f" [诊断] 对齐后的深度图内参: fx={real_intrinsics['fx']:.2f}, fy={real_intrinsics['fy']:.2f}")
    print(f" [诊断] 对齐后的深度图分辨率: {real_intrinsics['width']} x {real_intrinsics['height']}")

    # ================= 4. 初始化 3D 处理器 (传入真实内参) =================
    processor_3d = Vision3DProcessor(
        width=real_intrinsics["width"],
        height=real_intrinsics["height"],
        fx=real_intrinsics["fx"],
        fy=real_intrinsics["fy"],
        cx=real_intrinsics["cx"],
        cy=real_intrinsics["cy"],
        z_min=0.1,
        z_max=1.5,
        is_sim=False,
    )

    # ================= 5. 获取相机真实外参 (Eye-in-Hand 核心逻辑) =================
    print("🦾 正在获取机械臂实时位姿以计算相机外参...")
    try:
        # 获取机械臂末端当前的位姿 (x, y, z, qx, qy, qz, qw)
        pose = arm.get_current_pose()

        # 将四元数转换为 3x3 旋转矩阵
        rot_mat = R.from_quat([pose.qx, pose.qy, pose.qz, pose.qw]).as_matrix()

        # 构建机械臂末端到基座的变换矩阵 (T_ee2base)
        T_ee2base = np.eye(4)
        T_ee2base[:3, :3] = rot_mat
        T_ee2base[:3, 3] = [pose.x, pose.y, pose.z]

        # 计算相机到基座的绝对位姿 (T_cam2base)
        # 公式: T_cam2base = T_ee2base * T_cam2ee
        T_cam2base = T_ee2base @ T_cam2ee

        # 在真机中，机械臂基座就是“世界坐标系”
        T_sim_sensor2world = T_cam2base
        print(
            "✅ 外参计算完成 "
            f"(相机在基座坐标系下的位置: X:{T_cam2base[0, 3]:.3f} "
            f"Y:{T_cam2base[1, 3]:.3f} Z:{T_cam2base[2, 3]:.3f})"
        )

    except Exception as e:
        print(f"❌ 获取机械臂位姿失败: {e}")
        arm.close()
        cam.close()
        return -1

    # ================= 6. 2D 视觉推理 =================
    DETECT_CLASSES = ["teacup", "teapot"]
    CONF_THRESH = 0.25

    print("DEBUG 🟡 开始执行 yolow.predict_frame...")
    results = yolow.predict_frame(frame, DETECT_CLASSES, conf=CONF_THRESH)
    
    # 💡 别调用自带的阻塞函数了：# yolow.visualize_results(results, frame)
    
    res = results[0]
    
    # ======= 💡 优雅保留：把检测框画好后，直接塞回共享列表 =======
    # ======= 💡 自己把检测框画好，丢给后台线程去显示 =======
    if res.boxes is not None:
        plot_frame = frame.copy()
        cls_ids = res.boxes.cls.int().cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        xyxys = res.boxes.xyxy.cpu().numpy()
        
        for i in range(len(cls_ids)):
            if confs[i] >= CONF_THRESH:
                x1, y1, x2, y2 = map(int, xyxys[i])
                name = res.names[int(cls_ids[i])]
                cv2.rectangle(plot_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(plot_frame, f"{name} {confs[i]:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 💡 主线程绝对不碰 cv2.imshow！直接塞进列表的第 4 个坑位
        camera_data[3] = plot_frame
        print("🖼️ [视觉反馈] YOLO 识别框已发送至后台渲染。")
    # ========================================================

    mask_records = []
    print("DEBUG 🟡 开始处理 masks 数据...")
    if res.masks is not None and res.boxes is not None:
        masks_np = res.masks.data.cpu().numpy()
        cls_ids = res.boxes.cls.int().cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for i in range(len(cls_ids)):
            if confs[i] >= CONF_THRESH:
                cls_name = res.names[int(cls_ids[i])]
                mask_2d = masks_np[i].astype(bool)
                mask_records.append({"cls": cls_name, "mask": mask_2d, "conf": float(confs[i])})

    # ================= 7. 3D 重建 & 坐标系转换 =================
    pts_cam_full, valid_mask = processor_3d.reconstruct_point_cloud(depth_map)
    pts_world_full = processor_3d.apply_coordinate_transform(pts_cam_full, T_sim_sensor2world)

    # ================= 8. 掩码过滤 & 质心提取 =================
    object_records = processor_3d.extract_object_centroids(mask_records, pts_world_full, valid_mask)

    print("\n=== 📦 3D 场景结构化输出 (相对于机械臂基座) ===")
    for obj in object_records:
        x, y, z = obj["center_3d"]
        print(f"🏷️ {obj['cls']:<8} | 有效点: {obj['num_points']:<5} | 基座坐标: [{x:.3f}, {y:.3f}, {z:.3f}] m")

    # ================= 8.1 组装执行上下文 =================
    print("\n🚀 正在提取物体局部点云并组装执行上下文...")

    # 准备颜色 (转换为 [0, 1] float 范围)
    colors_float = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # 定义有效深度掩码
    depth_valid_mask = (depth_map > 0.1) & (depth_map < 1.5)

    # 构建执行上下文 (Context)
    # action.py 中读取的 key 是 'T_cam2world'，所以这里必须用这个名字
    exec_context = {"T_cam2world": T_sim_sensor2world}

    # 茶杯先按左右排序，再分配 teacup1 / teacup2 / teacup3 / teacup4
    object_records = sort_teacups_left_to_right(object_records)

    # 遍历已识别的物体，提取对应的相机系点云
    counter = defaultdict(int)
    for obj in object_records:
        counter[obj["cls"]] += 1
        obj["cls_id"] = f"{obj['cls']}{counter[obj['cls']]}"

        mask_2d = obj["mask"]
        combined_mask = mask_2d & depth_valid_mask

        # 利用全图点云直接切片
        obj_pts = pts_cam_full[combined_mask]
        obj_colors = colors_float[combined_mask]

        obj_id = obj["cls_id"]
        exec_context[obj_id] = {
            "center_3d": obj["center_3d"],
            "pts_cam": obj_pts,
            "colors_cam": obj_colors,
        }
        print(f"🔖 已缓存 {obj_id} 点云: {len(obj_pts)} 点 | 基座坐标: {obj['center_3d']}")

    # ================= 9. 点云可视化调试 =================
    # 正式语音运行时建议保持 False，避免 Open3D 窗口阻塞后续 ASR。
    VISUALIZE_POINT_CLOUD = False

    if VISUALIZE_POINT_CLOUD:
        try:
            import open3d as o3d

            pts_valid = pts_world_full[valid_mask]
            cloud_bg = o3d.geometry.PointCloud()
            cloud_bg.points = o3d.utility.Vector3dVector(pts_valid.astype(np.float64))
            cloud_bg.paint_uniform_color([0.7, 0.7, 0.7])

            # 添加机械臂基座坐标系
            axis_base = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])

            # 添加相机坐标系 (直观看看相机在哪)
            axis_cam = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
            axis_cam.transform(T_cam2base.astype(np.float64))

            cloud_objects = []
            colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            for idx, obj in enumerate(object_records):
                mask_2d = obj["mask"]
                pts_obj = pts_world_full[mask_2d & valid_mask]
                if len(pts_obj) == 0:
                    continue
                cloud_obj = o3d.geometry.PointCloud()
                cloud_obj.points = o3d.utility.Vector3dVector(pts_obj.astype(np.float64))
                cloud_obj.paint_uniform_color(colors[idx % len(colors)])
                cloud_objects.append(cloud_obj)

            print("🖼️ 启动 Open3D 可视化... (红色=X, 绿色=Y, 蓝色=Z)")
            o3d.visualization.draw_geometries(
                [cloud_bg, *cloud_objects, axis_base, axis_cam],
                window_name="RealSense 3D PointCloud (Base Frame)",
                width=1280,
                height=720,
            )

        except ImportError:
            print("💡 未安装 open3d，请运行: pip install open3d")

    # ================= 10. 连续语音识别 + llm.py 决策 + 动作执行 =================
    # USE_ASR=True：每轮执行完后重新进入语音识别，等待下一条命令。
    # 如果现场调试不方便说话，可临时改成 False，用键盘输入模拟语音文本。
    USE_ASR = True
    DEBUG_MODE = False

    gripper = None

    try:
        # 初始化夹爪 (请确认端口号是 /dev/ttyUSB0)
        print("🔌 正在初始化串口夹爪...")
        gripper = OmniPickerGripper(port="/dev/ttyUSB0", baudrate=115200)

        anygrasp_cfg = {
            "max_gripper_width": 0.1,
            "gripper_height": 0.03,
            "top_down_grasp": False,
            "debug": True,
        }

        # 实例化真机执行器：传入 arm 和 gripper
        executor = ActionExecutor(
            arm_api=arm,
            gripper_controller=gripper,
            processor_3d=processor_3d,
            anygrasp_cfg=anygrasp_cfg,
            gripper_length_offset=0.15,
        )

        # 给 llm.py 使用 cup1/cup2 命名；主程序执行上下文仍然保留 teacup1/teacup2。
        # 场景识别仍保持一次，不破坏原来的视觉与执行上下文构建逻辑。
        llm_object_records = build_llm_object_records(object_records)

        # 连续任务状态：只用于提示 LLM 当前状态，不直接替 LLM 写死动作决策。
        session_state = {
            "round_idx": 1,
            "teapot_in_gripper": False,
            "last_user_demand": "",
            "last_target": "",
            "successful_actions": [],
            "poured_records": [],
        }

        if DEBUG_MODE:
            print("\n🔧 [DEBUG] 使用硬编码动作序列测试执行器...（如需连续语音，请设置 DEBUG_MODE=False）")
            debug_actions = [
                'move_arm_to(teapot1)',
                'grasp(teapot1)',
                'move_arm_above(teacup3)',
                'pour_new2(teacup3)',
            ]
            debug_actions = force_pour_new2_target_to_rightmost_teacup(debug_actions, exec_context)
            debug_actions = ensure_move_above_before_pour_new2(debug_actions)
            print(f"🎯 模拟动作序列: {debug_actions}")
            results = executor.execute_sequence(debug_actions, exec_context)
            update_session_state_after_actions(session_state, debug_actions, results, "DEBUG 硬编码测试")
        else:
            print("\n🎙️ 已进入连续语音任务模式。")
            print("   说出任务后会执行动作；执行完会再次进入语音识别。")
            print("   可说：结束任务 / 停止 / 退出程序，用于安全退出循环。")

            while True:
                actions = []
                user_demand = ""

                print(f"\n{'='*24} 第 {session_state['round_idx']} 轮语音任务 {'='*24}")

                try:
                    if USE_ASR:
                        print("\n🎙️ 等待语音命令...")
                        user_demand = listen_and_transcribe_once()
                    else:
                        user_demand = input(
                            "\n🗣️ 请输入用户需求 "
                            "(如: 最右边的倒少点/展示茶艺礼仪/结束任务): "
                        ).strip()

                    if not user_demand:
                        print("⚠️ 当前语音/输入为空，本轮跳过，继续等待下一条命令。")
                        continue

                    print(f"📥 用户需求文本: \"{user_demand}\"")

                    if is_exit_command(user_demand):
                        print("\n🛑 收到结束口令，退出连续语音任务循环。")
                        break

                    arm_state_text = safe_get_arm_state_text(arm)
                    session_state_text = build_session_state_text(session_state, arm_state_text)

                    llm_response = llm.query(
                        object_records=llm_object_records,
                        user_question="请结合当前连续任务状态，只输出下一步最终动作序列",
                        user_demand=user_demand,
                        session_state_text=session_state_text,
                        print_prompt=True,
                    )

                    raw_actions = llm.parse_action_sequence(llm_response)
                    print(f"\n🔧 llm.py 原始动作序列: {raw_actions}")

                    actions = convert_llm_actions_to_main_actions(raw_actions)
                    print(f"🎯 转换后的主程序动作序列: {actions}")

                    # 凤凰三点头 pour_new2 固定使用最右边茶杯展示。
                    # 这里只修正动作参数，不修改 action.py 里的 pour_new2 原动作逻辑。
                    actions = force_pour_new2_target_to_rightmost_teacup(actions, exec_context)
                    actions = ensure_move_above_before_pour_new2(actions)
                    print(f"🎯 固定凤凰三点头目标杯并补齐上方移动后的动作序列: {actions}")

                    if not actions:
                        print("⚠️ LLM 未输出有效动作，本轮不执行，继续等待下一条命令。")
                        session_state["last_user_demand"] = user_demand
                        session_state["round_idx"] += 1
                        continue

                    print(f"\n🎬 开始执行 {len(actions)} 个动作...")
                    results = executor.execute_sequence(actions, exec_context)
                    print(f"\n📌 本轮动作执行结果: {results}")

                    update_session_state_after_actions(session_state, actions, results, user_demand)
                    session_state["round_idx"] += 1

                    print("\n✅ 本轮任务处理完成，即将重新进入语音识别。")

                except KeyboardInterrupt:
                    print("\n🛑 用户手动中断连续语音任务循环。")
                    break
                except Exception as e:
                    print(f"⚠️ 本轮语音识别 / LLM 决策 / 动作执行出现异常: {e}")
                    import traceback
                    traceback.print_exc()
                    session_state["last_user_demand"] = user_demand or session_state.get("last_user_demand", "")
                    session_state["round_idx"] += 1
                    print("⚠️ 本轮已跳过，程序保持运行，继续等待下一条语音命令。")

    except ImportError as e:
        print(f"💡 模块缺失 (请检查 gripper_control.py 是否存在): {e}")
    except Exception as e:
        print(f"⚠️ 动作执行模块初始化或连续任务主循环异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 确保退出时夹爪、机械臂、相机资源释放。
        if gripper is not None:
            try:
                gripper.close_port()
            except Exception as e:
                print(f"⚠️ 关闭夹爪串口失败: {e}")

        if arm is not None:
            try:
                arm.close()
            except Exception as e:
                print(f"⚠️ 关闭机械臂失败: {e}")

        if cam is not None:
            try:
                cam.close()
            except Exception as e:
                print(f"⚠️ 关闭相机失败: {e}")

    return 0



if __name__ == "__main__":
    main()
