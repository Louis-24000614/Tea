#!/usr/bin/env python3
"""
Intel RealSense D435 极简控制类
依赖: pip install pyrealsense2 opencv-python numpy
"""

import pyrealsense2 as rs
import numpy as np
import cv2

class Camera:
    def __init__(self, width=640, height=480, fps=30):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # 启用彩色流和深度流
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        
        # 启动数据流
        self.profile = self.pipeline.start(self.config)
        
        # ================= 🌟 核心：锁死深度相机参数 (Sim2Real 关键) =================
        depth_sensor = self.profile.get_device().first_depth_sensor()
        
        # 1. 关闭深度相机的自动曝光 (解决条纹/扭曲/噪点问题)
        if depth_sensor.supports(rs.option.enable_auto_exposure):
            depth_sensor.set_option(rs.option.enable_auto_exposure, 0) # 0 = 关闭
            print("✅ [Camera] 深度相机 Auto Exposure 已关闭")
            
        # 2. 手动固定红外激光功率 (D435 的范围通常是 0~360，推荐 150~300)
        # 如果你的环境比较暗，可以调高到 300；如果有点过曝，就调低到 150
        if depth_sensor.supports(rs.option.laser_power):
            depth_sensor.set_option(rs.option.laser_power, 150.0) 
            print("✅ [Camera] 激光功率已固定为: 150")
            
        # 3. (可选) 手动固定曝光时间 (单位通常是微秒，8000 是一个比较安全的默认值)
        if depth_sensor.supports(rs.option.exposure):
            depth_sensor.set_option(rs.option.exposure, 4000)
            print("✅ [Camera] 曝光时间已固定为: 8000")
        # =======================================================================
        
        # 获取深度比例因子
        self.depth_scale = depth_sensor.get_depth_scale()
        
        # 获取彩色相机内参
        self.color_intrinsics = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        
        # 创建对齐对象
        self.align = rs.align(rs.stream.color)
        
        # 预热
        for _ in range(30):
            self.pipeline.wait_for_frames()
            
        print(f"✅ [Camera] 初始化完成 | 深度比例因子: {self.depth_scale:.5f}")

    def get_intrinsics(self):
        """获取彩色相机内参"""
        return {
            'fx': self.color_intrinsics.fx,
            'fy': self.color_intrinsics.fy,
            'cx': self.color_intrinsics.ppx,
            'cy': self.color_intrinsics.ppy,
            'width': self.color_intrinsics.width,
            'height': self.color_intrinsics.height
        }

    def get_frames(self):
        """
        获取同步且对齐的 RGB 图、深度图 (单位：米) 以及 对齐后的深度图内参
        """
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        aligned_depth_frame = aligned_frames.get_depth_frame()
        
        if not color_frame or not aligned_depth_frame:
            return None, None, None
            
        color_image = np.asanyarray(color_frame.get_data()) # BGR, uint8
        
        # 🌟 关键修改：获取对齐后的深度图的内参
        depth_intrinsics = aligned_depth_frame.profile.as_video_stream_profile().get_intrinsics()
        
        # 将 uint16 转换为 float32，并乘以 depth_scale 转换为"米"
        depth_raw = np.asanyarray(aligned_depth_frame.get_data())
        
        # 🔍 诊断：检查深度图的内存布局
        # 🚨 关键：强制转换为 C-contiguous 数组，确保内存连续
        if not depth_raw.flags['C_CONTIGUOUS']:
            print("[Camera Debug] ⚠️ 深度图内存不连续，强制复制...")
            depth_raw = np.ascontiguousarray(depth_raw)
        
        depth_map_meters = depth_raw.astype(np.float32) * self.depth_scale
        
        # 返回内参字典
        intrinsics_dict = {
            'fx': depth_intrinsics.fx,
            'fy': depth_intrinsics.fy,
            'cx': depth_intrinsics.ppx,
            'cy': depth_intrinsics.ppy,
            'width': depth_intrinsics.width,
            'height': depth_intrinsics.height
        }
        
        return color_image, depth_map_meters, intrinsics_dict

    def close(self):
        """关闭相机释放资源"""
        self.pipeline.stop()


# ================= 独立运行测试 =================
if __name__ == '__main__':
    cam = Camera()
    
    print("📷 相机内参:", cam.get_intrinsics())
    print("📏 深度比例因子 (Depth Scale):", cam.depth_scale)
    print("按 'q' 退出...")
    
    try:
        while True:
            # 获取图像
            rgb, depth = cam.get_frames()
            if rgb is None:
                continue
                
            # 深度图可视化处理 (将 uint16 转为米，再映射到 0-255 显示)
            depth_meters = depth.astype(np.float32) * cam.depth_scale
            depth_vis = np.clip(depth_meters, 0, 3.0)  # 截断 3米 以外的背景
            depth_vis = (depth_vis / 3.0 * 255).astype(np.uint8)
            depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
            
            # 显示图像
            cv2.imshow('RGB', rgb)
            cv2.imshow('Depth', depth_colormap)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cam.close()
        cv2.destroyAllWindows()
