#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vision_3d.py (Sim2Real 升级版)
功能：深度图反投影、坐标系对齐变换、基于掩码的3D质心计算
"""

import numpy as np
import math

class Vision3DProcessor:
    def __init__(self, width: int, height: int, 
                 fov_deg: float = None, fov_axis: str = 'horizontal',
                 fx: float = None, fy: float = None, cx: float = None, cy: float = None,
                 z_min: float = 0.01, z_max: float = 10.0, 
                 is_sim: bool = False):
        """
        初始化 3D 视觉处理器
        
        :param is_sim: True=使用 CoppeliaSim 仿真逻辑, False=使用 RealSense 真机逻辑
        """
        self.width = width
        self.height = height
        self.z_min = z_min
        self.z_max = z_max
        self.is_sim = is_sim

        # 1. 计算/赋值相机内参
        if not is_sim and fx is not None and fy is not None:
            # 🌟 真机模式：使用真实内参
            self.fx = fx
            self.fy = fy
            self.cx = cx if cx is not None else width / 2.0
            self.cy = cy if cy is not None else height / 2.0
            print(f"✅ [Vision3D] 真机模式启用 | fx:{self.fx:.2f} fy:{self.fy:.2f} cx:{self.cx:.2f} cy:{self.cy:.2f}")
        else:
            # 🕹️ 仿真模式：使用 FOV 估算内参
            if fov_deg is None:
                raise ValueError("仿真模式必须提供 fov_deg")
            fov_rad = math.radians(fov_deg)
            if fov_axis == 'horizontal':
                self.fx = (width / 2.0) / math.tan(fov_rad / 2.0)
                self.fy = self.fx
            else:
                self.fy = (height / 2.0) / math.tan(fov_rad / 2.0)
                self.fx = self.fy
            self.cx = width / 2.0
            self.cy = height / 2.0
            print(f"✅ [Vision3D] 仿真模式启用 | FOV:{fov_deg} fx:{self.fx:.2f} fy:{self.fy:.2f}")

        # 2. 仿真传感器局部系 ↔ OpenCV相机系 修正矩阵
        # 真机不需要修正，直接设为单位矩阵
        if self.is_sim:
            self._axis_correction = np.array([
                [1,  0,  0, 0],
                [0, 1,  0, 0], # 注意：这里修正 Y 轴
                [0,  0, 1, 0], # 注意：这里修正 Z 轴
                [0,  0,  0, 1]
            ], dtype=np.float32) # 具体符号取决于你的 CoppeliaSim 设置，保持原样即可
        else:
            self._axis_correction = np.eye(4, dtype=np.float32) # 🌟 真机无需修正

    def reconstruct_point_cloud(self, depth_map: np.ndarray):
        """将深度图反投影至相机坐标系 (根据 is_sim 选择正确的公式)"""
        if depth_map.shape != (self.height, self.width):
            raise ValueError(f"Depth resolution mismatch: expected ({self.height},{self.width})")

        xmap, ymap = np.meshgrid(np.arange(self.width), np.arange(self.height))
        pts_z = depth_map
        
        
        pts_x = (xmap - self.cx) / self.fx * pts_z
        pts_y = (ymap - self.cy) / self.fy * pts_z
        
        pts_cam_full = np.stack([pts_x, pts_y, pts_z], axis=-1)
        valid_mask = (pts_z > self.z_min) & (pts_z < self.z_max)
        return pts_cam_full.astype(np.float32), valid_mask

    def apply_coordinate_transform(self, pts_cam_full: np.ndarray, T_sensor2world: np.ndarray):
        """将相机系点云转换至世界坐标系 (真机中为机械臂基座系)"""
        T_cam2world = T_sensor2world @ self._axis_correction
        h, w, _ = pts_cam_full.shape
        pts_hom = np.hstack([pts_cam_full.reshape(-1, 3), 
                             np.ones((h * w, 1), dtype=np.float32)])
        pts_world_full = (T_cam2world @ pts_hom.T).T[:, :3].reshape(h, w, 3)
        return pts_world_full.astype(np.float32)

    def extract_object_centroids(self, mask_records: list, pts_world_full: np.ndarray, valid_mask: np.ndarray):
        """根据2D掩码过滤有效点云，计算各物体3D质心"""
        centroids = []
        for rec in mask_records:
            cls_name = rec['cls']
            mask_2d = rec['mask']
            combined_mask = mask_2d & valid_mask
            pts_obj = pts_world_full[combined_mask]
            
            if len(pts_obj) == 0:
                continue
                
            center_3d = pts_obj.mean(axis=0)
            centroids.append({
                'cls': cls_name,
                'mask': mask_2d,
                'center_3d': center_3d,
                'num_points': len(pts_obj)
            })
        return centroids
    def estimate_teapot_orientation(self, pts_world: np.ndarray) -> dict:
        """
        通过 PCA 分析点云，估算茶壶的主轴方向及壶嘴朝向。
        用于在倒水任务中定向抓取，避免机械臂倒水时达到关节限位。
        
        :param pts_world: 世界坐标系（机械臂基座系）下的茶壶点云 (N, 3)
        :return: 包含主轴、壶嘴方向、RZ角等信息的字典；若点云过少返回 None
        """
        if pts_world is None or len(pts_world) < 20:
            print("   ⚠️ 点云过少，无法计算茶壶朝向")
            return None

        # 1. 提取 XY 平面坐标（忽略高度 Z）
        pts_xy = pts_world[:, :2]
        
        # 2. 去中心化
        mean_xy = np.mean(pts_xy, axis=0)
        pts_centered = pts_xy - mean_xy
        
        # 3. PCA：计算协方差矩阵并求特征值/特征向量
        cov = np.cov(pts_centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov)
        
        # 4. 最大特征值对应的特征向量即为“主轴”（长轴）
        idx = np.argmax(eigenvalues)
        main_axis = eigenvectors[:, idx] # 2D 向量，代表长轴方向
        
        # 5. 区分壶嘴和壶把（解决 PCA 的 180 度模糊问题）
        # 将点云投影到主轴上
        projections = np.dot(pts_centered, main_axis)
        
        # 找到主轴两端的极值区域（取最外侧的 10% 点云，避免噪点干扰）
        threshold = np.percentile(np.abs(projections), 90)
        pts_end_1 = pts_centered[projections > threshold]
        pts_end_2 = pts_centered[projections < -threshold]
        
        # 计算两端在“垂直于主轴方向”上的宽度（跨度）
        # 垂直向量
        perp_axis = np.array([-main_axis[1], main_axis[0]])
        
        width_1 = np.max(np.dot(pts_end_1, perp_axis)) - np.min(np.dot(pts_end_1, perp_axis)) if len(pts_end_1) > 0 else 0
        width_2 = np.max(np.dot(pts_end_2, perp_axis)) - np.min(np.dot(pts_end_2, perp_axis)) if len(pts_end_2) > 0 else 0
        
        # 🌟 核心假设：壶嘴通常比壶把更“窄”或更“尖锐”
        if width_1 < width_2:
            spout_dir = main_axis # 正方向是壶嘴
            width_spout, width_handle = width_1, width_2
        else:
            spout_dir = -main_axis # 负方向是壶嘴
            width_spout, width_handle = width_2, width_1
            
        # 6. 计算壶嘴在 XY 平面的角度 (弧度)
        theta_spout = np.arctan2(spout_dir[1], spout_dir[0])
        
        print(f"   🧭 茶壶朝向分析完成:")
        print(f"      ↳ 主轴方向: {main_axis}")
        print(f"      ↳ 壶嘴端宽度: {width_spout:.4f}m | 壶把端宽度: {width_handle:.4f}m")
        print(f"      ↳ 壶嘴指向角度 (世界系): {np.degrees(theta_spout):.1f}°")
        
        return {
            'main_axis': main_axis,
            'spout_direction': spout_dir,
            'center_2d': mean_xy,
            'spout_angle_rad': theta_spout,
            'spout_angle_deg': np.degrees(theta_spout)
        }