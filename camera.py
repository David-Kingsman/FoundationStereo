#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import sys
import argparse

# 添加项目路径
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(code_dir)

class DepthViewer:
    def __init__(self, rgb_image_path, depth_npy_path):
        """
        初始化深度查看器
        
        Args:
            rgb_image_path: RGB图像路径
            depth_npy_path: 深度图.npy文件路径
        """
        # 加载RGB图像
        self.rgb_image = cv2.imread(rgb_image_path)
        if self.rgb_image is None:
            raise ValueError(f"无法加载RGB图像: {rgb_image_path}")
        
        # 加载深度图
        self.depth_map = np.load(depth_npy_path)
        if self.depth_map is None:
            raise ValueError(f"无法加载深度图: {depth_npy_path}")
        
        # 检查尺寸是否匹配
        if self.rgb_image.shape[:2] != self.depth_map.shape[:2]:
            print(f"警告: RGB图像尺寸 {self.rgb_image.shape[:2]} 与深度图尺寸 {self.depth_map.shape[:2]} 不匹配")
            # 将深度图调整到RGB图像的尺寸
            self.depth_map = cv2.resize(self.depth_map, 
                                      (self.rgb_image.shape[1], self.rgb_image.shape[0]), 
                                      interpolation=cv2.INTER_NEAREST)
        
        self.height, self.width = self.rgb_image.shape[:2]
        
        # 创建深度可视化图像
        self.depth_vis = self.create_depth_visualization()
        
        # 创建组合显示图像
        self.combined_image = self.create_combined_display()
        
        print("深度查看器已初始化")
        print(f"图像尺寸: {self.width} x {self.height}")
        print(f"深度范围: {np.nanmin(self.depth_map):.3f} - {np.nanmax(self.depth_map):.3f} 米")
        print("使用说明:")
        print("- 点击图像任意位置查看UV坐标和深度值")
        print("- 按 'q' 或 ESC 退出")
        print("- 按 's' 保存当前显示的图像")
    
    def create_depth_visualization(self):
        """创建深度图的彩色可视化"""
        depth_vis = self.depth_map.copy()
        
        # 处理无效值
        valid_mask = np.isfinite(depth_vis) & (depth_vis > 0)
        
        if valid_mask.sum() == 0:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # 归一化到0-255
        min_depth = depth_vis[valid_mask].min()
        max_depth = depth_vis[valid_mask].max()
        
        # 避免除零
        if max_depth - min_depth > 0:
            depth_normalized = ((depth_vis - min_depth) / (max_depth - min_depth)) * 255
        else:
            depth_normalized = np.zeros_like(depth_vis)
        
        depth_normalized[~valid_mask] = 0
        depth_normalized = depth_normalized.clip(0, 255).astype(np.uint8)
        
        # 应用颜色映射 (TURBO颜色映射，近处是红色，远处是蓝色)
        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)
        
        return depth_colored
    
    def create_combined_display(self):
        """创建RGB和深度图的组合显示"""
        # 将RGB和深度图水平拼接
        combined = np.hstack([self.rgb_image, self.depth_vis])
        
        # 添加标题
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (255, 255, 255)
        thickness = 2
        
        # RGB标题
        cv2.putText(combined, "RGB Image (Left Camera)", (10, 30), 
                   font, font_scale, color, thickness)
        
        # 深度图标题
        cv2.putText(combined, "Depth Map (Absolute Depth in meters)", 
                   (self.width + 10, 30), font, font_scale, color, thickness)
        
        return combined
    
    def mouse_callback(self, event, x, y, flags, param):
        """鼠标点击回调函数"""
        if event == cv2.EVENT_LBUTTONDOWN:
            # 判断点击的是RGB图像还是深度图像
            if x < self.width:
                # 点击的是RGB图像
                u, v = x, y
                image_type = "RGB"
            else:
                # 点击的是深度图像
                u, v = x - self.width, y
                image_type = "Depth"
            
            # 检查坐标是否在有效范围内
            if 0 <= u < self.width and 0 <= v < self.height:
                depth_value = self.depth_map[v, u]
                
                # 获取RGB值
                rgb_value = self.rgb_image[v, u]  # BGR格式
                
                print(f"\n点击位置 ({image_type}图像):")
                print(f"UV坐标: ({u}, {v})")
                print(f"深度值: {depth_value:.4f} 米")
                print(f"RGB值: R={rgb_value[2]}, G={rgb_value[1]}, B={rgb_value[0]}")
                
                # 在图像上绘制标记点
                self.update_display_with_point(u, v, depth_value, x, y)
            else:
                print(f"点击位置超出图像范围: ({u}, {v})")
    
    def update_display_with_point(self, u, v, depth_value, display_x, display_y):
        """在显示图像上更新点击的点"""
        # 重新创建组合图像
        combined = self.create_combined_display()
        
        # 在两个图像上都绘制点击位置
        circle_color = (0, 255, 0)  # 绿色
        circle_radius = 5
        line_thickness = 2
        
        # 在RGB图像上绘制
        cv2.circle(combined, (u, v), circle_radius, circle_color, line_thickness)
        
        # 在深度图像上绘制
        cv2.circle(combined, (u + self.width, v), circle_radius, circle_color, line_thickness)
        
        # 添加坐标和深度信息文本
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        text_color = (0, 255, 0)
        text_thickness = 1
        
        info_text = f"UV:({u},{v}) Depth:{depth_value:.3f}m"
        text_size = cv2.getTextSize(info_text, font, font_scale, text_thickness)[0]
        
        # 确保文本在图像范围内
        text_x = max(5, min(display_x - text_size[0]//2, combined.shape[1] - text_size[0] - 5))
        text_y = max(text_size[1] + 5, v - 10)
        
        # 绘制文本背景
        cv2.rectangle(combined, 
                     (text_x - 2, text_y - text_size[1] - 2),
                     (text_x + text_size[0] + 2, text_y + 2),
                     (0, 0, 0), -1)
        
        # 绘制文本
        cv2.putText(combined, info_text, (text_x, text_y), 
                   font, font_scale, text_color, text_thickness)
        
        # 更新显示
        cv2.imshow('RGB and Depth Viewer', combined)
        
        # 保存更新后的图像引用
        self.current_display = combined
    
    def run(self):
        """运行交互式查看器"""
        # 创建窗口
        cv2.namedWindow('RGB and Depth Viewer', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('RGB and Depth Viewer', self.mouse_callback)
        
        # 初始显示
        self.current_display = self.combined_image
        cv2.imshow('RGB and Depth Viewer', self.current_display)
        
        print("\n交互式深度查看器已启动...")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' 或 ESC
                break
            elif key == ord('s'):  # 保存图像
                save_path = f"{code_dir}/depth_viewer_output.png"
                cv2.imwrite(save_path, self.current_display)
                print(f"图像已保存到: {save_path}")
        
        cv2.destroyAllWindows()
        print("深度查看器已关闭")


def main():
    parser = argparse.ArgumentParser(description='交互式RGB和深度图查看器')
    parser.add_argument('--rgb_image', 
                       default=f'{code_dir}/assets/left_0.jpg',
                       help='RGB图像路径')
    parser.add_argument('--depth_npy', 
                       default=f'{code_dir}/output/depth_meter.npy',
                       help='深度图.npy文件路径')
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.rgb_image):
        print(f"错误: RGB图像文件不存在: {args.rgb_image}")
        return
    
    if not os.path.exists(args.depth_npy):
        print(f"错误: 深度图文件不存在: {args.depth_npy}")
        print("请先运行 run_demo.py 生成深度图")
        return
    
    try:
        # 创建并运行查看器
        viewer = DepthViewer(args.rgb_image, args.depth_npy)
        viewer.run()
    except Exception as e:
        print(f"错误: {e}")


if __name__ == "__main__":
    main()
