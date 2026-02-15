"""
母图裁剪脚本 - 从游戏完整截图中自动裁剪出底部英雄头像栏

用法:
  python crop_hero_bar.py                        # 处理 raw_input/ 中的所有图片
  python crop_hero_bar.py path/to/image.jpg      # 处理单张图片
  python crop_hero_bar.py path/to/folder/        # 处理指定文件夹中的所有图片

裁剪结果保存到 input/ 目录, 供 batch_recognize.py 识别使用
"""

import cv2
import numpy as np
import os
import sys

# ===== 配置 =====
RAW_INPUT_DIR = "raw_input"    # 母图存放目录
OUTPUT_DIR = "input"           # 裁剪后子图存放目录 (batch_recognize.py 的输入)

# 底部英雄栏通常位于图片底部的这个比例范围内
# 会在这个范围内自动搜索橙色英雄栏的精确位置
SEARCH_TOP_RATIO = 0.65        # 搜索起点 (距顶部 65%)
SEARCH_BOTTOM_RATIO = 1.0      # 搜索终点 (图片底部)

# 英雄栏的橙色/金色 HSV 范围
# H: 10-25 (橙色), S: 80-255 (饱和), V: 150-255 (明亮)
HERO_BAR_HSV_LOW = np.array([8, 60, 140])
HERO_BAR_HSV_HIGH = np.array([28, 255, 255])

# 英雄栏占图片宽度的最小比例 (过滤误检)
MIN_BAR_WIDTH_RATIO = 0.4

# 英雄栏最大高度占图片高度的比例
# 超过此比例说明检测到了英雄栏以外的UI(如英雄选择面板), 需要截取底部
MAX_BAR_HEIGHT_RATIO = 0.18

# 裁剪时上下额外留的边距 (像素)
PADDING_TOP = 5
PADDING_BOTTOM = -16

# 水平缩进比例 (占图片宽度的百分比, 排除边缘装饰)
HORIZONTAL_INSET_RATIO = 0.025


def read_img(path):
    """读取图片 (支持中文路径)"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def find_hero_bar_region(img):
    """
    自动检测底部英雄头像栏的精确位置
    
    两步法:
    1. 使用 HSV 颜色检测找到英雄栏的垂直范围 (带高度上限)
    2. 使用列密度分析确定精确的水平范围
    
    Returns:
        (y1, y2, x1, x2) 裁剪区域坐标, 或 None 如果未检测到
    """
    h, w = img.shape[:2]
    
    # ===== 第一步: 找到垂直范围 =====
    search_y1 = int(h * SEARCH_TOP_RATIO)
    search_region = img[search_y1:h, :]
    
    hsv = cv2.cvtColor(search_region, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HERO_BAR_HSV_LOW, HERO_BAR_HSV_HIGH)
    
    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 逐行统计橙色像素
    row_counts = np.sum(mask > 0, axis=1)
    min_width = w * 0.30
    bar_rows = row_counts > min_width
    
    if not np.any(bar_rows):
        return _fallback_crop(h, w)
    
    bar_indices = np.where(bar_rows)[0]
    
    # 找最长连续段
    groups = []
    start = bar_indices[0]
    prev = bar_indices[0]
    for idx in bar_indices[1:]:
        if idx - prev > 5:
            groups.append((start, prev))
            start = idx
        prev = idx
    groups.append((start, prev))
    
    best_group = max(groups, key=lambda g: g[1] - g[0])
    bar_y1_rel = best_group[0]
    bar_y2_rel = best_group[1]
    
    abs_y1 = search_y1 + bar_y1_rel
    abs_y2 = search_y1 + bar_y2_rel
    
    # 高度上限: 如果检测到的区域太高, 说明包含了英雄栏以外的UI
    # 此时只保留底部 (英雄栏始终在屏幕最底部)
    max_bar_h = int(h * MAX_BAR_HEIGHT_RATIO)
    detected_h = abs_y2 - abs_y1
    if detected_h > max_bar_h:
        abs_y1 = abs_y2 - max_bar_h
    
    # 上下留边距
    crop_y1 = max(0, abs_y1 - PADDING_TOP)
    crop_y2 = min(h, abs_y2 + PADDING_BOTTOM)
    
    # ===== 第二步: 使用圆形检测确定精确区域 =====
    # 相比列密度分析，圆形检测能更准确地去除两侧的按钮和底部的装饰
    bar_strip = img[crop_y1:crop_y2, :]
    bar_gray = cv2.cvtColor(bar_strip, cv2.COLOR_BGR2GRAY)
    bar_h, bar_w = bar_strip.shape[:2]
    
    # 预估圆形半径范围 (7个圆占满宽度的大部分, 或占高度的60-80%)
    # 保守估计: 半径为高度的 25% ~ 60%
    min_radius = int(bar_h * 0.25)
    max_radius = int(bar_h * 0.6)
    
    circles = cv2.HoughCircles(
        bar_gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=min_radius * 1.5,
        param1=100, param2=30,
        minRadius=min_radius,
        maxRadius=max_radius
    )
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        all_circles = circles[0, :]
        
        # 过滤掉偏离中心的圆 (y坐标偏差过大)
        center_y = bar_h / 2
        valid_circles = [c for c in all_circles if abs(c[1] - center_y) < bar_h * 0.25]
        
        if len(valid_circles) >= 3: # 至少找到3个圆才认为是可靠的
            # 按x坐标排序
            valid_circles.sort(key=lambda c: c[0])
            
            # 计算新的边界
            # 左边界: 最左圆的左边缘 - 边距
            # 右边界: 最右圆的右边缘 + 边距
            # 下边界: 圆的最底端 + 少量边距 (去除底部装饰)
            
            c_margin = int(valid_circles[0][2] * 0.2) # 留20%半径的边距
            
            min_x = max(0, valid_circles[0][0] - valid_circles[0][2] - c_margin)
            max_x = min(w, valid_circles[-1][0] + valid_circles[-1][2] + c_margin)
            
            max_y_circle = max([c[1] + c[2] for c in valid_circles])
            padding_bottom_corr = int(valid_circles[0][2] * 0.1) # 底部留白很少
            
            # 更新全局坐标
            crop_x1 = min_x
            crop_x2 = max_x
            
            # 更新 crop_y2 (使用圆的底部作为基准，比原来的 padding 更准)
            # bar_strip 是从 crop_y1 开始的
            new_rel_y2 = min(bar_h, max_y_circle + padding_bottom_corr)
            crop_y2 = crop_y1 + new_rel_y2
            
            return (crop_y1, crop_y2, crop_x1, crop_x2)

    # Fallback: 如果圆形检测失败，使用原来的列分析逻辑 (作为保底)
    # 但做更严格的中间裁切
    bar_hsv = cv2.cvtColor(bar_strip, cv2.COLOR_BGR2HSV)
    bar_mask = cv2.inRange(bar_hsv, HERO_BAR_HSV_LOW, HERO_BAR_HSV_HIGH)
    
    # 每列中橙色像素的数量
    col_counts = np.sum(bar_mask > 0, axis=0)
    col_threshold = bar_h * 0.15
    
    dense_cols = col_counts > col_threshold
    col_indices = np.where(dense_cols)[0]
    
    if len(col_indices) > 0:
        crop_x1 = max(0, col_indices[0])
        crop_x2 = min(w, col_indices[-1])
        
        # 强制去除两侧各 15% (针对超宽屏的粗暴修正)
        if w > 2000:
             width = crop_x2 - crop_x1
             crop_x1 += int(width * 0.10)
             crop_x2 -= int(width * 0.10)
    else:
        crop_x1 = int(w * 0.25)
        crop_x2 = int(w * 0.75)
    
    return (crop_y1, crop_y2, crop_x1, crop_x2)


def _fallback_crop(h, w):
    """固定比例裁剪 (fallback) - 中间区域"""
    y1 = int(h * 0.80)
    y2 = int(h * 0.96)
    x1 = int(w * 0.25)
    x2 = int(w * 0.75)
    return (y1, y2, x1, x2)


def crop_hero_bar(image_path, output_dir):
    """
    裁剪单张图片的英雄栏
    
    Args:
        image_path: 母图路径
        output_dir: 输出目录
        
    Returns:
        output_path: 输出路径, 或 None 如果失败
    """
    img = read_img(image_path)
    if img is None:
        print(f"  ❌ 无法读取: {image_path}")
        return None
    
    h, w = img.shape[:2]
    
    # 检测英雄栏位置
    region = find_hero_bar_region(img)
    if region is None:
        print(f"  ❌ 未检测到英雄栏: {image_path}")
        return None
        
    y1, y2, x1, x2 = region
    cropped = img[y1:y2, x1:x2]
    
    # 生成输出文件名 (保留原文件名)
    basename = os.path.basename(image_path)
    name, ext = os.path.splitext(basename)
    output_path = os.path.join(output_dir, f"{name}{ext}")
    
    # 保存 (支持中文路径)
    os.makedirs(output_dir, exist_ok=True)
    cv2.imencode(ext if ext else '.jpg', cropped)[1].tofile(output_path)
    
    print(f"  ✅ {basename}: {w}x{h} → {x2-x1}x{y2-y1} (y={y1}~{y2})")
    return output_path


def process_directory(input_dir, output_dir):
    """批量处理目录中的所有图片"""
    if not os.path.exists(input_dir):
        print(f"[错误] 目录不存在: {input_dir}")
        print(f"[提示] 请创建 {input_dir}/ 目录并放入游戏截图")
        return
    
    image_files = sorted([
        f for f in os.listdir(input_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
    ])
    
    if not image_files:
        print(f"[警告] {input_dir}/ 中没有图片文件")
        return
    
    print(f"\n[裁剪] 共 {len(image_files)} 张母图 → {output_dir}/")
    print("=" * 60)
    
    success = 0
    for i, filename in enumerate(image_files, 1):
        path = os.path.join(input_dir, filename)
        print(f"[{i}/{len(image_files)}] {filename}")
        result = crop_hero_bar(path, output_dir)
        if result:
            success += 1
    
    print("=" * 60)
    print(f"[完成] 成功: {success}/{len(image_files)}")
    print(f"[下一步] 运行 python batch_recognize.py 进行识别")


def main():
    if len(sys.argv) > 1:
        target = sys.argv[1]
        
        if os.path.isfile(target):
            # 处理单张图片
            print(f"[裁剪] 处理单张图片: {target}")
            crop_hero_bar(target, OUTPUT_DIR)
            
        elif os.path.isdir(target):
            # 处理指定目录
            process_directory(target, OUTPUT_DIR)
            
        else:
            print(f"[错误] 路径不存在: {target}")
    else:
        # 默认处理 raw_input/ 目录
        process_directory(RAW_INPUT_DIR, OUTPUT_DIR)


if __name__ == "__main__":
    main()
