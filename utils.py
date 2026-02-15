
import cv2
import numpy as np
import os

def read_img(path):
    """
    读取图片（支持中文路径）
    
    Args:
        path: 图片路径
        
    Returns:
        cv2 image (BGR) or None
    """
    if not os.path.exists(path):
        return None
        
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取失败: {path} ({e})")
        return None

def apply_circular_mask(img, shrink_ratio=0.85):
    """
    对图片应用圆形掩码，将圆形外部置为0
    
    Args:
        img: 输入图像
        shrink_ratio: 内缩比例 (0-1), 小于1会裁剪掉边缘的金色边框
                      0.85 表示使用 85% 的半径，去除外圈15%的边框区域
    """
    if img is None:
        return None
        
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (int(w/2), int(h/2))
    radius = int(min(center[0], center[1]) * shrink_ratio)
    cv2.circle(mask, center, radius, 255, -1)
    
    masked_img = cv2.bitwise_and(img, img, mask=mask)
    return masked_img

def compute_hsv_histogram(img):
    """
    计算 HSV 颜色直方图 (归一化)
    对光照变化和轻微色调偏移鲁棒
    """
    if img is None:
        return None
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 创建非黑色掩码 (排除被圆形掩码置为0的区域)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)[1]
    
    # H: 30 bins, S: 32 bins, V: 16 bins — 平衡精度和鲁棒性
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [30, 32, 16], 
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist

def compare_histograms(hist1, hist2):
    """
    比较两个直方图的相似度
    使用相关系数法 (返回 -1 到 1, 1为完全匹配)
    """
    if hist1 is None or hist2 is None:
        return 0
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

def compute_orb_features(img, n_features=200):
    """
    计算 ORB 特征点和描述子
    """
    if img is None:
        return None, None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=n_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors

def match_orb_features(desc1, desc2, ratio_threshold=0.75):
    """
    使用 ORB 描述子匹配两张图片
    
    Returns:
        匹配得分 (0-1), 1为最佳匹配
    """
    if desc1 is None or desc2 is None:
        return 0
    
    if len(desc1) < 2 or len(desc2) < 2:
        return 0
    
    # BFMatcher with Hamming distance for ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    
    try:
        matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return 0
    
    # Lowe's ratio test
    good_matches = 0
    total = 0
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            total += 1
            if m.distance < ratio_threshold * n.distance:
                good_matches += 1
    
    if total == 0:
        return 0
    
    # 归一化: good_matches / total
    return good_matches / total