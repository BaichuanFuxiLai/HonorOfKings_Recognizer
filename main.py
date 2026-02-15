
import cv2
import os
import numpy as np
import time
from datetime import datetime

import config
from utils import (apply_circular_mask, compute_hsv_histogram, 
                   compare_histograms, compute_orb_features, match_orb_features)
from feature_cache import FeatureCache

class HeroRecognizer:
    def __init__(self):
        """初始化英雄识别器"""
        print("[系统] 初始化中...")
        
        # 特征数据库
        self.features_db = {}       # {name: masked_img}
        self.hist_db = {}           # {name: hsv_histogram}
        self.orb_db = {}            # {name: orb_descriptors}
        
        # 缓存管理器
        self.cache = FeatureCache(
            cache_file=config.CACHE_FILE,
            cache_version=config.CACHE_VERSION,
            db_dir=config.DB_DIR
        )
        
        print("[系统] ✅ 初始化完成\n")
    
    def load_db(self):
        """加载数据库"""
        print("[加载] 正在读取英雄数据库...")
        
        # 1. 尝试加载缓存
        if config.ENABLE_CACHE:
            features, metadata = self.cache.load()
            if features and 'hist_db' in (metadata or {}):
                self.features_db = features
                self.hist_db = metadata.get('hist_db', {})
                self.orb_db = metadata.get('orb_db', {})
                print(f"[就绪] ✅ 从缓存加载了 {len(features)} 个英雄模板 (多特征)")
                return
        
        # 2. 缓存失效，重新加载处理
        self._load_templates()
        
    def _load_templates(self):
        """加载并处理所有模板图片，预计算多种特征"""
        if not os.path.exists(config.DB_DIR):
            print(f"[错误] 数据库目录不存在: {config.DB_DIR}")
            return

        print("[处理] 正在处理模板图片 (多特征提取)...")
        self.features_db = {}
        self.hist_db = {}
        self.orb_db = {}
        target_size = config.IMAGE_SIZE
        shrink = getattr(config, 'MASK_SHRINK_RATIO', 0.82)
        
        files = sorted([f for f in os.listdir(config.DB_DIR) 
                       if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        
        count = 0
        for filename in files:
            name = os.path.splitext(filename)[0]
            path = os.path.join(config.DB_DIR, filename)
            
            try:
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                
                if img is not None:
                    # 预处理：缩放 -> 圆形掩码(内缩去边框)
                    img_small = cv2.resize(img, target_size)
                    img_masked = apply_circular_mask(img_small, shrink)
                    
                    self.features_db[name] = img_masked
                    
                    # 预计算 HSV 直方图
                    self.hist_db[name] = compute_hsv_histogram(img_masked)
                    
                    # 预计算 ORB 特征
                    _, desc = compute_orb_features(img_masked)
                    self.orb_db[name] = desc
                    
                    count += 1
            except Exception as e:
                print(f"[警告] 无法处理 {filename}: {e}")
                
        print(f"[就绪] ✅ 成功加载 {count} 个英雄模板 (含直方图+ORB特征)")
        
        # 保存缓存 (包含多种特征)
        if config.ENABLE_CACHE and self.features_db:
            metadata = {
                'hist_db': self.hist_db,
                'orb_db': self.orb_db,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            self.cache.save(self.features_db, metadata)

    def identify(self, image_name=None):
        """
        识别目标图像中的英雄 (向后兼容的方法)
        主要用于单张图片测试
        """
        if image_name is None:
            image_name = "target.jpg"
            
        if os.path.isabs(image_name):
            image_path = image_name
        else:
            image_path = os.path.join(config.INPUT_DIR, image_name)
            
        print(f"正在识别: {image_path}")
        
        if not os.path.exists(image_path):
            print(f"[错误] 文件不存在: {image_path}")
            return
        
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print("[错误] 无法读取图片")
            return
            
        h, w = img.shape[:2]
        if h >= config.HEIGHT_THRESHOLD:
            roi = img[int(h * config.ROI_CROP_RATIO):h, :]
        else:
            roi = img
            
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=config.DETECTION_PARAMS['dp'],
            minDist=config.DETECTION_PARAMS['minDist'],
            param1=config.DETECTION_PARAMS['param1'],
            param2=config.DETECTION_PARAMS['param2'],
            minRadius=config.DETECTION_PARAMS['minRadius'],
            maxRadius=config.DETECTION_PARAMS['maxRadius']
        )
        
        if circles is None:
            print("[结果] 未检测到圆形")
            return
            
        circles = np.round(circles[0, :]).astype("int")
        circles = sorted(circles, key=lambda x: x[0])
        
        print(f"[检测] 发现 {len(circles)} 个圆形")
        
        results = []
        result_img = roi.copy()
        
        for i, (cx, cy, r) in enumerate(circles):
            y1 = max(0, cy - r)
            y2 = min(roi.shape[0], cy + r)
            x1 = max(0, cx - r)
            x2 = min(roi.shape[1], cx + r)
            face = roi[y1:y2, x1:x2]
            
            top_k, confidence = self.match_hero(face)
            
            name = top_k[0][0] if top_k else "Unknown"
            score = top_k[0][1] if top_k else 0
            results.append((name, score))
            
            print(f"  位置 {i+1}: {name} (置信度: {score:.4f})")
            
            cv2.circle(result_img, (cx, cy), r, (0, 255, 0), 2)
            cv2.putText(result_img, name, (cx - 20, cy - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        if config.SAVE_VISUALIZATION:
            if not os.path.exists(config.VIS_OUTPUT_DIR):
                os.makedirs(config.VIS_OUTPUT_DIR)
            
            base_name = os.path.splitext(os.path.basename(image_name))[0]
            out_path = os.path.join(config.VIS_OUTPUT_DIR, f"{base_name}_result.jpg")
            cv2.imencode('.jpg', result_img)[1].tofile(out_path)
            print(f"[保存] 结果已保存至: {out_path}")

    def match_hero(self, target_img):
        """
        多特征融合匹配英雄 (核心方法)
        
        使用三种特征进行加权融合：
        1. HSV 直方图相似度 — 色彩匹配
        2. 模板匹配 (TM_CCOEFF_NORMED) — 结构匹配  
        3. ORB 特征点匹配 — 纹理匹配
        
        Args:
            target_img: 待识别的图片 (cv2格式)
            
        Returns:
            top_k: [(name, score, detail), ...]
            confidence: 最高置信度 (0-1)
        """
        if not self.features_db or target_img is None or target_img.size == 0:
            return [], 0
            
        # 预处理目标图片
        try:
            shrink = getattr(config, 'MASK_SHRINK_RATIO', 0.82)
            target_small = cv2.resize(target_img, config.IMAGE_SIZE)
            target_masked = apply_circular_mask(target_small, shrink)
        except Exception as e:
            print(f"[错误] 图片处理失败: {e}")
            return [], 0
        
        # 计算目标图片的特征
        target_hist = compute_hsv_histogram(target_masked)
        _, target_orb_desc = compute_orb_features(target_masked)
        
        # 获取权重
        w_hist = getattr(config, 'WEIGHT_HISTOGRAM', 0.35)
        w_tmpl = getattr(config, 'WEIGHT_TEMPLATE', 0.40)
        w_orb = getattr(config, 'WEIGHT_ORB', 0.25)
            
        results = []
        
        for name, db_img in self.features_db.items():
            # 1. 模板匹配得分
            res = cv2.matchTemplate(db_img, target_masked, cv2.TM_CCOEFF_NORMED)
            template_score = float(res[0][0])
            # 归一化到 [0, 1]
            template_score = max(0, (template_score + 1) / 2)
            
            # 2. HSV 直方图相似度
            db_hist = self.hist_db.get(name)
            hist_score = compare_histograms(target_hist, db_hist)
            hist_score = max(0, (hist_score + 1) / 2)  # 归一化到 [0, 1]
            
            # 3. ORB 特征匹配
            db_orb = self.orb_db.get(name)
            orb_score = match_orb_features(target_orb_desc, db_orb)
            
            # 融合得分
            fusion_score = (w_hist * hist_score + 
                          w_tmpl * template_score + 
                          w_orb * orb_score)
            
            if fusion_score > 0.1:
                detail = {
                    'hist': hist_score,
                    'template': template_score, 
                    'orb': orb_score
                }
                results.append((name, fusion_score, detail))
            
        results.sort(key=lambda x: x[1], reverse=True)
        
        top_k = results[:config.TOP_K]
        confidence = top_k[0][1] if top_k else 0
        
        return top_k, confidence

    def get_vector(self, img):
        """兼容性接口"""
        return img

if __name__ == "__main__":
    import sys
    
    image_name = None
    if len(sys.argv) > 1:
        image_name = sys.argv[1]
        
    recognizer = HeroRecognizer()
    recognizer.load_db()
    recognizer.identify(image_name)