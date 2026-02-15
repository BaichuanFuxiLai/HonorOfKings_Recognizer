
"""
批量识别脚本 - 多特征融合版
确保每张图片检测出恰好7个大小一致的圆形
"""
import os
import json
import csv
import traceback
import logging
from collections import Counter
from datetime import datetime
from main import HeroRecognizer
import config
from utils import read_img
import cv2
import numpy as np

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('batch.log', mode='w', encoding='utf-8')
    ]
)
log = logging.getLogger(__name__)

class EnhancedBatchRecognizer:
    """增强批量识别器 - 专门针对7个英雄的场景"""
    
    def __init__(self, input_dir="input"):
        self.input_dir = input_dir
        self.output_dir = "output/batch_results"
        
        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        
        log.info("\n[初始化] 正在加载识别系统...")
        self.recognizer = HeroRecognizer()
        self.recognizer.load_db()
        
        self.results = {}
        self.all_heroes = []
    
    def detect_exactly_7_circles(self, roi):
        """
        检测恰好7个大小一致且圆心共线的圆形
        核心改进：使用等间距约束选择最佳的7个圆形
        """
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_w = roi.shape[1]
        
        param_sets = [
            {'param2': 25, 'minDist': 50},
            {'param2': 23, 'minDist': 48},
            {'param2': 27, 'minDist': 52},
            {'param2': 20, 'minDist': 45},
            {'param2': 30, 'minDist': 55},
            {'param2': 15, 'minDist': 40},
        ]
        
        best_result = None
        best_score = -1
        
        for params in param_sets:
            circles = cv2.HoughCircles(
                gray,
                cv2.HOUGH_GRADIENT,
                dp=1.2,
                minDist=params['minDist'],
                param1=50,
                param2=params['param2'],
                minRadius=15,
                maxRadius=60
            )
            
            if circles is None:
                continue
            
            circles = np.round(circles[0, :]).astype("int").tolist()
            
            if len(circles) == 0:
                continue
                
            radii = [r for (x, y, r) in circles]
            median_r = np.median(radii)
            
            # 半径过滤 ±15%
            filtered = [
                (x, y, r) for (x, y, r) in circles
                if median_r * 0.85 <= r <= median_r * 1.15
            ]
            
            # 圆心共线性检查
            if len(filtered) > 0:
                y_coords = [y for (x, y, r) in filtered]
                median_y = np.median(y_coords)
                max_y_deviation = roi.shape[0] * 0.15
                filtered = [
                    (x, y, r) for (x, y, r) in filtered
                    if abs(y - median_y) <= max_y_deviation
                ]
            
            # 边缘排除：去掉太靠近左右边缘的圆（排除装饰元素）
            margin = median_r * 0.3
            filtered = [
                (x, y, r) for (x, y, r) in filtered
                if x - r >= -margin and x + r <= roi_w + margin
            ]
            
            filtered = sorted(filtered, key=lambda c: c[0])
            
            if len(filtered) < 7:
                # 不够7个，评分为-1但保留作为fallback
                score = len(filtered) - 7  # 负数
                if best_result is None or score > best_score:
                    best_score = score
                    best_result = (filtered, len(filtered), median_r)
                continue
            
            if len(filtered) == 7:
                # 刚好7个，评估等间距程度
                score = self._spacing_score(filtered)
                if score > best_score:
                    best_score = score
                    best_result = (filtered, 7, median_r)
                continue
            
            # 超过7个：选出等间距最佳的7个子集
            best_subset = self._select_best_7(filtered)
            if best_subset:
                score = self._spacing_score(best_subset)
                if score > best_score:
                    best_score = score
                    best_result = (best_subset, 7, median_r)
        
        if best_result:
            circles, count, median_r = best_result
            return circles, count, median_r
        
        return None, 0, 0
    
    def _spacing_score(self, circles):
        """评估一组圆的等间距程度, 返回0-1的分数"""
        if len(circles) < 2:
            return 0
        x_coords = [c[0] for c in circles]
        gaps = [x_coords[i+1] - x_coords[i] for i in range(len(x_coords)-1)]
        mean_gap = np.mean(gaps)
        if mean_gap == 0:
            return 0
        # 变异系数越小越好 (标准差/均值)
        cv = np.std(gaps) / mean_gap
        return max(0, 1 - cv)
    
    def _select_best_7(self, circles):
        """从多于7个的圆中选出等间距最佳的7个"""
        from itertools import combinations
        
        n = len(circles)
        if n <= 10:
            # 暴力搜索所有组合
            best_combo = None
            best_score = -1
            for combo in combinations(range(n), 7):
                subset = [circles[i] for i in combo]
                score = self._spacing_score(subset)
                if score > best_score:
                    best_score = score
                    best_combo = subset
            return best_combo
        else:
            # 太多组合，使用滑窗 + 贪心
            # 策略1: 取等间距理想位置最近的圆
            x_coords = [c[0] for c in circles]
            x_min, x_max = x_coords[0], x_coords[-1]
            ideal_gap = (x_max - x_min) / 6
            
            best_subset = []
            for start_idx in range(min(n - 6, 4)):
                subset = [circles[start_idx]]
                last_x = circles[start_idx][0]
                
                for target_i in range(1, 7):
                    target_x = circles[start_idx][0] + target_i * ideal_gap
                    # 找最接近target_x的圆
                    closest = min(circles[start_idx+1:], 
                                 key=lambda c: abs(c[0] - target_x))
                    if closest not in subset:
                        subset.append(closest)
                
                if len(subset) == 7:
                    subset = sorted(subset, key=lambda c: c[0])
                    score = self._spacing_score(subset)
                    if not best_subset or score > self._spacing_score(best_subset):
                        best_subset = subset
            
            return best_subset if len(best_subset) == 7 else circles[:7]
    
    def remove_duplicate_heroes(self, hero_data):
        """
        去除重复的英雄ID，保留置信度最高的
        """
        from collections import defaultdict
        
        hero_groups = defaultdict(list)
        for i, (hero_id, confidence, top_k) in enumerate(hero_data):
            hero_groups[hero_id].append((i, confidence, top_k))
            
        final_heroes = [''] * len(hero_data)
        used_heroes = set()
        
        # 按最高置信度排序所有组
        sorted_groups = sorted(hero_groups.items(), 
                              key=lambda x: max(item[1] for item in x[1]), 
                              reverse=True)
        
        for hero_id, items in sorted_groups:
            items.sort(key=lambda x: x[1], reverse=True)
            idx, conf, top_k = items[0]
            if final_heroes[idx] == '':
                final_heroes[idx] = hero_id
                used_heroes.add(hero_id)
        
        # 填补空缺
        for i in range(len(final_heroes)):
            if final_heroes[i] == '':
                _, _, top_k = hero_data[i]
                if top_k:
                    for name, score, _ in top_k:
                        if name not in used_heroes:
                            final_heroes[i] = name
                            used_heroes.add(name)
                            break
                            
        return [h for h in final_heroes if h]

    def recognize_single_image(self, image_path):
        """识别单张图片 - 确保检测7个圆形且无重复英雄"""
        img = read_img(image_path)
        if img is None:
            log.info(f"  [错误] 无法读取图片: {image_path}")
            return []
        
        h, w = img.shape[:2]
        
        if h < config.HEIGHT_THRESHOLD:
            roi = img
        else:
            roi = img[int(h * config.ROI_CROP_RATIO):h, :]
        
        circles, count, median_r = self.detect_exactly_7_circles(roi)
        
        if count == 0:
            log.info(f"  ❌ 未检测到圆形")
            return []
        
        log.info(f"  检测到 {count} 个圆形 (目标: 7个)")
        
        raw_results = []
        
        for i, (cx, cy, r) in enumerate(circles):
            y1 = max(0, cy - r)
            y2 = min(roi.shape[0], cy + r)
            x1 = max(0, cx - r)
            x2 = min(roi.shape[1], cx + r)
            
            face = roi[y1:y2, x1:x2]
            
            top_k, confidence = self.recognizer.match_hero(face)
            
            if top_k:
                name = top_k[0][0]
                threshold = config.TEMPLATE_MATCHING_THRESHOLD
                if confidence >= threshold:
                    raw_results.append((name, confidence, top_k))
                    log.info(f"    位置 {i+1}: {name} ({confidence:.4f})")
                else:
                    log.info(f"    位置 {i+1}: {name} (低置信度 {confidence:.4f})")
                    raw_results.append((name, confidence, top_k))

        if raw_results:
            hero_ids = self.remove_duplicate_heroes(raw_results)
            return hero_ids
            
        return []

    def process_all(self):
        """处理所有图片"""
        image_files = [
            f for f in os.listdir(self.input_dir)
            if os.path.isfile(os.path.join(self.input_dir, f))
            and f.lower().endswith(('.jpg', '.png', '.jpeg'))
        ]
        
        if not image_files:
            log.info(f"\n[警告] {self.input_dir} 目录中没有图片")
            return
        
        log.info(f"\n[批量识别] 找到 {len(image_files)} 张图片")
        log.info("=" * 70)
        
        for idx, filename in enumerate(image_files, 1):
            log.info(f"\n[{idx}/{len(image_files)}] 处理: {filename}")
            
            image_path = os.path.join(self.input_dir, filename)
            hero_ids = self.recognize_single_image(image_path)
            
            self.results[filename] = hero_ids
            self.all_heroes.extend(hero_ids)
            
            log.info(f"  结果: {', '.join(hero_ids)}")
        
        log.info("\n" + "=" * 70)
    
    def generate_statistics(self):
        """生成统计信息"""
        return {
            'summary': {'total': len(self.results)},
            'hero_frequency': dict(Counter(self.all_heroes)),
            'details': self.results
        }
    
    def print_hero_frequency(self, stats):
        """在控制台打印英雄出现频次和比例"""
        freq = stats.get('hero_frequency', {})
        if not freq:
            log.info("\n[统计] 未识别到任何英雄")
            return
        
        total = sum(freq.values())
        sorted_heroes = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        
        log.info("\n" + "=" * 50)
        log.info("  英雄出现频次统计")
        log.info("=" * 50)
        log.info(f"{'排名':<6}{'英雄':<12}{'次数':<8}{'占比':<10}")
        log.info("-" * 50)
        
        for rank, (hero, count) in enumerate(sorted_heroes, 1):
            ratio = count / total * 100
            log.info(f"{rank:<6}{hero:<12}{count:<8}{ratio:.1f}%")
        
        log.info("-" * 50)
        log.info(f"{'合计':<18}{total:<8}")
        log.info(f"共识别 {len(stats['details'])} 张图片，识别出 {len(freq)} 个不同英雄")
        log.info("=" * 50)
    
    def export_results(self, stats):
        """导出结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 导出识别详情 CSV
        detail_csv = os.path.join(self.output_dir, f"details_{timestamp}.csv")
        with open(detail_csv, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['文件名', '检测数', '目标数', '完成度', '英雄列表'])
            
            for filename, hero_ids in stats['details'].items():
                count = len(hero_ids)
                status = "完美" if count == 7 else f"缺{7-count}个"
                heroes_str = ', '.join(hero_ids) if hero_ids else ""
                writer.writerow([filename, count, 7, status, heroes_str])
        log.info(f"[导出] 详情 CSV: {detail_csv}")
        
        # 导出英雄频次 CSV
        freq = stats.get('hero_frequency', {})
        if freq:
            freq_csv = os.path.join(self.output_dir, f"frequency_{timestamp}.csv")
            total = sum(freq.values())
            sorted_heroes = sorted(freq.items(), key=lambda x: x[1], reverse=True)
            
            with open(freq_csv, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['排名', '英雄', '出现次数', '占比(%)'])
                for rank, (hero, count) in enumerate(sorted_heroes, 1):
                    ratio = count / total * 100
                    writer.writerow([rank, hero, count, f"{ratio:.1f}"])
            log.info(f"[导出] 频次 CSV: {freq_csv}")

    def run(self):
        self.process_all()
        stats = self.generate_statistics()
        if self.results:
            self.print_hero_frequency(stats)
            self.export_results(stats)

def main():
    import sys
    
    try:
        input_dir = sys.argv[1] if len(sys.argv) > 1 else "input"
        batch = EnhancedBatchRecognizer(input_dir=input_dir)
        batch.run()
        
    except Exception as e:
        log.error(f"ERROR: {e}")
        log.error(traceback.format_exc())

if __name__ == "__main__":
    main()
