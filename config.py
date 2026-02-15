
import os

# ================= 路径配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据库路径 (129个英名头像)
DB_DIR = os.path.join(BASE_DIR, 'Only_Avatars')

# 缓存文件路径
CACHE_DIR = os.path.join(BASE_DIR, 'cache')
CACHE_FILE = os.path.join(CACHE_DIR, 'features_cache.pkl')
CACHE_VERSION = 'v2.0_multi_feature'  # 多特征融合版本

# 输入/输出路径
INPUT_DIR = os.path.join(BASE_DIR, 'input')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
VIS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'visualization')
BATCH_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'batch_results')

# ================= 识别配置 =================
# 模板匹配阈值 (0-1, 融合得分低于此值的结果视为低置信度)
TEMPLATE_MATCHING_THRESHOLD = 0.3

# 图像尺寸 (模板匹配建议尺寸)
IMAGE_SIZE = (90, 90)

# Top-K 结果数量
TOP_K = 5

# ================= 多特征融合权重 =================
# 三种特征的融合权重，总和=1.0
WEIGHT_HISTOGRAM = 0.35    # HSV 直方图相似度
WEIGHT_TEMPLATE = 0.40     # 模板匹配得分
WEIGHT_ORB = 0.25          # ORB 特征点匹配得分

# 圆形掩码内缩比例 (去除金色边框)
MASK_SHRINK_RATIO = 0.82

# ================= 检测配置 =================
DETECTION_PARAMS = {
    'dp': 1.2,
    'minDist': 50,
    'param1': 50,
    'param2': 25,
    'minRadius': 15,
    'maxRadius': 60
}

# ROI 裁剪比例
ROI_CROP_RATIO = 0.4
HEIGHT_THRESHOLD = 500

# ================= 其他配置 =================
ENABLE_CACHE = True
SAVE_VISUALIZATION = True