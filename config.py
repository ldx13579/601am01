import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, 'wifi_positioning.db')
SECRET_KEY = 'wifi-positioning-demo-key'
ADMIN_PASSWORD = 'admin123'

N_APS = 6
AP_NAMES = [f"AP{i+1}" for i in range(N_APS)]

DENSITY_INCREASE_THRESHOLD = 1.5
DENSITY_SAMPLES_PER_TRIGGER = 5

MIN_MEASUREMENTS_PER_SUBMISSION = 3
MAX_MEASUREMENTS_PER_SUBMISSION = 10

# 相邻两次测量方位角最小间隔（度）
MIN_BEARING_INTERVAL = 60

# 合成指纹空间距离验证：RSSI欧氏距离超过此值时拒绝插入
SYNTHETIC_MAX_RSSI_DISTANCE = 25.0
# 合成指纹与最近邻物理距离的合理范围（米）
SYNTHETIC_MAX_PHYSICAL_DISTANCE = 8.0
