"""
WiFi指纹在线增量学习系统 —— 基于均值漂移的增量模式更新
- 新RSSI样本到达时增量更新参考点模点，无需重聚类
- 指数衰减遗忘机制，旧样本权重随时间递减
- 自适应遗忘因子：根据稳态误差波动幅度自动调节lambda
- 定期窗口重聚类校准：修正增量更新的累积偏差
- 测试定位误差收敛速度
- 模拟环境变化，观察模型自适应响应延迟
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from sklearn.cluster import MeanShift
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

# ========== 环境配置（与原系统一致） ==========
N_APS = 6
AP_NAMES = [f"AP{i+1}" for i in range(N_APS)]

true_means = {
    "参考点A（教室101）": np.array([-35, -50, -65, -72, -80, -45], dtype=float),
    "参考点B（走廊中部）": np.array([-55, -40, -48, -60, -70, -65], dtype=float),
    "参考点C（实验室201）": np.array([-70, -68, -42, -38, -55, -75], dtype=float),
}

noise_stds = np.array([3.0, 2.5, 4.0, 3.5, 2.0, 3.0])

reference_positions = {
    "参考点A（教室101）": np.array([0.0, 0.0]),
    "参考点B（走廊中部）": np.array([15.0, 0.0]),
    "参考点C（实验室201）": np.array([15.0, 12.0]),
}

ap_positions = {
    "AP1": np.array([0.0, 5.0]),
    "AP2": np.array([7.5, 0.0]),
    "AP3": np.array([15.0, 5.0]),
    "AP4": np.array([15.0, 12.0]),
    "AP5": np.array([7.5, 12.0]),
    "AP6": np.array([0.0, 12.0]),
}


# ========== 增量模式跟踪器（含自适应遗忘 + 重聚类校准） ==========
class IncrementalModeTracker:
    """
    基于加权均值漂移的在线增量模式点更新器。

    增强特性：
    1. 自适应遗忘因子：监控近期模点漂移幅度(稳态误差波动)，
       波动大时增大lambda加速收敛，波动小时减小lambda提升精度。
    2. 定期重聚类校准：每隔recalibrate_interval步，对窗口内全量数据
       执行一次MeanShift，将结果与增量模点比对，修正累积偏差。
    """

    def __init__(self, name, bandwidth=8.0, decay_lambda=0.05,
                 max_window=200, lr_base=0.3,
                 lambda_min=0.01, lambda_max=0.30,
                 fluctuation_window=10,
                 recalibrate_interval=30, recalibrate_blend=0.4):
        self.name = name
        self.bandwidth = bandwidth
        self.decay_lambda = decay_lambda
        self.max_window = max_window
        self.lr_base = lr_base

        # 自适应lambda参数
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.fluctuation_window = fluctuation_window

        # 重聚类校准参数
        self.recalibrate_interval = recalibrate_interval
        self.recalibrate_blend = recalibrate_blend  # 校准混合系数(0=全增量,1=全重聚类)

        self.samples = []       # [(timestamp, rssi_vector), ...]
        self.mode = None        # 当前模点估计
        self.n_updates = 0      # 累计更新次数
        self.mode_history = []  # 模点演化轨迹
        self.lambda_history = []  # lambda演化记录
        self.recalibrate_log = []  # 重聚类校准记录

    def _compute_weights(self, current_time):
        """计算所有样本的时间衰减权重"""
        weights = np.array([
            np.exp(-self.decay_lambda * (current_time - t))
            for t, _ in self.samples
        ])
        return weights

    def _gaussian_kernel(self, distances):
        """高斯核函数"""
        return np.exp(-0.5 * (distances / self.bandwidth) ** 2)

    def _effective_sample_count(self, weights):
        """有效样本数 = sum(w)^2 / sum(w^2)，衡量信息量"""
        w_sum = weights.sum()
        if w_sum < 1e-10:
            return 0.0
        return w_sum ** 2 / (weights ** 2).sum()

    def _adapt_lambda(self):
        """
        自适应遗忘因子调节。

        策略：计算最近fluctuation_window步内模点漂移量的标准差（波动幅度）。
        - 波动大（环境变化/尚未收敛）→ 增大lambda，加速遗忘旧数据
        - 波动小（已收敛/环境稳定）→ 减小lambda，保留更多历史提升精度

        使用sigmoid映射将波动幅度映射到[lambda_min, lambda_max]区间。
        """
        if len(self.mode_history) < self.fluctuation_window + 1:
            return

        recent_modes = np.array(self.mode_history[-self.fluctuation_window:])
        # 逐步漂移量
        shifts = np.linalg.norm(np.diff(recent_modes, axis=0), axis=1)
        fluctuation = np.std(shifts)
        mean_shift_mag = np.mean(shifts)

        # 综合指标：均值漂移幅度 + 波动标准差
        signal = mean_shift_mag + 0.5 * fluctuation

        # sigmoid映射：signal在[0.5, 3.0]区间映射到[lambda_min, lambda_max]
        # signal小 → lambda小(精度模式)；signal大 → lambda大(快速响应模式)
        midpoint = 1.5
        steepness = 2.0
        sigmoid = 1.0 / (1.0 + np.exp(-steepness * (signal - midpoint)))

        new_lambda = self.lambda_min + sigmoid * (self.lambda_max - self.lambda_min)

        # 平滑过渡，避免lambda剧烈抖动
        alpha = 0.3
        self.decay_lambda = (1 - alpha) * self.decay_lambda + alpha * new_lambda

    def _recalibrate(self, current_time):
        """
        窗口内全量数据重聚类校准。

        对当前窗口中有效样本(衰减权重>阈值)执行一次标准MeanShift，
        选择最大簇的簇心作为重聚类模点，与增量模点加权混合修正偏差。
        """
        if len(self.samples) < 10:
            return

        time_weights = self._compute_weights(current_time)
        valid_mask = time_weights > 0.01
        if valid_mask.sum() < 5:
            return

        active_samples = np.array([self.samples[i][1]
                                   for i in range(len(self.samples)) if valid_mask[i]])
        active_weights = time_weights[valid_mask]

        # 加权重采样：按权重重复样本模拟加权聚类效果
        n_resample = min(100, len(active_samples) * 2)
        probs = active_weights / active_weights.sum()
        indices = np.random.choice(len(active_samples), size=n_resample,
                                   replace=True, p=probs)
        resampled = active_samples[indices]

        try:
            ms = MeanShift(bandwidth=self.bandwidth, bin_seeding=True)
            ms.fit(resampled)
            labels = ms.labels_
            centers = ms.cluster_centers_

            # 选最大簇
            unique, counts = np.unique(labels, return_counts=True)
            dominant_idx = unique[np.argmax(counts)]
            recluster_mode = centers[dominant_idx]

            # 计算累积偏差
            drift = np.linalg.norm(recluster_mode - self.mode)

            # 自适应混合：偏差越大，越信任重聚类结果
            blend = self.recalibrate_blend * min(1.0, drift / self.bandwidth)
            corrected_mode = (1 - blend) * self.mode + blend * recluster_mode

            self.recalibrate_log.append({
                "time": current_time,
                "drift": drift,
                "blend": blend,
                "incremental_mode": self.mode.copy(),
                "recluster_mode": recluster_mode.copy(),
                "corrected_mode": corrected_mode.copy(),
            })

            self.mode = corrected_mode

        except Exception:
            pass

    def update(self, rssi_vector, timestamp):
        """
        增量更新：接收一个新RSSI样本，更新模点。

        步骤：
        1. 将新样本加入窗口（超限则淘汰最旧样本）
        2. 自适应调节遗忘因子lambda
        3. 计算所有样本的时间衰减权重
        4. 以当前模点为中心，计算高斯核空间权重
        5. 综合时间权重和空间权重，计算加权均值漂移向量
        6. 以自适应学习率更新模点
        7. 定期触发重聚类校准
        """
        rssi_vector = np.array(rssi_vector, dtype=float)

        # 加入样本窗口
        self.samples.append((timestamp, rssi_vector))
        if len(self.samples) > self.max_window:
            self.samples.pop(0)

        self.n_updates += 1

        # 初始模点：第一个样本
        if self.mode is None:
            self.mode = rssi_vector.copy()
            self.mode_history.append(self.mode.copy())
            self.lambda_history.append(self.decay_lambda)
            return self.mode.copy()

        # 自适应遗忘因子
        self._adapt_lambda()
        self.lambda_history.append(self.decay_lambda)

        # 计算时间衰减权重
        time_weights = self._compute_weights(timestamp)

        # 淘汰权重极低的样本（加速计算）
        valid_mask = time_weights > 1e-4
        if valid_mask.sum() < 2:
            valid_mask = np.ones(len(self.samples), dtype=bool)

        active_samples = np.array([self.samples[i][1] for i in range(len(self.samples)) if valid_mask[i]])
        active_weights = time_weights[valid_mask]

        # 计算空间距离（到当前模点）
        diffs = active_samples - self.mode
        distances = np.linalg.norm(diffs, axis=1)

        # 高斯核空间权重
        spatial_weights = self._gaussian_kernel(distances)

        # 综合权重 = 时间权重 * 空间权重
        combined_weights = active_weights * spatial_weights
        w_sum = combined_weights.sum()

        if w_sum < 1e-10:
            self.mode_history.append(self.mode.copy())
            return self.mode.copy()

        # 加权均值漂移向量
        shift_vector = (combined_weights[:, np.newaxis] * diffs).sum(axis=0) / w_sum

        # 自适应学习率：随有效样本数递减
        n_eff = self._effective_sample_count(active_weights)
        lr = self.lr_base / (1.0 + 0.1 * np.sqrt(max(n_eff - 1, 0)))

        # 更新模点
        self.mode = self.mode + lr * shift_vector

        # 定期重聚类校准
        if self.n_updates % self.recalibrate_interval == 0 and len(self.samples) >= 10:
            self._recalibrate(timestamp)

        self.mode_history.append(self.mode.copy())

        return self.mode.copy()

    def get_effective_samples(self, current_time):
        """返回当前有效样本数"""
        if not self.samples:
            return 0.0
        weights = self._compute_weights(current_time)
        return self._effective_sample_count(weights)

    def get_current_lambda(self):
        """返回当前遗忘因子"""
        return self.decay_lambda

    def reset(self):
        """重置跟踪器"""
        self.samples = []
        self.mode = None
        self.n_updates = 0
        self.mode_history = []
        self.lambda_history = []
        self.recalibrate_log = []


# ========== 定位误差计算 ==========
def compute_localization_error(fingerprint_db, test_rssi, true_position):
    """
    用当前指纹库定位测试点，返回定位误差（米）。
    使用kNN加权定位（与原系统一致）。
    """
    ref_names = list(fingerprint_db.keys())
    ref_vectors = np.array([fingerprint_db[name] for name in ref_names])

    distances = np.linalg.norm(ref_vectors - test_rssi, axis=1)
    k = min(3, len(ref_names))
    top_k = np.argsort(distances)[:k]

    top_k_dist = distances[top_k]
    epsilon = 1e-6
    weights = 1.0 / (top_k_dist + epsilon)
    weights /= weights.sum()

    top_k_pos = np.array([reference_positions[ref_names[i]] for i in top_k])
    estimated_pos = np.average(top_k_pos, axis=0, weights=weights)

    error = np.linalg.norm(estimated_pos - true_position)
    return error


def compute_mode_error(fingerprint_db, current_true_means):
    """计算所有参考点模点与当前真实均值的平均RSSI空间距离(dB)"""
    errors = []
    for name in fingerprint_db:
        if name in current_true_means:
            err = np.linalg.norm(fingerprint_db[name] - current_true_means[name])
            errors.append(err)
    return np.mean(errors) if errors else np.nan


def generate_test_points(n_points=12, seed=123):
    """
    生成测试点：每个参考点位置附近生成若干测试RSSI。
    测试点位于参考点坐标处（小偏移），用真实均值+噪声作为RSSI。
    这样定位误差直接反映指纹库质量。
    """
    rng = np.random.RandomState(seed)
    test_points = []

    ref_names = list(true_means.keys())
    ref_pos = [reference_positions[name] for name in ref_names]
    ref_means_arr = [true_means[name] for name in ref_names]

    points_per_ref = n_points // len(ref_names)
    for idx, name in enumerate(ref_names):
        for _ in range(points_per_ref):
            # 位置在参考点附近1米范围内
            offset = rng.randn(2) * 1.0
            true_pos = ref_pos[idx] + offset

            # RSSI：该参考点的真实均值 + 小噪声
            rssi = ref_means_arr[idx] + rng.randn(N_APS) * noise_stds * 0.6
            rssi = np.clip(rssi, -100, -20)

            test_points.append({"position": true_pos, "rssi": rssi, "ref_name": name})

    return test_points


# ========== 实验1：收敛速度测试 ==========
def experiment_convergence(n_samples=150, n_test_points=12):
    """
    逐样本喂入，观察定位误差收敛曲线。
    双指标评估：
    - 模点误差：模点与真实均值的RSSI空间距离(dB)
    - 定位误差：用当前指纹库对测试点做kNN定位的物理距离(m)
    """
    print("=" * 60)
    print("实验1：在线增量学习收敛速度测试")
    print("=" * 60)

    trackers = {}
    for name in true_means:
        trackers[name] = IncrementalModeTracker(
            name=name, bandwidth=8.0, decay_lambda=0.05,
            max_window=200, lr_base=0.3
        )

    test_points = generate_test_points(n_test_points)
    loc_error_history = []
    mode_error_history = []
    per_ref_error = {name: [] for name in true_means}

    rng = np.random.RandomState(42)

    for t in range(n_samples):
        for name, mean in true_means.items():
            noise = rng.randn(N_APS) * noise_stds
            sample = np.clip(mean + noise, -100, -20)
            trackers[name].update(sample, timestamp=t)

        fingerprint_db = {}
        for name, tracker in trackers.items():
            if tracker.mode is not None:
                fingerprint_db[name] = tracker.mode

        if len(fingerprint_db) < len(true_means):
            loc_error_history.append(np.nan)
            mode_error_history.append(np.nan)
            continue

        # 模点误差
        m_err = compute_mode_error(fingerprint_db, true_means)
        mode_error_history.append(m_err)

        # 定位误差
        errors = []
        for tp in test_points:
            err = compute_localization_error(fingerprint_db, tp["rssi"], tp["position"])
            errors.append(err)
        loc_error_history.append(np.mean(errors))

        # 各参考点独立模点误差
        for name in true_means:
            mode_err = np.linalg.norm(trackers[name].mode - true_means[name])
            per_ref_error[name].append(mode_err)

        if (t + 1) % 30 == 0 or t == 0:
            n_eff = {name.split("（")[0]: f"{trackers[name].get_effective_samples(t):.1f}"
                     for name in true_means}
            print(f"  样本数={t+1:>3d} | 模点误差={m_err:.2f}dB | "
                  f"定位误差={loc_error_history[-1]:.3f}m | 有效样本数={n_eff}")

    # 收敛判定：模点误差降到2dB以内
    print(f"\n  最终模点误差: {mode_error_history[-1]:.3f}dB")
    print(f"  最终定位误差: {loc_error_history[-1]:.3f}m")
    converged_at = next((i for i, e in enumerate(mode_error_history)
                         if e is not np.nan and e < 2.0), None)
    print(f"  收敛判定（模点误差<2dB）: ", end="")
    if converged_at is not None:
        print(f"第{converged_at+1}个样本时")
    else:
        print("未收敛")

    return loc_error_history, mode_error_history, per_ref_error, trackers


# ========== 实验2：环境变化自适应测试 ==========
def experiment_adaptation(n_samples=200, change_point=80):
    """
    模拟环境突变：在change_point时刻，参考点A的AP1/AP2信号增强8dB
    （模拟教室门打开或新障碍物移除），观察模型自适应恢复过程。
    对比不同遗忘率(lambda)的响应速度。
    用模点与当前真实均值的距离作为误差指标。
    """
    print(f"\n{'=' * 60}")
    print("实验2：环境变化自适应响应测试")
    print("=" * 60)
    print(f"  变化时刻: 第{change_point}个样本")
    print(f"  变化内容: 参考点A的AP1, AP2信号均值+8dB（模拟障碍物移除）")

    lambdas_to_test = [0.01, 0.05, 0.10, 0.20]
    results = {}

    # 环境变化前后的真实均值
    mean_A_before = true_means["参考点A（教室101）"].copy()
    mean_A_after = mean_A_before.copy()
    mean_A_after[0] += 8.0  # AP1 +8dB
    mean_A_after[1] += 8.0  # AP2 +8dB

    for lam in lambdas_to_test:
        trackers = {}
        for name in true_means:
            trackers[name] = IncrementalModeTracker(
                name=name, bandwidth=8.0, decay_lambda=lam,
                max_window=200, lr_base=0.3,
                lambda_min=lam, lambda_max=lam,  # 固定lambda，禁用自适应
                recalibrate_interval=99999,  # 禁用重聚类
            )

        error_history = []
        rng_local = np.random.RandomState(99)

        for t in range(n_samples):
            # 构建当前时刻的真实均值
            current_true = dict(true_means)
            for name, mean in true_means.items():
                if name == "参考点A（教室101）" and t >= change_point:
                    current_mean = mean_A_after
                else:
                    current_mean = mean

                noise = rng_local.randn(N_APS) * noise_stds
                sample = np.clip(current_mean + noise, -100, -20)
                trackers[name].update(sample, timestamp=t)

            # 计算模点与"当前"真实均值的距离
            # 环境变化后，真实目标变了，所以用变化后的均值衡量
            current_true_means = {}
            for name in true_means:
                if name == "参考点A（教室101）" and t >= change_point:
                    current_true_means[name] = mean_A_after
                else:
                    current_true_means[name] = true_means[name]

            fingerprint_db = {name: tr.mode for name, tr in trackers.items() if tr.mode is not None}
            if len(fingerprint_db) == len(true_means):
                err = compute_mode_error(fingerprint_db, current_true_means)
                error_history.append(err)
            else:
                error_history.append(np.nan)

        results[lam] = error_history

        # 计算恢复延迟：变化后模点误差回到2dB以内
        recovery_threshold = 2.0
        recovery_idx = None
        for i in range(change_point, n_samples):
            if error_history[i] <= recovery_threshold:
                recovery_idx = i - change_point
                break

        pre_err = np.mean(error_history[max(0, change_point-10):change_point])
        print(f"  λ={lam:.2f} | 变化前模点误差={pre_err:.2f}dB | "
              f"恢复延迟(到<2dB)={'%d样本' % recovery_idx if recovery_idx else '未恢复'} | "
              f"最终误差={error_history[-1]:.2f}dB")

    return results, change_point, lambdas_to_test


# ========== 实验3：模点轨迹跟踪 ==========
def experiment_mode_trajectory(n_samples=200, change_point=80):
    """
    记录参考点A的模点在AP1/AP2维度上的演化轨迹，
    展示环境变化前后模点的漂移过程。
    """
    print(f"\n{'=' * 60}")
    print("实验3：模点轨迹跟踪（参考点A，AP1-AP2平面）")
    print("=" * 60)

    mean_A_before = true_means["参考点A（教室101）"].copy()
    mean_A_after = mean_A_before.copy()
    mean_A_after[0] += 8.0
    mean_A_after[1] += 8.0

    tracker = IncrementalModeTracker(
        name="参考点A", bandwidth=8.0, decay_lambda=0.05,
        max_window=200, lr_base=0.3
    )

    rng = np.random.RandomState(77)

    for t in range(n_samples):
        if t < change_point:
            current_mean = mean_A_before
        else:
            current_mean = mean_A_after

        noise = rng.randn(N_APS) * noise_stds
        sample = np.clip(current_mean + noise, -100, -20)
        tracker.update(sample, timestamp=t)

    trajectory = np.array(tracker.mode_history)

    print(f"  初始模点 AP1={trajectory[0, 0]:.2f}, AP2={trajectory[0, 1]:.2f}")
    print(f"  变化前模点(t={change_point-1}) AP1={trajectory[change_point-1, 0]:.2f}, AP2={trajectory[change_point-1, 1]:.2f}")
    print(f"  最终模点(t={n_samples-1}) AP1={trajectory[-1, 0]:.2f}, AP2={trajectory[-1, 1]:.2f}")
    print(f"  真实目标 AP1={mean_A_after[0]:.2f}, AP2={mean_A_after[1]:.2f}")

    return trajectory, change_point, mean_A_before, mean_A_after


# ========== 实验4：自适应lambda + 重聚类校准 vs 固定lambda 对比 ==========
def experiment_adaptive_vs_fixed(n_samples=200, change_point=80):
    """
    对比三种模式在环境突变场景下的表现：
    1. 固定lambda=0.05（基线）
    2. 自适应lambda（无重聚类校准）
    3. 自适应lambda + 定期重聚类校准（完整方案）

    环境变化：参考点A的AP1/AP2在change_point时刻+8dB
    """
    print(f"\n{'=' * 60}")
    print("实验4：自适应遗忘因子 + 重聚类校准 效果对比")
    print("=" * 60)
    print(f"  对比方案: 固定λ=0.05 / 自适应λ / 自适应λ+重聚类校准")
    print(f"  环境变化: t={change_point}时参考点A AP1,AP2 +8dB")

    mean_A_before = true_means["参考点A（教室101）"].copy()
    mean_A_after = mean_A_before.copy()
    mean_A_after[0] += 8.0
    mean_A_after[1] += 8.0

    configs = {
        "固定λ=0.05": {
            "decay_lambda": 0.05,
            "lambda_min": 0.05, "lambda_max": 0.05,  # 固定不变
            "recalibrate_interval": 99999,  # 不触发重聚类
        },
        "自适应λ (无校准)": {
            "decay_lambda": 0.05,
            "lambda_min": 0.01, "lambda_max": 0.30,
            "recalibrate_interval": 99999,  # 不触发重聚类
        },
        "自适应λ + 重聚类校准": {
            "decay_lambda": 0.05,
            "lambda_min": 0.01, "lambda_max": 0.30,
            "recalibrate_interval": 30,
        },
    }

    results = {}
    lambda_traces = {}

    for config_name, params in configs.items():
        trackers = {}
        for name in true_means:
            trackers[name] = IncrementalModeTracker(
                name=name, bandwidth=8.0,
                decay_lambda=params["decay_lambda"],
                max_window=200, lr_base=0.3,
                lambda_min=params["lambda_min"],
                lambda_max=params["lambda_max"],
                recalibrate_interval=params["recalibrate_interval"],
                recalibrate_blend=0.4,
            )

        error_history = []
        rng_local = np.random.RandomState(99)

        for t in range(n_samples):
            for name, mean in true_means.items():
                if name == "参考点A（教室101）" and t >= change_point:
                    current_mean = mean_A_after
                else:
                    current_mean = mean

                noise = rng_local.randn(N_APS) * noise_stds
                sample = np.clip(current_mean + noise, -100, -20)
                trackers[name].update(sample, timestamp=t)

            current_true_means = {}
            for name in true_means:
                if name == "参考点A（教室101）" and t >= change_point:
                    current_true_means[name] = mean_A_after
                else:
                    current_true_means[name] = true_means[name]

            fingerprint_db = {name: tr.mode for name, tr in trackers.items() if tr.mode is not None}
            if len(fingerprint_db) == len(true_means):
                err = compute_mode_error(fingerprint_db, current_true_means)
                error_history.append(err)
            else:
                error_history.append(np.nan)

        results[config_name] = error_history
        # 记录参考点A的lambda轨迹
        lambda_traces[config_name] = trackers["参考点A（教室101）"].lambda_history

        # 统计
        pre_err = np.mean(error_history[max(0, change_point-10):change_point])
        recovery_threshold = 2.0
        recovery_idx = None
        for i in range(change_point, n_samples):
            if error_history[i] <= recovery_threshold:
                recovery_idx = i - change_point
                break
        final_err = error_history[-1]
        # 稳态波动：最后30步的标准差
        steady_std = np.std(error_history[-30:])

        print(f"  {config_name:<20s} | 变化前={pre_err:.2f}dB | "
              f"恢复延迟={'%2d样本' % recovery_idx if recovery_idx else '未恢复':>6s} | "
              f"最终={final_err:.2f}dB | 稳态波动={steady_std:.3f}dB")

        # 报告重聚类信息
        n_recal = len(trackers["参考点A（教室101）"].recalibrate_log)
        if n_recal > 0:
            drifts = [r["drift"] for r in trackers["参考点A（教室101）"].recalibrate_log]
            print(f"    重聚类校准: {n_recal}次, 平均偏差={np.mean(drifts):.3f}dB, "
                  f"最大偏差={np.max(drifts):.3f}dB")

    return results, lambda_traces, change_point


# ========== 运行实验 ==========
print("=" * 60)
print("WiFi指纹在线增量学习系统")
print("基于加权均值漂移的增量模式更新 + 指数遗忘机制")
print("含自适应遗忘因子 + 定期重聚类校准")
print("=" * 60)

# 实验1
loc_error_history, mode_error_history, per_ref_error, trackers = experiment_convergence(n_samples=150)

# 实验2
adaptation_results, change_point, lambdas = experiment_adaptation(n_samples=200, change_point=80)

# 实验3
trajectory, traj_change_point, mean_before, mean_after = experiment_mode_trajectory(n_samples=200, change_point=80)

# 实验4
adaptive_results, lambda_traces, adapt_change_point = experiment_adaptive_vs_fixed(n_samples=200, change_point=80)


# ========== 可视化 ==========

# 图1：收敛曲线
fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(14, 5))

# 1a: 模点误差收敛（主指标）
ax1a.plot(range(1, len(mode_error_history)+1), mode_error_history, 'b-', linewidth=2, label='平均模点误差')
ax1a.axhline(y=2.0, color='r', linestyle='--', alpha=0.7, label='收敛阈值 (2.0 dB)')
converged_at = next((i for i, e in enumerate(mode_error_history)
                     if e is not np.nan and e < 2.0), None)
if converged_at:
    ax1a.axvline(x=converged_at+1, color='g', linestyle=':', alpha=0.7,
                 label=f'收敛点 (n={converged_at+1})')
ax1a.set_xlabel('累计样本数', fontsize=11)
ax1a.set_ylabel('模点误差 (dB)', fontsize=11)
ax1a.set_title('在线增量学习：模点收敛曲线', fontsize=13, fontweight='bold')
ax1a.legend(fontsize=10)
ax1a.grid(True, alpha=0.3)
ax1a.set_ylim(bottom=0)

# 1b: 各参考点模点误差
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
for idx, (name, errors) in enumerate(per_ref_error.items()):
    short_name = name.split("（")[0]
    ax1b.plot(range(1, len(errors)+1), errors, color=colors[idx],
              linewidth=1.5, alpha=0.8, label=short_name)
ax1b.set_xlabel('累计样本数', fontsize=11)
ax1b.set_ylabel('模点与真实均值的距离 (dB)', fontsize=11)
ax1b.set_title('各参考点模点收敛过程', fontsize=13, fontweight='bold')
ax1b.legend(fontsize=10)
ax1b.grid(True, alpha=0.3)
ax1b.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig("incremental_convergence.png", dpi=150, bbox_inches='tight')
print(f"\n✓ 收敛曲线已保存: incremental_convergence.png")


# 图2：环境变化自适应
fig2, ax2 = plt.subplots(figsize=(12, 6))

lambda_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']
for lam, color in zip(lambdas, lambda_colors):
    errors = adaptation_results[lam]
    ax2.plot(range(1, len(errors)+1), errors, color=color, linewidth=1.8,
             alpha=0.85, label=f'λ={lam:.2f}')

ax2.axvline(x=change_point, color='black', linestyle='--', linewidth=2, alpha=0.7,
            label=f'环境突变 (t={change_point})')
ax2.axhline(y=2.0, color='gray', linestyle=':', alpha=0.5, label='恢复阈值 (2dB)')

ax2.set_xlabel('累计样本数', fontsize=11)
ax2.set_ylabel('模点误差 (dB)', fontsize=11)
ax2.set_title('环境变化后的自适应响应（不同遗忘率对比）\n'
              '参考点A: AP1, AP2均值+8dB', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10, loc='upper right')
ax2.grid(True, alpha=0.3)
ax2.set_ylim(bottom=0)

ax2.annotate('环境突变', xy=(change_point, ax2.get_ylim()[1]*0.9),
             fontsize=10, ha='center', color='red', fontweight='bold')

plt.tight_layout()
plt.savefig("incremental_adaptation.png", dpi=150, bbox_inches='tight')
print(f"✓ 自适应响应图已保存: incremental_adaptation.png")


# 图3：模点轨迹
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 5))

n_steps = len(trajectory)
time_axis = range(n_steps)

# 3a: AP1维度上的模点演化
ax3a.plot(time_axis, trajectory[:, 0], 'b-', linewidth=1.5, label='模点 AP1 分量')
ax3a.axhline(y=mean_before[0], color='green', linestyle='--', alpha=0.7, label=f'变化前真实值 ({mean_before[0]:.0f}dBm)')
ax3a.axhline(y=mean_after[0], color='red', linestyle='--', alpha=0.7, label=f'变化后真实值 ({mean_after[0]:.0f}dBm)')
ax3a.axvline(x=traj_change_point, color='black', linestyle=':', alpha=0.5)
ax3a.set_xlabel('时间步', fontsize=11)
ax3a.set_ylabel('AP1 RSSI (dBm)', fontsize=11)
ax3a.set_title('参考点A模点轨迹 — AP1维度', fontsize=13, fontweight='bold')
ax3a.legend(fontsize=9)
ax3a.grid(True, alpha=0.3)

# 3b: AP2维度上的模点演化
ax3b.plot(time_axis, trajectory[:, 1], 'orange', linewidth=1.5, label='模点 AP2 分量')
ax3b.axhline(y=mean_before[1], color='green', linestyle='--', alpha=0.7, label=f'变化前真实值 ({mean_before[1]:.0f}dBm)')
ax3b.axhline(y=mean_after[1], color='red', linestyle='--', alpha=0.7, label=f'变化后真实值 ({mean_after[1]:.0f}dBm)')
ax3b.axvline(x=traj_change_point, color='black', linestyle=':', alpha=0.5)
ax3b.set_xlabel('时间步', fontsize=11)
ax3b.set_ylabel('AP2 RSSI (dBm)', fontsize=11)
ax3b.set_title('参考点A模点轨迹 — AP2维度', fontsize=13, fontweight='bold')
ax3b.legend(fontsize=9)
ax3b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("incremental_mode_trajectory.png", dpi=150, bbox_inches='tight')
print(f"✓ 模点轨迹图已保存: incremental_mode_trajectory.png")


# 图4：自适应lambda + 重聚类校准对比
fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={'height_ratios': [2, 1]})

# 4a: 模点误差对比
config_colors = {'固定λ=0.05': '#e41a1c', '自适应λ (无校准)': '#377eb8', '自适应λ + 重聚类校准': '#4daf4a'}
for config_name, errors in adaptive_results.items():
    ax4a.plot(range(1, len(errors)+1), errors, color=config_colors[config_name],
              linewidth=1.8, alpha=0.85, label=config_name)

ax4a.axvline(x=adapt_change_point, color='black', linestyle='--', linewidth=2, alpha=0.7,
             label=f'环境突变 (t={adapt_change_point})')
ax4a.axhline(y=2.0, color='gray', linestyle=':', alpha=0.5, label='恢复阈值 (2dB)')
ax4a.set_xlabel('累计样本数', fontsize=11)
ax4a.set_ylabel('模点误差 (dB)', fontsize=11)
ax4a.set_title('自适应遗忘因子 + 重聚类校准 效果对比\n'
               '环境突变: 参考点A AP1,AP2 +8dB', fontsize=13, fontweight='bold')
ax4a.legend(fontsize=10, loc='upper right')
ax4a.grid(True, alpha=0.3)
ax4a.set_ylim(bottom=0)

# 4b: lambda演化轨迹
for config_name, lam_trace in lambda_traces.items():
    if len(lam_trace) > 0:
        ax4b.plot(range(1, len(lam_trace)+1), lam_trace, color=config_colors[config_name],
                  linewidth=1.5, alpha=0.8, label=config_name)

ax4b.axvline(x=adapt_change_point, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
ax4b.axhline(y=0.05, color='gray', linestyle=':', alpha=0.3)
ax4b.set_xlabel('累计样本数', fontsize=11)
ax4b.set_ylabel('遗忘因子 λ', fontsize=11)
ax4b.set_title('遗忘因子λ实时演化（参考点A）', fontsize=12, fontweight='bold')
ax4b.legend(fontsize=9, loc='upper left')
ax4b.grid(True, alpha=0.3)
ax4b.set_ylim(0, 0.35)

plt.tight_layout()
plt.savefig("incremental_adaptive_lambda.png", dpi=150, bbox_inches='tight')
print(f"✓ 自适应lambda对比图已保存: incremental_adaptive_lambda.png")


# ========== 汇总报告 ==========
print(f"\n{'=' * 60}")
print("实验汇总")
print(f"{'=' * 60}")
print(f"\n1. 收敛性能（自适应λ + 重聚类校准）:")
print(f"   - 最终模点误差: {mode_error_history[-1]:.3f}dB")
print(f"   - 最终定位误差: {loc_error_history[-1]:.3f}m")
print(f"   - 收敛到2dB所需样本数: {converged_at+1 if converged_at else '未收敛'}")
print(f"   - 各参考点最终模点误差:")
for name, errors in per_ref_error.items():
    short = name.split("（")[0]
    print(f"     {short}: {errors[-1]:.3f} dB")

print(f"\n2. 固定λ环境突变响应:")
for lam in lambdas:
    errors = adaptation_results[lam]
    pre_err = np.mean(errors[max(0, change_point-10):change_point])
    recovery_threshold = 2.0
    recovery = None
    for i in range(change_point, len(errors)):
        if errors[i] <= recovery_threshold:
            recovery = i - change_point
            break
    print(f"   λ={lam:.2f}: 恢复延迟={'%d样本' % recovery if recovery else '未恢复'}, "
          f"变化前误差={pre_err:.2f}dB, 最终误差={errors[-1]:.2f}dB")

print(f"\n3. 自适应λ + 重聚类校准 vs 固定λ:")
for config_name, errors in adaptive_results.items():
    pre_err = np.mean(errors[max(0, adapt_change_point-10):adapt_change_point])
    recovery = None
    for i in range(adapt_change_point, len(errors)):
        if errors[i] <= 2.0:
            recovery = i - adapt_change_point
            break
    steady_std = np.std(errors[-30:])
    print(f"   {config_name:<20s}: 恢复={'%2d样本' % recovery if recovery else '未恢复':>6s}, "
          f"稳态波动={steady_std:.3f}dB, 最终={errors[-1]:.2f}dB")

print(f"\n4. 机制总结:")
print(f"   自适应遗忘因子:")
print(f"   - 监控模点漂移幅度波动，sigmoid映射到[λ_min, λ_max]")
print(f"   - 误差大时自动增大λ加速收敛，误差小时减小λ提升精度")
print(f"   - 兼顾了快速响应和高稳态精度，无需手动选择固定λ")
print(f"   定期重聚类校准:")
print(f"   - 每{trackers[list(trackers.keys())[0]].recalibrate_interval}步对窗口数据执行一次完整MeanShift")
print(f"   - 偏差越大混合系数越高，小偏差时几乎不修正")
print(f"   - 修正增量更新的累积漂移偏差，保证长期精度")

print("\n完成。")
