"""
可导入的WiFi指纹定位引擎，从原始脚本提取核心算法。
"""
import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score

N_APS = 6
AP_NAMES = [f"AP{i+1}" for i in range(N_APS)]

true_means = {
    "参考点A（教室101）": np.array([-35, -50, -65, -72, -80, -45]),
    "参考点B（走廊中部）": np.array([-55, -40, -48, -60, -70, -65]),
    "参考点C（实验室201）": np.array([-70, -68, -42, -38, -55, -75]),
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

PATH_LOSS_PARAMS = {
    "P0": -30.0,
    "n": 3.0,
    "n_min": 2.0,
    "n_max": 5.0,
    "d0": 1.0,
}

AP_FILTER_PARAMS = {
    "max_removal_ratio": 0.5,
    "min_valid_aps": 3,
    "anomaly_threshold": 12.0,
}


def log_distance_rssi(distance, P0=-30.0, n=3.0, d0=1.0):
    if distance < d0:
        distance = d0
    return P0 - 10 * n * np.log10(distance / d0)


def estimate_adaptive_path_loss(rssi_vector, estimated_pos, ap_positions_dict,
                                P0=-30.0, d0=1.0, n_min=2.0, n_max=5.0):
    n_estimates = []
    weights = []

    for i, (ap_name, ap_pos) in enumerate(ap_positions_dict.items()):
        if rssi_vector[i] > P0 or rssi_vector[i] < -100:
            n_estimates.append(np.nan)
            continue

        distance = np.linalg.norm(estimated_pos - ap_pos)
        if distance < d0:
            n_estimates.append(np.nan)
            continue

        log_ratio = 10.0 * np.log10(distance / d0)
        if log_ratio < 1e-6:
            n_estimates.append(np.nan)
            continue

        n_i = (P0 - rssi_vector[i]) / log_ratio
        n_estimates.append(n_i)

        signal_weight = max(0.0, (rssi_vector[i] + 100.0) / 70.0)
        weights.append(signal_weight)

    n_estimates = np.array(n_estimates)
    valid_n = n_estimates[~np.isnan(n_estimates)]

    if len(valid_n) == 0:
        return PATH_LOSS_PARAMS["n"], n_estimates, 0.0

    weights = np.array(weights)
    if len(weights) != len(valid_n):
        weights = np.ones(len(valid_n))

    valid_n_clipped = np.clip(valid_n, n_min, n_max)

    sorted_idx = np.argsort(valid_n_clipped)
    sorted_n = valid_n_clipped[sorted_idx]
    sorted_w = weights[sorted_idx]
    cumulative_w = np.cumsum(sorted_w)
    median_idx = np.searchsorted(cumulative_w, cumulative_w[-1] * 0.5)
    median_idx = min(median_idx, len(sorted_n) - 1)
    adaptive_n = sorted_n[median_idx]

    n_std = np.std(valid_n_clipped)
    consistency = max(0.0, 1.0 - n_std / (n_max - n_min))
    coverage = min(1.0, len(valid_n) / len(ap_positions_dict))
    confidence = consistency * 0.7 + coverage * 0.3

    return float(adaptive_n), n_estimates, float(confidence)


def filter_anomalous_aps(rssi_vector, estimated_pos, ap_positions_dict, threshold=12.0,
                         P0=-30.0, n=3.0, d0=1.0, min_valid=3, max_removal_ratio=0.5):
    n_aps = len(rssi_vector)
    residuals = np.zeros(n_aps)
    physical_mask = np.ones(n_aps, dtype=bool)
    model_mask = np.ones(n_aps, dtype=bool)

    for i, (ap_name, ap_pos) in enumerate(ap_positions_dict.items()):
        if rssi_vector[i] > P0 or rssi_vector[i] < -100:
            physical_mask[i] = False
            residuals[i] = abs(rssi_vector[i] - P0)
            continue

        distance = np.linalg.norm(estimated_pos - ap_pos)
        theoretical_rssi = log_distance_rssi(distance, P0, n, d0)
        residuals[i] = abs(rssi_vector[i] - theoretical_rssi)
        if residuals[i] > threshold:
            model_mask[i] = False

    valid_mask = physical_mask.copy()

    max_removable = int(np.floor(n_aps * max_removal_ratio))
    already_removed = int((~physical_mask).sum())
    remaining_budget = max(0, max_removable - already_removed)

    model_anomalies = np.where(physical_mask & ~model_mask)[0]
    model_anomalies = model_anomalies[np.argsort(-residuals[model_anomalies])]

    removed_count = 0
    for idx in model_anomalies:
        if valid_mask.sum() <= min_valid:
            break
        if removed_count >= remaining_budget:
            break
        valid_mask[idx] = False
        removed_count += 1

    return valid_mask, residuals


def locate_position(rssi_vector, fingerprint_db, ref_positions=None, ap_pos=None,
                    k=3, anomaly_threshold=None, max_iterations=3,
                    max_removal_ratio=None, min_valid_aps=None):
    if ref_positions is None:
        ref_positions = reference_positions
    if ap_pos is None:
        ap_pos = ap_positions
    if anomaly_threshold is None:
        anomaly_threshold = AP_FILTER_PARAMS["anomaly_threshold"]
    if max_removal_ratio is None:
        max_removal_ratio = AP_FILTER_PARAMS["max_removal_ratio"]
    if min_valid_aps is None:
        min_valid_aps = AP_FILTER_PARAMS["min_valid_aps"]

    rssi_vector = np.array(rssi_vector, dtype=float)
    ref_names = list(fingerprint_db.keys())
    ref_vectors = np.array([fingerprint_db[name] for name in ref_names])
    n_aps = len(rssi_vector)

    P0 = PATH_LOSS_PARAMS["P0"]
    pre_valid = (rssi_vector <= P0) & (rssi_vector >= -100)
    if pre_valid.sum() >= 3:
        rssi_for_dist = rssi_vector[pre_valid]
        ref_for_dist = ref_vectors[:, pre_valid]
    else:
        rssi_for_dist = rssi_vector
        ref_for_dist = ref_vectors
        pre_valid = np.ones(n_aps, dtype=bool)

    distances = np.linalg.norm(ref_for_dist - rssi_for_dist, axis=1)

    k = min(k, len(ref_names))
    sorted_indices = np.argsort(distances)
    top_k_indices = sorted_indices[:k]

    top_k_distances = distances[top_k_indices]
    epsilon = 1e-6
    weights = 1.0 / (top_k_distances + epsilon)
    weights /= weights.sum()

    top_k_positions = np.array([ref_positions[ref_names[i]] for i in top_k_indices])
    estimated_pos = np.average(top_k_positions, axis=0, weights=weights)

    distance_info = []
    for i in range(len(ref_names)):
        distance_info.append({
            "name": ref_names[i],
            "distance": float(distances[i]),
        })
    distance_info.sort(key=lambda x: x["distance"])

    valid_mask = np.ones(n_aps, dtype=bool)
    current_n = PATH_LOSS_PARAMS["n"]

    for iteration in range(max_iterations):
        adaptive_n, n_per_ap, n_confidence = estimate_adaptive_path_loss(
            rssi_vector, estimated_pos, ap_pos,
            P0=PATH_LOSS_PARAMS["P0"],
            d0=PATH_LOSS_PARAMS["d0"],
            n_min=PATH_LOSS_PARAMS["n_min"],
            n_max=PATH_LOSS_PARAMS["n_max"],
        )

        current_n = n_confidence * adaptive_n + (1 - n_confidence) * PATH_LOSS_PARAMS["n"]

        mask, residuals = filter_anomalous_aps(
            rssi_vector, estimated_pos, ap_pos,
            threshold=anomaly_threshold,
            P0=PATH_LOSS_PARAMS["P0"],
            n=current_n,
            d0=PATH_LOSS_PARAMS["d0"],
            min_valid=min_valid_aps,
            max_removal_ratio=max_removal_ratio,
        )

        new_valid_mask = valid_mask & mask

        if np.array_equal(new_valid_mask, valid_mask):
            break

        valid_mask = new_valid_mask

        if valid_mask.sum() >= min_valid_aps:
            rssi_valid = rssi_vector[valid_mask]
            ref_vectors_valid = ref_vectors[:, valid_mask]
            distances_valid = np.linalg.norm(ref_vectors_valid - rssi_valid, axis=1)

            sorted_indices_valid = np.argsort(distances_valid)
            top_k_valid = sorted_indices_valid[:k]
            top_k_dist_valid = distances_valid[top_k_valid]
            weights_valid = 1.0 / (top_k_dist_valid + epsilon)
            weights_valid /= weights_valid.sum()

            top_k_pos_valid = np.array([ref_positions[ref_names[i]] for i in top_k_valid])
            estimated_pos = np.average(top_k_pos_valid, axis=0, weights=weights_valid)

    anomalous_aps = [AP_NAMES[i] for i in range(n_aps) if not valid_mask[i]]

    return {
        "estimated_position": estimated_pos,
        "nearest_ref": distance_info[0]["name"],
        "distance_info": distance_info,
        "anomalous_aps": anomalous_aps,
        "effective_n": float(current_n),
    }


def build_initial_fingerprint_db():
    """运行Mean Shift聚类生成初始指纹数据库"""
    np.random.seed(42)
    fingerprint_db = {}

    for name, mean in true_means.items():
        noise = np.random.randn(100, N_APS) * noise_stds
        data = mean + noise
        data = np.clip(data, -100, -20)

        bw_est = estimate_bandwidth(data, quantile=0.3)
        bw_min = max(bw_est * 0.3, 1.0)
        bw_max = bw_est * 2.5
        candidates = np.linspace(bw_min, bw_max, 20)

        best_score = -1
        best_model = None
        max_clusters = max(int(len(data) * 0.1), 5)

        for bw in candidates:
            ms = MeanShift(bandwidth=bw, bin_seeding=True)
            ms.fit(data)
            labels = ms.labels_
            n_clusters = len(ms.cluster_centers_)
            if n_clusters < 2 or n_clusters > max_clusters:
                continue
            score = silhouette_score(data, labels)
            if score > best_score:
                best_score = score
                best_model = ms

        if best_model is None:
            ms = MeanShift(bandwidth=bw_est, bin_seeding=True)
            ms.fit(data)
            best_model = ms

        labels = best_model.labels_
        centers = best_model.cluster_centers_

        unique_labels = np.unique(labels)
        best_label = unique_labels[0]
        best_count = 0
        for k in unique_labels:
            count = (labels == k).sum()
            if count > best_count:
                best_count = count
                best_label = k

        fingerprint_db[name] = centers[best_label].tolist()

    return fingerprint_db


def run_interference_experiment():
    """楼层间信号干扰实验：模拟不同楼层干扰场景下的定位误差"""
    np.random.seed(42)
    fingerprint_db = build_initial_fingerprint_db()
    fp_db_np = {k: np.array(v) for k, v in fingerprint_db.items()}

    FAF_PER_FLOOR = 18.0
    scenarios = [
        {"name": "无干扰（基线）", "floors": 0},
        {"name": "1层干扰（FAF=-18dB）", "floors": 1},
        {"name": "2层干扰（FAF=-36dB）", "floors": 2},
    ]

    test_points = [
        {"name": "教室101附近", "true_pos": np.array([2.0, 1.0]),
         "base_rssi": np.array([-36, -51, -64, -71, -79, -46])},
        {"name": "走廊中部", "true_pos": np.array([14.0, 1.0]),
         "base_rssi": np.array([-56, -41, -49, -61, -71, -66])},
        {"name": "实验室201附近", "true_pos": np.array([14.0, 11.0]),
         "base_rssi": np.array([-69, -67, -43, -39, -56, -74])},
        {"name": "走廊与实验室之间", "true_pos": np.array([15.0, 6.0]),
         "base_rssi": np.array([-62, -55, -44, -48, -60, -70])},
    ]

    results = []
    n_trials = 50

    for scenario in scenarios:
        scenario_errors = []
        for tp in test_points:
            point_errors = []
            for _ in range(n_trials):
                rssi = tp["base_rssi"].copy().astype(float)
                rssi += np.random.randn(N_APS) * 2.5

                if scenario["floors"] > 0:
                    interference = rssi - FAF_PER_FLOOR * scenario["floors"]
                    interference += np.random.randn(N_APS) * 4.0
                    combined = 10 * np.log10(
                        10 ** (rssi / 10) + 10 ** (interference / 10)
                    )
                    rssi = combined

                rssi = np.clip(rssi, -100, -20)

                result = locate_position(rssi.tolist(), fp_db_np)
                est_pos = result["estimated_position"]
                error = np.linalg.norm(est_pos - tp["true_pos"])
                point_errors.append(error)

            scenario_errors.extend(point_errors)

        errors_arr = np.array(scenario_errors)
        results.append({
            "scenario": scenario["name"],
            "mean_error": float(np.mean(errors_arr)),
            "max_error": float(np.max(errors_arr)),
            "std_error": float(np.std(errors_arr)),
            "median_error": float(np.median(errors_arr)),
            "p90_error": float(np.percentile(errors_arr, 90)),
        })

    return results


class IncrementalModeTracker:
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
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.fluctuation_window = fluctuation_window
        self.recalibrate_interval = recalibrate_interval
        self.recalibrate_blend = recalibrate_blend
        self.samples = []
        self.mode = None
        self.n_updates = 0
        self.mode_history = []
        self.lambda_history = []

    def _compute_weights(self, current_time):
        return np.array([
            np.exp(-self.decay_lambda * (current_time - t))
            for t, _ in self.samples
        ])

    def _gaussian_kernel(self, distances):
        return np.exp(-0.5 * (distances / self.bandwidth) ** 2)

    def _effective_sample_count(self, weights):
        w_sum = weights.sum()
        if w_sum < 1e-10:
            return 0.0
        return w_sum ** 2 / (weights ** 2).sum()

    def _adapt_lambda(self):
        if len(self.mode_history) < self.fluctuation_window + 1:
            return
        recent_modes = np.array(self.mode_history[-self.fluctuation_window:])
        shifts = np.linalg.norm(np.diff(recent_modes, axis=0), axis=1)
        fluctuation = np.std(shifts)
        mean_shift_mag = np.mean(shifts)
        signal = mean_shift_mag + 0.5 * fluctuation
        midpoint = 1.5
        steepness = 2.0
        sigmoid = 1.0 / (1.0 + np.exp(-steepness * (signal - midpoint)))
        new_lambda = self.lambda_min + sigmoid * (self.lambda_max - self.lambda_min)
        alpha = 0.3
        self.decay_lambda = (1 - alpha) * self.decay_lambda + alpha * new_lambda

    def update(self, rssi_vector, timestamp):
        rssi_vector = np.array(rssi_vector, dtype=float)
        self.samples.append((timestamp, rssi_vector))
        if len(self.samples) > self.max_window:
            self.samples.pop(0)
        self.n_updates += 1

        if self.mode is None:
            self.mode = rssi_vector.copy()
            self.mode_history.append(self.mode.copy())
            self.lambda_history.append(self.decay_lambda)
            return self.mode.copy()

        self._adapt_lambda()
        self.lambda_history.append(self.decay_lambda)

        time_weights = self._compute_weights(timestamp)
        valid_mask = time_weights > 1e-4
        if valid_mask.sum() < 2:
            valid_mask = np.ones(len(self.samples), dtype=bool)

        active_samples = np.array([self.samples[i][1] for i in range(len(self.samples)) if valid_mask[i]])
        active_weights = time_weights[valid_mask]

        diffs = active_samples - self.mode
        distances = np.linalg.norm(diffs, axis=1)
        spatial_weights = self._gaussian_kernel(distances)
        combined_weights = active_weights * spatial_weights
        w_sum = combined_weights.sum()

        if w_sum < 1e-10:
            self.mode_history.append(self.mode.copy())
            return self.mode.copy()

        shift_vector = (combined_weights[:, np.newaxis] * diffs).sum(axis=0) / w_sum
        n_eff = self._effective_sample_count(active_weights)
        lr = self.lr_base / (1.0 + 0.1 * np.sqrt(max(n_eff - 1, 0)))
        self.mode = self.mode + lr * shift_vector
        self.mode_history.append(self.mode.copy())

        return self.mode.copy()
