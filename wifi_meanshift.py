"""
教学楼WiFi指纹采集与均值漂移聚类分析
- 在3个参考点各采集100条WiFi RSSI信号强度向量
- 使用Mean Shift算法对每个参考点的RSSI向量聚类
- 主簇选择综合样本量与簇内方差（紧凑且样本多优先）
- 使用t-SNE和UMAP降维可视化，保留局部结构
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

# ========== 1. 模拟WiFi RSSI数据采集 ==========
N_APS = 6
N_SAMPLES = 100
AP_NAMES = [f"AP{i+1}" for i in range(N_APS)]

true_means = {
    "参考点A（教室101）": np.array([-35, -50, -65, -72, -80, -45]),
    "参考点B（走廊中部）": np.array([-55, -40, -48, -60, -70, -65]),
    "参考点C（实验室201）": np.array([-70, -68, -42, -38, -55, -75]),
}

noise_stds = np.array([3.0, 2.5, 4.0, 3.5, 2.0, 3.0])

reference_data = {}
for name, mean in true_means.items():
    noise = np.random.randn(N_SAMPLES, N_APS) * noise_stds
    rssi = mean + noise
    rssi = np.clip(rssi, -100, -20)
    reference_data[name] = rssi

print("=" * 60)
print("教学楼WiFi指纹采集与均值漂移(Mean Shift)聚类分析")
print("=" * 60)
print(f"\n接入点数量: {N_APS}")
print(f"每个参考点采集样本数: {N_SAMPLES}")
print(f"接入点列表: {AP_NAMES}")


# ========== 2. 主簇评分函数 ==========
def select_dominant_cluster(data, labels, centers, min_ratio=0.10):
    """
    综合样本量与簇内方差选择主簇。
    评分 = 0.6 * 归一化样本占比 + 0.4 * (1 - 归一化方差)
    约束：簇样本数必须 >= min_ratio * 总样本数（至少10%），否则不参与评选。
    """
    unique_labels = np.unique(labels)
    n_total = len(labels)
    min_count = max(int(n_total * min_ratio), 3)

    scores = {}
    details = {}
    for k in unique_labels:
        mask = labels == k
        count = mask.sum()
        cluster_data = data[mask]
        intra_var = np.mean(np.var(cluster_data, axis=0)) if count > 1 else 0.0
        details[k] = {"count": count, "variance": intra_var}
        scores[k] = (count, intra_var)

    # 过滤掉样本数不足的簇
    eligible = [k for k in unique_labels if details[k]["count"] >= min_count]
    if not eligible:
        eligible = list(unique_labels)

    counts = np.array([scores[k][0] for k in eligible], dtype=float)
    variances = np.array([scores[k][1] for k in eligible], dtype=float)

    count_norm = counts / n_total

    if variances.max() > variances.min():
        var_norm = (variances - variances.min()) / (variances.max() - variances.min())
    else:
        var_norm = np.zeros_like(variances)

    composite = 0.6 * count_norm + 0.4 * (1.0 - var_norm)

    best_idx = np.argmax(composite)
    best_label = eligible[best_idx]

    all_scores = {}
    for k in unique_labels:
        if k in eligible:
            idx_in_eligible = eligible.index(k)
            all_scores[k] = composite[idx_in_eligible]
        else:
            all_scores[k] = -1.0  # 不合格

    return best_label, details, all_scores


# ========== 3. 带宽寻优 + Mean Shift聚类 ==========
def optimize_bandwidth(data, bw_min=None, bw_max=None, n_candidates=20):
    """
    对单个参考点遍历多组带宽值，选择轮廓系数最大的带宽。
    约束：聚类数在[2, max_clusters]之间才有效（避免过碎或单簇）。
    """
    bw_est = estimate_bandwidth(data, quantile=0.3)
    if bw_min is None:
        bw_min = max(bw_est * 0.3, 1.0)
    if bw_max is None:
        bw_max = bw_est * 2.5

    max_clusters = max(int(len(data) * 0.1), 5)

    candidates = np.linspace(bw_min, bw_max, n_candidates)
    search_log = []
    best_score = -1
    best_bw = bw_est
    best_model = None

    for bw in candidates:
        ms = MeanShift(bandwidth=bw, bin_seeding=True)
        ms.fit(data)
        labels = ms.labels_
        n_clusters = len(ms.cluster_centers_)

        if n_clusters < 2 or n_clusters > max_clusters:
            score = -1.0
        else:
            score = silhouette_score(data, labels)

        search_log.append({"bandwidth": bw, "silhouette": score, "n_clusters": n_clusters})

        if score > best_score:
            best_score = score
            best_bw = bw
            best_model = ms

    if best_model is None or best_score <= 0:
        ms = MeanShift(bandwidth=bw_est, bin_seeding=True)
        ms.fit(data)
        best_bw = bw_est
        best_model = ms
        best_score = 0.0

    return best_bw, best_score, best_model, search_log


results = {}

for name, data in reference_data.items():
    print(f"\n{'─' * 60}")
    print(f"▶ {name}")
    print(f"{'─' * 60}")

    bw_est = estimate_bandwidth(data, quantile=0.3)
    print(f"  初始估计带宽: {bw_est:.4f}")

    # 带宽网格搜索寻优
    best_bw, best_sil, ms, search_log = optimize_bandwidth(data)

    labels = ms.labels_
    cluster_centers = ms.cluster_centers_
    n_clusters = len(cluster_centers)

    print(f"  搜索范围: [{search_log[0]['bandwidth']:.3f}, {search_log[-1]['bandwidth']:.3f}]")
    print(f"  最优带宽: {best_bw:.4f} (轮廓系数={best_sil:.4f})")
    print(f"  聚类数量: {n_clusters}")

    # 综合评分选主簇
    best_label, cluster_details, cluster_scores = select_dominant_cluster(
        data, labels, cluster_centers
    )
    dominant_center = cluster_centers[best_label]
    dominant_count = cluster_details[best_label]["count"]
    dominant_var = cluster_details[best_label]["variance"]

    print(f"\n  各簇评分详情:")
    print(f"  {'簇ID':<6} {'样本数':<8} {'簇内方差':<12} {'综合评分':<10}")
    for k in sorted(cluster_details.keys()):
        d = cluster_details[k]
        marker = " <-- 最优" if k == best_label else ""
        print(f"  {k:<6} {d['count']:<8} {d['variance']:<12.4f} {cluster_scores[k]:<10.4f}{marker}")

    print(f"\n  选定主簇: 簇{best_label} (样本数={dominant_count}, 簇内方差={dominant_var:.4f})")
    print(f"  模点向量(指纹代表):")
    print(f"    {AP_NAMES}")
    print(f"    {np.array2string(dominant_center, precision=2, separator=', ')} dBm")

    results[name] = {
        "bandwidth": best_bw,
        "silhouette": best_sil,
        "n_clusters": n_clusters,
        "labels": labels,
        "centers": cluster_centers,
        "dominant_label": best_label,
        "dominant_center": dominant_center,
        "dominant_count": dominant_count,
        "dominant_var": dominant_var,
        "cluster_scores": cluster_scores,
        "search_log": search_log,
        "data": data,
        "model": ms,
    }

# ========== 4. 输出汇总表 ==========
print(f"\n{'=' * 60}")
print("指纹代表汇总（带宽寻优 + 综合样本量+紧凑度评分）")
print(f"{'=' * 60}")
print(f"{'参考点':<16} {'最优带宽':>8} {'轮廓系数':>8} {'簇数':>5} {'主簇样本':>8} {'簇内方差':>8}  {'模点向量 (dBm)'}")
print(f"{'─' * 80}")
for name, r in results.items():
    vec_str = ", ".join(f"{v:.1f}" for v in r["dominant_center"])
    short_name = name.split("（")[0]
    print(f"{short_name:<12} {r['bandwidth']:>8.3f} {r['silhouette']:>8.4f} {r['n_clusters']:>5} "
          f"{r['dominant_count']:>6}/100 {r['dominant_var']:>8.3f}  [{vec_str}]")

# ========== 4.5 绘制带宽-轮廓系数寻优曲线 ==========
fig_bw, axes_bw = plt.subplots(1, 3, figsize=(18, 5))
ref_colors_bw = ['#1f77b4', '#ff7f0e', '#2ca02c']

for ax, (name, r), color in zip(axes_bw, results.items(), ref_colors_bw):
    log = r["search_log"]
    bws = [entry["bandwidth"] for entry in log]
    sils = [entry["silhouette"] for entry in log]
    n_cls = [entry["n_clusters"] for entry in log]

    ax.plot(bws, sils, 'o-', color=color, linewidth=2, markersize=5, label="轮廓系数")
    ax.axvline(x=r["bandwidth"], color='red', linestyle='--', linewidth=2,
               label=f"最优 bw={r['bandwidth']:.2f}")

    # 标注最优点
    ax.scatter([r["bandwidth"]], [r["silhouette"]], color='red', s=150,
               zorder=5, marker='*', edgecolors='black', linewidths=1)

    # 次坐标轴显示簇数量
    ax2_twin = ax.twinx()
    ax2_twin.bar(bws, n_cls, width=(bws[1] - bws[0]) * 0.6, alpha=0.15,
                 color='gray', label="簇数量")
    ax2_twin.set_ylabel("簇数量", fontsize=10, color='gray')
    ax2_twin.tick_params(axis='y', labelcolor='gray')

    short_name = name.split("（")[0]
    ax.set_title(f"{short_name}\n最优bw={r['bandwidth']:.3f}, Sil={r['silhouette']:.4f}",
                 fontsize=12, fontweight='bold')
    ax.set_xlabel("带宽 (bandwidth)", fontsize=10)
    ax.set_ylabel("轮廓系数 (Silhouette)", fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.2, 1.0)

plt.suptitle("逐点带宽寻优: 带宽 vs 轮廓系数", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("bandwidth_optimization.png", dpi=150, bbox_inches='tight')
print(f"\n✓ 带宽寻优曲线已保存: bandwidth_optimization.png")

# ========== 5. t-SNE降维 ==========
all_data = np.vstack([r["data"] for r in results.values()])
all_labels_global = []
all_cluster_labels = []
for idx, (name, r) in enumerate(results.items()):
    all_labels_global.extend([idx] * N_SAMPLES)
    all_cluster_labels.extend(r["labels"] + idx * 10)

print("\n正在进行t-SNE降维...")
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
all_2d_tsne = tsne.fit_transform(all_data)

# 同时对簇心进行映射：将簇心追加到数据末尾一起做t-SNE
all_centers = np.vstack([r["centers"] for r in results.values()])
combined = np.vstack([all_data, all_centers])
tsne_combined = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
combined_2d = tsne_combined.fit_transform(combined)

data_2d_tsne = combined_2d[:len(all_data)]
centers_2d_tsne = combined_2d[len(all_data):]

# ========== 6. UMAP降维（如果可用） ==========
if HAS_UMAP:
    print("正在进行UMAP降维...")
    umap_model = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    combined_2d_umap = umap_model.fit_transform(combined)
    data_2d_umap = combined_2d_umap[:len(all_data)]
    centers_2d_umap = combined_2d_umap[len(all_data):]

# ========== 7. 绘制t-SNE分图（每个参考点独立） ==========
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
colors_map = plt.cm.tab10(np.linspace(0, 1, 10))

center_offset = 0
data_offset = 0
for ax, (name, r) in zip(axes, results.items()):
    n = len(r["data"])
    nc = len(r["centers"])
    d2d = data_2d_tsne[data_offset:data_offset + n]
    c2d = centers_2d_tsne[center_offset:center_offset + nc]
    data_offset += n
    center_offset += nc

    labels = r["labels"]
    n_clusters = r["n_clusters"]

    for k in range(n_clusters):
        mask = labels == k
        is_dominant = (k == r["dominant_label"])
        marker_style = 'o' if is_dominant else 'D'
        alpha = 0.6 if is_dominant else 0.4
        ax.scatter(d2d[mask, 0], d2d[mask, 1],
                   c=[colors_map[k % 10]], alpha=alpha, s=35, marker=marker_style,
                   label=f"簇{k} (n={mask.sum()}, var={r['cluster_scores'].get(k, 0):.3f})")

    # 漂移路径
    for i in range(n):
        cid = labels[i]
        ax.annotate("", xy=(c2d[cid, 0], c2d[cid, 1]),
                    xytext=(d2d[i, 0], d2d[i, 1]),
                    arrowprops=dict(arrowstyle="-", color="gray", alpha=0.12, lw=0.5))

    # 簇心标注
    for k in range(n_clusters):
        edge_color = 'gold' if k == r["dominant_label"] else 'black'
        lw = 2.5 if k == r["dominant_label"] else 1.5
        ax.scatter(c2d[k, 0], c2d[k, 1],
                   c='red', marker='X', s=250, edgecolors=edge_color,
                   linewidths=lw, zorder=5)

    short_name = name.split("（")[0] + "\n" + name.split("（")[1].replace("）", "") if "（" in name else name
    ax.set_title(short_name, fontsize=13, fontweight='bold')
    ax.set_xlabel("t-SNE 维度1", fontsize=10)
    ax.set_ylabel("t-SNE 维度2", fontsize=10)
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle("Mean Shift聚类效果与漂移路径（t-SNE降维）", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("meanshift_tsne_detail.png", dpi=150, bbox_inches='tight')
print(f"\n✓ t-SNE分图已保存: meanshift_tsne_detail.png")

# ========== 8. 绘制t-SNE综合对比图 ==========
fig2, ax2 = plt.subplots(figsize=(10, 8))
markers = ['o', 's', '^']
ref_colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

data_offset = 0
center_offset = 0
for idx, (name, r) in enumerate(results.items()):
    n = len(r["data"])
    nc = len(r["centers"])
    d2d = data_2d_tsne[data_offset:data_offset + n]
    c2d = centers_2d_tsne[center_offset:center_offset + nc]
    dominant_c2d = c2d[r["dominant_label"]]
    data_offset += n
    center_offset += nc

    short_name = name.split("（")[0]
    ax2.scatter(d2d[:, 0], d2d[:, 1],
                c=ref_colors[idx], alpha=0.35, s=25, marker=markers[idx])
    ax2.scatter(dominant_c2d[0], dominant_c2d[1],
                c=ref_colors[idx], marker='X', s=350,
                edgecolors='black', linewidths=2, zorder=5,
                label=f"{short_name} 模点 (var={r['dominant_var']:.2f})")

    for i in range(0, n, 4):
        ax2.annotate("", xy=(dominant_c2d[0], dominant_c2d[1]),
                     xytext=(d2d[i, 0], d2d[i, 1]),
                     arrowprops=dict(arrowstyle="->", color=ref_colors[idx],
                                     alpha=0.25, lw=0.8))

ax2.set_xlabel("t-SNE 维度1", fontsize=12)
ax2.set_ylabel("t-SNE 维度2", fontsize=12)
ax2.set_title("三个参考点WiFi指纹分布与Mean Shift漂移路径（t-SNE）", fontsize=14, fontweight='bold')
ax2.legend(fontsize=11, loc='best')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("meanshift_tsne_overview.png", dpi=150, bbox_inches='tight')
print(f"✓ t-SNE综合图已保存: meanshift_tsne_overview.png")

# ========== 9. UMAP可视化（如果可用） ==========
if HAS_UMAP:
    fig3, ax3 = plt.subplots(figsize=(10, 8))

    data_offset = 0
    center_offset = 0
    for idx, (name, r) in enumerate(results.items()):
        n = len(r["data"])
        nc = len(r["centers"])
        d2d = data_2d_umap[data_offset:data_offset + n]
        c2d = centers_2d_umap[center_offset:center_offset + nc]
        dominant_c2d = c2d[r["dominant_label"]]
        data_offset += n
        center_offset += nc

        short_name = name.split("（")[0]
        ax3.scatter(d2d[:, 0], d2d[:, 1],
                    c=ref_colors[idx], alpha=0.35, s=25, marker=markers[idx])
        ax3.scatter(dominant_c2d[0], dominant_c2d[1],
                    c=ref_colors[idx], marker='X', s=350,
                    edgecolors='black', linewidths=2, zorder=5,
                    label=f"{short_name} 模点 (var={r['dominant_var']:.2f})")

        for i in range(0, n, 4):
            ax3.annotate("", xy=(dominant_c2d[0], dominant_c2d[1]),
                         xytext=(d2d[i, 0], d2d[i, 1]),
                         arrowprops=dict(arrowstyle="->", color=ref_colors[idx],
                                         alpha=0.25, lw=0.8))

    ax3.set_xlabel("UMAP 维度1", fontsize=12)
    ax3.set_ylabel("UMAP 维度2", fontsize=12)
    ax3.set_title("三个参考点WiFi指纹分布与Mean Shift漂移路径（UMAP）", fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11, loc='best')
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("meanshift_umap_overview.png", dpi=150, bbox_inches='tight')
    print(f"✓ UMAP综合图已保存: meanshift_umap_overview.png")
else:
    print("\n[提示] 未安装umap-learn，跳过UMAP可视化。安装命令: pip install umap-learn")

# ========== 10. 实时定位系统 ==========
# 参考点物理坐标 (x, y) 单位：米
reference_positions = {
    "参考点A（教室101）": np.array([0.0, 0.0]),
    "参考点B（走廊中部）": np.array([15.0, 0.0]),
    "参考点C（实验室201）": np.array([15.0, 12.0]),
}

# AP物理位置坐标 (x, y)
ap_positions = {
    "AP1": np.array([0.0, 5.0]),
    "AP2": np.array([7.5, 0.0]),
    "AP3": np.array([15.0, 5.0]),
    "AP4": np.array([15.0, 12.0]),
    "AP5": np.array([7.5, 12.0]),
    "AP6": np.array([0.0, 12.0]),
}

# 对数距离路径损耗模型参数
PATH_LOSS_PARAMS = {
    "P0": -30.0,        # 1米处参考RSSI (dBm)
    "n": 3.0,           # 路径损耗指数初始值（室内典型值2.5~4.0）
    "n_min": 2.0,       # 路径损耗指数下界
    "n_max": 5.0,       # 路径损耗指数上界
    "d0": 1.0,          # 参考距离 (m)
}

# 异常AP剔除控制参数
AP_FILTER_PARAMS = {
    "max_removal_ratio": 0.5,   # 异常AP剔除比例上限（最多剔除50%的AP）
    "min_valid_aps": 3,         # 保留最低有效AP数量
    "anomaly_threshold": 12.0,  # 残差阈值 (dB)
}


def log_distance_rssi(distance, P0=-30.0, n=3.0, d0=1.0):
    """对数距离路径损耗模型：根据距离估算理论RSSI"""
    if distance < d0:
        distance = d0
    return P0 - 10 * n * np.log10(distance / d0)


def estimate_adaptive_path_loss(rssi_vector, estimated_pos, ap_positions,
                                P0=-30.0, d0=1.0, n_min=2.0, n_max=5.0):
    """
    环境因子自适应估计：根据实时信号特征动态调整路径损耗指数n。

    原理：对每个物理合理的AP，根据实测RSSI和已知AP距离反推路径损耗指数，
    使用加权中位数（按信号强度加权，信号越强权重越高）得到环境自适应n值。

    参数:
        rssi_vector: 实测RSSI向量
        estimated_pos: 当前估计位置
        ap_positions: AP物理坐标
        P0: 1米处参考功率
        d0: 参考距离
        n_min/n_max: 路径损耗指数的合理范围

    返回:
        adaptive_n: 自适应路径损耗指数
        n_estimates: 各AP反推的n值（用于诊断）
        confidence: 估计置信度 [0,1]
    """
    n_estimates = []
    weights = []

    for i, (ap_name, ap_pos) in enumerate(ap_positions.items()):
        if rssi_vector[i] > P0 or rssi_vector[i] < -100:
            n_estimates.append(np.nan)
            continue

        distance = np.linalg.norm(estimated_pos - ap_pos)
        if distance < d0:
            n_estimates.append(np.nan)
            continue

        # 反推n: RSSI = P0 - 10*n*log10(d/d0) => n = (P0 - RSSI) / (10*log10(d/d0))
        log_ratio = 10.0 * np.log10(distance / d0)
        if log_ratio < 1e-6:
            n_estimates.append(np.nan)
            continue

        n_i = (P0 - rssi_vector[i]) / log_ratio
        n_estimates.append(n_i)

        # 信号越强（RSSI越大/越接近0），测量越可靠，权重越高
        signal_weight = max(0.0, (rssi_vector[i] + 100.0) / 70.0)
        weights.append(signal_weight)

    n_estimates = np.array(n_estimates)
    valid_n = n_estimates[~np.isnan(n_estimates)]

    if len(valid_n) == 0:
        return PATH_LOSS_PARAMS["n"], n_estimates, 0.0

    weights = np.array(weights)
    if len(weights) != len(valid_n):
        weights = np.ones(len(valid_n))

    # 裁剪到合理范围后加权
    valid_n_clipped = np.clip(valid_n, n_min, n_max)

    # 加权中位数：按权重排序取累积权重达50%处的值
    sorted_idx = np.argsort(valid_n_clipped)
    sorted_n = valid_n_clipped[sorted_idx]
    sorted_w = weights[sorted_idx]
    cumulative_w = np.cumsum(sorted_w)
    median_idx = np.searchsorted(cumulative_w, cumulative_w[-1] * 0.5)
    median_idx = min(median_idx, len(sorted_n) - 1)
    adaptive_n = sorted_n[median_idx]

    # 置信度：基于有效AP数量和n估计值的一致性（标准差越小越可信）
    n_std = np.std(valid_n_clipped)
    consistency = max(0.0, 1.0 - n_std / (n_max - n_min))
    coverage = min(1.0, len(valid_n) / len(ap_positions))
    confidence = consistency * 0.7 + coverage * 0.3

    return float(adaptive_n), n_estimates, float(confidence)


def filter_anomalous_aps(rssi_vector, estimated_pos, ap_positions, threshold=12.0,
                         P0=-30.0, n=3.0, d0=1.0, min_valid=3, max_removal_ratio=0.5):
    """
    信号衰减模型修正：剔除异常AP。
    三级约束保护：
      1. 物理不合理（RSSI > P0 或 < -100dBm）— 无条件剔除
      2. 模型残差超阈值 — 按残差从大到小剔除，但受以下约束：
         a. 保留至少min_valid个有效AP
         b. 剔除数量不超过总AP数 * max_removal_ratio

    返回: valid_mask (布尔数组), residuals (各AP的残差)
    """
    n_aps = len(rssi_vector)
    residuals = np.zeros(n_aps)
    physical_mask = np.ones(n_aps, dtype=bool)
    model_mask = np.ones(n_aps, dtype=bool)

    for i, (ap_name, ap_pos) in enumerate(ap_positions.items()):
        if rssi_vector[i] > P0 or rssi_vector[i] < -100:
            physical_mask[i] = False
            residuals[i] = abs(rssi_vector[i] - P0)
            continue

        distance = np.linalg.norm(estimated_pos - ap_pos)
        theoretical_rssi = log_distance_rssi(distance, P0, n, d0)
        residuals[i] = abs(rssi_vector[i] - theoretical_rssi)
        if residuals[i] > threshold:
            model_mask[i] = False

    # 无条件剔除物理不合理的AP
    valid_mask = physical_mask.copy()

    # 计算允许剔除的最大数量（受比例上限和最低保留数双重约束）
    max_removable = int(np.floor(n_aps * max_removal_ratio))
    already_removed = int((~physical_mask).sum())
    remaining_budget = max(0, max_removable - already_removed)

    # 对模型异常AP按残差从大到小逐个剔除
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


def locate_position(rssi_vector, fingerprint_db, reference_positions, ap_positions,
                    k=3, anomaly_threshold=None, max_iterations=3,
                    max_removal_ratio=None, min_valid_aps=None):
    """
    实时定位主函数（含环境因子自适应估计）。

    步骤：
    1. 计算输入RSSI与所有参考点模点向量的欧氏距离
    2. 选取距离最近的k个参考点
    3. 按距离倒数加权估计初始位置坐标
    4. 自适应估计当前环境路径损耗指数n
    5. 基于自适应n的信号衰减模型修正：剔除异常AP后重新计算（受比例上限约束）

    参数:
        rssi_vector: 实测RSSI向量 (N_APS,)
        fingerprint_db: {参考点名: 模点向量}
        reference_positions: {参考点名: (x,y)坐标}
        ap_positions: {AP名: (x,y)坐标}
        k: 加权参考点数量
        anomaly_threshold: 异常AP剔除阈值(dB)，None则使用全局默认值
        max_iterations: 迭代修正次数
        max_removal_ratio: 异常AP剔除比例上限，None则使用全局默认值
        min_valid_aps: 最低保留有效AP数量，None则使用全局默认值

    返回:
        dict: 包含估计位置、距离信息、异常AP、自适应环境因子等
    """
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

    # 预筛选：排除物理不合理的AP（避免污染初始距离计算）
    P0 = PATH_LOSS_PARAMS["P0"]
    pre_valid = (rssi_vector <= P0) & (rssi_vector >= -100)
    if pre_valid.sum() >= 3:
        rssi_for_dist = rssi_vector[pre_valid]
        ref_for_dist = ref_vectors[:, pre_valid]
    else:
        rssi_for_dist = rssi_vector
        ref_for_dist = ref_vectors
        pre_valid = np.ones(n_aps, dtype=bool)

    # 第一步：计算欧氏距离（用筛选后的AP子集）
    distances = np.linalg.norm(ref_for_dist - rssi_for_dist, axis=1)

    # 第二步：选取最近k个
    k = min(k, len(ref_names))
    sorted_indices = np.argsort(distances)
    top_k_indices = sorted_indices[:k]

    # 第三步：距离倒数加权 (IDW)
    top_k_distances = distances[top_k_indices]
    epsilon = 1e-6
    weights = 1.0 / (top_k_distances + epsilon)
    weights /= weights.sum()

    top_k_positions = np.array([reference_positions[ref_names[i]] for i in top_k_indices])
    estimated_pos = np.average(top_k_positions, axis=0, weights=weights)

    # 记录各参考点信息
    distance_info = []
    for i in range(len(ref_names)):
        distance_info.append({
            "name": ref_names[i],
            "distance": distances[i],
            "fingerprint": ref_vectors[i],
        })
    distance_info.sort(key=lambda x: x["distance"])

    # 第四步：环境因子自适应估计 + 信号衰减模型迭代修正
    valid_mask = np.ones(n_aps, dtype=bool)
    iteration_log = []
    current_n = PATH_LOSS_PARAMS["n"]
    adaptive_n_history = []

    for iteration in range(max_iterations):
        # 自适应估计当前环境的路径损耗指数
        adaptive_n, n_per_ap, n_confidence = estimate_adaptive_path_loss(
            rssi_vector, estimated_pos, ap_positions,
            P0=PATH_LOSS_PARAMS["P0"],
            d0=PATH_LOSS_PARAMS["d0"],
            n_min=PATH_LOSS_PARAMS["n_min"],
            n_max=PATH_LOSS_PARAMS["n_max"],
        )

        # 平滑过渡：置信度高则采用自适应值，低则保守回退到默认值
        current_n = n_confidence * adaptive_n + (1 - n_confidence) * PATH_LOSS_PARAMS["n"]
        adaptive_n_history.append({
            "iteration": iteration + 1,
            "adaptive_n": adaptive_n,
            "confidence": n_confidence,
            "effective_n": current_n,
            "n_per_ap": n_per_ap.copy(),
        })

        # 使用自适应n进行异常检测（受比例上限约束）
        mask, residuals = filter_anomalous_aps(
            rssi_vector, estimated_pos, ap_positions,
            threshold=anomaly_threshold,
            P0=PATH_LOSS_PARAMS["P0"],
            n=current_n,
            d0=PATH_LOSS_PARAMS["d0"],
            min_valid=min_valid_aps,
            max_removal_ratio=max_removal_ratio,
        )

        new_valid_mask = valid_mask & mask
        n_removed = int((~new_valid_mask).sum())

        iteration_log.append({
            "iteration": iteration + 1,
            "valid_aps": int(new_valid_mask.sum()),
            "removed_aps": n_removed,
            "residuals": residuals.copy(),
            "estimated_pos": estimated_pos.copy(),
            "effective_n": current_n,
            "n_confidence": n_confidence,
        })

        if np.array_equal(new_valid_mask, valid_mask):
            break

        valid_mask = new_valid_mask

        # 用有效AP子集重新计算距离和位置
        if valid_mask.sum() >= min_valid_aps:
            rssi_valid = rssi_vector[valid_mask]
            ref_vectors_valid = ref_vectors[:, valid_mask]
            distances_valid = np.linalg.norm(ref_vectors_valid - rssi_valid, axis=1)

            sorted_indices_valid = np.argsort(distances_valid)
            top_k_valid = sorted_indices_valid[:k]
            top_k_dist_valid = distances_valid[top_k_valid]
            weights_valid = 1.0 / (top_k_dist_valid + epsilon)
            weights_valid /= weights_valid.sum()

            top_k_pos_valid = np.array([reference_positions[ref_names[i]] for i in top_k_valid])
            estimated_pos = np.average(top_k_pos_valid, axis=0, weights=weights_valid)

    # 汇总异常AP
    anomalous_aps = [AP_NAMES[i] for i in range(n_aps) if not valid_mask[i]]

    return {
        "estimated_position": estimated_pos,
        "distance_info": distance_info,
        "weights": weights,
        "top_k_names": [ref_names[i] for i in top_k_indices],
        "valid_mask": valid_mask,
        "anomalous_aps": anomalous_aps,
        "iteration_log": iteration_log,
        "adaptive_n_history": adaptive_n_history,
        "final_effective_n": current_n,
    }


# ========== 11. 构建指纹数据库 & 演示定位 ==========
fingerprint_db = {name: r["dominant_center"] for name, r in results.items()}

print(f"\n{'=' * 60}")
print("实时WiFi指纹定位系统（含环境因子自适应估计）")
print(f"{'=' * 60}")
print(f"\n系统参数:")
print(f"  路径损耗指数范围: [{PATH_LOSS_PARAMS['n_min']}, {PATH_LOSS_PARAMS['n_max']}], 初始值: {PATH_LOSS_PARAMS['n']}")
print(f"  异常AP剔除比例上限: {AP_FILTER_PARAMS['max_removal_ratio']*100:.0f}%")
print(f"  最低保留有效AP数: {AP_FILTER_PARAMS['min_valid_aps']}")
print(f"  残差阈值: {AP_FILTER_PARAMS['anomaly_threshold']} dB")

print(f"\n指纹数据库（模点向量）:")
for name, fp in fingerprint_db.items():
    short = name.split("（")[0]
    pos = reference_positions[name]
    print(f"  {short} 坐标({pos[0]:.1f}, {pos[1]:.1f}): [{', '.join(f'{v:.1f}' for v in fp)}] dBm")

# 模拟用户输入的测试RSSI
test_cases = [
    {
        "name": "测试点1（靠近教室101）",
        "rssi": [-37, -52, -63, -70, -78, -47],
    },
    {
        "name": "测试点2（走廊中间偏实验室）",
        "rssi": [-60, -50, -45, -42, -58, -70],
    },
    {
        "name": "测试点3（含异常AP信号）",
        "rssi": [-36, -51, -64, -10, -79, -46],  # AP4异常（-10远高于正常值）
    },
    {
        "name": "测试点4（多AP异常-验证剔除上限）",
        "rssi": [-35, -5, -8, -12, -80, -44],  # AP2/AP3/AP4均异常，验证50%上限保护
    },
]

for tc in test_cases:
    print(f"\n{'─' * 60}")
    print(f"▶ {tc['name']}")
    print(f"  输入RSSI: {tc['rssi']} dBm")
    print(f"{'─' * 60}")

    result = locate_position(
        rssi_vector=tc["rssi"],
        fingerprint_db=fingerprint_db,
        reference_positions=reference_positions,
        ap_positions=ap_positions,
        k=3,
        max_iterations=3,
    )

    print(f"\n  [欧氏距离计算]")
    for info in result["distance_info"]:
        short = info["name"].split("（")[0]
        print(f"    {short}: 欧氏距离 = {info['distance']:.4f}")

    print(f"\n  [加权定位]")
    print(f"    参与加权的参考点: {[n.split('（')[0] for n in result['top_k_names']]}")
    print(f"    初始估计位置: ({result['estimated_position'][0]:.2f}, {result['estimated_position'][1]:.2f})")

    print(f"\n  [环境因子自适应估计]")
    for ah in result["adaptive_n_history"]:
        n_per_ap_str = ", ".join(
            f"{v:.2f}" if not np.isnan(v) else "N/A"
            for v in ah["n_per_ap"]
        )
        print(f"    迭代{ah['iteration']}: 自适应n={ah['adaptive_n']:.3f}, "
              f"置信度={ah['confidence']:.3f}, 生效n={ah['effective_n']:.3f}")
        print(f"      各AP反推n: [{n_per_ap_str}]")
    print(f"    最终生效路径损耗指数: {result['final_effective_n']:.3f}")

    if result["anomalous_aps"]:
        print(f"\n  [信号衰减模型修正（剔除上限={AP_FILTER_PARAMS['max_removal_ratio']*100:.0f}%, 最低保留={AP_FILTER_PARAMS['min_valid_aps']}个AP）]")
        print(f"    检测到异常AP: {result['anomalous_aps']}")
        for log in result["iteration_log"]:
            print(f"    迭代{log['iteration']}: 有效AP={log['valid_aps']}/{N_APS}, "
                  f"剔除={log['removed_aps']}, n={log['effective_n']:.3f}, "
                  f"位置=({log['estimated_pos'][0]:.2f}, {log['estimated_pos'][1]:.2f})")
            print(f"      各AP残差: [{', '.join(f'{r:.1f}' for r in log['residuals'])}] dB")
        print(f"    修正后位置: ({result['estimated_position'][0]:.2f}, {result['estimated_position'][1]:.2f})")
    else:
        print(f"\n  [信号衰减模型修正] 未检测到异常AP，无需修正")
        if result["iteration_log"]:
            log = result["iteration_log"][-1]
            print(f"    (自适应n={result['final_effective_n']:.3f}, 全部{log['valid_aps']}个AP有效)")


# ========== 12. 交互式定位入口 ==========
def interactive_locate():
    """交互式实时定位：用户手动输入RSSI向量"""
    print(f"\n{'=' * 60}")
    print("交互式WiFi定位（输入q退出）")
    print(f"{'=' * 60}")
    print(f"请输入{N_APS}个AP的RSSI值（逗号分隔，单位dBm）")
    print(f"AP顺序: {AP_NAMES}")
    print(f"示例输入: -35,-50,-65,-72,-80,-45")

    while True:
        try:
            user_input = input("\nRSSI> ").strip()
            if user_input.lower() == 'q':
                print("退出定位系统。")
                break

            values = [float(x.strip()) for x in user_input.split(",")]
            if len(values) != N_APS:
                print(f"  错误: 需要{N_APS}个值，收到{len(values)}个")
                continue

            result = locate_position(
                rssi_vector=values,
                fingerprint_db=fingerprint_db,
                reference_positions=reference_positions,
                ap_positions=ap_positions,
            )

            print(f"  估计位置: ({result['estimated_position'][0]:.2f}, "
                  f"{result['estimated_position'][1]:.2f})")
            if result["anomalous_aps"]:
                print(f"  异常AP(已剔除): {result['anomalous_aps']}")
            print(f"  最近参考点: {result['distance_info'][0]['name'].split('（')[0]} "
                  f"(距离={result['distance_info'][0]['distance']:.2f})")

        except ValueError:
            print("  格式错误，请用逗号分隔数值")
        except KeyboardInterrupt:
            print("\n退出。")
            break


# 运行演示（取消注释下一行可进入交互模式）
# interactive_locate()

print("\n完成。")
