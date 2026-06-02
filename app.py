from flask import Flask, render_template, request, jsonify, session
from config import SECRET_KEY, ADMIN_PASSWORD, N_APS, AP_NAMES, MIN_MEASUREMENTS_PER_SUBMISSION, MIN_BEARING_INTERVAL
from models import (
    init_db, get_fingerprint_db, get_reference_positions_from_db,
    add_submission, get_pending_submissions, approve_submission, reject_submission,
    log_query, get_query_stats, get_density_events, check_and_trigger_density,
    get_all_fingerprints, get_submission_stats
)
from positioning import (
    locate_position, reference_positions, ap_positions,
    run_interference_experiment
)
import numpy as np

app = Flask(__name__)
app.secret_key = SECRET_KEY

init_db()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/collect')
def collect():
    return render_template('collect.html')


@app.route('/admin')
def admin():
    return render_template('admin.html')


@app.route('/report')
def report():
    return render_template('report.html')


@app.route('/api/locate', methods=['POST'])
def api_locate():
    data = request.get_json()
    if not data or 'rssi' not in data:
        return jsonify({"error": "需要提供rssi数组"}), 400

    rssi = data['rssi']
    if len(rssi) != N_APS:
        return jsonify({"error": f"RSSI数组长度必须为{N_APS}"}), 400

    try:
        rssi = [float(v) for v in rssi]
    except (ValueError, TypeError):
        return jsonify({"error": "RSSI值必须为数字"}), 400

    fingerprint_db = get_fingerprint_db()
    ref_pos = get_reference_positions_from_db()

    if not ref_pos:
        ref_pos = reference_positions

    result = locate_position(rssi, fingerprint_db, ref_pos, ap_positions)

    est_pos = result["estimated_position"]
    nearest_ref = result["nearest_ref"]

    log_query(rssi, float(est_pos[0]), float(est_pos[1]), nearest_ref)
    density_triggered = check_and_trigger_density()

    return jsonify({
        "x": float(est_pos[0]),
        "y": float(est_pos[1]),
        "nearest_ref": nearest_ref,
        "anomalous_aps": result["anomalous_aps"],
        "effective_n": result["effective_n"],
        "distance_info": result["distance_info"],
        "density_triggered": density_triggered,
    })


@app.route('/api/submit', methods=['POST'])
def api_submit():
    data = request.get_json()
    if not data:
        return jsonify({"error": "无效请求"}), 400

    x = data.get('x')
    y = data.get('y')
    measurements = data.get('measurements')
    bearings = data.get('bearings')
    submitted_by = data.get('submitted_by', '')

    if x is None or y is None or measurements is None:
        return jsonify({"error": "需要提供x, y坐标和measurements测量数组"}), 400

    if not isinstance(measurements, list) or len(measurements) < MIN_MEASUREMENTS_PER_SUBMISSION:
        return jsonify({"error": f"至少需要{MIN_MEASUREMENTS_PER_SUBMISSION}次测量才能提交"}), 400

    if not bearings or len(bearings) != len(measurements):
        return jsonify({"error": "每次测量必须附带方位角信息"}), 400

    try:
        x = float(x)
        y = float(y)
        parsed = []
        for m in measurements:
            row = [float(v) for v in m]
            if len(row) != N_APS:
                return jsonify({"error": f"每次测量的RSSI数组长度必须为{N_APS}"}), 400
            parsed.append(row)
        bearings = [float(b) % 360 for b in bearings]
    except (ValueError, TypeError):
        return jsonify({"error": "参数格式错误"}), 400

    for i in range(1, len(bearings)):
        diff = abs(bearings[i] - bearings[i - 1]) % 360
        if diff > 180:
            diff = 360 - diff
        if diff < MIN_BEARING_INTERVAL:
            return jsonify({
                "error": f"第{i}次与第{i+1}次测量方位角间隔仅{diff:.0f}°，不满足最小间隔{MIN_BEARING_INTERVAL}°的要求"
            }), 400

    rssi_mean = [
        sum(parsed[j][i] for j in range(len(parsed))) / len(parsed)
        for i in range(N_APS)
    ]

    add_submission(x, y, rssi_mean, submitted_by)
    return jsonify({
        "status": "pending",
        "message": f"已提交（{len(parsed)}次测量均值，方位覆盖{min(bearings):.0f}°~{max(bearings):.0f}°），等待管理员审核",
        "measurement_count": len(parsed),
        "rssi_mean": [round(v, 1) for v in rssi_mean],
    })


@app.route('/api/admin/login', methods=['POST'])
def api_admin_login():
    data = request.get_json()
    if not data or data.get('password') != ADMIN_PASSWORD:
        return jsonify({"error": "密码错误"}), 401
    session['is_admin'] = True
    return jsonify({"status": "ok"})


@app.route('/api/admin/pending', methods=['GET'])
def api_admin_pending():
    if not session.get('is_admin'):
        return jsonify({"error": "未授权"}), 401
    return jsonify(get_pending_submissions())


@app.route('/api/admin/review', methods=['POST'])
def api_admin_review():
    if not session.get('is_admin'):
        return jsonify({"error": "未授权"}), 401

    data = request.get_json()
    sub_id = data.get('id')
    action = data.get('action')

    if not sub_id or action not in ('approve', 'reject'):
        return jsonify({"error": "参数错误"}), 400

    if action == 'approve':
        ok = approve_submission(sub_id)
    else:
        reject_submission(sub_id)
        ok = True

    return jsonify({"status": "ok" if ok else "not_found"})


@app.route('/api/admin/stats', methods=['GET'])
def api_admin_stats():
    if not session.get('is_admin'):
        return jsonify({"error": "未授权"}), 401

    return jsonify({
        "query_stats": get_query_stats(),
        "density_events": get_density_events(),
        "submission_stats": get_submission_stats(),
        "fingerprint_count": len(get_all_fingerprints()),
    })


@app.route('/api/report/interference', methods=['GET'])
def api_report_interference():
    results = run_interference_experiment()
    return jsonify(results)


@app.route('/api/map_data', methods=['GET'])
def api_map_data():
    ref_pos = {}
    for name, pos in reference_positions.items():
        ref_pos[name] = {"x": float(pos[0]), "y": float(pos[1])}

    ap_pos = {}
    for name, pos in ap_positions.items():
        ap_pos[name] = {"x": float(pos[0]), "y": float(pos[1])}

    return jsonify({
        "reference_positions": ref_pos,
        "ap_positions": ap_pos,
        "ap_names": AP_NAMES,
        "map_width": 18.0,
        "map_height": 15.0,
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
