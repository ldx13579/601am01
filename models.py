import sqlite3
import json
import time
from config import (
    DATABASE, N_APS, DENSITY_INCREASE_THRESHOLD, DENSITY_SAMPLES_PER_TRIGGER,
    SYNTHETIC_MAX_RSSI_DISTANCE, SYNTHETIC_MAX_PHYSICAL_DISTANCE
)
from positioning import true_means, noise_stds, reference_positions, build_initial_fingerprint_db
import numpy as np


def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS fingerprints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ref_name TEXT NOT NULL,
            x REAL NOT NULL,
            y REAL NOT NULL,
            rssi_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            source TEXT NOT NULL DEFAULT 'initial'
        );
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            x REAL NOT NULL,
            y REAL NOT NULL,
            rssi_json TEXT NOT NULL,
            submitted_by TEXT DEFAULT '',
            submitted_at REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            reviewed_at REAL
        );
        CREATE TABLE IF NOT EXISTS query_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rssi_json TEXT NOT NULL,
            result_x REAL NOT NULL,
            result_y REAL NOT NULL,
            nearest_ref TEXT NOT NULL,
            queried_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS density_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ref_name TEXT NOT NULL,
            triggered_at REAL NOT NULL,
            query_count INTEGER NOT NULL,
            samples_added INTEGER NOT NULL
        );
    """)

    count = conn.execute("SELECT COUNT(*) FROM fingerprints").fetchone()[0]
    if count == 0:
        fingerprint_db = build_initial_fingerprint_db()
        now = time.time()
        for name, rssi in fingerprint_db.items():
            pos = reference_positions[name]
            conn.execute(
                "INSERT INTO fingerprints (ref_name, x, y, rssi_json, created_at, source) VALUES (?,?,?,?,?,?)",
                (name, float(pos[0]), float(pos[1]), json.dumps(rssi), now, 'initial')
            )
    conn.commit()
    conn.close()


def get_fingerprint_db():
    conn = get_db()
    rows = conn.execute("SELECT ref_name, rssi_json FROM fingerprints").fetchall()
    conn.close()

    db = {}
    for row in rows:
        name = row['ref_name']
        rssi = np.array(json.loads(row['rssi_json']))
        if name in db:
            db[name] = (db[name] + rssi) / 2.0
        else:
            db[name] = rssi
    return db


def get_reference_positions_from_db():
    conn = get_db()
    rows = conn.execute("SELECT DISTINCT ref_name, x, y FROM fingerprints").fetchall()
    conn.close()
    return {row['ref_name']: np.array([row['x'], row['y']]) for row in rows}


def add_submission(x, y, rssi_list, submitted_by=''):
    conn = get_db()
    conn.execute(
        "INSERT INTO submissions (x, y, rssi_json, submitted_by, submitted_at, status) VALUES (?,?,?,?,?,?)",
        (x, y, json.dumps(rssi_list), submitted_by, time.time(), 'pending')
    )
    conn.commit()
    conn.close()


def get_pending_submissions():
    conn = get_db()
    rows = conn.execute(
        "SELECT id, x, y, rssi_json, submitted_by, submitted_at, status FROM submissions WHERE status='pending' ORDER BY submitted_at DESC"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def approve_submission(sub_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM submissions WHERE id=?", (sub_id,)).fetchone()
    if row is None:
        conn.close()
        return False

    ref_name = f"用户贡献点({row['x']:.1f},{row['y']:.1f})"
    conn.execute(
        "INSERT INTO fingerprints (ref_name, x, y, rssi_json, created_at, source) VALUES (?,?,?,?,?,?)",
        (ref_name, row['x'], row['y'], row['rssi_json'], time.time(), 'user_approved')
    )
    conn.execute(
        "UPDATE submissions SET status='approved', reviewed_at=? WHERE id=?",
        (time.time(), sub_id)
    )
    conn.commit()
    conn.close()
    return True


def reject_submission(sub_id):
    conn = get_db()
    conn.execute(
        "UPDATE submissions SET status='rejected', reviewed_at=? WHERE id=?",
        (time.time(), sub_id)
    )
    conn.commit()
    conn.close()


def log_query(rssi_list, result_x, result_y, nearest_ref):
    conn = get_db()
    conn.execute(
        "INSERT INTO query_log (rssi_json, result_x, result_y, nearest_ref, queried_at) VALUES (?,?,?,?,?)",
        (json.dumps(rssi_list), result_x, result_y, nearest_ref, time.time())
    )
    conn.commit()
    conn.close()


def get_query_stats():
    conn = get_db()
    rows = conn.execute(
        "SELECT nearest_ref, COUNT(*) as cnt FROM query_log GROUP BY nearest_ref"
    ).fetchall()
    conn.close()
    return {row['nearest_ref']: row['cnt'] for row in rows}


def get_density_events():
    conn = get_db()
    rows = conn.execute(
        "SELECT ref_name, triggered_at, query_count, samples_added FROM density_events ORDER BY triggered_at DESC LIMIT 20"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def validate_synthetic_fingerprint(conn, x, y, rssi_array):
    """
    验证合成指纹与邻近指纹的空间距离是否合理。
    返回 (is_valid, reason)
    """
    rows = conn.execute(
        "SELECT x, y, rssi_json FROM fingerprints"
    ).fetchall()

    if not rows:
        return True, ""

    min_physical_dist = float('inf')
    min_rssi_dist = float('inf')
    nearest_name = ""

    for row in rows:
        fx, fy = row['x'], row['y']
        phys_dist = np.sqrt((x - fx) ** 2 + (y - fy) ** 2)
        fp_rssi = np.array(json.loads(row['rssi_json']))
        rssi_dist = np.linalg.norm(rssi_array - fp_rssi)

        if phys_dist < min_physical_dist:
            min_physical_dist = phys_dist
            min_rssi_dist = rssi_dist

    if min_physical_dist > SYNTHETIC_MAX_PHYSICAL_DISTANCE:
        return False, f"物理距离{min_physical_dist:.1f}m超过阈值{SYNTHETIC_MAX_PHYSICAL_DISTANCE}m"

    if min_rssi_dist > SYNTHETIC_MAX_RSSI_DISTANCE:
        return False, f"RSSI距离{min_rssi_dist:.1f}dB超过阈值{SYNTHETIC_MAX_RSSI_DISTANCE}dB"

    return True, ""


def check_and_trigger_density():
    stats = get_query_stats()
    if not stats or len(stats) < 2:
        return None

    mean_count = sum(stats.values()) / len(stats)
    threshold = mean_count * DENSITY_INCREASE_THRESHOLD

    conn = get_db()
    triggered = []
    warnings = []

    for ref_name, count in stats.items():
        if count <= threshold:
            continue

        existing = conn.execute(
            "SELECT query_count FROM density_events WHERE ref_name=? ORDER BY triggered_at DESC LIMIT 1",
            (ref_name,)
        ).fetchone()

        if existing and count - existing['query_count'] < 10:
            continue

        fp_row = conn.execute(
            "SELECT x, y, rssi_json FROM fingerprints WHERE ref_name=? LIMIT 1", (ref_name,)
        ).fetchone()

        if fp_row is None:
            continue

        base_rssi = np.array(json.loads(fp_row['rssi_json']))
        x, y = fp_row['x'], fp_row['y']

        inserted_count = 0
        for _ in range(DENSITY_SAMPLES_PER_TRIGGER):
            noisy_rssi = base_rssi + np.random.randn(N_APS) * noise_stds * 0.5
            noisy_rssi = np.clip(noisy_rssi, -100, -20)

            is_valid, reason = validate_synthetic_fingerprint(conn, x, y, noisy_rssi)
            if not is_valid:
                warnings.append({"ref_name": ref_name, "reason": reason})
                continue

            conn.execute(
                "INSERT INTO fingerprints (ref_name, x, y, rssi_json, created_at, source) VALUES (?,?,?,?,?,?)",
                (ref_name, x, y, json.dumps(noisy_rssi.tolist()), time.time(), 'auto_density')
            )
            inserted_count += 1

        if inserted_count > 0:
            conn.execute(
                "INSERT INTO density_events (ref_name, triggered_at, query_count, samples_added) VALUES (?,?,?,?)",
                (ref_name, time.time(), count, inserted_count)
            )
            triggered.append(ref_name)

    conn.commit()
    conn.close()

    result = None
    if triggered or warnings:
        result = {"triggered": triggered, "warnings": warnings}
    return result


def get_all_fingerprints():
    conn = get_db()
    rows = conn.execute(
        "SELECT ref_name, x, y, rssi_json, source, created_at FROM fingerprints ORDER BY created_at"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_submission_stats():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM submissions WHERE status='pending'").fetchone()[0]
    approved = conn.execute("SELECT COUNT(*) FROM submissions WHERE status='approved'").fetchone()[0]
    rejected = conn.execute("SELECT COUNT(*) FROM submissions WHERE status='rejected'").fetchone()[0]
    conn.close()
    return {"total": total, "pending": pending, "approved": approved, "rejected": rejected}
