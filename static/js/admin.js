document.addEventListener('DOMContentLoaded', function() {
    const loginPanel = document.getElementById('login-panel');
    const adminContent = document.getElementById('admin-content');
    const loginForm = document.getElementById('login-form');
    const loginError = document.getElementById('login-error');

    loginForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        const password = document.getElementById('admin-pass').value;

        try {
            const resp = await fetch('/api/admin/login', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ password })
            });

            if (resp.ok) {
                loginPanel.classList.add('hidden');
                adminContent.classList.remove('hidden');
                loadPending();
                loadStats();
            } else {
                loginError.textContent = '密码错误';
                loginError.classList.remove('hidden');
            }
        } catch (err) {
            loginError.textContent = '登录失败';
            loginError.classList.remove('hidden');
        }
    });

    // Tab switching
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.add('hidden'));
            this.classList.add('active');
            document.getElementById('tab-' + this.dataset.tab).classList.remove('hidden');
        });
    });

    async function loadPending() {
        const resp = await fetch('/api/admin/pending');
        if (!resp.ok) return;
        const submissions = await resp.json();
        const list = document.getElementById('pending-list');

        if (submissions.length === 0) {
            list.innerHTML = '<p style="color:#95a5a6;text-align:center">暂无待审核提交</p>';
            return;
        }

        list.innerHTML = submissions.map(s => {
            const rssi = JSON.parse(s.rssi_json);
            const time = new Date(s.submitted_at * 1000).toLocaleString('zh-CN');
            return `
                <div class="submission-card" id="sub-${s.id}">
                    <div class="submission-info">
                        <div><strong>位置:</strong> (${s.x.toFixed(1)}, ${s.y.toFixed(1)}) 米</div>
                        <div><strong>RSSI:</strong> [${rssi.map(v => v.toFixed(0)).join(', ')}] dBm</div>
                        <div><strong>提交者:</strong> ${s.submitted_by || '匿名'} | ${time}</div>
                    </div>
                    <div class="submission-actions">
                        <button class="btn btn-success" onclick="reviewSubmission(${s.id}, 'approve')">批准</button>
                        <button class="btn btn-danger" onclick="reviewSubmission(${s.id}, 'reject')">拒绝</button>
                    </div>
                </div>
            `;
        }).join('');
    }

    window.reviewSubmission = async function(id, action) {
        const resp = await fetch('/api/admin/review', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id, action })
        });

        if (resp.ok) {
            const card = document.getElementById('sub-' + id);
            card.style.opacity = '0.5';
            card.innerHTML = `<p style="color:#27ae60">已${action === 'approve' ? '批准' : '拒绝'}</p>`;
            setTimeout(() => card.remove(), 1000);
        }
    };

    async function loadStats() {
        const resp = await fetch('/api/admin/stats');
        if (!resp.ok) return;
        const stats = await resp.json();

        document.getElementById('stat-fingerprints').textContent = stats.fingerprint_count;
        document.getElementById('stat-submissions').innerHTML = `
            <div>待审核: ${stats.submission_stats.pending}</div>
            <div>已批准: ${stats.submission_stats.approved}</div>
            <div>已拒绝: ${stats.submission_stats.rejected}</div>
        `;

        // Query stats table
        const queryStats = stats.query_stats;
        if (Object.keys(queryStats).length > 0) {
            let table = '<table class="data-table"><thead><tr><th>参考点</th><th>查询次数</th></tr></thead><tbody>';
            for (const [name, count] of Object.entries(queryStats)) {
                const shortName = name.split('（')[0];
                table += `<tr><td>${shortName}</td><td>${count}</td></tr>`;
            }
            table += '</tbody></table>';
            document.getElementById('query-stats-table').innerHTML = table;
        } else {
            document.getElementById('query-stats-table').innerHTML = '<p style="color:#95a5a6">暂无查询记录</p>';
        }

        // Density events
        const events = stats.density_events;
        if (events.length > 0) {
            let table = '<table class="data-table"><thead><tr><th>参考点</th><th>触发时间</th><th>查询数</th><th>新增样本</th></tr></thead><tbody>';
            events.forEach(ev => {
                const time = new Date(ev.triggered_at * 1000).toLocaleString('zh-CN');
                const shortName = ev.ref_name.split('（')[0];
                table += `<tr><td>${shortName}</td><td>${time}</td><td>${ev.query_count}</td><td>${ev.samples_added}</td></tr>`;
            });
            table += '</tbody></table>';
            document.getElementById('density-events-table').innerHTML = table;
        } else {
            document.getElementById('density-events-table').innerHTML = '<p style="color:#95a5a6">暂无密度增加事件</p>';
        }
    }
});
