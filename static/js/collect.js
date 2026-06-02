document.addEventListener('DOMContentLoaded', function() {
    const floorMap = new FloorMap('floor-map');
    const MIN_MEASUREMENTS = 3;
    const MIN_BEARING_INTERVAL = 60;
    let measurements = []; // [{rssi: [...], bearing: number}]

    floorMap.onCanvasClick(function(x, y) {
        document.getElementById('pos-x').value = x.toFixed(1);
        document.getElementById('pos-y').value = y.toFixed(1);
        floorMap.setSelectedPosition(x, y);
    });

    setTimeout(() => {
        const x = parseFloat(document.getElementById('pos-x').value);
        const y = parseFloat(document.getElementById('pos-y').value);
        floorMap.setSelectedPosition(x, y);
    }, 500);

    // Compass needle visual update
    const bearingInput = document.getElementById('bearing');
    const needle = document.getElementById('compass-needle');
    bearingInput.addEventListener('input', function() {
        needle.style.transform = `rotate(${this.value}deg)`;
    });

    function angleDiff(a, b) {
        let diff = Math.abs(a - b) % 360;
        return diff > 180 ? 360 - diff : diff;
    }

    function checkBearingConflict(newBearing) {
        if (measurements.length === 0) return null;
        const lastBearing = measurements[measurements.length - 1].bearing;
        const diff = angleDiff(newBearing, lastBearing);
        if (diff < MIN_BEARING_INTERVAL) {
            return { lastBearing, diff };
        }
        return null;
    }

    function bearingLabel(deg) {
        const dirs = ['北','东北','东','东南','南','西南','西','西北'];
        return dirs[Math.round(deg / 45) % 8];
    }

    function updateMeasurementsUI() {
        const countEl = document.getElementById('measurement-count');
        const listEl = document.getElementById('measurements-list');
        const meanEl = document.getElementById('measurements-mean');
        const submitBtn = document.getElementById('btn-submit');

        countEl.textContent = measurements.length;

        listEl.innerHTML = measurements.map((m, idx) => {
            return `<div class="measurement-row">
                <span class="measurement-label">第${idx + 1}次 <span class="bearing-tag">${m.bearing}° ${bearingLabel(m.bearing)}</span>:</span>
                <span class="measurement-values">[${m.rssi.map(v => v.toFixed(0)).join(', ')}]</span>
                <button type="button" class="btn-remove" onclick="removeMeasurement(${idx})">×</button>
            </div>`;
        }).join('');

        if (measurements.length >= 2) {
            const mean = computeMean();
            meanEl.innerHTML = `<strong>当前均值:</strong> [${mean.map(v => v.toFixed(1)).join(', ')}] dBm`;
            meanEl.classList.remove('hidden');
        } else {
            meanEl.classList.add('hidden');
        }

        if (measurements.length >= MIN_MEASUREMENTS) {
            submitBtn.disabled = false;
            submitBtn.textContent = `提交指纹（${measurements.length}次测量均值）`;
        } else {
            submitBtn.disabled = true;
            submitBtn.textContent = `提交指纹（还需${MIN_MEASUREMENTS - measurements.length}次测量）`;
        }

        updateBearingHint();
    }

    function updateBearingHint() {
        let hintEl = document.getElementById('bearing-hint');
        if (!hintEl) {
            hintEl = document.createElement('div');
            hintEl.id = 'bearing-hint';
            hintEl.className = 'bearing-hint';
            document.querySelector('.bearing-input').appendChild(hintEl);
        }

        if (measurements.length === 0) {
            hintEl.textContent = '';
            hintEl.classList.remove('warning');
            return;
        }

        const lastB = measurements[measurements.length - 1].bearing;
        const suggested = (lastB + 90) % 360;
        hintEl.textContent = `上次方位: ${lastB}°，建议下次朝向≥${(lastB + MIN_BEARING_INTERVAL) % 360}°（如 ${suggested}°）`;
        hintEl.classList.remove('warning');
    }

    function computeMean() {
        const n = measurements.length;
        const mean = new Array(6).fill(0);
        for (let i = 0; i < 6; i++) {
            for (let j = 0; j < n; j++) {
                mean[i] += measurements[j].rssi[i];
            }
            mean[i] /= n;
        }
        return mean;
    }

    window.removeMeasurement = function(idx) {
        measurements.splice(idx, 1);
        updateMeasurementsUI();
    };

    document.getElementById('btn-add-measurement').addEventListener('click', function() {
        const rssi = [];
        for (let i = 1; i <= 6; i++) {
            const val = parseFloat(document.getElementById('c-ap' + i).value);
            if (isNaN(val) || val < -100 || val > -20) {
                alert(`AP${i}的RSSI值必须在-100到-20之间`);
                return;
            }
            rssi.push(val);
        }

        const bearing = parseInt(document.getElementById('bearing').value, 10);
        if (isNaN(bearing) || bearing < 0 || bearing > 359) {
            alert('方位角必须在0~359°之间');
            return;
        }

        // Check bearing interval with last measurement
        const conflict = checkBearingConflict(bearing);
        if (conflict) {
            alert(`方位角间隔不足！当前${bearing}°与上次${conflict.lastBearing}°仅相差${conflict.diff.toFixed(0)}°，` +
                  `需要至少间隔${MIN_BEARING_INTERVAL}°。请转向后重新测量。`);
            return;
        }

        if (measurements.length >= 10) {
            alert('最多记录10次测量');
            return;
        }

        measurements.push({ rssi, bearing });
        updateMeasurementsUI();

        this.textContent = '✓ 已添加';
        this.classList.add('btn-added');
        setTimeout(() => {
            this.textContent = '+ 添加本次测量';
            this.classList.remove('btn-added');
        }, 800);
    });

    document.getElementById('btn-submit').addEventListener('click', async function() {
        if (measurements.length < MIN_MEASUREMENTS) return;

        const x = parseFloat(document.getElementById('pos-x').value);
        const y = parseFloat(document.getElementById('pos-y').value);
        const submitted_by = document.getElementById('submitted-by').value;
        const statusDiv = document.getElementById('submit-status');

        const payload = {
            x, y,
            measurements: measurements.map(m => m.rssi),
            bearings: measurements.map(m => m.bearing),
            submitted_by
        };

        try {
            const resp = await fetch('/api/submit', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await resp.json();
            statusDiv.classList.remove('hidden', 'error', 'success');

            if (data.error) {
                statusDiv.classList.add('error');
                statusDiv.textContent = data.error;
            } else {
                statusDiv.classList.add('success');
                statusDiv.textContent = data.message;
                measurements = [];
                updateMeasurementsUI();
            }
        } catch (err) {
            statusDiv.classList.remove('hidden', 'success');
            statusDiv.classList.add('error');
            statusDiv.textContent = '提交失败: ' + err.message;
        }
    });

    updateMeasurementsUI();
});
