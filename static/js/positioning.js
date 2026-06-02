document.addEventListener('DOMContentLoaded', function() {
    const floorMap = new FloorMap('floor-map');

    const form = document.getElementById('rssi-form');
    form.addEventListener('submit', async function(e) {
        e.preventDefault();

        const rssi = [];
        for (let i = 1; i <= 6; i++) {
            rssi.push(parseFloat(document.getElementById('ap' + i).value));
        }

        try {
            const resp = await fetch('/api/locate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ rssi })
            });

            const data = await resp.json();

            if (data.error) {
                alert(data.error);
                return;
            }

            document.getElementById('result-coords').textContent =
                `(${data.x.toFixed(2)}, ${data.y.toFixed(2)}) 米`;
            document.getElementById('result-nearest').textContent =
                data.nearest_ref.split('（')[0];
            document.getElementById('result-n').textContent =
                data.effective_n.toFixed(3);
            document.getElementById('result-anomaly').textContent =
                data.anomalous_aps.length > 0 ? data.anomalous_aps.join(', ') : '无';

            document.getElementById('result-panel').classList.remove('hidden');

            floorMap.setEstimatedPosition(data.x, data.y);
        } catch (err) {
            alert('定位请求失败: ' + err.message);
        }
    });
});
