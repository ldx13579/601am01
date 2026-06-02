class FloorMap {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        if (!this.canvas) return;
        this.ctx = this.canvas.getContext('2d');
        this.mapData = null;
        this.estimatedPos = null;
        this.selectedPos = null;
        this.padding = 40;
        this.load();
    }

    async load() {
        const resp = await fetch('/api/map_data');
        this.mapData = await resp.json();
        this.draw();
    }

    metersToPixels(x, y) {
        const drawW = this.canvas.width - 2 * this.padding;
        const drawH = this.canvas.height - 2 * this.padding;
        const scaleX = drawW / this.mapData.map_width;
        const scaleY = drawH / this.mapData.map_height;
        const scale = Math.min(scaleX, scaleY);
        const px = this.padding + x * scale;
        const py = this.canvas.height - this.padding - y * scale;
        return { px, py, scale };
    }

    pixelsToMeters(px, py) {
        const drawW = this.canvas.width - 2 * this.padding;
        const drawH = this.canvas.height - 2 * this.padding;
        const scaleX = drawW / this.mapData.map_width;
        const scaleY = drawH / this.mapData.map_height;
        const scale = Math.min(scaleX, scaleY);
        const x = (px - this.padding) / scale;
        const y = (this.canvas.height - this.padding - py) / scale;
        return { x, y };
    }

    draw() {
        if (!this.mapData) return;
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;

        ctx.clearRect(0, 0, w, h);

        // Background
        ctx.fillStyle = '#fafbfc';
        ctx.fillRect(0, 0, w, h);

        // Draw building outline
        const topLeft = this.metersToPixels(0, 0);
        const botRight = this.metersToPixels(15, 12);
        ctx.strokeStyle = '#95a5a6';
        ctx.lineWidth = 2;
        ctx.setLineDash([]);
        ctx.strokeRect(topLeft.px, botRight.py, botRight.px - topLeft.px, topLeft.py - botRight.py);

        // Room labels
        ctx.fillStyle = '#bdc3c7';
        ctx.font = '11px sans-serif';
        ctx.textAlign = 'center';

        const room101 = this.metersToPixels(3.75, 3);
        ctx.fillText('教室101', room101.px, room101.py);

        const corridor = this.metersToPixels(7.5, 6);
        ctx.fillText('走廊', corridor.px, corridor.py);

        const lab201 = this.metersToPixels(11.25, 9.5);
        ctx.fillText('实验室201', lab201.px, lab201.py);

        // Grid lines
        ctx.strokeStyle = '#ecf0f1';
        ctx.lineWidth = 0.5;
        ctx.setLineDash([3, 3]);
        for (let x = 0; x <= 18; x += 3) {
            const p = this.metersToPixels(x, 0);
            ctx.beginPath();
            ctx.moveTo(p.px, this.padding);
            ctx.lineTo(p.px, h - this.padding);
            ctx.stroke();
        }
        for (let y = 0; y <= 15; y += 3) {
            const p = this.metersToPixels(0, y);
            ctx.beginPath();
            ctx.moveTo(this.padding, p.py);
            ctx.lineTo(w - this.padding, p.py);
            ctx.stroke();
        }
        ctx.setLineDash([]);

        // Draw APs
        const apPos = this.mapData.ap_positions;
        ctx.fillStyle = '#3498db';
        ctx.font = 'bold 11px sans-serif';
        ctx.textAlign = 'center';
        for (const [name, pos] of Object.entries(apPos)) {
            const { px, py } = this.metersToPixels(pos.x, pos.y);
            ctx.beginPath();
            ctx.moveTo(px, py - 8);
            ctx.lineTo(px - 7, py + 5);
            ctx.lineTo(px + 7, py + 5);
            ctx.closePath();
            ctx.fill();
            ctx.fillText(name, px, py - 12);
        }

        // Draw reference points
        const refPos = this.mapData.reference_positions;
        ctx.fillStyle = '#27ae60';
        ctx.font = '11px sans-serif';
        for (const [name, pos] of Object.entries(refPos)) {
            const { px, py } = this.metersToPixels(pos.x, pos.y);
            ctx.beginPath();
            ctx.arc(px, py, 7, 0, Math.PI * 2);
            ctx.fill();
            const shortName = name.split('（')[0];
            ctx.fillText(shortName, px, py + 18);
        }

        // Draw selected position (collection mode)
        if (this.selectedPos) {
            const { px, py } = this.metersToPixels(this.selectedPos.x, this.selectedPos.y);
            ctx.fillStyle = '#f39c12';
            ctx.beginPath();
            ctx.arc(px, py, 9, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#e67e22';
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.fillStyle = '#fff';
            ctx.font = 'bold 10px sans-serif';
            ctx.fillText('+', px, py + 4);
        }

        // Draw estimated position
        if (this.estimatedPos) {
            const { px, py } = this.metersToPixels(this.estimatedPos.x, this.estimatedPos.y);

            // Pulse animation ring
            ctx.strokeStyle = 'rgba(231, 76, 60, 0.3)';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(px, py, 15, 0, Math.PI * 2);
            ctx.stroke();

            // Main dot
            ctx.fillStyle = '#e74c3c';
            ctx.beginPath();
            ctx.arc(px, py, 8, 0, Math.PI * 2);
            ctx.fill();

            // White center
            ctx.fillStyle = '#fff';
            ctx.beginPath();
            ctx.arc(px, py, 3, 0, Math.PI * 2);
            ctx.fill();

            // Coordinate label
            ctx.fillStyle = '#e74c3c';
            ctx.font = 'bold 11px sans-serif';
            ctx.fillText(`(${this.estimatedPos.x.toFixed(1)}, ${this.estimatedPos.y.toFixed(1)})`, px, py - 18);
        }

        // Axis labels
        ctx.fillStyle = '#7f8c8d';
        ctx.font = '10px sans-serif';
        ctx.textAlign = 'center';
        for (let x = 0; x <= 15; x += 5) {
            const p = this.metersToPixels(x, 0);
            ctx.fillText(x + 'm', p.px, p.py + 15);
        }
        ctx.textAlign = 'right';
        for (let y = 0; y <= 12; y += 4) {
            const p = this.metersToPixels(0, y);
            ctx.fillText(y + 'm', p.px - 8, p.py + 4);
        }
    }

    setEstimatedPosition(x, y) {
        this.estimatedPos = { x, y };
        this.draw();
    }

    setSelectedPosition(x, y) {
        this.selectedPos = { x, y };
        this.draw();
    }

    onCanvasClick(callback) {
        this.canvas.addEventListener('click', (e) => {
            if (!this.mapData) return;
            const rect = this.canvas.getBoundingClientRect();
            const scaleX = this.canvas.width / rect.width;
            const scaleY = this.canvas.height / rect.height;
            const px = (e.clientX - rect.left) * scaleX;
            const py = (e.clientY - rect.top) * scaleY;
            const { x, y } = this.pixelsToMeters(px, py);
            if (x >= 0 && x <= this.mapData.map_width && y >= 0 && y <= this.mapData.map_height) {
                callback(x, y);
            }
        });
    }
}
