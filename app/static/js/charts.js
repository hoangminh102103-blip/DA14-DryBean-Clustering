/* ==========================================================================
   charts.js — Vẽ toàn bộ biểu đồ bằng HTML5 Canvas (100% offline, không CDN)
   Mọi biểu đồ đều có: Tiêu đề, nhãn 2 trục kèm ĐƠN VỊ, chú giải, thanh/dải sai số.
   ========================================================================== */

const VARIETY_COLORS = {
  DERMASON: '#1D4ED8',
  SIRA: '#0F766E',
  SEKER: '#D97706',
  HOROZ: '#DC2626',
  CALI: '#7C3AED',
  BARBUNYA: '#059669',
  BOMBAY: '#EA580C',
};

const CLUSTER_PALETTE = [
  '#1D4ED8', '#0F766E', '#D97706', '#DC2626', '#7C3AED',
  '#0284C7', '#EA580C', '#4F46E5', '#65A30D', '#DB2777', '#334155', '#0D9488'
];

function prepCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(320, Math.floor(rect.width));
  const h = Math.max(240, Math.floor(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawAxes(ctx, w, h, pad, xLabel, yLabel, xTicks, yTicks, xMin, xMax, yMin, yMax) {
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const sx = (v) => pad.l + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * pw;
  const sy = (v) => pad.t + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-9)) * ph;

  ctx.strokeStyle = '#E2E8F0';
  ctx.lineWidth = 1;
  yTicks.forEach((yv) => {
    const y = sy(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillStyle = '#475569';
    ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(typeof yv === 'number' ? yv.toFixed(yMax <= 1.2 ? 2 : 0) : String(yv), pad.l - 7, y);
  });

  if (xTicks) {
    xTicks.forEach((xv) => {
      const x = sx(xv);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
      ctx.fillStyle = '#475569';
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(String(xv), x, h - pad.b + 6);
    });
  }

  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();

  // Axis labels with units
  ctx.fillStyle = '#0F172A';
  ctx.font = 'bold 11.5px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  ctx.fillText(xLabel, pad.l + pw / 2, h - 4);

  ctx.save();
  ctx.translate(14, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();

  return { sx, sy, pw, ph };
}

function drawLegend(ctx, items, xStart, yPos) {
  ctx.font = 'bold 11px system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  let x = xStart;
  items.forEach((it) => {
    ctx.fillStyle = it.color;
    ctx.strokeStyle = it.color;
    if (it.dashed) {
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(x, yPos); ctx.lineTo(x + 14, yPos); ctx.stroke();
      ctx.setLineDash([]);
    } else {
      ctx.fillRect(x, yPos - 4, 12, 8);
    }
    ctx.fillStyle = '#0F172A';
    ctx.fillText(it.label, x + 16, yPos);
    x += ctx.measureText(it.label).width + 28;
  });
}

/* MÀN 1: Biểu đồ cột phân bố 7 giống đậu */
function drawClassBarChart(canvas, phanBo) {
  if (!canvas || !phanBo || !phanBo.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 58, r: 18, t: 28, b: 56 };
  const maxVal = Math.max(...phanBo.map((d) => d.so_luong)) * 1.15;
  const yTicks = [0, Math.round(maxVal * 0.25), Math.round(maxVal * 0.5), Math.round(maxVal * 0.75), Math.round(maxVal)];
  const { sy, pw, ph } = drawAxes(ctx, w, h, pad, 'Giống đậu khô (7 lớp)', 'Số lượng mẫu (hạt)', null, yTicks, 0, phanBo.length, 0, maxVal);

  const slot = pw / phanBo.length;
  const bw = Math.min(54, slot * 0.65);

  phanBo.forEach((d, i) => {
    const cx = pad.l + slot * (i + 0.5);
    const yTop = sy(d.so_luong);
    const bh = pad.t + ph - yTop;
    ctx.fillStyle = VARIETY_COLORS[d.lop] || '#0F766E';
    ctx.fillRect(cx - bw / 2, yTop, bw, bh);
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1;
    ctx.strokeRect(cx - bw / 2, yTop, bw, bh);

    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 10.5px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(`${d.so_luong.toLocaleString('vi-VN')}`, cx, yTop - 3);

    ctx.font = '10.5px system-ui, sans-serif';
    ctx.textBaseline = 'top';
    ctx.fillText(d.lop, cx, h - pad.b + 6);
    ctx.fillStyle = '#475569';
    ctx.fillText(`(${d.ty_le_pct}%)`, cx, h - pad.b + 20);
  });
}

/* MÀN 4: Phương sai tích lũy PCA với vạch đánh dấu k */
function drawPcaVarianceChart(canvas, cacPc, currentK) {
  if (!canvas || !cacPc || !cacPc.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 56, r: 20, t: 30, b: 44 };
  const xTicks = [1, 2, 4, 6, 7, 8, 10, 12, 14, 16];
  const yTicks = [0, 20, 40, 60, 80, 95, 100];
  const { sx, sy, ph } = drawAxes(ctx, w, h, pad, 'Số thành phần chính giữ lại k (thành phần)', 'Phương sai giải thích (%)', xTicks, yTicks, 1, 16, 0, 105);

  // Bars for individual PC variance
  const bw = Math.max(8, (sx(2) - sx(1)) * 0.55);
  cacPc.forEach((p) => {
    const x = sx(p.pc);
    const y = sy(p.phuong_sai_pct);
    ctx.fillStyle = p.pc <= currentK ? '#99F6E4' : '#E2E8F0';
    ctx.fillRect(x - bw / 2, y, bw, pad.t + ph - y);
  });

  // 95% threshold line
  ctx.strokeStyle = '#15803D';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.3;
  ctx.beginPath(); ctx.moveTo(pad.l, sy(95)); ctx.lineTo(w - pad.r, sy(95)); ctx.stroke();
  ctx.setLineDash([]);

  // Cumulative line
  ctx.strokeStyle = '#0F766E';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  cacPc.forEach((p, idx) => {
    const x = sx(p.pc), y = sy(p.tich_luy_pct);
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  cacPc.forEach((p) => {
    ctx.fillStyle = p.pc === currentK ? '#DC2626' : '#0F766E';
    ctx.beginPath(); ctx.arc(sx(p.pc), sy(p.tich_luy_pct), p.pc === currentK ? 5.5 : 3.2, 0, Math.PI * 2); ctx.fill();
  });

  // Current k vertical line
  const xk = sx(currentK);
  ctx.strokeStyle = '#DC2626';
  ctx.lineWidth = 1.8;
  ctx.setLineDash([5, 3]);
  ctx.beginPath(); ctx.moveTo(xk, pad.t); ctx.lineTo(xk, pad.t + ph); ctx.stroke();
  ctx.setLineDash([]);

  const cur = cacPc[currentK - 1];
  if (cur) {
    ctx.fillStyle = '#991B1B';
    ctx.font = 'bold 11.5px system-ui, sans-serif';
    ctx.textAlign = currentK > 11 ? 'right' : 'left';
    ctx.fillText(`k=${currentK}: ${cur.tich_luy_pct.toFixed(1)}%`, xk + (currentK > 11 ? -6 : 6), pad.t + 16);
  }

  drawLegend(ctx, [
    { color: '#0F766E', label: 'Tích lũy (%)' },
    { color: '#15803D', label: 'Ngưỡng 95%', dashed: true },
    { color: '#DC2626', label: `Đang chọn k=${currentK}`, dashed: true },
  ], pad.l + 4, 14);
}

/* MÀN 4: Hiệu năng theo số chiều PCA d */
function drawPcaPerfChart(canvas, rows, currentK) {
  if (!canvas || !rows || !rows.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 56, r: 18, t: 30, b: 44 };
  const xTicks = [2, 4, 5, 7, 10, 12, 14, 16];
  const yTicks = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75];
  const { sx, sy, ph } = drawAxes(ctx, w, h, pad, 'Số chiều PCA giữ lại k (thành phần)', 'Độ khớp ARI (k = 7, không đơn vị)', xTicks, yTicks, 2, 16, 0.50, 0.75);

  const drawLine = (key, color, dashed = false) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.setLineDash(dashed ? [5, 3] : []);
    ctx.beginPath();
    rows.forEach((r, idx) => {
      const x = sx(r.d), y = sy(r[key]);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    rows.forEach((r) => {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(sx(r.d), sy(r[key]), 3.2, 0, Math.PI * 2); ctx.fill();
    });
  };

  drawLine('ari_pam_sach', '#0F766E', false);
  drawLine('ari_pam_ngoai_lai', '#059669', true);
  drawLine('ari_kmeans_sach', '#1D4ED8', false);
  drawLine('ari_kmeans_ngoai_lai', '#DC2626', true);

  // Vạch k hiện tại
  const xk = sx(currentK);
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(xk, pad.t); ctx.lineTo(xk, pad.t + ph); ctx.stroke();
  ctx.setLineDash([]);

  drawLegend(ctx, [
    { color: '#0F766E', label: 'PAM Sạch' },
    { color: '#059669', label: 'PAM Nhiễu', dashed: true },
    { color: '#1D4ED8', label: 'KMeans Sạch' },
    { color: '#DC2626', label: 'KMeans Nhiễu', dashed: true },
  ], pad.l, 14);
}

/* MÀN 4: Scatter 2D PCA tô màu theo đủ 7 giống đậu */
function drawPca2dScatter(canvas, points) {
  if (!canvas || !points || !points.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 54, r: 16, t: 44, b: 44 };
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  points.forEach((p) => {
    if (p.x < xMin) xMin = p.x; if (p.x > xMax) xMax = p.x;
    if (p.y < yMin) yMin = p.y; if (p.y > yMax) yMax = p.y;
  });
  const mx = (xMax - xMin) * 0.06, my = (yMax - yMin) * 0.08;
  const { sx, sy } = drawAxes(ctx, w, h, pad, 'Thành phần chính PC1 (thang σ)', 'Thành phần chính PC2 (thang σ)',
    [Math.round(xMin), 0, Math.round(xMax)], [Math.round(yMin), 0, Math.round(yMax)],
    xMin - mx, xMax + mx, yMin - my, yMax + my);

  points.forEach((p) => {
    ctx.fillStyle = (VARIETY_COLORS[p.label] || '#334155') + 'AA';
    ctx.beginPath();
    ctx.arc(sx(p.x), sy(p.y), 2.3, 0, Math.PI * 2);
    ctx.fill();
  });

  // Hiển thị ĐỦ 7 giống đậu chia làm 2 hàng rõ ràng
  const allEntries = Object.entries(VARIETY_COLORS).map(([k, v]) => ({ color: v, label: k }));
  drawLegend(ctx, allEntries.slice(0, 4), pad.l, 12);
  drawLegend(ctx, allEntries.slice(4), pad.l, 28);
}

/* MÀN 5: Biểu đồ cột có thanh sai số ± SD */
function drawErrorBarChart(canvas, items) {
  if (!canvas || !items || !items.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 54, r: 16, t: 22, b: 64 };
  const yTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const { sy, pw, ph } = drawAxes(ctx, w, h, pad, 'Phương pháp / Mốc đối chứng', 'ARI (Mean ± SD, không đơn vị)', null, yTicks, 0, items.length, 0, 0.95);

  const slot = pw / items.length;
  const bw = Math.min(44, slot * 0.62);
  items.forEach((it, i) => {
    const cx = pad.l + slot * (i + 0.5);
    const yTop = sy(it.mean);
    const bh = pad.t + ph - yTop;
    ctx.fillStyle = it.color;
    ctx.fillRect(cx - bw / 2, yTop, bw, bh);

    // Thanh sai số ± SD
    if (it.sd > 0) {
      const yHi = sy(Math.min(0.95, it.mean + it.sd));
      const yLo = sy(Math.max(0, it.mean - it.sd));
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(cx, yHi); ctx.lineTo(cx, yLo);
      ctx.moveTo(cx - 5, yHi); ctx.lineTo(cx + 5, yHi);
      ctx.moveTo(cx - 5, yLo); ctx.lineTo(cx + 5, yLo);
      ctx.stroke();
    }

    ctx.fillStyle = '#0F172A';
    ctx.font = 'bold 10.5px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(it.mean.toFixed(3), cx, sy(it.mean + (it.sd || 0)) - 4);

    ctx.font = '10px system-ui, sans-serif';
    ctx.textBaseline = 'top';
    const lines = it.label.split('\n');
    lines.forEach((ln, li) => ctx.fillText(ln, cx, h - pad.b + 6 + li * 13));
  });
}

/* MÀN 5 & MÀN 6: Đường cong 3 đường theo k với dải sai số ± SD */
function drawThreeLinesWithBands(canvas, rows, showOutlier = false) {
  if (!canvas || !rows || !rows.length) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 54, r: 16, t: 30, b: 44 };
  const ks = rows.map((r) => r.kc);
  const xMin = Math.min(...ks), xMax = Math.max(...ks);
  const yTicks = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
  const { sx, sy } = drawAxes(ctx, w, h, pad, 'Số cụm k (cụm)', 'ARI / Hệ số bóng (Mean ± SD)', ks.filter((_, i) => i % 2 === 0 || i === ks.length - 1), yTicks, xMin, xMax, 0.18, 0.80);

  const drawSeries = (mKey, sKey, color, dashed = false) => {
    // Shaded ± SD band
    ctx.fillStyle = color + '26';
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = sx(r.kc), y = sy(Math.min(0.8, r[mKey] + (r[sKey] || 0)));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    for (let i = rows.length - 1; i >= 0; i--) {
      const r = rows[i];
      ctx.lineTo(sx(r.kc), sy(Math.max(0.18, r[mKey] - (r[sKey] || 0))));
    }
    ctx.closePath();
    ctx.fill();

    // Mean line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.setLineDash(dashed ? [5, 3] : []);
    ctx.beginPath();
    rows.forEach((r, i) => {
      const x = sx(r.kc), y = sy(r[mKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);
    rows.forEach((r) => {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(sx(r.kc), sy(r[mKey]), 3, 0, Math.PI * 2); ctx.fill();
    });
  };

  if (showOutlier) {
    drawSeries('pam_o', 'pam_o_sd', '#0F766E', false);
    drawSeries('km_o', 'km_o_sd', '#DC2626', false);
    drawSeries('sil_o', 'sil_o_sd', '#D97706', true);
    drawLegend(ctx, [
      { color: '#0F766E', label: 'ARI PAM (1% Nhiễu)' },
      { color: '#DC2626', label: 'ARI K-Means (1% Nhiễu)' },
      { color: '#D97706', label: 'Silhouette (± SD)', dashed: true },
    ], pad.l, 14);
  } else {
    drawSeries('pam_s', 'pam_s_sd', '#0F766E', false);
    drawSeries('km_s', 'km_s_sd', '#1D4ED8', false);
    drawSeries('sil_s', 'sil_s_sd', '#D97706', true);
    drawLegend(ctx, [
      { color: '#0F766E', label: 'ARI PAM (± SD)' },
      { color: '#1D4ED8', label: 'ARI K-Means (± SD)' },
      { color: '#D97706', label: 'Silhouette (± SD)', dashed: true },
    ], pad.l, 14);
  }
}
