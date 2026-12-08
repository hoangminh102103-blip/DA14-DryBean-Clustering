/* ==========================================================================
   app.js — Điều khiển toàn bộ 6 màn hình, gọi API FastAPI, 3 trạng thái
   (đang tải / thành công / lỗi — KHÔNG dùng alert()), polling huấn luyện nền.
   ========================================================================== */

const APP = {
  activeScreen: 1,
  thongKe: null,
  phuongSai: null,
  lastPcaData: null,
  lastPcaK: 7,
  m2Edited: false,
  results: null,
  m5Dim: 16,
  m5SortCol: 'kc',
  m5SortAsc: true,
  trainPollTimer: null,
  // Màn 6 state — gọi thẳng thuật toán NumPy gốc qua POST /api/screen6/cluster
  m6: {
    loaded: false,
    beans: [],
    k: 7,
    d: 16,
    std: true,
    outlier: false,
    selectedVariety: null,
    selectedMedoid: 0,
    vp: { scale: 1.0, ox: 0, oy: 0 },
    kmAssign: [],
    kmCentroids: [],
    kmCleanCentroids: [],
    medAssign: [],
    medIndices: [],
    ariKm: 0,
    ariMed: 0,
    silKm: 0,
    silMed: 0,
    shift: 0,
    medScreenPos: [],
    debounceTimer: null,
  },
};

/* ---------- BANNER TRẠNG THÁI (ĐANG TẢI / THÀNH CÔNG / LỖI) ---------- */
function setBanner(type, text, showRetry = false) {
  const el = document.getElementById('globalBanner');
  const txt = document.getElementById('globalBannerText');
  const btn = document.getElementById('btnRetryHealth');
  if (!type) {
    el.className = 'status-banner';
    return;
  }
  el.className = `status-banner show ${type}`;
  txt.textContent = text;
  btn.style.display = showRetry ? 'inline-flex' : 'none';
}

async function apiFetch(url, opts = {}) {
  try {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `Mã lỗi HTTP ${res.status}`;
      try { const j = await res.json(); if (j.detail) detail = j.detail; } catch (_) {}
      throw new Error(detail);
    }
    return await res.json();
  } catch (err) {
    const isNet = err instanceof TypeError || /Failed to fetch|NetworkError/i.test(err.message);
    if (isNet) {
      updateServerPill(false);
      setBanner('error', '✗ Mất kết nối tới máy chủ FastAPI (127.0.0.1:8000). Hãy kiểm tra lại lệnh `uvicorn app.main:app --reload` và bấm Thử kết nối lại.', true);
    } else {
      setBanner('error', `✗ Lỗi API: ${err.message}`, false);
    }
    throw err;
  }
}

function updateServerPill(ok, info = '') {
  const pill = document.getElementById('serverStatusPill');
  if (ok) {
    pill.className = 'pill ok';
    pill.textContent = `● Máy chủ sẵn sàng ${info}`;
  } else {
    pill.className = 'pill err';
    pill.textContent = '● Mất kết nối máy chủ';
  }
}

async function checkHealth() {
  try {
    const d = await apiFetch('/api/health');
    updateServerPill(true, `(${d.so_mau.toLocaleString('vi-VN')} hạt)`);
    return true;
  } catch (_) {
    return false;
  }
}

/* ---------- ĐIỀU HƯỚNG 6 MÀN HÌNH ---------- */
async function switchScreen(num) {
  APP.activeScreen = Number(num);
  document.querySelectorAll('.screen').forEach((s) => s.classList.remove('active'));
  document.getElementById(`screen-${APP.activeScreen}`).classList.add('active');
  document.querySelectorAll('.nav-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.screen) === APP.activeScreen);
  });

  if (APP.activeScreen === 1) await loadScreen1();
  if (APP.activeScreen === 2) await initScreen2();
  if (APP.activeScreen === 4) await loadScreen4();
  if (APP.activeScreen === 5) await loadScreen5();
  if (APP.activeScreen === 6) await loadScreen6();
}

/* ==========================================================================
   MÀN 1: TỔNG QUAN & KIỂM KÊ DỮ LIỆU ĐỘNG
   ========================================================================== */
async function loadScreen1() {
  setBanner('loading', '⏳ Đang nạp bảng kiểm kê dữ liệu động và mẫu thật từ FastAPI...');
  try {
    if (!APP.thongKe) APP.thongKe = await apiFetch('/api/thong_ke');
    const tk = APP.thongKe;
    document.getElementById('m1Rows').textContent = tk.so_mau.toLocaleString('vi-VN');
    document.getElementById('m1Feats').textContent = `${tk.so_dac_trung} cột`;
    document.getElementById('m1Missing').textContent = `${tk.so_o_khuyet} / ${tk.so_trung_lap}`;
    document.getElementById('m1Corr').textContent = `${tk.so_cap_tuong_quan_09} cặp · ${tk.cond_z_train}`;

    drawClassBarChart(document.getElementById('cM1ClassDist'), tk.phan_bo_lop);

    const fBody = document.getElementById('m1FeatTableBody');
    fBody.innerHTML = tk.bang_dac_trung.map((f) => `
      <tr>
        <td><code>${f.cot}</code></td>
        <td>${f.ten_viet}</td>
        <td>${f.don_vi}</td>
        <td class="tabular">${f.min}</td>
        <td class="tabular">${f.max}</td>
        <td class="tabular">${f.o_khuyet}</td>
      </tr>
    `).join('');

    await loadScreen1Samples();
    setBanner('success', '✓ Đã nạp xong dữ liệu động từ API /api/thong_ke và /api/mau.');
  } catch (_) {}
}

async function loadScreen1Samples() {
  const data = await apiFetch('/api/mau?n=7&split=train');
  const cols = data.ten_cot;
  document.getElementById('m1SampleHead').innerHTML = `
    <tr><th>#Train</th><th>Nhãn đúng</th>${cols.map((c) => `<th>${c}</th>`).join('')}</tr>
  `;
  document.getElementById('m1SampleBody').innerHTML = data.mau.map((row) => `
    <tr>
      <td>#${row.index}</td>
      <td><span class="tag pam">${row.label}</span></td>
      ${cols.map((c) => `<td>${Number(row.features[c]).toFixed(row.features[c] >= 100 ? 1 : 4)}</td>`).join('')}
    </tr>
  `).join('');
}

/* ==========================================================================
   MÀN 2: THỬ MÔ HÌNH TRỰC TIẾP
   ========================================================================== */
let m2Initialized = false;
async function initScreen2() {
  if (!APP.thongKe) APP.thongKe = await apiFetch('/api/thong_ke');
  if (!m2Initialized) {
    const wrap = document.getElementById('m2FeatInputs');
    wrap.innerHTML = APP.thongKe.bang_dac_trung.map((f) => `
      <div class="feat-item">
        <label for="f_in_${f.cot}">${f.ten_viet} (<code>${f.cot}</code>, ${f.don_vi})</label>
        <input id="f_in_${f.cot}" type="number" step="any" value="${f.mean}" />
      </div>
    `).join('');
    wrap.querySelectorAll('input').forEach((inp) => {
      inp.addEventListener('input', () => { APP.m2Edited = true; });
    });
    m2Initialized = true;
    await runScreen2Predict(true);
  }
}

async function runScreen2Predict(fromTestIndex = true) {
  const models = Array.from(document.querySelectorAll('.m2-model-chk:checked')).map((c) => c.value);
  if (!models.length) {
    setBanner('error', '✗ Vui lòng chọn ít nhất 1 mô hình để so sánh.');
    return;
  }
  const payload = { models };
  if (fromTestIndex) {
    APP.m2Edited = false;
    payload.sample_index = Number(document.getElementById('m2SampleIdx').value) || 0;
  } else {
    const feats = {};
    APP.thongKe.bang_dac_trung.forEach((f) => {
      feats[f.cot] = Number(document.getElementById(`f_in_${f.cot}`).value);
    });
    payload.features = feats;
  }

  setBanner('loading', '⏳ Đang chạy suy luận song song các mô hình đã huấn luyện...');
  try {
    const res = await apiFetch('/api/du_doan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    // Đồng bộ 16 ô nhập theo mẫu vừa nạp
    Object.entries(res.dac_trung_dau_vao).forEach(([k, v]) => {
      const inp = document.getElementById(`f_in_${k}`);
      if (inp) inp.value = v;
    });

    const banner = document.getElementById('m2TrueBanner');
    banner.style.display = 'block';
    banner.innerHTML = res.nhan_that
      ? `<strong>Nhãn giống thật của mẫu test #${document.getElementById('m2SampleIdx').value}:</strong> <span class="tag ok" style="font-size:13.5px;">${res.nhan_that}</span> · Tọa độ PCA 2D: <code>PC1 = ${res.toa_do_pca2d[0]}, PC2 = ${res.toa_do_pca2d[1]}</code>`
      : `<strong>Đang suy luận trên 16 thông số tự nhập</strong> · Tọa độ PCA 2D: <code>PC1 = ${res.toa_do_pca2d[0]}, PC2 = ${res.toa_do_pca2d[1]}</code>`;

    const warnBanner = document.getElementById('m2WarnBanner');
    if (res.canh_bao && res.canh_bao.length) {
      warnBanner.style.display = 'block';
      warnBanner.innerHTML = `<strong>⚠ Cảnh báo nghiệp vụ &amp; Ngoại lai (OOD):</strong><ul style="margin:6px 0 0 18px;">${res.canh_bao.map((w) => `<li>${w}</li>`).join('')}</ul>`;
    } else {
      warnBanner.style.display = 'none';
    }

    const grid = document.getElementById('m2CardsGrid');
    grid.innerHTML = res.ket_qua_mo_hinh.map((m) => {
      const dung = res.nhan_that && m.giong_suy_dien === res.nhan_that;
      const statusTag = m.la_ngoai_lai_ood
        ? '<span class="tag bad">⚠ Nghi OOD</span>'
        : (res.nhan_that
          ? (dung ? '<span class="tag ok">✓ Khớp giống thật</span>' : '<span class="tag bad">✗ Khác giống thật</span>')
          : '<span class="tag pam">Tự nhập</span>');
      const topProbs = Object.entries(m.xac_suat_lop)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
        .map(([lop, p]) => `
          <div style="display:grid; grid-template-columns:86px 1fr 48px; align-items:center; gap:6px; font-size:11.8px; margin-top:4px;">
            <span>${lop}</span>
            <div style="height:8px; background:#E2E8F0; border-radius:4px; overflow:hidden;">
              <div style="height:100%; width:${(p * 100).toFixed(1)}%; background:${VARIETY_COLORS[lop] || '#0F766E'};"></div>
            </div>
            <span class="tabular" style="text-align:right;">${(p * 100).toFixed(1)}%</span>
          </div>
        `).join('');
      const metricLine = m.do_gan_tam !== null && m.do_gan_tam !== undefined
        ? `Độ thuần cụm: <strong class="tabular">${(m.do_thuan_cum * 100).toFixed(1)}%</strong> · Độ gần tâm: <strong class="tabular">${(m.do_gan_tam * 100).toFixed(1)}%</strong> · Thời gian: <strong class="tabular">${m.thoi_gian_ms} ms</strong>`
        : `Xác suất lớp: <strong class="tabular">${(m.do_tin_cay * 100).toFixed(1)}%</strong> · Thời gian: <strong class="tabular">${m.thoi_gian_ms} ms</strong>`;
      const noteBox = m.ghi_chu
        ? `<div style="margin-top:6px; font-size:11.8px; color:${m.la_ngoai_lai_ood ? '#B91C1C' : 'var(--ink-muted)'};">${m.ghi_chu}</div>`
        : '';
      const medBox = m.medoid_that
        ? `<div class="glossary-box" style="margin-top:8px; font-size:12px;"><strong>Hạt Medoid đại diện thật:</strong> #Train_${m.medoid_that.train_index} (${m.medoid_that.giong_that}) · Area=${m.medoid_that.Area}, Aspect=${m.medoid_that.AspectRation}</div>`
        : '';
      return `
        <div class="card">
          <div style="display:flex; justify-content:space-between; align-items:start; gap:6px;">
            <div>
              <div style="font-size:11px; font-weight:800; color:var(--ink-muted); text-transform:uppercase;">${m.nhom}</div>
              <h3 style="margin:2px 0 6px; font-size:14.5px;">${m.ten}</h3>
            </div>
            ${statusTag}
          </div>
          <div style="font-size:13.2px; margin-bottom:6px;">
            Suy diễn: <strong style="font-size:16px; color:var(--pam);">${m.giong_suy_dien}</strong> (${m.cum_du_doan})<br/>
            ${metricLine}
          </div>
          ${topProbs}
          ${noteBox}
          ${medBox}
        </div>
      `;
    }).join('');
    setBanner('success', `✓ Hoàn tất suy luận so sánh ${res.ket_qua_mo_hinh.length} mô hình.`);
  } catch (_) {}
}

/* ==========================================================================
   MÀN 3: HUẤN LUYỆN CHẠY NỀN + POLLING TRẠNG THÁI
   ========================================================================== */
async function startBackgroundTrain() {
  const body = {
    thuat_toan: document.getElementById('m3Algo').value,
    k: Number(document.getElementById('m3K').value),
    d: Number(document.getElementById('m3D').value),
    n_mau: Number(document.getElementById('m3N').value),
    chuan_hoa: document.getElementById('m3Std').checked,
    co_ngoai_lai: document.getElementById('m3Out').checked,
  };
  setBanner('loading', '⏳ Đang gửi tác vụ huấn luyện nền...');
  try {
    await apiFetch('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    document.getElementById('btnM3Start').disabled = true;
    document.getElementById('btnM3Stop').disabled = false;
    if (APP.trainPollTimer) clearInterval(APP.trainPollTimer);
    APP.trainPollTimer = setInterval(pollTrainStatus, 400);
    await pollTrainStatus();
  } catch (_) {}
}

async function pollTrainStatus() {
  try {
    const st = await apiFetch('/api/train/status');
    document.getElementById('m3StatusMsg').textContent = st.message;
    document.getElementById('m3ProgressPct').textContent = `${st.progress}%`;
    document.getElementById('m3ProgressFill').style.width = `${st.progress}%`;
    document.getElementById('m3LogBox').textContent = (st.logs || []).join('\n');

    if (st.status !== 'running') {
      clearInterval(APP.trainPollTimer);
      APP.trainPollTimer = null;
      document.getElementById('btnM3Start').disabled = false;
      document.getElementById('btnM3Stop').disabled = true;
      if (st.status === 'completed' && st.result) {
        renderTrainResult(st.result);
        setBanner('success', `✓ ${st.message}`);
      } else if (st.status === 'stopped') {
        setBanner('error', `⏹ ${st.message}`);
      } else if (st.status === 'error') {
        setBanner('error', `✗ ${st.message}`);
      }
    }
  } catch (_) {
    clearInterval(APP.trainPollTimer);
    APP.trainPollTimer = null;
    document.getElementById('btnM3Start').disabled = false;
    document.getElementById('btnM3Stop').disabled = true;
  }
}

function renderTrainResult(r) {
  const wrap = document.getElementById('m3ResultWrap');
  wrap.style.display = 'flex';
  document.getElementById('m3Ari').textContent = r.ari.toFixed(4);
  document.getElementById('m3Nmi').textContent = r.nmi.toFixed(4);
  document.getElementById('m3Sil').textContent = r.silhouette.toFixed(4);

  const bc = r.bang_cheo;
  const maxV = Math.max(1, ...bc.values.flat());
  let html = `<thead><tr><th>Giống \\ Cụm</th>${bc.cols.map((c) => `<th>${c}</th>`).join('')}</tr></thead><tbody>`;
  bc.rows.forEach((rowName, ri) => {
    html += `<tr><td><strong>${rowName}</strong></td>`;
    bc.values[ri].forEach((val) => {
      const alpha = (val / maxV) * 0.55;
      html += `<td style="background:rgba(15,118,110,${alpha.toFixed(2)}); font-weight:${val > maxV * 0.25 ? '800' : '400'};">${val}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody>';
  document.getElementById('m3CrossTab').innerHTML = html;

  document.getElementById('m3PrfBody').innerHTML = r.bang_lop.map((x) => `
    <tr>
      <td><strong>${x.lop}</strong></td>
      <td>${x.precision.toFixed(3)}</td>
      <td>${x.recall.toFixed(3)}</td>
      <td><strong>${x.f1.toFixed(3)}</strong></td>
      <td>${x.support}</td>
    </tr>
  `).join('');
}

/* ==========================================================================
   MÀN 4: PHÂN TÍCH GIẢM CHIỀU PCA (CLO1)
   ========================================================================== */
function redrawScreen4Charts() {
  if (!APP.phuongSai || !APP.lastPcaData) return;
  drawPcaVarianceChart(document.getElementById('cM4Variance'), APP.phuongSai.cac_pc, APP.lastPcaK);
  drawPcaPerfChart(document.getElementById('cM4Perf'), APP.phuongSai.hieu_nang_theo_d, APP.lastPcaK);
  drawPca2dScatter(document.getElementById('cM4Scatter'), APP.lastPcaData.scatter_2d);
}

async function loadScreen4() {
  const k = Number(document.getElementById('m4SliderK').value);
  document.getElementById('m4KBadge').textContent = `d = ${k}`;
  setBanner('loading', `⏳ Đang nạp phân tích PCA-SVD ở số chiều d = ${k}...`);
  try {
    if (!APP.phuongSai) APP.phuongSai = await apiFetch('/api/phuong_sai');
    const pcaD = await apiFetch(`/api/pca?k=${k}&n_sample=2400`);
    APP.lastPcaData = pcaD;
    APP.lastPcaK = k;

    document.getElementById('m4VarPct').textContent = `${pcaD.phuong_sai_tich_luy_pct}%`;
    document.getElementById('m4Mse').textContent = pcaD.mse_dung_nguoc_test.toFixed(5);
    const m = APP.phuongSai.cac_moc;
    document.getElementById('m4Thresholds').textContent = `${m['80']} / ${m['90']} / ${m['95']} / ${m['99']}`;

    redrawScreen4Charts();

    const nPc = pcaD.so_pc_hien_thi;
    const pcCols = Array.from({ length: nPc }, (_, i) => `PC${i + 1}`);
    document.getElementById('m4LoadHead').innerHTML = `
      <tr><th>Đặc trưng gốc</th>${pcCols.map((c) => `<th>${c}</th>`).join('')}<th>Đóng góp (d=${k})</th></tr>
    `;
    document.getElementById('m4LoadBody').innerHTML = pcaD.loadings.map((row) => `
      <tr>
        <td><strong>${row.cot}</strong> <span style="color:var(--ink-muted);">(${row.ten_viet})</span></td>
        ${pcCols.map((c) => {
          const v = row[c];
          const strong = Math.abs(v) >= 0.32 ? 'font-weight:800; color:var(--pam);' : '';
          return `<td style="${strong}">${v >= 0 ? '+' : ''}${v.toFixed(3)}</td>`;
        }).join('')}
        <td><strong>${(row.dong_gop_k * 100).toFixed(1)}%</strong></td>
      </tr>
    `).join('');
    setBanner('success', `✓ Đã cập nhật toàn bộ biểu đồ và bảng trọng số PCA cho d = ${k}.`);
  } catch (_) {}
}

/* ==========================================================================
   MÀN 5: SO SÁNH & KẾT QUẢ (ĐỌC TỪ results/bang/*.csv)
   ========================================================================== */
function getM5Rows(dim) {
  if (!APP.results) return [];
  const raw = APP.results.bang_truoc_sau.filter((r) => Number(r.d) === Number(dim));
  const byK = {};
  raw.forEach((r) => {
    if (r.thuat_toan !== 'pam' && r.thuat_toan !== 'kmeans') return;
    const k = Number(r.kc);
    if (!byK[k]) byK[k] = { kc: k };
    if (r.thuat_toan === 'pam') {
      byK[k].pam_s = r.ari_sach_mean; byK[k].pam_s_sd = r.ari_sach_std;
      byK[k].pam_o = r.ari_ngoai_lai_mean; byK[k].pam_o_sd = r.ari_ngoai_lai_std;
      byK[k].sil_s = r.sil_sach_mean; byK[k].sil_s_sd = r.sil_sach_std;
      byK[k].sil_o = r.sil_ngoai_lai_mean; byK[k].sil_o_sd = r.sil_ngoai_lai_std;
      byK[k].dp = r.delta_ari_mean;
    } else {
      byK[k].km_s = r.ari_sach_mean; byK[k].km_s_sd = r.ari_sach_std;
      byK[k].km_o = r.ari_ngoai_lai_mean; byK[k].km_o_sd = r.ari_ngoai_lai_std;
      byK[k].dk = r.delta_ari_mean;
    }
  });
  return Object.values(byK).sort((a, b) => a.kc - b.kc);
}

function renderScreen5TablesAndCharts() {
  const rows = getM5Rows(APP.m5Dim);
  document.getElementById('m5DimLabel').textContent = APP.m5Dim === 16 ? 'Không gian gốc d = 16' : `Không gian PCA d = ${APP.m5Dim}`;
  drawThreeLinesWithBands(document.getElementById('cM5CurveBand'), rows, false);

  const sorted = [...rows].sort((a, b) => {
    const va = a[APP.m5SortCol] ?? 0, vb = b[APP.m5SortCol] ?? 0;
    return APP.m5SortAsc ? va - vb : vb - va;
  });
  const fmtMS = (m, s) => `${m.toFixed(3)} ± ${s.toFixed(3)}`;
  const fmtD = (d) => `<span class="tag ${d < -0.02 ? 'bad' : 'ok'}">${d >= 0 ? '+' : ''}${d.toFixed(3)}</span>`;

  document.getElementById('m5TableBody').innerHTML = sorted.map((r) => `
    <tr class="${r.kc === 7 ? 'row-hl' : ''}">
      <td><strong>k = ${r.kc}</strong></td>
      <td>${fmtMS(r.pam_s, r.pam_s_sd)}</td>
      <td>${fmtMS(r.km_s, r.km_s_sd)}</td>
      <td>${fmtMS(r.sil_s, r.sil_s_sd)}</td>
      <td>${fmtMS(r.pam_o, r.pam_o_sd)}</td>
      <td>${fmtMS(r.km_o, r.km_o_sd)}</td>
      <td>${fmtD(r.dp)}</td>
      <td>${fmtD(r.dk)}</td>
    </tr>
  `).join('');

  // Bar chart with ± SD error bars
  const b16 = getM5Rows(16).find((r) => r.kc === 7);
  const rawKm = APP.results.bang_truoc_sau.find((r) => r.thuat_toan === 'kmeans_chua_chuan_hoa');
  const rf16 = APP.results.phan_lop_moc_tren.find((r) => r.cau_hinh === 'RF_16D_StandardScaler');
  const mahalSvd = APP.results.mahalanobis_3loi.find((r) => r.phuong_phap === 'Mahalanobis_SVD_pinv');
  if (b16 && rawKm && rf16) {
    drawErrorBarChart(document.getElementById('cM5BarErr'), [
      { label: '1 cụm\n(Sàn)', mean: 0.0, sd: 0, color: '#94A3B8' },
      { label: 'KMeans\nTHÔ', mean: rawKm.ari_sach_mean, sd: rawKm.ari_sach_std, color: '#F97316' },
      { label: 'Mahal.\nSVD', mean: mahalSvd ? mahalSvd.ari_mean : 0.489, sd: mahalSvd ? mahalSvd.ari_std : 0.047, color: '#64748B' },
      { label: 'KMeans\n1% Nhiễu', mean: b16.km_o, sd: b16.km_o_sd, color: '#DC2626' },
      { label: 'KMeans\nSạch', mean: b16.km_s, sd: b16.km_s_sd, color: '#1D4ED8' },
      { label: 'PAM\n1% Nhiễu', mean: b16.pam_o, sd: b16.pam_o_sd, color: '#059669' },
      { label: 'PAM\nSạch', mean: b16.pam_s, sd: b16.pam_s_sd, color: '#0F766E' },
      { label: 'RF 16D\nMốc trên', mean: rf16.test_ari, sd: 0, color: '#6D28D9' },
    ]);
  }
}

async function loadScreen5() {
  setBanner('loading', '⏳ Đang nạp toàn bộ bảng kết quả 10 seeds từ results/bang/...');
  try {
    if (!APP.results) APP.results = await apiFetch('/api/results');
    renderScreen5TablesAndCharts();

    document.getElementById('m5WilcoxonBody').innerHTML = APP.results.kiem_dinh_wilcoxon.map((w) => `
      <tr>
        <td><code>${w.phep_so}</code></td>
        <td>d=${w.d}</td>
        <td>${Number(w.trung_binh_pam).toFixed(4)}</td>
        <td>${Number(w.trung_binh_kmeans).toFixed(4)}</td>
        <td><strong>${Number(w.p_value).toFixed(5)}</strong></td>
        <td>${w.co_y_nghia_005 ? '<span class="tag ok">Có ý nghĩa (p &lt; 0,05)</span>' : '<span class="tag warn">Chưa đủ ý nghĩa</span>'}</td>
      </tr>
    `).join('');

    document.getElementById('m5MahalBody').innerHTML = APP.results.mahalanobis_3loi.map((m) => `
      <tr>
        <td><strong>${m.phuong_phap}</strong></td>
        <td>${m.ari_mean.toFixed(3)} ± ${m.ari_std.toFixed(3)}</td>
        <td>${m.nmi_mean.toFixed(3)} ± ${m.nmi_std.toFixed(3)}</td>
        <td>${m.sil_mean.toFixed(3)} ± ${m.sil_std.toFixed(3)}</td>
      </tr>
    `).join('');
    setBanner('success', '✓ Đã nạp đầy đủ kết quả thực nghiệm từ results/bang/.');
  } catch (_) {}
}

/* ==========================================================================
   MÀN 6 (ĐẶC THÙ DA-14): HAI BẢN ĐỒ ĐẶT CẠNH NHAU — K-MEANS (+) VS PAM (◉)
   Gọi TRỰC TIẾP thuật toán NumPy tự viết ở backend qua POST /api/screen6/cluster
   (tuyệt đối KHÔNG nhân bản thuật toán sang JavaScript — tuân thủ 07b).
   ========================================================================== */
async function runM6Clustering() {
  const m6 = APP.m6;
  if (!m6.beans || !m6.beans.length) return;
  setBanner('loading', `⏳ Đang chạy K-Means++ và PAM (NumPy thật) ở backend cho k=${m6.k}, d=${m6.d}...`);
  try {
    const res = await apiFetch('/api/screen6/cluster', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        k: m6.k,
        d: m6.d,
        chuan_hoa: m6.std,
        co_ngoai_lai: m6.outlier,
        n_sample: m6.beans.length,
      }),
    });

    m6.items = m6.beans.map((b, i) => ({
      x2: b.pc[0],
      y2: b.pc[1],
      isOut: Boolean(res.is_outlier[i]),
    }));
    m6.kmAssign = res.km_assign;
    m6.kmCentroids = res.km_centroids_2d;
    if (!m6.outlier) {
      m6.kmCleanCentroids = res.km_centroids_2d.map((p) => ({ ...p }));
    }
    m6.medAssign = res.med_assign;
    m6.medIndices = res.med_indices;
    m6.ariKm = res.ari_km;
    m6.ariMed = res.ari_med;
    m6.silKm = res.sil_km;
    m6.silMed = res.sil_med;
    if (m6.selectedMedoid >= m6.k) m6.selectedMedoid = 0;

    // Tính độ dịch chuyển lớn nhất của tâm K-Means (+) trên mặt phẳng PC1-PC2 khi tiêm ngoại lai
    let shift = 0;
    if (m6.outlier && m6.kmCleanCentroids.length === m6.k) {
      m6.kmCentroids.forEach((p) => {
        let minD = Infinity;
        m6.kmCleanCentroids.forEach((q) => { minD = Math.min(minD, Math.hypot(p.x - q.x, p.y - q.y)); });
        if (minD > shift) shift = minD;
      });
    }
    m6.shift = shift;

    renderM6All();
    setBanner(
      'success',
      `✓ Backend NumPy hoàn tất (PAM ${res.n_swap_pam} bước SWAP): ARI PAM = ${res.ari_med.toFixed(3)} vs K-Means = ${res.ari_km.toFixed(3)}.`
    );
  } catch (_) {}
}

function scheduleM6Cluster() {
  clearTimeout(APP.m6.debounceTimer);
  APP.m6.debounceTimer = setTimeout(() => { runM6Clustering(); }, 180);
}

function drawM6Scatter(canvas, mode) {
  const m6 = APP.m6;
  if (!canvas || !m6.items) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 50, r: 16, t: 18, b: 42 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  // Khung nhìn cố định theo dữ liệu sạch PC1 [-6, 12], PC2 [-6, 8.5] + zoom/pan đồng bộ
  const xMin0 = -6.2, xMax0 = 12.2, yMin0 = -5.8, yMax0 = 8.6;
  const cx0 = (xMin0 + xMax0) / 2, cy0 = (yMin0 + yMax0) / 2;
  const hw = ((xMax0 - xMin0) / 2) / m6.vp.scale;
  const hh = ((yMax0 - yMin0) / 2) / m6.vp.scale;
  const xMin = cx0 - hw - m6.vp.ox, xMax = cx0 + hw - m6.vp.ox;
  const yMin = cy0 - hh - m6.vp.oy, yMax = cy0 + hh - m6.vp.oy;

  const { sx, sy } = drawAxes(ctx, w, h, pad, 'PC1 — Trục kích thước (thang σ)', 'PC2 — Trục độ thuôn dài (thang σ)',
    [-5, 0, 5, 10], [-4, 0, 4, 8], xMin, xMax, yMin, yMax);

  ctx.save();
  ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();

  const assign = mode === 'kmeans' ? m6.kmAssign : m6.medAssign;
  m6.items.forEach((it, idx) => {
    const bean = m6.beans[idx];
    const isDim = m6.selectedVariety && bean.variety !== m6.selectedVariety;
    const x = sx(it.x2), y = sy(it.y2);
    if (it.isOut) {
      ctx.fillStyle = '#DC2626';
      ctx.beginPath(); ctx.arc(Math.min(w - pad.r - 4, x), y, 3.8, 0, Math.PI * 2); ctx.fill();
      return;
    }
    const col = CLUSTER_PALETTE[assign[idx] % CLUSTER_PALETTE.length];
    ctx.fillStyle = isDim ? '#CBD5E144' : col + '99';
    ctx.beginPath(); ctx.arc(x, y, isDim ? 1.8 : 2.5, 0, Math.PI * 2); ctx.fill();
  });

  if (mode === 'kmeans') {
    m6.kmCentroids.forEach((c, idx) => {
      const x = Math.min(w - pad.r - 10, Math.max(pad.l + 10, sx(c.x)));
      const y = Math.min(h - pad.b - 10, Math.max(pad.t + 10, sy(c.y)));
      ctx.strokeStyle = '#0F172A'; ctx.lineWidth = 4.5;
      ctx.beginPath(); ctx.moveTo(x - 9, y); ctx.lineTo(x + 9, y); ctx.moveTo(x, y - 9); ctx.lineTo(x, y + 9); ctx.stroke();
      ctx.strokeStyle = '#FACC15'; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(x - 8, y); ctx.lineTo(x + 8, y); ctx.moveTo(x, y - 8); ctx.lineTo(x, y + 8); ctx.stroke();
      ctx.fillStyle = '#0F172A'; ctx.font = 'bold 10.5px system-ui, sans-serif';
      ctx.fillText(`C${idx + 1}`, x + 10, y - 6);
    });
  } else {
    m6.medScreenPos = [];
    m6.medIndices.forEach((bIdx, idx) => {
      const it = m6.items[bIdx];
      const x = sx(it.x2), y = sy(it.y2);
      m6.medScreenPos.push({ idx, x, y });
      const sel = idx === m6.selectedMedoid;
      ctx.fillStyle = sel ? '#FACC15' : '#FFFFFF';
      ctx.strokeStyle = sel ? '#DC2626' : '#0F172A';
      ctx.lineWidth = sel ? 3.2 : 2.4;
      ctx.beginPath(); ctx.arc(x, y, sel ? 10 : 8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#0F766E';
      ctx.beginPath(); ctx.arc(x, y, 3.6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#0F172A'; ctx.font = 'bold 10.5px system-ui, sans-serif';
      ctx.fillText(`M${idx + 1}`, x + 11, y - 6);
    });
  }
  ctx.restore();
}

function renderM6All() {
  const m6 = APP.m6;
  document.getElementById('m6KLabel').textContent = `k = ${m6.k}`;
  document.getElementById('m6DLabel').textContent = `d = ${m6.d}`;
  document.getElementById('m6AriKm').textContent = m6.ariKm.toFixed(3);
  document.getElementById('m6AriMed').textContent = m6.ariMed.toFixed(3);
  document.getElementById('m6Shift').textContent = `${m6.shift.toFixed(2)} σ`;
  document.getElementById('m6FootKm').textContent = `ARI = ${m6.ariKm.toFixed(3)}`;
  document.getElementById('m6FootMed').textContent = `ARI = ${m6.ariMed.toFixed(3)} · Bấm điểm ◉`;
  document.getElementById('m6ZoomInfo').textContent = `Zoom: ${m6.vp.scale.toFixed(1)}×`;

  const btnOut = document.getElementById('btnM6Outlier');
  btnOut.textContent = m6.outlier ? '⚡ ĐANG TIÊM 1% NGOẠI LAI (Bấm để tắt)' : '⚡ Tiêm ngoại lai 1%';
  const btnStd = document.getElementById('btnM6Std');
  btnStd.textContent = m6.std ? 'Chuẩn hóa Z-score: ĐANG BẬT' : 'Chuẩn hóa Z-score: ĐÃ TẮT (Cảnh báo Area!)';
  btnStd.className = m6.std ? 'btn primary' : 'btn danger';

  drawM6Scatter(document.getElementById('cM6KMeans'), 'kmeans');
  drawM6Scatter(document.getElementById('cM6KMedoids'), 'kmedoids');

  // Variety pills
  const vp = document.getElementById('m6VarietyPills');
  vp.innerHTML = Object.entries(VARIETY_COLORS).map(([v, col]) => {
    const cls = m6.selectedVariety === v ? 'v-pill active' : (m6.selectedVariety ? 'v-pill dim' : 'v-pill');
    return `<button class="${cls}" data-var="${v}" type="button"><span class="v-dot" style="background:${col};"></span>${v}</button>`;
  }).join('');
  vp.querySelectorAll('.v-pill').forEach((b) => {
    b.onclick = () => {
      m6.selectedVariety = m6.selectedVariety === b.dataset.var ? null : b.dataset.var;
      renderM6All();
    };
  });

  // Medoid inspector
  const mp = document.getElementById('m6MedoidPills');
  mp.innerHTML = m6.medIndices.map((_, i) => `
    <button class="btn ${i === m6.selectedMedoid ? 'primary' : ''}" style="padding:3px 9px; font-size:12px;" data-mi="${i}" type="button">M${i + 1}</button>
  `).join('');
  mp.querySelectorAll('button').forEach((b) => {
    b.onclick = () => { m6.selectedMedoid = Number(b.dataset.mi); renderM6All(); };
  });

  const bean = m6.beans[m6.medIndices[m6.selectedMedoid]];
  if (bean) {
    document.getElementById('m6MedoidBanner').innerHTML = `
      <strong>Hạt Medoid M${m6.selectedMedoid + 1} là hạt đậu CÓ THẬT:</strong>
      <code>#Bean_${String(bean.id).padStart(5, '0')}</code> · Giống thật: <strong>${bean.variety}</strong> · Tọa độ: <code>PC1 = ${bean.pc[0].toFixed(2)}, PC2 = ${bean.pc[1].toFixed(2)}</code>
    `;
    document.getElementById('m6MedoidGrid').innerHTML = Object.entries(bean.features).map(([k, v]) => `
      <div class="feat-item">
        <label>${k}</label>
        <strong>${Number(v).toFixed(v >= 100 ? 1 : 4)}</strong>
      </div>
    `).join('');
  }

  // Đồ thị 3 đường theo k bên dưới Màn 6
  if (APP.results) {
    const dimKey = m6.d <= 2 ? 2 : (m6.d <= 4 ? 4 : 16);
    drawThreeLinesWithBands(document.getElementById('cM6ThreeLines'), getM5Rows(dimKey), m6.outlier);
  }
}

function bindM6CanvasEvents(canvas, clickableMedoid) {
  let dragging = false, lx = 0, ly = 0;
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    APP.m6.vp.scale = Math.min(6.0, Math.max(0.7, APP.m6.vp.scale * factor));
    renderM6All();
  }, { passive: false });
  canvas.addEventListener('mousedown', (e) => { dragging = true; lx = e.clientX; ly = e.clientY; });
  window.addEventListener('mouseup', () => { dragging = false; });
  canvas.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    const dx = (e.clientX - lx) / (canvas.clientWidth * 0.06 * APP.m6.vp.scale);
    const dy = (e.clientY - ly) / (canvas.clientHeight * 0.06 * APP.m6.vp.scale);
    APP.m6.vp.ox += dx; APP.m6.vp.oy -= dy;
    lx = e.clientX; ly = e.clientY;
    renderM6All();
  });
  if (clickableMedoid) {
    canvas.addEventListener('click', (e) => {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left, y = e.clientY - rect.top;
      let best = -1, bd = 20;
      APP.m6.medScreenPos.forEach((p) => {
        const d = Math.hypot(p.x - x, p.y - y);
        if (d < bd) { bd = d; best = p.idx; }
      });
      if (best >= 0) { APP.m6.selectedMedoid = best; renderM6All(); }
    });
  }
}

async function loadScreen6() {
  if (!APP.m6.loaded) {
    setBanner('loading', '⏳ Đang nạp 2.400 hạt đậu mẫu phân tầng (từ tập Train) cho Màn hình 6...');
    try {
      const [d6, res] = await Promise.all([
        apiFetch('/api/screen6_data?n_sample=2400'),
        APP.results ? Promise.resolve(APP.results) : apiFetch('/api/results'),
      ]);
      APP.results = res;
      APP.m6.beans = d6.beans;
      APP.m6.loaded = true;
      await runM6Clustering();
    } catch (_) {}
  } else {
    renderM6All();
  }
}

/* ---------- KHỞI TẠO SỰ KIỆN ---------- */
window.addEventListener('DOMContentLoaded', async () => {
  document.querySelectorAll('.nav-btn').forEach((b) => {
    b.onclick = () => switchScreen(b.dataset.screen);
  });
  document.getElementById('btnRetryHealth').onclick = async () => {
    setBanner('loading', '⏳ Đang thử kết nối lại máy chủ...');
    if (await checkHealth()) {
      setBanner('success', '✓ Đã khôi phục kết nối máy chủ FastAPI!');
      await switchScreen(APP.activeScreen);
    }
  };
  document.getElementById('btnReloadSamples').onclick = loadScreen1Samples;

  // Màn 2: chỉ gửi features tự nhập khi người dùng thực sự đã chỉnh sửa ô số đo
  document.getElementById('btnM2LoadTest').onclick = () => runScreen2Predict(true);
  document.getElementById('btnM2Random').onclick = () => {
    document.getElementById('m2SampleIdx').value = Math.floor(Math.random() * 2723);
    runScreen2Predict(true);
  };
  document.getElementById('btnM2Predict').onclick = () => runScreen2Predict(!APP.m2Edited);

  // Màn 3
  document.getElementById('btnM3Start').onclick = startBackgroundTrain;
  document.getElementById('btnM3Stop').onclick = async () => {
    await apiFetch('/api/train/stop', { method: 'POST' });
  };

  // Màn 4
  document.getElementById('m4SliderK').addEventListener('input', () => loadScreen4());

  // Màn 5
  document.querySelectorAll('.m5-dim-btn').forEach((b) => {
    b.onclick = () => {
      APP.m5Dim = Number(b.dataset.dim);
      document.querySelectorAll('.m5-dim-btn').forEach((x) => x.classList.toggle('active-tab', x === b));
      renderScreen5TablesAndCharts();
    };
  });
  document.querySelectorAll('th.sortable').forEach((th) => {
    th.onclick = () => {
      const col = th.dataset.sort;
      if (APP.m5SortCol === col) APP.m5SortAsc = !APP.m5SortAsc;
      else { APP.m5SortCol = col; APP.m5SortAsc = false; }
      renderScreen5TablesAndCharts();
    };
  });

  // Màn 6: gọi backend thật qua POST /api/screen6/cluster (debounce nhẹ khi kéo slider)
  document.getElementById('m6SliderK').addEventListener('input', (e) => {
    APP.m6.k = Number(e.target.value);
    document.getElementById('m6KLabel').textContent = `k = ${APP.m6.k}`;
    scheduleM6Cluster();
  });
  document.getElementById('m6SliderD').addEventListener('input', (e) => {
    APP.m6.d = Number(e.target.value);
    document.getElementById('m6DLabel').textContent = `d = ${APP.m6.d}`;
    scheduleM6Cluster();
  });
  document.getElementById('btnM6Outlier').onclick = () => { APP.m6.outlier = !APP.m6.outlier; runM6Clustering(); };
  document.getElementById('btnM6Std').onclick = () => { APP.m6.std = !APP.m6.std; runM6Clustering(); };
  document.getElementById('btnM6Reset').onclick = () => {
    APP.m6.k = 7; APP.m6.d = 16; APP.m6.std = true; APP.m6.outlier = false; APP.m6.selectedVariety = null;
    APP.m6.vp = { scale: 1.0, ox: 0, oy: 0 };
    document.getElementById('m6SliderK').value = 7;
    document.getElementById('m6SliderD').value = 16;
    runM6Clustering();
  };
  bindM6CanvasEvents(document.getElementById('cM6KMeans'), false);
  bindM6CanvasEvents(document.getElementById('cM6KMedoids'), true);

  window.addEventListener('resize', () => {
    if (APP.activeScreen === 1 && APP.thongKe) drawClassBarChart(document.getElementById('cM1ClassDist'), APP.thongKe.phan_bo_lop);
    if (APP.activeScreen === 4) redrawScreen4Charts();
    if (APP.activeScreen === 5 && APP.results) renderScreen5TablesAndCharts();
    if (APP.activeScreen === 6 && APP.m6.loaded) renderM6All();
  });

  // Kiểm tra sức khỏe ban đầu và nạp Màn 1
  if (await checkHealth()) await loadScreen1();
});
