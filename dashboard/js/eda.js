(async function () {
  if (window.CPGuard && window.CPGuard.checkProtocolOrWarn()) return;

  if (typeof Chart === 'undefined') {
    console.error('Customer Pulse: Chart.js did not load — js/vendor/chart.umd.js is missing or failed to execute.');
    if (window.CPGuard) window.CPGuard.reportFetchFailure('Chart.js library failed to load (js/vendor/chart.umd.js). Confirm that file exists and was deployed alongside eda.html.');
    return;
  }

  const PALETTE = {
    pulse: '#2F6F5E', pulseSoft: 'rgba(47,111,94,0.14)',
    amber: '#B8842E', amberSoft: 'rgba(184,132,46,0.16)',
    alert: '#A8412E', alertSoft: 'rgba(168,65,46,0.14)',
    ink: '#16241F', muted: '#7B8B82', line: '#D3DBD2',
    series: ['#2F6F5E', '#B8842E', '#4C6B8A', '#A8412E', '#7A6A9B', '#5E8B7E'],
  };
  Chart.defaults.font.family = "'Inter', sans-serif";
  Chart.defaults.color = PALETTE.muted;
  Chart.defaults.borderColor = PALETTE.line;

  const $ = (id) => document.getElementById(id);
  const fetchJSON = (f) => fetch(`data/${f}`).then(r => {
    if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
    return r.json();
  });

  let weekly, segTrend, stateSnap, catMix, chanMix, supportSummary,
      campSummary, cvMetrics, featImportance, riskRoster, segSummary;
  try {
    [weekly, segTrend, stateSnap, catMix, chanMix, supportSummary,
     campSummary, cvMetrics, featImportance, riskRoster, segSummary] = await Promise.all([
      fetchJSON('weekly_trend.json'), fetchJSON('segment_trend.json'), fetchJSON('state_snapshot.json'),
      fetchJSON('category_mix.json'), fetchJSON('channel_mix.json'), fetchJSON('support_summary.json'),
      fetchJSON('campaign_summary.json'), fetchJSON('cv_metrics.json'), fetchJSON('feature_importance.json'),
      fetchJSON('risk_roster.json'), fetchJSON('segment_summary.json'),
    ]);
  } catch (err) {
    console.error('Customer Pulse: failed to load dashboard data', err);
    if (window.CPGuard) window.CPGuard.reportFetchFailure(err);
    return;
  }

  const segments = segSummary.map(s => s.segment);
  const filterEl = $('segment-filter');
  segments.forEach(seg => {
    const btn = document.createElement('button');
    btn.className = 'seg-pill';
    btn.dataset.seg = seg;
    btn.textContent = seg;
    filterEl.appendChild(btn);
  });

  let charts = {};
  function destroy(id) { if (charts[id]) { charts[id].destroy(); delete charts[id]; } }

  function lineChart(id, labels, datasets, opts = {}) {
    destroy(id);
    charts[id] = new Chart($(id), {
      type: 'line',
      data: { labels, datasets },
      options: Object.assign({
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: datasets.length > 1, labels: { boxWidth: 10, font: { size: 11 } } } },
        scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { beginAtZero: true } },
        elements: { point: { radius: 0 }, line: { tension: 0.25 } },
      }, opts),
    });
    $(id).closest('.chart-card')?.classList.add('js-loaded');
  }

  function barChart(id, labels, datasets, opts = {}) {
    destroy(id);
    charts[id] = new Chart($(id), {
      type: 'bar',
      data: { labels, datasets },
      options: Object.assign({
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: datasets.length > 1 } },
      }, opts),
    });
    $(id).closest('.chart-card')?.classList.add('js-loaded');
  }

  const weekSeqToDate = Object.fromEntries(weekly.map(w => [w.week_seq, w.week_start]));

  function getSeries(seg) {
    if (seg === 'All') {
      return {
        weeks: weekly.map(w => w.week_start),
        orders: weekly.map(w => w.orders),
        revenue: weekly.map(w => w.revenue),
        drift: weekly.map(w => w.avg_drift_score),
      };
    }
    const rows = segTrend.filter(r => r.segment === seg).sort((a, b) => a.week_seq - b.week_seq);
    return {
      weeks: rows.map(r => weekSeqToDate[r.week_seq] ?? r.week_seq),
      orders: rows.map(r => r.orders),
      revenue: rows.map(r => r.revenue),
      drift: rows.map(r => r.avg_drift_score),
    };
  }

  function renderPerformanceAndDrift(seg) {
    const s = getSeries(seg);
    lineChart('chart-orders', s.weeks, [{
      label: 'Weekly orders', data: s.orders, borderColor: PALETTE.pulse,
      backgroundColor: PALETTE.pulseSoft, fill: true,
    }], { plugins: { title: { display: true, text: `Weekly order volume ${seg !== 'All' ? '· ' + seg : ''}`, align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } }, legend: { display: false } } });

    lineChart('chart-revenue', s.weeks, [{
      label: 'Weekly revenue', data: s.revenue, borderColor: PALETTE.amber,
      backgroundColor: PALETTE.amberSoft, fill: true,
    }], { plugins: { title: { display: true, text: `Weekly revenue (₹) ${seg !== 'All' ? '· ' + seg : ''}`, align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } }, legend: { display: false } } });

    lineChart('chart-drift', s.weeks, [{
      label: 'Avg. drift score', data: s.drift, borderColor: PALETTE.alert,
      backgroundColor: PALETTE.alertSoft, fill: true,
    }], { plugins: { title: { display: true, text: `Composite drift score (0-100) ${seg !== 'All' ? '· ' + seg : ''}`, align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } }, legend: { display: false } } });
  }

  function renderDriftBySegment(activeSeg) {
    const labels = segSummary.map(s => s.segment);
    barChart('chart-driftseg', labels, [{
      label: 'Avg drift score', data: segSummary.map(s => s.avg_drift),
      backgroundColor: labels.map(l => l === activeSeg ? PALETTE.alert : PALETTE.pulse),
    }], { plugins: { title: { display: true, text: 'Average drift score by segment', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } }, legend: { display: false } } });
  }

  function renderRoster(seg) {
    const rows = (seg === 'All' ? riskRoster : riskRoster.filter(r => r.segment === seg)).slice(0, 50);
    const tbody = document.querySelector('#roster-table tbody');
    tbody.innerHTML = rows.map(r => `
      <tr>
        <td class="mono-cell">${r.customer_id}</td>
        <td>${r.segment}</td>
        <td>${r.state}</td>
        <td><span class="pill ${r.risk_score >= 0.7 ? 'pill-risk' : r.risk_score >= 0.4 ? 'pill-watch' : 'pill-ok'}">${(r.risk_score * 100).toFixed(1)}%</span></td>
        <td>${r.drift_score.toFixed(1)}</td>
        <td>${r.weeks_since_last_order}</td>
      </tr>
    `).join('');
  }

  // ---- static (non-segment-filtered) charts, rendered once ----
  function renderStatic() {
    barChart('chart-category', catMix.map(c => c.category_name), [{
      label: 'Revenue', data: catMix.map(c => c.revenue), backgroundColor: PALETTE.pulse,
    }], {
      indexAxis: 'y',
      plugins: { legend: { display: false }, title: { display: true, text: 'Revenue by category', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } },
    });

    const yws = [...new Set(chanMix.map(c => c.yw))].sort();
    const chNames = [...new Set(chanMix.map(c => c.channel_name))];
    const chanDatasets = chNames.map((name, i) => ({
      label: name,
      data: yws.map(yw => (chanMix.find(c => c.yw === yw && c.channel_name === name) || {}).orders || 0),
      borderColor: PALETTE.series[i % PALETTE.series.length],
      backgroundColor: PALETTE.series[i % PALETTE.series.length] + '33',
      fill: true,
    }));
    lineChart('chart-channel', yws, chanDatasets, {
      scales: { x: { stacked: true, ticks: { maxTicksLimit: 8 } }, y: { stacked: true } },
      plugins: { title: { display: true, text: 'Orders by channel over time', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } },
    });

    const topStates = [...stateSnap].sort((a, b) => b.avg_risk - a.avg_risk).slice(0, 12);
    barChart('chart-state', topStates.map(s => s.state), [{
      label: 'Avg. risk score', data: topStates.map(s => s.avg_risk), backgroundColor: PALETTE.alert,
    }], {
      indexAxis: 'y',
      plugins: { legend: { display: false }, title: { display: true, text: 'Top 12 states by average predicted risk', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } },
    });

    barChart('chart-support', supportSummary.map(s => s.issue_type), [{
      label: 'Ticket count', data: supportSummary.map(s => s.tickets), backgroundColor: PALETTE.amber,
    }], {
      indexAxis: 'y',
      plugins: { legend: { display: false }, title: { display: true, text: 'Support tickets by issue type', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } },
    });

    const camChannels = [...new Set(campSummary.map(c => c.channel))];
    const camOutcomes = [...new Set(campSummary.map(c => c.outcome))];
    const camDatasets = camOutcomes.map((o, i) => ({
      label: o,
      data: camChannels.map(ch => (campSummary.find(c => c.channel === ch && c.outcome === o) || {}).count || 0),
      backgroundColor: PALETTE.series[i % PALETTE.series.length],
    }));
    barChart('chart-campaign', camChannels, camDatasets, {
      scales: { x: { stacked: true }, y: { stacked: true } },
      plugins: { title: { display: true, text: 'Campaign outcomes by channel', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } },
    });

    barChart('chart-cv', cvMetrics.map(c => `Fold ${c.fold}`), [
      { label: 'AUC', data: cvMetrics.map(c => c.auc), backgroundColor: PALETTE.pulse },
      { label: 'Avg. precision', data: cvMetrics.map(c => c.avg_precision), backgroundColor: PALETTE.amber },
    ], { plugins: { title: { display: true, text: 'Cross-validation metrics per expanding-window fold', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } } });

    const topFeat = featImportance.slice(0, 10);
    barChart('chart-importance', topFeat.map(f => f.feature), [{
      label: 'Importance', data: topFeat.map(f => f.importance), backgroundColor: PALETTE.pulse,
    }], {
      indexAxis: 'y',
      plugins: { legend: { display: false }, title: { display: true, text: 'Top 10 model features (gain)', align: 'start', color: PALETTE.ink, font: { size: 13, weight: '600' } } },
    });
  }

  function setActiveSegment(seg) {
    document.querySelectorAll('.seg-pill').forEach(b => b.classList.toggle('active', b.dataset.seg === seg));
    renderPerformanceAndDrift(seg);
    renderDriftBySegment(seg === 'All' ? null : seg);
    renderRoster(seg);
  }

  filterEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-pill');
    if (!btn) return;
    setActiveSegment(btn.dataset.seg);
  });

  renderStatic();
  setActiveSegment('All');
})();
