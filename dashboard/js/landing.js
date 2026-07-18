(async function () {
  if (window.CPGuard && window.CPGuard.checkProtocolOrWarn()) return;

  function fmt(n) { return Number(n).toLocaleString('en-US'); }
  function pct(n) { return (Number(n) * 100).toFixed(1) + '%'; }

  function sparkline(values, w = 200, h = 28, color = 'var(--pulse)') {
    if (!values.length) return '';
    const min = Math.min(...values), max = Math.max(...values);
    const span = (max - min) || 1;
    const step = w / (values.length - 1);
    const pts = values.map((v, i) => `${(i * step).toFixed(1)},${(h - ((v - min) / span) * h).toFixed(1)}`).join(' ');
    return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;
  }

  try {
    const [hero, weekly, segSummary] = await Promise.all([
      fetch('data/hero_stats.json').then(r => r.json()),
      fetch('data/weekly_trend.json').then(r => r.json()),
      fetch('data/segment_summary.json').then(r => r.json()),
    ]);

    document.getElementById('stat-customers').textContent = fmt(hero.n_customers);
    document.getElementById('stat-atrisk').textContent = fmt(hero.at_risk_customers);
    document.getElementById('stat-auc').textContent = hero.avg_model_auc;

    const driftSeries = weekly.map(w => w.avg_drift_score).filter(v => v != null);
    const revenueSeries = weekly.map(w => w.revenue).filter(v => v != null);
    const orderSeries = weekly.map(w => w.orders).filter(v => v != null);

    const churnRate = hero.n_churned / hero.n_customers;
    const atRiskRate = hero.at_risk_customers / hero.n_active;

    const cards = [
      {
        label: 'Customers monitored', value: fmt(hero.n_customers),
        sub: `${fmt(hero.n_active)} active`, spark: sparkline(orderSeries.slice(-26)),
      },
      {
        label: 'Realized churn', value: pct(churnRate),
        sub: `${fmt(hero.n_churned)} customers`, spark: null,
      },
      {
        label: 'Flagged this week', value: pct(atRiskRate),
        sub: `${fmt(hero.at_risk_customers)} of ${fmt(hero.n_active)} active`, spark: sparkline(driftSeries.slice(-26), 200, 28, 'var(--amber)'),
      },
      {
        label: 'Risk model AUC', value: hero.avg_model_auc,
        sub: `${hero.weeks_modeled} weeks · expanding CV`, spark: null,
      },
    ];

    const grid = document.getElementById('vitals-grid');
    grid.innerHTML = cards.map(c => `
      <div class="card vital">
        <span class="label">${c.label}</span>
        <span class="value">${c.value}</span>
        <span class="delta">${c.sub}</span>
        ${c.spark || ''}
      </div>
    `).join('');
  } catch (e) {
    console.error('Failed to load Customer Pulse data', e);
    if (window.CPGuard) window.CPGuard.reportFetchFailure(e);
  }
})();
