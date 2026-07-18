// Customer Pulse — Ops Console
// Retrieval layer reads the same exported JSON the EDA dashboard uses, builds
// a grounded context for whatever the person asked about, then hands that
// context + question to a small model running fully in the browser
// (Transformers.js — no API key, no server round trip) to phrase the answer.
// If the in-browser model can't load (no WebGPU/WASM, offline, etc.) the
// console still answers directly from the retrieved data via templates.

const FRIENDLY_FEATURE = {
  n_orders_r4: 'Recent order rate', n_orders_r8: '8-week order rate', n_orders_r12: '12-week order rate',
  net_spend_r4: 'Recent spend level', net_spend_r8: '8-week spend level', net_spend_r12: '12-week spend level',
  basket_size_r4: 'Recent basket size', basket_size_r8: '8-week basket size',
  promo_share_r4: 'Recent discount dependency', promo_share_r8: '8-week discount dependency',
  n_sessions_r4: 'Recent engagement level', n_sessions_r8: '8-week engagement level',
  avg_session_duration_r4: 'Recent session depth', avg_session_duration_r8: '8-week session depth',
  n_touches_r4: 'Recent marketing exposure', response_rate_r4: 'Recent campaign response rate',
  n_orders_drift_ratio: 'Order frequency decline', net_spend_drift_ratio: 'Spend decline',
  basket_size_drift_ratio: 'Basket size contraction', promo_share_drift_ratio: 'Rising discount dependency',
  n_sessions_drift_ratio: 'App/site engagement drop', avg_session_duration_drift_ratio: 'Session depth decline',
  weeks_since_last_order: 'Weeks since last purchase', weeks_since_last_session: 'Weeks since last visit',
  csat_r8: 'Support satisfaction', support_tickets_r8: 'Support ticket volume',
  tenure_weeks: 'Customer tenure', cpi_index: 'Inflation (CPI, macro)', trend_index: 'Category demand trend (macro)',
  online_share: 'Online channel share',
};
function friendly(feat) { return FRIENDLY_FEATURE[feat] || feat; }

const DATA = {};
let generator = null;
let modelReady = false;

const els = {
  log: document.getElementById('chat-log'),
  form: document.getElementById('chat-form'),
  input: document.getElementById('chat-input'),
  status: document.getElementById('model-status'),
  statusText: document.getElementById('model-status-text'),
  rosterMini: document.getElementById('roster-mini'),
  suggestions: document.getElementById('suggestions'),
};

async function loadData() {
  const files = [
    'hero_stats', 'weekly_trend', 'segment_summary', 'state_snapshot',
    'feature_importance', 'cv_metrics', 'customer_explanations', 'risk_roster',
    'category_mix', 'support_summary',
  ];
  const results = await Promise.all(files.map(f => fetch(`data/${f}.json`).then(r => r.json())));
  files.forEach((f, i) => (DATA[f] = results[i]));
}

function renderRosterMini() {
  const top = DATA.risk_roster.slice(0, 8);
  els.rosterMini.innerHTML = top.map(r => `
    <div class="roster-mini-row" data-cust="${r.customer_id}">
      <span class="rid">${r.customer_id}</span>
      <span class="rrisk">${(r.risk_score * 100).toFixed(0)}%</span>
    </div>
  `).join('');
  els.rosterMini.querySelectorAll('.roster-mini-row').forEach(row => {
    row.addEventListener('click', () => {
      els.input.value = `Why is ${row.dataset.cust} at risk?`;
      els.form.requestSubmit();
    });
  });
}

function renderSuggestions() {
  const sample = DATA.risk_roster[0];
  const seg = DATA.segment_summary[0].segment;
  const state = DATA.state_snapshot[0].state;
  const prompts = [
    `Why is ${sample.customer_id} at risk?`,
    `How is the ${seg} segment doing?`,
    `What's driving risk in ${state}?`,
    'What does the risk model rely on most?',
    'How accurate is the risk model?',
    'Give me the top 5 highest-risk customers.',
  ];
  els.suggestions.innerHTML = prompts.map(p => `<button type="button" class="suggestion-chip">${p}</button>`).join('');
  els.suggestions.querySelectorAll('.suggestion-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      els.input.value = btn.textContent;
      els.form.requestSubmit();
    });
  });
}

// ---------------------------------------------------------------- retrieval --
function findCustomer(id) {
  return DATA.customer_explanations.find(c => c.customer_id.toUpperCase() === id.toUpperCase())
      || DATA.risk_roster.find(c => c.customer_id.toUpperCase() === id.toUpperCase());
}

function findSegment(text) {
  return DATA.segment_summary.find(s => text.toLowerCase().includes(s.segment.toLowerCase()));
}

function findState(text) {
  return DATA.state_snapshot.find(s => text.toLowerCase().includes(s.state.toLowerCase()));
}

function retrieve(question) {
  const q = question.trim();
  const idMatch = q.match(/CUST[0-9A-Z]+/i);

  if (idMatch) {
    const cust = findCustomer(idMatch[0]);
    if (!cust) {
      return { kind: 'not_found', context: `No customer record found for ${idMatch[0]} in the current scored roster (it may not be in the active, scored customer set).` };
    }
    return { kind: 'customer', data: cust };
  }

  if (/top\s*\d*\s*(risk|risky|at.risk)/i.test(q) || /highest.risk/i.test(q)) {
    const n = Math.min(10, parseInt((q.match(/\d+/) || [5])[0], 10) || 5);
    return { kind: 'top_risk', data: DATA.risk_roster.slice(0, n) };
  }

  if (/model|auc|accura|feature|driver|shap/i.test(q)) {
    return { kind: 'model', data: { cv: DATA.cv_metrics, importance: DATA.feature_importance.slice(0, 8) } };
  }

  const seg = findSegment(q);
  if (seg) return { kind: 'segment', data: seg };

  const state = findState(q);
  if (state) return { kind: 'state', data: state };

  if (/support|ticket|csat/i.test(q)) {
    return { kind: 'support', data: DATA.support_summary };
  }

  if (/categor|product|revenue/i.test(q)) {
    return { kind: 'category', data: DATA.category_mix.slice(0, 6) };
  }

  return { kind: 'overview', data: DATA.hero_stats };
}

function driverLines(drivers) {
  return drivers.map(d => `<span class="driver-line">• ${d.feature} — ${d.direction} (value ${d.value})</span>`).join('');
}

function templateAnswer(retrieved) {
  switch (retrieved.kind) {
    case 'not_found':
      return `<p>${retrieved.context}</p>`;
    case 'customer': {
      const c = retrieved.data;
      const drivers = c.top_drivers ? driverLines(c.top_drivers) : '';
      return `<p><strong>${c.customer_id}</strong> (${c.segment} segment, ${c.state}) has a predicted 6-week inactivity risk of
        <strong>${(c.risk_score * 100).toFixed(1)}%</strong> and a drift score of <strong>${c.drift_score.toFixed(1)}/100</strong>.
        Last order was ${c.weeks_since_last_order} week(s) ago.</p>
        ${drivers ? `<p>Top drivers behind this score:</p>${drivers}` : ''}`;
    }
    case 'top_risk': {
      const rows = retrieved.data.map(c => `<span class="driver-line">${c.customer_id} — ${(c.risk_score * 100).toFixed(1)}% risk, ${c.segment}, ${c.state}</span>`).join('');
      return `<p>Highest-risk customers right now:</p>${rows}`;
    }
    case 'model': {
      const avgAuc = (retrieved.data.cv.reduce((a, b) => a + b.auc, 0) / retrieved.data.cv.length).toFixed(3);
      const feats = retrieved.data.importance.map(f => `<span class="driver-line">${friendly(f.feature)} — ${f.importance.toFixed(3)}</span>`).join('');
      return `<p>The risk model averages <strong>AUC ${avgAuc}</strong> across ${retrieved.data.cv.length} expanding-window
        time-series folds. It leans most heavily on:</p>${feats}`;
    }
    case 'segment': {
      const s = retrieved.data;
      return `<p>The <strong>${s.segment}</strong> segment has ${s.customers} customers with an average risk score of
        <strong>${(s.avg_risk * 100).toFixed(1)}%</strong> and average drift score of ${s.avg_drift.toFixed(1)}.
        ${s.at_risk} of them are currently flagged at ≥50% risk.</p>`;
    }
    case 'state': {
      const s = retrieved.data;
      return `<p><strong>${s.state}</strong> has ${s.customers} scored customers, averaging <strong>${(s.avg_risk * 100).toFixed(1)}%</strong>
        predicted risk (drift score ${s.avg_drift.toFixed(1)}), with ${s.high_risk} customers at ≥50% risk.</p>`;
    }
    case 'support': {
      const rows = retrieved.data.map(s => `<span class="driver-line">${s.issue_type} — ${s.tickets} tickets, avg CSAT ${s.avg_csat}</span>`).join('');
      return `<p>Support ticket breakdown by issue type:</p>${rows}`;
    }
    case 'category': {
      const rows = retrieved.data.map(c => `<span class="driver-line">${c.category_name} — ₹${Number(c.revenue).toLocaleString('en-US')}</span>`).join('');
      return `<p>Top categories by revenue:</p>${rows}`;
    }
    default: {
      const h = retrieved.data;
      return `<p>Cohort snapshot: <strong>${h.n_customers.toLocaleString()}</strong> customers monitored,
        <strong>${h.at_risk_customers.toLocaleString()}</strong> currently flagged at ≥50% risk,
        model AUC <strong>${h.avg_model_auc}</strong> over ${h.weeks_modeled} weeks
        (${h.horizon_start} → ${h.horizon_end}).</p>`;
    }
  }
}

function contextToPrompt(question, retrieved) {
  // Flatten the retrieved JSON into a compact text block the small model can
  // read as ground truth, instructed to answer only from it.
  const contextText = JSON.stringify(retrieved.data ?? retrieved.context).slice(0, 1200);
  return [
    { role: 'system', content: 'You are the Customer Pulse ops console. Answer briefly (2-4 sentences) and ONLY using the JSON context provided. Never invent numbers. If the context lacks the answer, say so plainly.' },
    { role: 'user', content: `Context JSON: ${contextText}\n\nQuestion: ${question}` },
  ];
}

// ------------------------------------------------------------------- chat --
function appendMessage(role, html, { thinking = false } = {}) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role === 'user' ? 'msg-user' : 'msg-system'}`;
  wrap.innerHTML = `
    <div class="msg-avatar ${role === 'user' ? 'user' : 'sys'}">${role === 'user' ? 'You' : 'CP'}</div>
    <div class="msg-bubble${thinking ? ' thinking' : ''}">${html}</div>
  `;
  els.log.appendChild(wrap);
  els.log.scrollTop = els.log.scrollHeight;
  return wrap.querySelector('.msg-bubble');
}

async function handleQuestion(question) {
  appendMessage('user', `<p>${question}</p>`);
  const bubble = appendMessage('system', 'Reading the risk data…', { thinking: true });

  const retrieved = retrieve(question);
  const fallback = templateAnswer(retrieved);

  if (!modelReady || !generator) {
    bubble.classList.remove('thinking');
    bubble.innerHTML = fallback;
    return;
  }

  try {
    const messages = contextToPrompt(question, retrieved);
    const output = await generator(messages, { max_new_tokens: 180, temperature: 0.3, do_sample: false });
    const text = Array.isArray(output) ? output[0]?.generated_text : output?.generated_text;
    const last = Array.isArray(text) ? text[text.length - 1]?.content : text;
    bubble.classList.remove('thinking');
    bubble.innerHTML = last ? `<p>${last}</p>` : fallback;
  } catch (err) {
    console.warn('Local model generation failed, falling back to template answer', err);
    bubble.classList.remove('thinking');
    bubble.innerHTML = fallback;
  }
}

els.form.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = els.input.value.trim();
  if (!q) return;
  els.input.value = '';
  handleQuestion(q);
});

// --------------------------------------------------------------- model init --
async function initModel() {
  try {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.2.4/dist/transformers.min.js');
    els.statusText.textContent = 'Downloading model (first run only)…';
    generator = await pipeline('text-generation', 'onnx-community/Qwen2.5-0.5B-Instruct', {
      dtype: 'q4',
      progress_callback: (p) => {
        if (p.status === 'progress' && p.file) {
          els.statusText.textContent = `Downloading ${p.file.split('/').pop()} — ${Math.round(p.progress || 0)}%`;
        }
      },
    });
    modelReady = true;
    els.status.classList.add('ready');
    els.statusText.textContent = 'In-browser model ready (Qwen2.5-0.5B)';
  } catch (err) {
    console.warn('Local model unavailable, console will answer from retrieved data directly.', err);
    els.status.classList.add('error');
    els.statusText.textContent = 'Model unavailable — answering directly from data';
  }
}

(async function init() {
  if (window.CPGuard && window.CPGuard.checkProtocolOrWarn()) return;
  try {
    await loadData();
  } catch (err) {
    console.error('Customer Pulse: failed to load console data', err);
    if (window.CPGuard) window.CPGuard.reportFetchFailure(err);
    return;
  }
  renderRosterMini();
  renderSuggestions();
  initModel(); // don't block the UI on model download
})();
