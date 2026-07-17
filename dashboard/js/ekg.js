/* Renders a continuously scrolling pulse waveform inside #ekg (an <svg>),
   with an occasional irregular beat to represent early drift detection.
   Pure SVG path animation, no dependencies. */
(function () {
  const svg = document.getElementById('ekg');
  if (!svg) return;

  const NS = 'http://www.w3.org/2000/svg';
  const path = document.createElementNS(NS, 'path');
  path.setAttribute('id', 'ekg-line');
  svg.appendChild(path);

  const label = document.createElementNS(NS, 'text');
  label.setAttribute('x', '999');
  label.setAttribute('y', '20');
  label.setAttribute('font-family', "'IBM Plex Mono', monospace");
  label.setAttribute('font-size', '10');
  label.setAttribute('fill', '#A8412E');
  label.setAttribute('opacity', '0');
  label.textContent = 'EARLY DRIFT DETECTED';
  svg.appendChild(label);

  const W = 640, H = 160, MID = H / 2;
  const SPEED = 2.4;         // px per frame
  const BEAT_SPACING = 130;  // px between heartbeat spikes
  let anomalyCounter = 0;
  let sincePeak = 0;
  let points = [];
  for (let x = -20; x <= W + 20; x += SPEED) points.push({ x, y: MID });

  function sample(localX, isAnomalyBeat) {
    // localX: distance since last beat trigger
    const spacing = isAnomalyBeat ? BEAT_SPACING * 1.6 : BEAT_SPACING;
    const t = ((localX % spacing) + spacing) % spacing;
    let y = MID + Math.sin(localX * 0.04) * 2.5; // gentle baseline wander

    // QRS-like spike near t == spacing*0.5
    const center = spacing * 0.5;
    const d = t - center;
    if (Math.abs(d) < 10) {
      const amp = isAnomalyBeat ? 28 : 46;
      y -= Math.exp(-(d * d) / 10) * amp;
      if (Math.abs(d) < 3) y += Math.exp(-(d * d) / 2) * (amp * 0.55);
    }
    return y;
  }

  let globalX = 0;
  let anomalyActive = false;
  let anomalyStart = 0;

  function tick() {
    globalX += SPEED;
    sincePeak += SPEED;

    // trigger an anomaly beat roughly every ~9-14 seconds
    if (!anomalyActive && sincePeak > BEAT_SPACING * (7 + Math.random() * 3)) {
      anomalyActive = true;
      anomalyStart = globalX;
      sincePeak = 0;
    }
    if (anomalyActive && globalX - anomalyStart > BEAT_SPACING * 1.8) {
      anomalyActive = false;
    }

    points.push({ x: W + 20, y: sample(globalX, anomalyActive) });
    for (const p of points) p.x -= SPEED;
    while (points.length && points[0].x < -20) points.shift();

    const d = points.map((p, i) => (i === 0 ? 'M' : 'L') + p.x.toFixed(1) + ',' + p.y.toFixed(1)).join(' ');
    path.setAttribute('d', d);
    path.classList.toggle('alert-beat', anomalyActive);

    if (anomalyActive) {
      const age = globalX - anomalyStart;
      label.setAttribute('x', String(W - 200));
      label.setAttribute('opacity', age < BEAT_SPACING ? '1' : '0');
    } else {
      label.setAttribute('opacity', '0');
    }

    const pill = document.getElementById('hero-pill');
    if (pill) {
      if (anomalyActive) {
        pill.textContent = 'DRIFT DETECTED';
        pill.className = 'pill pill-risk';
      } else {
        pill.textContent = 'STABLE';
        pill.className = 'pill pill-ok';
      }
    }

    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
