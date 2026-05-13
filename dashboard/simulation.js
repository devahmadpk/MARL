const API = 'http://localhost:5000';
const canvas = document.getElementById('map-canvas');
const ctx = canvas.getContext('2d');
const WORLD = 600;

// Frontend runtime for the tactical map: polling, command dispatch, and canvas rendering.

let state = {};
let selectedDrone = null;

async function fetchState() {
  try {
    const r = await fetch(`${API}/state`);
    state = await r.json();
    render();
  } catch(e) {}
}

async function cmd(command, params={}) {
  await fetch(`${API}/command`, {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({cmd: command, ...params})
  });
}

function setMode(mode) {
  cmd('set_mode', {mode});
  document.getElementById('mode-badge').textContent = mode.toUpperCase();
  document.querySelectorAll('.map-controls button').forEach(b => {
    b.classList.toggle('active', b.textContent.toLowerCase().startsWith(mode.slice(0,4)));
  });
}

function sendMsg() {
  const inp = document.getElementById('msg-input');
  if (!inp.value.trim()) return;
  cmd('send_message', {content: inp.value.trim()});
  inp.value = '';
}

function toggleDropout() {
  const id = document.getElementById('dropout-id').value;
  if (id === '') return;
  cmd('toggle_dropout', {drone_id: parseInt(id)});
}

// Map click → set target
canvas.addEventListener('click', e => {
  const rect = canvas.getBoundingClientRect();
  const scaleX = WORLD / rect.width;
  const scaleY = WORLD / rect.height;
  const x = (e.clientX - rect.left) * scaleX;
  const y = (e.clientY - rect.top)  * scaleY;
  cmd('set_target', {x, y});
  // Flash target marker
  targetFlash = {x, y, ttl: 20};
});

let targetFlash = null;

// ── RENDER ──────────────────────────────────────────────────────────

function toCanvas(pos) {
  const rect = canvas.getBoundingClientRect();
  return [pos[0] * (rect.width  / WORLD),
          pos[1] * (rect.height / WORLD)];
}

function scaleVal(v) {
  const rect = canvas.getBoundingClientRect();
  return v * (rect.width / WORLD);
}

function render() {
  if (!state.graph) return;
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Grid
  ctx.strokeStyle = 'rgba(30,58,74,0.5)';
  ctx.lineWidth = 0.5;
  for (let i = 0; i <= 6; i++) {
    const x = i * W / 6, y = i * H / 6;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  // Target flash
  if (targetFlash && targetFlash.ttl > 0) {
    const [tx, ty] = toCanvas(targetFlash);
    const alpha = targetFlash.ttl / 20;
    ctx.strokeStyle = `rgba(255,180,0,${alpha})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(tx, ty, scaleVal(20) * (1 - alpha + 0.3), 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = `rgba(255,180,0,${alpha * 0.5})`;
    ctx.beginPath();
    ctx.arc(tx, ty, scaleVal(8), 0, Math.PI * 2);
    ctx.stroke();
    targetFlash.ttl--;
  }

  const nodes = state.graph.nodes || [];
  const edges = state.graph.edges || [];
  const eprio = state.edge_priorities || [];

  // Build edge priority lookup
  const prioMap = {};
  eprio.forEach(e => { prioMap[`${e.source}-${e.target}`] = e.priority; });

  // Draw edges first so nodes and labels remain visually dominant.
  edges.forEach(e => {
    const src = nodes.find(n => n.id === e.source);
    const dst = nodes.find(n => n.id === e.target);
    if (!src || !dst) return;

    const [x1, y1] = toCanvas(src.position);
    const [x2, y2] = toCanvas(dst.position);
    const prio  = prioMap[`${e.source}-${e.target}`] || 0;
    const attn  = src.attention[String(e.target)] || 0;
    // Keep a base alpha so weak links stay visible while attention still affects emphasis.
    const alpha = 0.15 + attn * 0.6;
    const width = 0.5 + prio * 2.5;

    if (e.is_ms) {
      ctx.strokeStyle = `rgba(255,215,0,${alpha})`;
      ctx.setLineDash([4, 3]);
    } else {
      ctx.strokeStyle = `rgba(0,255,157,${alpha})`;
      ctx.setLineDash([]);
    }
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
  });

  // Draw drones
  nodes.forEach(node => {
    const [cx, cy] = toCanvas(node.position);
    const r = node.role === 'mothership' ? scaleVal(12) : scaleVal(7);
    const anomaly = node.anomaly || 0;

    // Anomaly ring
    if (anomaly > 0.5 && node.role !== 'mothership') {
      ctx.strokeStyle = `rgba(255,59,59,${anomaly})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, r + scaleVal(6), 0, Math.PI * 2);
      ctx.stroke();
    }

    // Comm dropout X
    if (node.dropout) {
      ctx.strokeStyle = 'rgba(255,59,59,0.7)';
      ctx.lineWidth = 1.5;
      const d = r + 4;
      ctx.beginPath();
      ctx.moveTo(cx - d, cy - d); ctx.lineTo(cx + d, cy + d);
      ctx.moveTo(cx + d, cy - d); ctx.lineTo(cx - d, cy + d);
      ctx.stroke();
    }

    // Body
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);

    if (node.role === 'mothership') {
      ctx.fillStyle   = 'rgba(255,215,0,0.9)';
      ctx.strokeStyle = '#ffd700';
    } else if (node.role === 'rogue') {
      ctx.fillStyle   = 'rgba(255,59,59,0.85)';
      ctx.strokeStyle = '#ff3b3b';
    } else {
      ctx.fillStyle   = 'rgba(0,255,157,0.75)';
      ctx.strokeStyle = '#00ff9d';
    }
    ctx.lineWidth = 1.5;
    ctx.fill();
    ctx.stroke();

    // Velocity arrow
    const spd = Math.hypot(node.velocity[0], node.velocity[1]);
    if (spd > 1) {
      const vx = node.velocity[0] / spd * scaleVal(14);
      const vy = node.velocity[1] / spd * scaleVal(14);
      ctx.strokeStyle = 'rgba(200,220,232,0.4)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + vx, cy + vy);
      ctx.stroke();
    }

    // ID label
    ctx.fillStyle = node.role === 'mothership' ? '#ffd700' : '#c8dde8';
    ctx.font = `bold ${Math.round(scaleVal(9))}px Courier New`;
    ctx.textAlign = 'center';
    ctx.fillText(node.role === 'mothership' ? 'MS' : `${node.id}`, cx, cy - r - 4);
  });

  updateHUD();
}

function updateHUD() {
  if (!state.metrics) return;
  const m = state.metrics;

  document.getElementById('step-num').textContent = state.step || 0;
  document.getElementById('health-val').textContent  = m.swarm_health  + '%';
  document.getElementById('density-val').textContent = m.graph_density + '%';
  document.getElementById('anomaly-val').textContent = m.avg_anomaly   + '%';
  document.getElementById('node-count').textContent  = m.node_count;
  document.getElementById('edge-count').textContent  = m.edge_count;

  document.getElementById('health-bar').style.width  = m.swarm_health  + '%';
  document.getElementById('density-bar').style.width = m.graph_density + '%';
  document.getElementById('anomaly-bar').style.width = m.avg_anomaly   + '%';

  // Edge priority predictions
  const pl = document.getElementById('pred-list');
  const top = (state.edge_priorities || [])
    .sort((a,b) => b.priority - a.priority).slice(0, 5);
  pl.innerHTML = top.map(e =>
    `<div class="pred-item">
       <span>${e.source}→${e.target}</span>
       <span class="pred-val">${(e.priority*100).toFixed(0)}%</span>
     </div>`).join('');

  // Roster
  const dl = document.getElementById('drone-list');
  const nodes = (state.graph && state.graph.nodes) || [];
  dl.innerHTML = nodes.map(n => {
    const cls = [n.role, n.dropout ? 'dropout' : ''].join(' ');
    const anomPct = (n.anomaly * 100).toFixed(0);
    return `<div class="drone-item ${cls}" onclick="">
      <div class="drone-dot dot-${n.role}"></div>
      <div class="drone-info">
        <div class="drone-id">${n.role === 'mothership' ? '◆ MS-00' : `· CD-${String(n.id).padStart(2,'0')}`}</div>
        <div class="drone-sub">${n.position.map(v=>v.toFixed(0)).join(', ')}</div>
      </div>
      ${n.anomaly > 0.5 ? `<span class="anomaly-pill">${anomPct}%</span>` : ''}
    </div>`;
  }).join('');

  // Mission log
  const log = document.getElementById('mission-log');
  const entries = (state.log || []).slice().reverse();
  log.innerHTML = entries.map(e =>
    `<div class="log-entry log-${e.level}">${e.text}</div>`
  ).join('');
}

// Poll every 100ms
setInterval(fetchState, 100);
fetchState();