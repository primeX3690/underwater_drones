// command-center/backend/server.js
// Receives REAL gateway uplinks (POST /api/alerts) and streams them to the war-room UI over socket.io.
// The old version invented a random "threat" 15% of the time and hard-coded "98.4 %" - a fake feed in a
// command centre is dangerous, so nothing here is random. For demos, set REPLAY=1 to replay the file
// written by `python3 -m uwmesh.scenario` (clearly flagged as REPLAY in every message).
const fs = require('fs');
const path = require('path');
const http = require('http');
const express = require('express');
const cors = require('cors');
const { Server } = require('socket.io');

const PORT = parseInt(process.env.PORT || '5000', 10);
const ORIGIN = process.env.UI_ORIGIN || 'http://localhost:5173';
const API_TOKEN = process.env.API_TOKEN || '';                 // set in production; gateway sends it as Bearer
const DATA_DIR = process.env.DATA_DIR || path.join(__dirname, '..', '..', 'core', 'data');
const REPLAY = process.env.REPLAY === '1';
const REPLAY_SPEEDUP = parseFloat(process.env.REPLAY_SPEEDUP || '60');

const app = express();
app.use(cors({ origin: ORIGIN }));
app.use(express.json({ limit: '32kb' }));

const server = http.createServer(app);
const io = new Server(server, { cors: { origin: ORIGIN, methods: ['GET', 'POST'] } });

// ---- state (single source of truth for every connected officer)
const state = { mode: REPLAY ? 'REPLAY' : 'LIVE', topology: null, events: [], contacts: new Map(), lastUpdate: null };

function loadTopology() {
  const f = path.join(DATA_DIR, 'topology.json');
  if (fs.existsSync(f)) state.topology = JSON.parse(fs.readFileSync(f, 'utf8'));
}

const ALLOWED_TYPES = new Set(['alert', 'node_last_gasp', 'node_silent']);
function validEvent(e) {
  return e && typeof e === 'object' && ALLOWED_TYPES.has(e.type) && Number.isInteger(e.node) && e.node >= 0 && e.node <= 65535;
}

function ingest(e, source) {
  const ev = { ...e, source, receivedAt: new Date().toISOString() };
  state.events.push(ev);
  if (state.events.length > 2000) state.events.shift();
  if (ev.type === 'alert') {
    const id = ev.contact_id || 0;
    const c = state.contacts.get(id) || { id, class: ev.class, firstSeen: ev.receivedAt, reports: [], estimate: null };
    c.reports.push({ node: ev.node, xy: ev.node_xy || null, snr_db: ev.snr_db, confidence_pct: ev.confidence_pct, t: ev.t });
    c.lastSeen = ev.receivedAt;
    c.confidence_pct = Math.max(c.confidence_pct || 0, ev.confidence_pct || 0);
    // position estimate = SNR-weighted centroid of the reporting nodes' positions (needs >=1 report with xy)
    const pts = c.reports.filter(r => r.xy);
    if (pts.length) {
      const w = pts.map(r => Math.pow(10, (r.snr_db || 0) / 10));
      const sw = w.reduce((a, b) => a + b, 0);
      c.estimate = { x: pts.reduce((a, r, i) => a + r.xy[0] * w[i], 0) / sw, y: pts.reduce((a, r, i) => a + r.xy[1] * w[i], 0) / sw, nodes: pts.length };
    }
    state.contacts.set(id, c);
  }
  state.lastUpdate = ev.receivedAt;
  io.emit('event', ev);
  io.emit('contacts', [...state.contacts.values()]);
}

function auth(req, res, next) {
  if (!API_TOKEN) return next();
  if ((req.get('authorization') || '') === `Bearer ${API_TOKEN}`) return next();
  return res.status(401).json({ error: 'unauthorized' });
}

app.post('/api/alerts', auth, (req, res) => {
  if (!validEvent(req.body)) return res.status(400).json({ error: 'invalid event' });
  ingest(req.body, 'gateway');
  res.json({ ok: true });
});
app.get('/api/state', (_req, res) => res.json({ mode: state.mode, topology: state.topology, contacts: [...state.contacts.values()], events: state.events.slice(-200), lastUpdate: state.lastUpdate }));
app.get('/api/mission', (_req, res) => {            // results of `python3 -m uwmesh.mission_sim` (computed, not live telemetry)
  const f = path.join(DATA_DIR, 'mission_results.json');
  if (!fs.existsSync(f)) return res.status(404).json({ error: 'run python3 -m uwmesh.mission_sim in core/ first' });
  res.type('application/json').send(fs.readFileSync(f, 'utf8'));
});
app.get('/health', (_req, res) => res.json({ ok: true, mode: state.mode }));

io.on('connection', (socket) => {
  console.log(`[Command Center] officer connected: ${socket.id}`);
  socket.emit('snapshot', { mode: state.mode, topology: state.topology, contacts: [...state.contacts.values()], events: state.events.slice(-200) });
});

function startReplay() {
  const f = path.join(DATA_DIR, 'scenario_events.jsonl');
  if (!fs.existsSync(f)) return console.warn('[Replay] no scenario_events.jsonl - run `python3 -m uwmesh.scenario` in core/');
  const evs = fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)).filter(validEvent).sort((a, b) => a.t - b.t);
  console.log(`[Replay] ${evs.length} recorded events at ${REPLAY_SPEEDUP}x`);
  let prev = evs.length ? evs[0].t : 0, delay = 500;
  evs.forEach((e) => { delay += Math.max(0, (e.t - prev) * 1000 / REPLAY_SPEEDUP); prev = e.t; setTimeout(() => ingest(e, 'REPLAY'), delay); });
}

loadTopology();
server.listen(PORT, () => {
  console.log(`[War Room Server] port ${PORT}, mode ${state.mode}`);
  if (REPLAY) startReplay();
});
