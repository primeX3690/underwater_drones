// Local read-only SITL feed for the existing dashboard and the detailed SITL view.
const { spawn } = require('node:child_process');
const http = require('node:http');
const path = require('node:path');
const readline = require('node:readline');
const express = require('express');
const { Server } = require('socket.io');

const root = path.resolve(__dirname, '..');
const port = Number(process.env.SITL_PORT ?? 5000);
const app = express();
const server = http.createServer(app);
const allowedOrigins = new Set(['http://localhost:5173', 'http://127.0.0.1:5173']);
if (process.env.SITL_UI_ORIGIN) allowedOrigins.add(process.env.SITL_UI_ORIGIN);
function originAllowed(origin) {
  return !origin || allowedOrigins.has(origin);
}
const io = new Server(server, {
  cors: { origin: (origin, callback) => callback(null, originAllowed(origin)) },
  allowRequest: (request, callback) => callback(null, originAllowed(request.headers.origin)),
});
let snapshot = { mode: 'SITL', t: 0, topology: null, contacts: [], events: [], vehicles: [] };
let status = 'starting';
let lastEventId = 0;
let child;

app.use((request, response, next) => {
  const origin = request.get('origin');
  if (origin && originAllowed(origin)) {
    response.set('Access-Control-Allow-Origin', origin);
    response.vary('Origin');
  }
  next();
});
app.get('/health', (_request, response) => {
  response.status(status === 'failed' ? 503 : 200).json({ ok: status !== 'failed', mode: 'SITL', status });
});
app.get('/api/state', (_request, response) => response.set('Cache-Control', 'no-store').json({ ...snapshot, status }));
app.get('/api/mission', (_request, response) => response.sendFile(path.join(root, 'core/data/mission_results.json')));
app.get('/sitl/', (_request, response) => response.sendFile(path.join(__dirname, 'status.html')));
app.use(express.static(path.join(root, 'command-center/frontend/dist')));
io.on('connection', (socket) => {
  socket.emit('snapshot', snapshot);
  socket.emit('sitl', { ...snapshot, status });
});

function publishStatus() {
  io.emit('sitl', { ...snapshot, status });
}

function startRunner() {
  child = spawn(process.env.SITL_PYTHON || 'python', [
    '-B', '-m', 'sim.sitl_runner', '--jsonl', ...process.argv.slice(2),
  ], { cwd: root, stdio: ['ignore', 'pipe', 'inherit'], windowsHide: true });
  readline.createInterface({ input: child.stdout }).on('line', (line) => {
    try {
      const frame = JSON.parse(line);
      if (frame.mode !== 'SITL' || !Array.isArray(frame.vehicles) || !Array.isArray(frame.events)) {
        throw new Error('invalid SITL snapshot');
      }
      snapshot = frame;
      status = 'running';
      for (const event of snapshot.events) {
        if (event.id > lastEventId) {
          io.emit('event', event);
          lastEventId = event.id;
        }
      }
      io.emit('snapshot', snapshot);
      publishStatus();
    } catch (error) {
      console.error(`SITL output error: ${error.message}`);
      child.kill();
    }
  });
  child.on('error', (error) => {
    status = 'failed';
    console.error(`SITL runner failed: ${error.message}`);
    publishStatus();
  });
  child.on('close', (code) => {
    status = code === 0 ? 'finished' : 'failed';
    publishStatus();
  });
}

server.listen(port, '127.0.0.1', () => {
  const boundPort = server.address().port;
  for (const host of ['localhost', '127.0.0.1']) allowedOrigins.add(`http://${host}:${boundPort}`);
  console.log(`SITL dashboard http://localhost:${boundPort}/sitl/`);
  startRunner();
});
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.once(signal, () => {
    if (child && child.exitCode === null) child.kill();
    io.close(() => process.exit(0));
  });
}
