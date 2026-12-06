// command-center/frontend/src/App.jsx
// Live telemetry comes from the backend (real gateway uplink or clearly-labelled REPLAY); fixed dimensions come from CAD.
// Removed: hard-coded "MESH INTEGRITY 99.8%", fixed "98.4 %" confidence, random node positions,
// and a click-to-toggle fake radar blip.
import React, { useEffect, useMemo, useState } from 'react';
import { io } from 'socket.io-client';
import './App.css';

const SERVER = import.meta.env.VITE_SERVER_URL || 'http://localhost:5000';

export default function App() {
  const [tab, setTab] = useState('mesh');
  const [mode, setMode] = useState('CONNECTING');
  const [topology, setTopology] = useState(null);
  const [events, setEvents] = useState([]);
  const [contacts, setContacts] = useState([]);
  const [sel, setSel] = useState(null);
  const [mission, setMission] = useState(null);

  useEffect(() => {
    const s = io(SERVER);
    s.on('connect', () => setMode('ONLINE'));
    s.on('disconnect', () => setMode('OFFLINE'));
    s.on('snapshot', (d) => { setMode(d.mode); setTopology(d.topology); setEvents(d.events || []); setContacts(d.contacts || []); });
    s.on('event', (e) => setEvents((p) => [...p.slice(-199), e]));
    s.on('contacts', setContacts);
    return () => s.disconnect();
  }, []);

  useEffect(() => {
    fetch(`${SERVER}/api/mission`).then((r) => (r.ok ? r.json() : null)).then(setMission).catch(() => setMission(null));
  }, []);

  const alerting = useMemo(() => new Set(events.filter((e) => e.type === 'alert').map((e) => e.node)), [events]);
  const nodes = topology?.nodes || [];
  const alive = nodes.filter((n) => !n.gateway && n.alive).length;
  const total = nodes.filter((n) => !n.gateway).length;
  const lastAlert = [...events].reverse().find((e) => e.type === 'alert');
  const pos = (n) => ({ left: `${(n.x / (topology.width_m + 1)) * 90 + 5}%`, top: `${(1 - n.y / (topology.height_m + 1)) * 90 + 5}%` });

  return (
    <div className="war-room-container">
      <header className="war-room-header">
        <div className="logo-area">
          <h1>UNDERWATER DEFENSE SHIELD - COMMAND &amp; VISUALIZER</h1>
          <p className="sub-title">Indian Ocean Autonomous Sub-Surface Surveillance Grid (SwarmOS-UW)</p>
        </div>
        <div className="system-status">
          <span className="dot pulse"></span> FEED: {mode}{mode === 'REPLAY' ? ' (recorded scenario, not live)' : ''} | NODES ALIVE: {total ? `${alive}/${total}` : 'n/a'}
        </div>
      </header>

      <nav className="control-tabs">
        {[['mesh', 'Mesh Topology'], ['sonar', 'Latest Detection'], ['propulsion', 'Hybrid Propulsion'], ['radar', 'Contacts'], ['mission', 'Mission Parameters']].map(([k, label]) => (
          <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>{label}</button>
        ))}
      </nav>

      <main className="dashboard-content">
        {tab === 'mesh' && (
          <div className="tab-pane">
            <h2>Acoustic mesh (positions from deployment survey)</h2>
            <p className="desc">Grey = destroyed or silent, green = healthy, red = reported a contact, blue = surface gateway buoy. Click a node for details.</p>
            <div className="mesh-visualizer-box">
              {topology && nodes.map((n) => (
                <div key={n.id} className={`mesh-node ${n.alive ? 'active' : 'destroyed'}`}
                     style={{ ...pos(n), background: n.gateway ? '#1e6fd9' : alerting.has(n.id) ? '#d62828' : undefined }}
                     onClick={() => setSel(n)} title={`Node #${n.id}`}><span>{n.gateway ? 'GW' : ''}</span></div>
              ))}
              {!topology && <p>Waiting for topology from the backend...</p>}
            </div>
            {sel && <p>Node #{sel.id}: {sel.gateway ? 'gateway buoy' : sel.alive ? 'alive' : 'destroyed/silent'} at ({(sel.x / 1000).toFixed(1)} km, {(sel.y / 1000).toFixed(1)} km){alerting.has(sel.id) ? ' - reported a contact' : ''}</p>}
          </div>
        )}

        {tab === 'sonar' && (
          <div className="tab-pane">
            <h2>Latest classified detection</h2>
            {lastAlert ? (
              <div className="sonar-analyzer-grid">
                <div className="analyzer-card">
                  <h3>Node #{lastAlert.node}</h3>
                  <p><strong>Tonal line:</strong> {lastAlert.freq_hz} Hz</p>
                  <p><strong>SNR:</strong> {lastAlert.snr_db} dB</p>
                  <p><strong>Hops / latency:</strong> {lastAlert.hops ?? 'n/a'} / {lastAlert.latency_s ?? 'n/a'} s</p>
                </div>
                <div className="analyzer-card ai-result">
                  <h3>Edge AI decision</h3>
                  <p className="ai-verdict threat">{String(lastAlert.class).toUpperCase()}</p>
                  <p>Confidence: <strong>{lastAlert.confidence_pct}%</strong> (3-of-4 window confirmation)</p>
                  <p>Source: {lastAlert.source}</p>
                </div>
              </div>
            ) : <p className="safe-text">No alerts received.</p>}
          </div>
        )}

        {tab === 'propulsion' && (
          <div className="tab-pane">
            <h2>Hybrid glider propulsion</h2>
            <p className="desc">The glider uses a variable-volume oil bladder and piston pump for buoyancy changes, with a low-noise rim-driven ducted thruster for powered transit and inspection.</p>
            <div className="propulsion-info-panel">
              <div className="physics-output-box">
                <h3>Variable buoyancy</h3>
                <p>Depth-cycle energy is dominated by hydrostatic pressure work and pump efficiency. The vehicle model exposes pump energy and buoyancy-force estimates.</p>
              </div>
              <div className="physics-output-box">
                <h3>Rim-driven thruster</h3>
                <p>The CAD-matched duct is 0.17 m outer diameter. RPM-to-thrust and cavitation/noise curves are engineering estimates, not measured telemetry; calibrate the propulsor in a pressure tank and tow tank.</p>
              </div>
              <div className="physics-output-box">
                <h3>Depth safety</h3>
                <p>The embedded depth guard latches emergency positive-buoyancy, ballast-release, and thruster-inhibit outputs when the crush-depth margin is crossed. Validate the installed actuators and independent pressure sensor before deployment.</p>
              </div>
            </div>
          </div>
        )}

        {tab === 'radar' && (
          <div className="tab-pane">
            <h2>Fused contacts (via gateway buoy and satellite)</h2>
            <div className="war-radar-screen">
              <div className="radar-info">
                {contacts.length === 0 && <span className="safe-text">All sectors clear.</span>}
                {contacts.map((c) => (
                  <p key={c.id} className="threat-text">
                    Contact {c.id}: {c.class}, {c.reports.length} report(s), confidence {c.confidence_pct}%
                    {c.estimate ? ` - est. position (${(c.estimate.x / 1000).toFixed(1)}, ${(c.estimate.y / 1000).toFixed(1)}) km from ${c.estimate.nodes} node(s)` : ''}
                  </p>
                ))}
              </div>
            </div>
          </div>
        )}
        {tab === 'mission' && (
          <div className="tab-pane">
            <h2>Vehicle &amp; mission parameters (simulation results)</h2>
            {!mission && <p className="desc">No results yet: run <code>python3 -m uwmesh.mission_sim</code> in core/. Full report: reports/mission_dashboard.html</p>}
            {mission && (() => {
              const t = mission.vehicle['design target (350 Wh/kg + 1.5 W thermal assist)'];
              return (
                <div className="physics-output-box">
                  <p><strong>Endurance:</strong> {t.mission_mix_endurance_days} d (glide-only {t.glide_only_endurance_days} d)</p>
                  <p><strong>Battery:</strong> {t.battery_kg} kg, {t.battery_wh_usable} Wh usable</p>
                  <p><strong>Range:</strong> {t.mission_mix_range_km} km | <strong>Glide speed:</strong> {t.glide_speed_kt} kt | <strong>Payload:</strong> {t.payload_kg} kg</p>
                  {Object.entries(t.modes).map(([k, m]) => (
                    <p key={k}>{k}: {m.speed_kt} kt, {m.power_w} W, runtime {m.endurance_h} h, range {m.range_km} km</p>
                  ))}
                  <p><strong>Dead-man alert:</strong> {mission.self_healing.first_detect_s} s to detect, {mission.self_healing.gateway_alert_s} s to gateway</p>
                  <p><strong>Localization after 12 h:</strong> {mission.localization.final_dr_m} m alone vs {mission.localization.final_coop_m} m cooperative</p>
                  <h3>Brief vs physics</h3>
                  {mission.brief_vs_physics.map((r) => (<p key={r.item}><strong>{r.item}:</strong> {r.physics} - {r.verdict}</p>))}
                </div>
              );
            })()}
          </div>
        )}
      </main>
    </div>
  );
}
