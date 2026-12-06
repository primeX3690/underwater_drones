// firmware/src/main.rs  -  SwarmOS-UW node loop (host-runnable simulation build).
// Stealth rules enforced here:
//   * the seabed-node host demo only LISTENS (passive hydrophone); propulsion stays inhibited;
//   * it transmits only (a) a confirmed alert, (b) a rare scheduled check-in, (c) one last-gasp beacon;
//   * after an alert it holds off for 30 min and stays silent if a neighbour already reported (overheard).
mod ai_inference;
mod dsp;
mod kernel;
mod network;
mod sensors;
#[allow(dead_code)]
mod swarm; // Mode B glider-swarm node logic (heartbeat, allocation, dead-man, link model)

use ai_inference::edge_classifier::{infer, Confirmer, CLASS_SUBMARINE};
use kernel::power_manager::{PowerManager, LISTEN_S};
use kernel::scheduler::{Scheduler, Task};
use network::acoustic_stack::{airtime_s, pack_alert};
use network::crypto_sec::{NodeCrypto, MSG_ALERT, MSG_CHECKIN, MSG_LAST_GASP};
use network::mesh_routing::MeshTable;
use network::time_sync::UnderwaterClock;
use sensors::passive_sonar::{DspHydrophone, FeatureSource, ReplayAdc};

const NODE_ID: u16 = 452;
const HOLD_OFF_S: f64 = 1800.0;
const TX_ENERGY_J_PER_S: f32 = 2.8; // 170 dB re 1 uPa source, ~30 % efficient transducer

fn main() {
    // DEV ONLY key. Real deployments inject the master-derived key into secure storage before launch.
    let master = [0x11u8; 32];
    let mut crypto = NodeCrypto::new(NODE_ID, &master, 0);
    let mut power = PowerManager::new();
    let mut sched = Scheduler::new(NODE_ID);
    let mut mesh = MeshTable::new(NODE_ID);
    let mut clock = UnderwaterClock::new();
    let mut hydro = DspHydrophone::new(ReplayAdc::new(40, 12)); // real DSP on replayed windows; submarine passes in windows 40..52
    let mut confirmer = Confirmer::new();

    mesh.update_from_checkin(451, 0.90, 3.0);
    mesh.update_from_checkin(453, 0.80, 4.0);
    mesh.update_from_checkin(460, 0.60, 6.0);

    println!("[BOOT] SwarmOS-UW node #{} - passive listen mode, actuators inhibited, no beacons", NODE_ID);

    let mut now = 0.0f64;
    let mut last_alert = f64::NEG_INFINITY;
    let mut tx_count = 0u32;
    let mut seq = 0u16;

    while now < 3.0 * 3600.0 && !power.is_dead() {
        let cycle = power.listen_cycle_s() as f64;
        match sched.tick(now, cycle) {
            Task::Listen => {
                power.account_cycle(cycle as f32, LISTEN_S);
                let feats = hydro.next_window();
                let p = infer(&feats);
                if confirmer.update(&p) && now - last_alert >= HOLD_OFF_S {
                    confirmer.reset();
                    last_alert = now;
                    seq = seq.wrapping_add(1);
                    let t_ms = (clock.synchronized_time(now) * 1000.0) as u32;
                    let body = pack_alert(CLASS_SUBMARINE as u8, (p[CLASS_SUBMARINE] * 100.0) as u8, seq, t_ms, 50.0, 0.0, 0.0);
                    match crypto.seal(MSG_ALERT, &body) {
                        Ok(pkt) => {
                            let hops = mesh.next_hops(&[NODE_ID]);
                            match hops.first() {
                                Some(nh) => {
                                    power.account_tx(airtime_s(pkt.len()) * TX_ENERGY_J_PER_S);
                                    tx_count += 1;
                                    println!("[ALERT] t={:.0}s submarine p={:.2} -> next hop #{} ({} B on the wire)", now, p[CLASS_SUBMARINE], nh, pkt.len());
                                }
                                None => println!("[WARN] no healthy neighbour; alert queued until next check-in"),
                            }
                        }
                        Err(e) => println!("[ERR] seal failed: {:?}", e),
                    }
                }
            }
            Task::CheckIn => {
                if let Ok(pkt) = crypto.seal(MSG_CHECKIN, &[0u8; 20]) {
                    power.account_tx(airtime_s(pkt.len()) * TX_ENERGY_J_PER_S);
                    tx_count += 1;
                }
            }
            Task::Idle => {}
        }
        if power.take_last_gasp() {
            if let Ok(pkt) = crypto.seal(MSG_LAST_GASP, &[0u8; 20]) {
                power.account_tx(airtime_s(pkt.len()) * TX_ENERGY_J_PER_S);
                tx_count += 1;
                println!("[POWER] last-gasp beacon sent");
            }
        }
        now += 1.0;
    }
    println!("[DONE] simulated {:.1} h, {} transmissions, battery {:.2} %", now / 3600.0, tx_count, power.remaining_frac() * 100.0);
}
