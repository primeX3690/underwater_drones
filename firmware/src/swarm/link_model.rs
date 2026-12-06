// Acoustic link model (port of core/uwmesh/acoustics.py for the swarm modem: 12 kHz, 3 kHz band, 150 dB re 1 uPa @ 1 m).
// Used to turn a last-known range into a packet-drop probability, which sets how many missed heartbeats are tolerated.
const CENTER_HZ: f64 = 12_000.0;
const BANDWIDTH_HZ: f64 = 3_000.0;
const SOURCE_LEVEL_DB: f64 = 150.0;
const REQUIRED_SNR_DB: f64 = 10.0;

pub fn thorp_db_per_km(f_hz: f64) -> f64 {
    let f = f_hz / 1000.0;
    let f2 = f * f;
    0.11 * f2 / (1.0 + f2) + 44.0 * f2 / (4100.0 + f2) + 2.75e-4 * f2 + 0.003
}

pub fn ambient_noise_db_per_hz(f_hz: f64, shipping: f64, wind_mps: f64) -> f64 {
    let f = f_hz.max(1.0) / 1000.0;
    let lg = |x: f64| x.log10();
    let turb = 17.0 - 30.0 * lg(f);
    let ship = 40.0 + 20.0 * (shipping - 0.5) + 26.0 * lg(f) - 60.0 * lg(f + 0.03);
    let wind = 50.0 + 7.5 * wind_mps.sqrt() + 20.0 * lg(f) - 40.0 * lg(f + 0.4);
    let therm = -15.0 + 20.0 * lg(f);
    let sum: f64 = [turb, ship, wind, therm].iter().map(|x| 10f64.powf(x / 10.0)).sum();
    10.0 * sum.log10()
}

pub fn transmission_loss_db(range_m: f64, f_hz: f64, k: f64) -> f64 {
    let r = range_m.max(1.0);
    10.0 * k * r.log10() + thorp_db_per_km(f_hz) * r / 1000.0
}

pub fn link_snr_db(range_m: f64) -> f64 {
    let nl = ambient_noise_db_per_hz(CENTER_HZ, 0.5, 5.0) + 10.0 * BANDWIDTH_HZ.log10();
    SOURCE_LEVEL_DB - transmission_loss_db(range_m, CENTER_HZ, 1.5) - nl
}

pub fn packet_success_prob(range_m: f64) -> f64 {
    let snr = link_snr_db(range_m);
    let p = 1.0 / (1.0 + (-(snr - REQUIRED_SNR_DB) / 2.0).exp());
    p * if range_m < 15_000.0 { 0.97 } else { 0.9 }
}

pub fn drop_probability(range_m: f64) -> f64 {
    1.0 - packet_success_prob(range_m)
}
