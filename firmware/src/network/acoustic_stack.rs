// firmware/src/network/acoustic_stack.rs
// Modem-facing helpers: alert body (20 B, fixed size so packet length leaks nothing) and airtime math.
use super::crypto_sec::{HDR_LEN, HOP_TAG_LEN};

pub const ALERT_BODY_LEN: usize = 20;
pub const BITRATE_BPS: f32 = 500.0; // after FEC (OFDM + Reed-Solomon in the modem DSP)

/// class(u8) conf%(u8) seq(u16) t_ms(u32) freq_hz(f32) snr_db(f32) bearing_deg(f32), all big-endian.
pub fn pack_alert(class: u8, conf_pct: u8, seq: u16, t_ms: u32, freq_hz: f32, snr_db: f32, bearing_deg: f32) -> [u8; ALERT_BODY_LEN] {
    let mut b = [0u8; ALERT_BODY_LEN];
    b[0] = class;
    b[1] = conf_pct;
    b[2..4].copy_from_slice(&seq.to_be_bytes());
    b[4..8].copy_from_slice(&t_ms.to_be_bytes());
    b[8..12].copy_from_slice(&freq_hz.to_be_bytes());
    b[12..16].copy_from_slice(&snr_db.to_be_bytes());
    b[16..20].copy_from_slice(&bearing_deg.to_be_bytes());
    b
}

pub fn wire_len_for_alert() -> usize {
    HDR_LEN + ALERT_BODY_LEN + 16 + HOP_TAG_LEN
}

/// Seconds on the air for a packet of `len_bytes` (+12 B modem preamble/sync overhead).
pub fn airtime_s(len_bytes: usize) -> f32 {
    (len_bytes as f32 + 12.0) * 8.0 / BITRATE_BPS
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alert_wire_len_is_47() {
        assert_eq!(wire_len_for_alert(), 47);
    }
}
