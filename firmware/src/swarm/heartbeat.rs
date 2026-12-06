// 10-byte heartbeat: id(u8) state(u8: mode<<5 | battery/31) x(i16, 8 m units) y(i16) seq(u8) alive_mask(u16 BE) crc8.
// The alive mask IS the whole swarm coordination state (see allocation.rs).
pub const HB_LEN: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Heartbeat {
    pub id: u8,
    pub mode: u8,
    pub battery_pct: f32,
    pub x_m: i32,
    pub y_m: i32,
    pub seq: u8,
    pub alive_mask: u16,
}

pub fn crc8(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in data {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 { (c << 1) ^ 0x07 } else { c << 1 };
        }
    }
    c
}

pub fn pack(id: u8, mode: u8, battery_pct: f32, x_m: f32, y_m: f32, seq: u8, alive_mask: u16) -> [u8; HB_LEN] {
    let mut b = [0u8; HB_LEN];
    let mut bat = (battery_pct / 100.0 * 31.0) as i32;
    if bat > 31 {
        bat = 31;
    }
    if bat < 0 {
        bat = 0;
    }
    b[0] = id;
    b[1] = ((mode & 7) << 5) | bat as u8;
    b[2..4].copy_from_slice(&((x_m / 8.0) as i16).to_be_bytes());
    b[4..6].copy_from_slice(&((y_m / 8.0) as i16).to_be_bytes());
    b[6] = seq;
    b[7..9].copy_from_slice(&alive_mask.to_be_bytes());
    b[9] = crc8(&b[..9]);
    b
}

pub fn unpack(raw: &[u8]) -> Option<Heartbeat> {
    if raw.len() != HB_LEN || crc8(&raw[..9]) != raw[9] {
        return None;
    }
    Some(Heartbeat {
        id: raw[0],
        mode: raw[1] >> 5,
        battery_pct: (raw[1] & 31) as f32 / 31.0 * 100.0,
        x_m: i16::from_be_bytes([raw[2], raw[3]]) as i32 * 8,
        y_m: i16::from_be_bytes([raw[4], raw[5]]) as i32 * 8,
        seq: raw[6],
        alive_mask: u16::from_be_bytes([raw[7], raw[8]]),
    })
}
