// Patrol allocation = pure function of the 16-bit alive mask. Every drone computes the same answer locally, so no
// negotiation messages are needed and packet loss can only delay convergence, never deadlock it.
use heapless::Vec;

/// Alive drones (by id) take equally spaced slot centres along the fence: slot k centre = (k + 0.5) * L / alive_count.
pub fn patrol_slots(alive_mask: u16, n: u8, fence_len_m: f32) -> Vec<(u8, f32), 16> {
    let mut out: Vec<(u8, f32), 16> = Vec::new();
    let mut count = 0u32;
    for i in 0..n {
        if (alive_mask >> i) & 1 == 1 {
            count += 1;
        }
    }
    if count == 0 {
        return out;
    }
    let spacing = fence_len_m / count as f32;
    let mut k = 0u32;
    for i in 0..n {
        if (alive_mask >> i) & 1 == 1 {
            let _ = out.push((i, (k as f32 + 0.5) * spacing));
            k += 1;
        }
    }
    out
}

pub fn slot_of(alive_mask: u16, n: u8, fence_len_m: f32, id: u8) -> Option<f32> {
    patrol_slots(alive_mask, n, fence_len_m).iter().find(|s| s.0 == id).map(|s| s.1)
}
