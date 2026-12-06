// firmware/src/network/mesh_routing.rs
// Stealth-first routing. There are NO periodic hello beacons. The table is refreshed only at rare
// scheduled check-ins; between check-ins a neighbour that stops ACKing is marked suspect locally
// (reactive self-healing) and the next-best neighbour is tried.
use heapless::Vec;

pub const MAX_NEIGHBORS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor {
    pub id: u16,
    pub link_p: f32,      // survey / check-in packet success probability (0..1]
    pub cost_to_gw: f32,  // ETX-to-gateway advertised by that neighbour at last check-in
    pub suspect: bool,
}

pub struct MeshTable {
    pub node_id: u16,
    nbrs: Vec<Neighbor, MAX_NEIGHBORS>,
}

impl MeshTable {
    pub fn new(node_id: u16) -> Self {
        Self { node_id, nbrs: Vec::new() }
    }

    /// Insert/refresh a neighbour from a check-in exchange. Clears its suspect flag.
    pub fn update_from_checkin(&mut self, id: u16, link_p: f32, cost_to_gw: f32) {
        let n = Neighbor { id, link_p, cost_to_gw, suspect: false };
        if let Some(pos) = self.nbrs.iter().position(|r| r.id == id) {
            self.nbrs[pos] = n;
        } else {
            let _ = self.nbrs.push(n);
        }
    }

    /// No ACK after retries -> remember locally; no network-wide broadcast (stealth).
    pub fn mark_failed(&mut self, id: u16) {
        if let Some(pos) = self.nbrs.iter().position(|r| r.id == id) {
            self.nbrs[pos].suspect = true;
        }
    }

    pub fn forget(&mut self, id: u16) {
        self.nbrs.retain(|r| r.id != id);
    }

    /// Our own advertised cost = best (1/p + neighbour cost) among healthy neighbours.
    pub fn my_cost(&self) -> f32 {
        let mut best = f32::INFINITY;
        for n in self.nbrs.iter() {
            if !n.suspect && n.link_p > 0.0 {
                let c = 1.0 / n.link_p + n.cost_to_gw;
                if c < best {
                    best = c;
                }
            }
        }
        best
    }

    /// Up to 4 next-hop candidates, best first, skipping suspects and already-visited nodes.
    pub fn next_hops(&self, visited: &[u16]) -> Vec<u16, 4> {
        let mut keyed: [(f32, u16); MAX_NEIGHBORS] = [(f32::INFINITY, 0); MAX_NEIGHBORS];
        let mut cnt = 0usize;
        for n in self.nbrs.iter() {
            if n.suspect || n.link_p <= 0.0 || visited.contains(&n.id) {
                continue;
            }
            keyed[cnt] = (n.cost_to_gw + 1.0 / n.link_p, n.id);
            cnt += 1;
        }
        // insertion sort on the small candidate list (no heap, no std sort)
        for i in 1..cnt {
            let mut j = i;
            while j > 0 && keyed[j - 1].0 > keyed[j].0 {
                keyed.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut out: Vec<u16, 4> = Vec::new();
        for k in 0..cnt.min(4) {
            let _ = out.push(keyed[k].1);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefers_cheaper_and_skips_failed() {
        let mut t = MeshTable::new(1);
        t.update_from_checkin(2, 0.9, 2.0);
        t.update_from_checkin(3, 0.9, 5.0);
        assert_eq!(t.next_hops(&[])[0], 2);
        t.mark_failed(2);
        assert_eq!(t.next_hops(&[])[0], 3);
        assert!(t.my_cost().is_finite());
    }
    #[test]
    fn no_route_when_all_dead() {
        let mut t = MeshTable::new(1);
        t.update_from_checkin(2, 0.9, 2.0);
        t.mark_failed(2);
        assert!(t.next_hops(&[]).is_empty());
        assert!(t.my_cost().is_infinite());
    }
}
