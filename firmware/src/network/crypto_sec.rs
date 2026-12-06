// firmware/src/network/crypto_sec.rs
// Real crypto replacing the old "XOR every byte with key[0]" placeholder.
//   end-to-end : AES-256-GCM, key = HKDF-SHA256(master, "node:"||id), nonce = id||counter||0*6, header = AAD
//   hop-by-hop : 4-byte truncated HMAC-SHA256 under an epoch key (relays drop foreign garbage cheaply)
// Wire format (must match core/uwmesh/security.py and gateway-buoy/crypto.go):
//   origin(u16 BE) | counter(u32 BE) | msg_type(u8) | AEAD ciphertext||16B tag | 4B hop tag
use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use heapless::Vec;
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use sha2::Sha256;

pub const HDR_LEN: usize = 7;
pub const HOP_TAG_LEN: usize = 4;
pub const MAX_WIRE: usize = 96;
pub const MSG_ALERT: u8 = 1;
pub const MSG_CHECKIN: u8 = 2;
pub const MSG_LAST_GASP: u8 = 3;

#[derive(Debug, PartialEq)]
pub enum CryptoError {
    CounterExhausted,
    Encrypt,
    TooLarge,
}

fn hkdf32(master: &[u8; 32], info: &[u8]) -> [u8; 32] {
    let hk = Hkdf::<Sha256>::new(Some(b"uwmesh-v1"), master);
    let mut okm = [0u8; 32];
    hk.expand(info, &mut okm).expect("32 bytes is a valid HKDF-SHA256 output length");
    okm
}

pub fn derive_node_key(master: &[u8; 32], node_id: u16) -> [u8; 32] {
    let mut info = [0u8; 7];
    info[..5].copy_from_slice(b"node:");
    info[5..].copy_from_slice(&node_id.to_be_bytes());
    hkdf32(master, &info)
}

pub fn derive_epoch_key(master: &[u8; 32], epoch: u32) -> [u8; 32] {
    let mut info = [0u8; 10];
    info[..6].copy_from_slice(b"epoch:");
    info[6..].copy_from_slice(&epoch.to_be_bytes());
    hkdf32(master, &info)
}

fn header(origin: u16, counter: u32, msg_type: u8) -> [u8; HDR_LEN] {
    let mut h = [0u8; HDR_LEN];
    h[..2].copy_from_slice(&origin.to_be_bytes());
    h[2..6].copy_from_slice(&counter.to_be_bytes());
    h[6] = msg_type;
    h
}

fn nonce(origin: u16, counter: u32) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[..2].copy_from_slice(&origin.to_be_bytes());
    n[2..6].copy_from_slice(&counter.to_be_bytes());
    n
}

fn hop_tag(epoch_key: &[u8; 32], data: &[u8]) -> [u8; HOP_TAG_LEN] {
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(epoch_key).expect("HMAC accepts any key length");
    mac.update(data);
    let full = mac.finalize().into_bytes();
    [full[0], full[1], full[2], full[3]]
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for i in 0..a.len() {
        d |= a[i] ^ b[i];
    }
    d == 0
}

pub struct NodeCrypto {
    node_id: u16,
    counter: u32, // persisted to non-volatile memory on real hardware so a reboot can never reuse a nonce
    cipher: Aes256Gcm,
    epoch_key: [u8; 32],
    seen: [(u16, u32); 32],
    seen_idx: usize,
    pub bad_hop_tags: u32,
}

impl NodeCrypto {
    pub fn new(node_id: u16, master: &[u8; 32], epoch: u32) -> Self {
        let nk = derive_node_key(master, node_id);
        Self {
            node_id,
            counter: 0,
            cipher: Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&nk)),
            epoch_key: derive_epoch_key(master, epoch),
            seen: [(0, 0); 32],
            seen_idx: 0,
            bad_hop_tags: 0,
        }
    }

    pub fn set_counter(&mut self, c: u32) {
        self.counter = c;
    }

    /// Build a full wire packet for an origin message.
    pub fn seal(&mut self, msg_type: u8, plaintext: &[u8]) -> Result<Vec<u8, MAX_WIRE>, CryptoError> {
        if self.counter == u32::MAX {
            return Err(CryptoError::CounterExhausted);
        }
        self.counter += 1;
        let hdr = header(self.node_id, self.counter, msg_type);
        let n = nonce(self.node_id, self.counter);
        let ct = self
            .cipher
            .encrypt(Nonce::from_slice(&n), Payload { msg: plaintext, aad: &hdr })
            .map_err(|_| CryptoError::Encrypt)?;
        let mut out: Vec<u8, MAX_WIRE> = Vec::new();
        out.extend_from_slice(&hdr).map_err(|_| CryptoError::TooLarge)?;
        out.extend_from_slice(&ct).map_err(|_| CryptoError::TooLarge)?;
        let tag = hop_tag(&self.epoch_key, &out);
        out.extend_from_slice(&tag).map_err(|_| CryptoError::TooLarge)?;
        Ok(out)
    }

    /// Relay-side check: valid hop tag and not a duplicate. No decryption, so relays learn nothing.
    pub fn relay_accept(&mut self, raw: &[u8]) -> bool {
        if raw.len() < HDR_LEN + 16 + HOP_TAG_LEN {
            return false;
        }
        let split = raw.len() - HOP_TAG_LEN;
        let good = hop_tag(&self.epoch_key, &raw[..split]);
        if !ct_eq(&good, &raw[split..]) {
            self.bad_hop_tags += 1;
            return false;
        }
        let origin = u16::from_be_bytes([raw[0], raw[1]]);
        let counter = u32::from_be_bytes([raw[2], raw[3], raw[4], raw[5]]);
        for e in self.seen.iter() {
            if e.0 == origin && e.1 == counter {
                return false;
            }
        }
        self.seen[self.seen_idx] = (origin, counter);
        self.seen_idx = (self.seen_idx + 1) % self.seen.len();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> std::vec::Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    #[test]
    fn matches_python_known_answer() {
        let master = [0x11u8; 32];
        let mut n = NodeCrypto::new(452, &master, 0);
        let pt = hex("036100010001e240424800004160000000000000");
        let out = n.seal(MSG_ALERT, &pt).unwrap();
        assert_eq!(&out[..], &hex("01c40000000101beefffa2e958f4ece6063fa0d793784937ad0de93e490553210870fb36e8fd67fbc44b058e0c7c35")[..]);
    }

    #[test]
    fn relay_rejects_tamper_and_duplicates() {
        let master = [0x11u8; 32];
        let mut tx = NodeCrypto::new(7, &master, 0);
        let mut relay = NodeCrypto::new(8, &master, 0);
        let pkt = tx.seal(MSG_ALERT, &[0u8; 20]).unwrap();
        assert!(relay.relay_accept(&pkt));
        assert!(!relay.relay_accept(&pkt)); // duplicate
        let mut bad = pkt.clone();
        bad[9] ^= 1;
        assert!(!relay.relay_accept(&bad)); // tampered
    }

    #[test]
    fn foreign_key_is_dropped() {
        let mut evil = NodeCrypto::new(7, &[0x99u8; 32], 0);
        let mut relay = NodeCrypto::new(8, &[0x11u8; 32], 0);
        let pkt = evil.seal(MSG_ALERT, &[0u8; 20]).unwrap();
        assert!(!relay.relay_accept(&pkt));
    }
}
