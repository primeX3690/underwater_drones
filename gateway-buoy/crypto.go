// gateway-buoy/crypto.go
// Gateway side of the mesh security layer. Wire format and key derivation MUST match
// core/uwmesh/security.py and firmware/src/network/crypto_sec.rs (cross-checked by known-answer tests).
package main

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"math"
)

const (
	hdrLen    = 7
	hopTagLen = 4
	gcmTagLen = 16

	msgAlert    = 1
	msgCheckin  = 2
	msgLastGasp = 3
)

var (
	errShort  = errors.New("short packet")
	errAuth   = errors.New("authentication failed")
	errReplay = errors.New("replay or duplicate")
)

// hkdfSHA256 returns a single 32-byte block (enough for AES-256 keys): HKDF-Extract(salt, ikm) then Expand(info).
func hkdfSHA256(ikm, salt, info []byte) []byte {
	ext := hmac.New(sha256.New, salt)
	ext.Write(ikm)
	prk := ext.Sum(nil)
	exp := hmac.New(sha256.New, prk)
	exp.Write(info)
	exp.Write([]byte{1})
	return exp.Sum(nil)
}

func deriveNodeKey(master []byte, nodeID uint16) []byte {
	info := append([]byte("node:"), byte(nodeID>>8), byte(nodeID))
	return hkdfSHA256(master, []byte("uwmesh-v1"), info)
}

type replayState struct {
	hi   uint32
	mask uint64
}

// accept implements a 64-packet sliding window (same semantics as the Python reference).
func (r *replayState) accept(counter uint32) bool {
	if counter > r.hi {
		shift := counter - r.hi
		if shift < 64 {
			r.mask = (r.mask << shift) | 1
		} else {
			r.mask = 1
		}
		r.hi = counter
		return true
	}
	off := r.hi - counter
	if off >= 64 || (r.mask>>off)&1 == 1 {
		return false
	}
	r.mask |= 1 << off
	return true
}

type Opened struct {
	Origin  uint16
	Counter uint32
	MsgType uint8
	Body    []byte
}

type GatewayCrypto struct {
	master  []byte
	aeads   map[uint16]cipher.AEAD
	replays map[uint16]*replayState
	RejAuth, RejReplay int
}

func NewGatewayCrypto(master []byte) *GatewayCrypto {
	return &GatewayCrypto{master: master, aeads: map[uint16]cipher.AEAD{}, replays: map[uint16]*replayState{}}
}

func (g *GatewayCrypto) aead(origin uint16) (cipher.AEAD, error) {
	if a, ok := g.aeads[origin]; ok {
		return a, nil
	}
	blk, err := aes.NewCipher(deriveNodeKey(g.master, origin))
	if err != nil {
		return nil, err
	}
	a, err := cipher.NewGCM(blk)
	if err != nil {
		return nil, err
	}
	g.aeads[origin] = a
	return a, nil
}

func (g *GatewayCrypto) Open(raw []byte) (*Opened, error) {
	if len(raw) < hdrLen+gcmTagLen+hopTagLen {
		return nil, errShort
	}
	hdr := raw[:hdrLen]
	origin := binary.BigEndian.Uint16(hdr[0:2])
	counter := binary.BigEndian.Uint32(hdr[2:6])
	msgType := hdr[6]
	ct := raw[hdrLen : len(raw)-hopTagLen]

	a, err := g.aead(origin)
	if err != nil {
		return nil, err
	}
	nonce := make([]byte, 12)
	binary.BigEndian.PutUint16(nonce[0:2], origin)
	binary.BigEndian.PutUint32(nonce[2:6], counter)
	pt, err := a.Open(nil, nonce, ct, hdr)
	if err != nil {
		g.RejAuth++
		return nil, errAuth
	}
	rs, ok := g.replays[origin]
	if !ok {
		rs = &replayState{}
		g.replays[origin] = rs
	}
	if !rs.accept(counter) {
		g.RejReplay++
		return nil, errReplay
	}
	return &Opened{Origin: origin, Counter: counter, MsgType: msgType, Body: pt}, nil
}

// AlertBody mirrors security.pack_alert / acoustic_stack::pack_alert (20 bytes, big endian).
type AlertBody struct {
	Class      uint8   `json:"class_id"`
	Confidence uint8   `json:"confidence_pct"`
	Seq        uint16  `json:"seq"`
	TimeMs     uint32  `json:"node_time_ms"`
	FreqHz     float32 `json:"freq_hz"`
	SNRdB      float32 `json:"snr_db"`
	BearingDeg float32 `json:"bearing_deg"`
}

func ParseAlertBody(b []byte) (AlertBody, error) {
	if len(b) != 20 {
		return AlertBody{}, errShort
	}
	return AlertBody{
		Class:      b[0],
		Confidence: b[1],
		Seq:        binary.BigEndian.Uint16(b[2:4]),
		TimeMs:     binary.BigEndian.Uint32(b[4:8]),
		FreqHz:     math.Float32frombits(binary.BigEndian.Uint32(b[8:12])),
		SNRdB:      math.Float32frombits(binary.BigEndian.Uint32(b[12:16])),
		BearingDeg: math.Float32frombits(binary.BigEndian.Uint32(b[16:20])),
	}, nil
}
