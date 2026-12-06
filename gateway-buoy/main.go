// gateway-buoy/main.go
// Receives acoustic-modem datagrams on UDP, authenticates + decrypts them (AES-256-GCM), drops replays,
// fuses repeat alerts into one contact, stamps the REAL buoy position, and forwards in bursts.
package main

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"os"
	"strconv"
	"sync"
	"time"
)

var classNames = map[uint8]string{0: "ambient", 1: "biologic", 2: "surface_ship", 3: "submarine"}

type Event struct {
	Type        string  `json:"type"`
	Node        uint16  `json:"node"`
	Class       string  `json:"class,omitempty"`
	Confidence  uint8   `json:"confidence_pct,omitempty"`
	FreqHz      float32 `json:"freq_hz,omitempty"`
	SNRdB       float32 `json:"snr_db,omitempty"`
	BearingDeg  float32 `json:"bearing_deg,omitempty"`
	NodeTimeMs  uint32  `json:"node_time_ms,omitempty"`
	ContactID   int     `json:"contact_id,omitempty"`
	Priority    string  `json:"priority,omitempty"`
	GatewayLat  float64 `json:"gateway_lat"`
	GatewayLon  float64 `json:"gateway_lon"`
	PosSource   string  `json:"position_source"`
	ReceivedUTC string  `json:"received_utc"`
}

type contact struct {
	id    int
	first time.Time
	class string
	nodes map[uint16]bool
}

type Gateway struct {
	mu       sync.Mutex
	crypto   *GatewayCrypto
	gps      *GPSModule
	queue    []Event
	contacts []*contact
	lastSeen map[uint16]time.Time
	fuseWin  time.Duration
}

func NewGateway(master []byte, gps *GPSModule) *Gateway {
	return &Gateway{crypto: NewGatewayCrypto(master), gps: gps, lastSeen: map[uint16]time.Time{}, fuseWin: 30 * time.Minute}
}

func (g *Gateway) Ingest(raw []byte, now time.Time) (*Event, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	o, err := g.crypto.Open(raw)
	if err != nil {
		return nil, err
	}
	g.lastSeen[o.Origin] = now
	lat, lon, src := g.gps.Position()
	ev := Event{Node: o.Origin, GatewayLat: lat, GatewayLon: lon, PosSource: src, ReceivedUTC: now.UTC().Format(time.RFC3339)}
	switch o.MsgType {
	case msgCheckin:
		ev.Type = "checkin"
		return &ev, nil // not forwarded: keeps the satellite link quiet
	case msgLastGasp:
		ev.Type, ev.Priority = "node_last_gasp", "MEDIUM"
	case msgAlert:
		b, err := ParseAlertBody(o.Body)
		if err != nil {
			return nil, err
		}
		ev.Type, ev.Class, ev.Confidence = "alert", classNames[b.Class], b.Confidence
		ev.FreqHz, ev.SNRdB, ev.BearingDeg, ev.NodeTimeMs, ev.Priority = b.FreqHz, b.SNRdB, b.BearingDeg, b.TimeMs, "HIGH"
		ev.ContactID = g.fuse(o.Origin, ev.Class, now)
	default:
		return nil, errShort
	}
	g.queue = append(g.queue, ev)
	return &ev, nil
}

func (g *Gateway) fuse(node uint16, class string, now time.Time) int {
	for i := len(g.contacts) - 1; i >= 0; i-- {
		c := g.contacts[i]
		if c.class == class && now.Sub(c.first) <= g.fuseWin {
			c.nodes[node] = true
			return c.id
		}
	}
	c := &contact{id: len(g.contacts) + 1, first: now, class: class, nodes: map[uint16]bool{node: true}}
	g.contacts = append(g.contacts, c)
	return c.id
}

// SilentNodes: nodes expected but not heard for longer than maxSilence (check-ins are every 12 h).
func (g *Gateway) SilentNodes(expected []uint16, now time.Time, maxSilence time.Duration) []uint16 {
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []uint16
	for _, id := range expected {
		if t, ok := g.lastSeen[id]; !ok || now.Sub(t) > maxSilence {
			out = append(out, id)
		}
	}
	return out
}

func (g *Gateway) Flush(up Uplink) {
	g.mu.Lock()
	batch := g.queue
	g.queue = nil
	g.mu.Unlock()
	for _, ev := range batch {
		data, _ := json.Marshal(ev)
		if err := up.Send(data); err != nil {
			log.Printf("[Uplink] failed (%v) - re-queued", err)
			g.mu.Lock()
			g.queue = append(g.queue, ev)
			g.mu.Unlock()
		}
	}
}

func envFloat(k string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(k), 64); err == nil {
		return v
	}
	return def
}

func main() {
	keyHex := os.Getenv("MESH_MASTER_KEY_HEX")
	master, err := hex.DecodeString(keyHex)
	if err != nil || len(master) != 32 {
		log.Fatalf("MESH_MASTER_KEY_HEX must be 64 hex chars (32-byte master key); got %d bytes", len(master))
	}
	gps := NewGPSModule(envFloat("GATEWAY_LAT", 0), envFloat("GATEWAY_LON", 0))
	gw := NewGateway(master, gps)

	var up Uplink = LogUplink{SatelliteID: "GSAT-7A-RUKMINI"}
	if u := os.Getenv("COMMAND_CENTER_URL"); u != "" {
		up = NewHTTPUplink(u)
	}
	burst := time.Duration(envFloat("UPLINK_BURST_SECONDS", 30)) * time.Second
	go func() {
		for range time.Tick(burst) {
			gw.Flush(up)
		}
	}()

	conn, err := net.ListenUDP("udp", &net.UDPAddr{Port: 9090, IP: net.ParseIP("0.0.0.0")})
	if err != nil {
		log.Fatalf("[Gateway] cannot bind modem socket: %v", err)
	}
	defer conn.Close()
	fmt.Println("[Gateway Buoy] listening for acoustic modem datagrams on :9090 (uplink burst", burst, ")")

	buf := make([]byte, 1024)
	for {
		n, _, err := conn.ReadFromUDP(buf)
		if err != nil {
			log.Printf("[Gateway] read error: %v", err)
			continue
		}
		raw := make([]byte, n)
		copy(raw, buf[:n])
		if ev, err := gw.Ingest(raw, time.Now()); err != nil {
			log.Printf("[Gateway] dropped packet: %v", err)
		} else if ev.Type == "alert" {
			log.Printf("[Gateway] ALERT node #%d class=%s contact=%d", ev.Node, ev.Class, ev.ContactID)
		}
	}
}
