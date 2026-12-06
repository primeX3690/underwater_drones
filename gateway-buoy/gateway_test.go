package main

import (
	"encoding/hex"
	"testing"
	"time"
)

const (
	katMaster = "1111111111111111111111111111111111111111111111111111111111111111"
	katPacket = "01c40000000101beefffa2e958f4ece6063fa0d793784937ad0de93e490553210870fb36e8fd67fbc44b058e0c7c35"
)

func mustHex(t *testing.T, s string) []byte {
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// The packet below was produced by the Python reference (core/uwmesh/security.py).
func TestOpensPythonPacket(t *testing.T) {
	gc := NewGatewayCrypto(mustHex(t, katMaster))
	o, err := gc.Open(mustHex(t, katPacket))
	if err != nil {
		t.Fatalf("open failed: %v", err)
	}
	if o.Origin != 452 || o.Counter != 1 || o.MsgType != msgAlert {
		t.Fatalf("bad header %+v", o)
	}
	b, err := ParseAlertBody(o.Body)
	if err != nil || b.Class != 3 || b.Confidence != 97 || b.TimeMs != 123456 || b.FreqHz != 50.0 || b.SNRdB != 14.0 {
		t.Fatalf("bad body %+v err=%v", b, err)
	}
}

func TestReplayAndTamperRejected(t *testing.T) {
	gc := NewGatewayCrypto(mustHex(t, katMaster))
	pkt := mustHex(t, katPacket)
	if _, err := gc.Open(pkt); err != nil {
		t.Fatal(err)
	}
	if _, err := gc.Open(pkt); err != errReplay {
		t.Fatalf("want replay, got %v", err)
	}
	bad := append([]byte{}, pkt...)
	bad[9] ^= 1
	if _, err := NewGatewayCrypto(mustHex(t, katMaster)).Open(bad); err != errAuth {
		t.Fatalf("want auth failure, got %v", err)
	}
}

func TestGatewayFusesContacts(t *testing.T) {
	g := NewGateway(mustHex(t, katMaster), NewGPSModule(8.4, 76.9))
	ev, err := g.Ingest(mustHex(t, katPacket), time.Unix(1000, 0))
	if err != nil || ev.ContactID != 1 || ev.Class != "submarine" || ev.PosSource != "deployment-survey" {
		t.Fatalf("unexpected %+v %v", ev, err)
	}
}

func TestParseGGA(t *testing.T) {
	la, lo, ok := ParseGGA("$GPGGA,123519,0824.000,N,07654.000,E,1,08,0.9,10.0,M,0.0,M,,*47")
	if !ok || la < 8.39 || la > 8.41 || lo < 76.89 || lo > 76.91 {
		t.Fatalf("got %v %v %v", la, lo, ok)
	}
	if _, _, ok := ParseGGA("$GPGGA,123519,,,,,0,00,,,M,,M,,*47"); ok {
		t.Fatal("no-fix sentence must be rejected")
	}
}
