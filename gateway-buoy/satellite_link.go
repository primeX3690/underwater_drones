// gateway-buoy/satellite_link.go
// Uplink abstraction. A military SATCOM modem driver (GSAT-7A / Rukmini terminal) implements Uplink on
// real hardware; here we ship a logging uplink and an HTTP uplink to the command-centre backend.
// The buoy is the one part that is NOT silent/invisible, so uplink is store-and-forward in short bursts.
package main

import (
	"bytes"
	"fmt"
	"net/http"
	"time"
)

type Uplink interface {
	Send(payload []byte) error
}

type LogUplink struct{ SatelliteID string }

func (l LogUplink) Send(p []byte) error {
	fmt.Printf("[Uplink %s] %d bytes: %s\n", l.SatelliteID, len(p), string(p))
	return nil
}

type HTTPUplink struct {
	URL    string
	Client *http.Client
}

func NewHTTPUplink(url string) *HTTPUplink {
	return &HTTPUplink{URL: url, Client: &http.Client{Timeout: 5 * time.Second}}
}

func (h *HTTPUplink) Send(p []byte) error {
	resp, err := h.Client.Post(h.URL, "application/json", bytes.NewReader(p))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		return fmt.Errorf("command centre returned %s", resp.Status)
	}
	return nil
}
