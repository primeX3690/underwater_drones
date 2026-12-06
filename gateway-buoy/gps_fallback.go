// gateway-buoy/gps_fallback.go
// Real GPS handling. The old code hard-coded 12.9716, 80.2594 (a spot in Chennai city, not at sea) for
// every alert. Now: NMEA $GPGGA/$GNGGA parsing from the buoy's receiver, with the last good fix cached and
// a surveyed deployment position (GATEWAY_LAT/GATEWAY_LON) as the fallback when satellites are lost.
package main

import (
	"strconv"
	"strings"
	"sync"
)

type GPSModule struct {
	mu       sync.Mutex
	lat, lon float64
	hasFix   bool
	Source   string // "gps" or "deployment-survey"
}

func NewGPSModule(surveyLat, surveyLon float64) *GPSModule {
	return &GPSModule{lat: surveyLat, lon: surveyLon, Source: "deployment-survey"}
}

// ParseGGA parses a $xxGGA sentence. ok=false when the sentence is malformed or has no fix.
func ParseGGA(line string) (lat, lon float64, ok bool) {
	if i := strings.Index(line, "*"); i >= 0 {
		line = line[:i]
	}
	f := strings.Split(strings.TrimSpace(line), ",")
	if len(f) < 7 || !(strings.HasSuffix(f[0], "GGA")) {
		return 0, 0, false
	}
	if q, err := strconv.Atoi(f[6]); err != nil || q == 0 {
		return 0, 0, false
	}
	la, ok1 := dm(f[2], 2)
	lo, ok2 := dm(f[4], 3)
	if !ok1 || !ok2 {
		return 0, 0, false
	}
	if f[3] == "S" {
		la = -la
	}
	if f[5] == "W" {
		lo = -lo
	}
	return la, lo, true
}

// dm converts ddmm.mmmm / dddmm.mmmm to decimal degrees.
func dm(s string, degDigits int) (float64, bool) {
	if len(s) < degDigits+2 {
		return 0, false
	}
	d, err1 := strconv.ParseFloat(s[:degDigits], 64)
	m, err2 := strconv.ParseFloat(s[degDigits:], 64)
	if err1 != nil || err2 != nil {
		return 0, false
	}
	return d + m/60.0, true
}

func (g *GPSModule) Feed(nmea string) {
	if la, lo, ok := ParseGGA(nmea); ok {
		g.mu.Lock()
		g.lat, g.lon, g.hasFix, g.Source = la, lo, true, "gps"
		g.mu.Unlock()
	}
}

func (g *GPSModule) Position() (lat, lon float64, source string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.lat, g.lon, g.Source
}
