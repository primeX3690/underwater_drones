"""Headless deterministic inspection SITL and optional loopback MAVLink output."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import heapq
import json
import math
import sys
import time

import numpy as np

from core.uwmesh.docking import DockStation
from core.uwmesh.glider import GliderSpec
from .subsea_comms_nav import (AcousticChannel, NavSensors, Navigator, Packet, SEABED_NODE,
                              SOUND_SPEED_MPS, dock_transfer, usbl_fix)
from .subsea_physics import G, CadHydrostatics, Controls, OceanProfile, SubseaVehicle
from .subsea_sensors import InspectionPayload, SurveySite
from .threat_forensics import Incident, hear_incident, synthetic_incident


DT_S = .05
SITE_SIZE_M = 100.
BEACON = (29., 39., 63.2)
DOCK = (16., 30., 62.5)
BATTERY_WH = GliderSpec().battery_wh
DOCK_RELEASE_WH = BATTERY_WH * .97


@dataclass
class Drone:
    node: int
    vehicle: SubseaVehicle
    navigator: Navigator
    nav_sensors: NavSensors
    payload: InspectionPayload
    mode: str
    battery_wh: float
    backlog_bytes: float = 0.
    offloaded_bytes: float = 0.
    dock_bearer: str | None = None
    peer_packets: int = 0
    latest_sensor: dict | None = None


class SwarmSimulation:
    def __init__(self, count: int = 3, seed: int = 7, rating_m: int = 500,
                 incident: str = 'mechanical', acoustic_enabled: bool = True,
                 stochastic_channel: bool = True, site: SurveySite | None = None):
        if not 1 <= count <= 8:
            raise ValueError('count must be 1–8')
        if incident not in ('none', 'mechanical', 'marine', 'unknown'):
            raise ValueError('unknown incident fixture')
        self.site = site or SurveySite()
        self.cad, self.ocean = CadHydrostatics.load(rating_m), OceanProfile()
        self.station = DockStation()
        self.incident_fixture = incident
        self.tick = 0
        self._event_id = 0
        self.events: deque[dict] = deque(maxlen=200)
        self._audible = []
        self._incidents: dict[int, Incident] = {}
        self._closed_incidents = set()
        self._silence_reported = set()
        self._last_contact = dict.fromkeys(range(1, count + 1), 0.)
        self._alert_times: dict[tuple[int, str], float] = {}
        seeds = np.random.SeedSequence(seed).spawn(3 + 2 * count)
        self.channel = AcousticChannel(np.random.default_rng(seeds[0]),
                                       enabled=acoustic_enabled, stochastic=stochastic_channel)
        self.usbl_rng = np.random.default_rng(seeds[1])
        self.hearing_rng = np.random.default_rng(seeds[2])
        self.drones: dict[int, Drone] = {}
        for node in range(1, count + 1):
            if node == 1:
                position, mode = (DOCK[0] - .14, DOCK[1], DOCK[2]), 'approach_dock'
            elif node == 2:
                position, mode = (18., self.site.pipe_east_m, self.site.bottom_depth_m - 1.65), 'powered_inspection'
            else:
                position = (19. + (node - 3) * 1.5, self.site.cable_east_m - (node - 3) * 3., 61.)
                mode = 'glide'
            vehicle = SubseaVehicle(self.cad, self.ocean, position)
            surveyed_position = np.asarray(position) + [.45, -.30, .04]
            nav = Navigator(surveyed_position, vehicle.attitude)
            sensors = NavSensors(np.random.default_rng(seeds[2 * node + 1]))
            payload = InspectionPayload(self.site, np.random.default_rng(seeds[2 * node + 2]))
            charge = DOCK_RELEASE_WH - .90 if node == 1 else BATTERY_WH * .75
            self.drones[node] = Drone(node, vehicle, nav, sensors, payload, mode, charge,
                                      backlog_bytes=800_000. if node == 1 else 0.)

    @property
    def now(self) -> float:
        return self.tick * DT_S

    def event(self, event_type: str, node: int, **details) -> None:
        self._event_id += 1
        self.events.append(dict(id=self._event_id, type=event_type, source='SITL', t=self.now,
                                node=node, **details))

    def step(self) -> None:
        self.tick += 1
        now = self.now
        if self.incident_fixture != 'none' and len(self.drones) >= 3 and self.tick == 280:
            self._lose(self.drones[max(self.drones)], self.incident_fixture)
        docked = sum(drone.mode == 'charging' for drone in self.drones.values())
        for drone in self.drones.values():
            if drone.mode == 'lost':
                continue
            if drone.mode == 'approach_dock' and docked < self.station.slots and self._capture_dock(drone):
                docked += 1
            if drone.mode == 'charging':
                self._charge(drone)
                if drone.mode != 'charging':
                    docked -= 1
            else:
                self._move(drone)
            if drone.mode == 'lost':
                continue
            drone.navigator.step(drone.nav_sensors.sample(drone.vehicle,
                self.site.bottom_depth_m - drone.vehicle.position[2]), DT_S)
            if self.tick % 20 == 0 and drone.mode in ('glide', 'powered_inspection'):
                self._inspect(drone)
            if self.tick % 240 == 20 + 25 * (drone.node - 1):
                self._query_beacon(drone)
            if self.tick % 200 == 55 + 16 * (drone.node - 1) and len(self.drones) > 1:
                peer = self.drones[drone.node % len(self.drones) + 1]
                if peer.mode != 'lost':
                    self._send(drone.node, peer.node, 'peer_status', {'battery_wh': drone.battery_wh}, 16)
        while self._audible and self._audible[0][0] <= now:
            _, witness_id, incident_id, distance, trace = heapq.heappop(self._audible)
            if self.drones[witness_id].mode != 'lost':
                observation = hear_incident(incident_id, trace, distance, self.hearing_rng)
                self._send(witness_id, SEABED_NODE, 'hydrophone', observation, 24)
        for reception in self.channel.receive(now):
            self._receive(reception.packet, reception.snr_db)
        self._finish_incidents()

    def _capture_dock(self, drone: Drone) -> bool:
        vehicle = drone.vehicle
        distance = math.dist(vehicle.position, DOCK)
        pointing = math.acos(float(np.clip(vehicle.attitude.as_matrix()[0, 0], -1., 1.)))
        if distance > .20 or pointing > .25 or np.linalg.norm(vehicle.velocity[:3]) > .20:
            return False
        drone.mode = 'charging'
        vehicle.velocity.fill(0.)
        vehicle.rpm = vehicle.power_w = 0.
        vehicle.specific_force = -vehicle.attitude.inv().apply([0., 0., G])
        self.event('dock_capture', drone.node, range_m=distance, station='dock_station')
        return True

    def _charge(self, drone: Drone) -> None:
        distance = math.dist(drone.vehicle.position, DOCK)
        angle = math.acos(float(np.clip(drone.vehicle.attitude.as_matrix()[0, 0], -1., 1.)))
        bearer, rate = dock_transfer(self.station, distance, angle)
        drone.dock_bearer = bearer
        transferred = min(drone.backlog_bytes, rate * DT_S)
        drone.backlog_bytes -= transferred
        drone.offloaded_bytes += transferred
        if distance <= .25 and angle <= .55:
            drone.battery_wh = min(BATTERY_WH, drone.battery_wh + self.station.charge_w * self.station.coupler_eff * DT_S / 3600.)
        if drone.battery_wh >= DOCK_RELEASE_WH and drone.backlog_bytes == 0.:
            drone.mode, drone.dock_bearer = 'powered_inspection', None
            self.event('dock_release', drone.node, battery_wh=drone.battery_wh,
                       offloaded_bytes=int(drone.offloaded_bytes), station='dock_station')

    def _move(self, drone: Drone) -> None:
        vehicle = drone.vehicle
        if drone.mode == 'glide':
            # Alternating volume and longitudinal trim on a short demonstration cycle.
            sign = 1. if (self.now + drone.node) % 52. < 26. else -1.
            control = Controls(vbe_m3=.00085 * sign, trim_m=-.04 * sign)
        elif drone.mode == 'approach_dock':
            control = Controls(rpm=150.)
        else:
            # A local depth-hold controller consumes the navigation estimate.
            target_depth = self.site.bottom_depth_m - 1.65
            depth_error = drone.navigator.state[2] - target_depth
            volume = (self.cad.mass_kg / self.ocean.density(drone.navigator.state[2])
                      - self.cad.displacement_m3 + .0013 * depth_error + .007 * drone.navigator.state[5])
            control = Controls(rpm=660., vbe_m3=volume)
        vehicle.step(DT_S, self.now - DT_S, control)
        drone.battery_wh = max(0., drone.battery_wh - vehicle.power_w * DT_S / 3600.)
        if drone.battery_wh == 0. or not .3 <= vehicle.position[2] <= self.site.bottom_depth_m - .3:
            self._lose(drone, 'mechanical')

    def _inspect(self, drone: Drone) -> None:
        stream, candidates = drone.payload.sample(self.now, drone.vehicle, drone.navigator.state[:3],
                                                   drone.navigator.attitude)
        drone.latest_sensor = stream
        drone.backlog_bytes += 4096.
        for candidate in candidates:
            key = (drone.node, candidate['kind'])
            if self.now - self._alert_times.get(key, -math.inf) >= 12.:
                if self._send(drone.node, SEABED_NODE, 'inspection', candidate, 44):
                    self._alert_times[key] = self.now

    def _query_beacon(self, drone: Drone) -> None:
        # Simulator metadata retains the sample pose outside the on-wire byte model.
        data = (self.now, drone.navigator.state[:3].copy(), drone.vehicle.position.copy())
        self._send(drone.node, SEABED_NODE, 'usbl_query', data, 12)

    def _send(self, sender: int, receiver: int, kind: str, data, size: int) -> bool:
        def location(node):
            return BEACON if node == SEABED_NODE else self.drones[node].vehicle.position

        return self.channel.send(self.now, Packet(sender, receiver, kind, data, size),
                                 location(sender), location(receiver))

    def _receive(self, packet: Packet, snr_db: float) -> None:
        if packet.receiver == SEABED_NODE:
            self._last_contact[packet.sender] = self.now
            self._silence_reported.discard(packet.sender)
        elif self.drones[packet.receiver].mode == 'lost':
            return
        if packet.kind == 'usbl_query':
            measured_at, estimate, position = packet.data
            fix = usbl_fix(position, BEACON, self.usbl_rng)
            self._send(SEABED_NODE, packet.sender, 'usbl_fix', (measured_at, estimate, fix), 28)
        elif packet.kind == 'usbl_fix':
            measured_at, estimate, fix = packet.data
            self.drones[packet.receiver].navigator.apply_delayed_fix(fix, estimate, self.now - measured_at)
        elif packet.kind == 'peer_status':
            self.drones[packet.receiver].peer_packets += 1
        elif packet.kind == 'inspection':
            self.event('inspection_alert', packet.sender, via='seabed_node', snr_db=snr_db, **packet.data)
        elif packet.kind in ('last_gasp', 'hydrophone'):
            incident_id = packet.data.incident_id
            if incident_id in self._closed_incidents:
                return
            incident = self._incidents.setdefault(incident_id, Incident(incident_id, self.now))
            if packet.kind == 'last_gasp':
                incident.last_gasp = packet.data
            else:
                incident.witnesses[packet.sender] = packet.data

    def _lose(self, drone: Drone, kind: str) -> None:
        drone.mode = 'lost'
        drone.dock_bearer = None
        gasp, trace = synthetic_incident(kind, drone.node, drone.vehicle.velocity[:3])
        self._send(drone.node, SEABED_NODE, 'last_gasp', gasp, 24)
        for witness in self.drones.values():
            distance = math.dist(witness.vehicle.position, drone.vehicle.position)
            if witness.mode != 'lost' and distance <= 100.:
                heard_at = self.now + distance / SOUND_SPEED_MPS + .50
                heapq.heappush(self._audible, (heard_at, witness.node, drone.node, distance, trace))

    def _finish_incidents(self) -> None:
        for incident_id, incident in list(self._incidents.items()):
            if self.now - incident.when_s >= 8.:
                self.event('vehicle_diagnostic', incident.node, via='seabed_node', **incident.evaluate())
                self._closed_incidents.add(incident_id)
                del self._incidents[incident_id]
        for node, last_contact in self._last_contact.items():
            if (node not in self._closed_incidents and node not in self._incidents
                    and node not in self._silence_reported and self.now - last_contact > 22.):
                self._silence_reported.add(node)
                self.event('vehicle_unreachable', node, via='seabed_node')

    def snapshot(self) -> dict:
        nodes = []
        vehicles = []
        for drone in self.drones.values():
            nav, vehicle = drone.navigator, drone.vehicle
            north, east, depth = nav.state[:3].tolist()
            nodes.append(dict(id=drone.node, x=east, y=north, z=depth, alive=drone.mode != 'lost'))
            vehicles.append(dict(id=drone.node, mode=drone.mode, position_ned_m=vehicle.position.tolist(),
                                 navigation_ned_m=nav.state[:3].tolist(), velocity_ned_mps=nav.state[3:].tolist(),
                                 nav_sigma_m=np.sqrt(nav.covariance.diagonal()[:3]).tolist(),
                                 rpy_rad=nav.attitude.as_euler('xyz').tolist(), body_rates_rad_s=vehicle.velocity[3:].tolist(),
                                 dvl_lock=nav.dvl_locked, usbl_fixes=nav.usbl_fixes, peer_packets=drone.peer_packets,
                                 rpm=vehicle.rpm, vbe_l=vehicle.vbe_m3 * 1000., power_w=vehicle.power_w,
                                 battery_wh=drone.battery_wh, battery_pct=100. * drone.battery_wh / BATTERY_WH,
                                 dock_bearer=drone.dock_bearer, offloaded_bytes=int(drone.offloaded_bytes),
                                 backlog_bytes=int(drone.backlog_bytes), sensors=drone.latest_sensor))
        north, east, depth = BEACON
        nodes.append(dict(id=SEABED_NODE, x=east, y=north, z=depth, alive=True, gateway=True))
        return dict(mode='SITL', t=self.now, mass_kg=self.cad.mass_kg, topology=dict(nodes=nodes,
                    width_m=SITE_SIZE_M, height_m=SITE_SIZE_M), vehicles=vehicles, contacts=[], events=list(self.events),
                    bottom_depth_m=self.site.bottom_depth_m, dock_position_ned_m=DOCK,
                    acoustic=dict(self.channel.stats))


class MavlinkOutput:
    """One MAVLink system ID per simulated vehicle, with an outbound local UDP feed."""

    def __init__(self, port: int):
        from pymavlink import mavutil

        self.link = mavutil.mavlink_connection(f'udpout:127.0.0.1:{port}', source_component=1)
        self.protocol = mavutil.mavlink

    def publish(self, snapshot: dict) -> None:
        mav = self.link.mav
        now_ms = int(1000. * snapshot['t']) & 0xffffffff
        for vehicle in snapshot['vehicles']:
            mav.srcSystem = vehicle['id']
            status = self.protocol.MAV_STATE_CRITICAL if vehicle['mode'] == 'lost' else self.protocol.MAV_STATE_ACTIVE
            mav.heartbeat_send(self.protocol.MAV_TYPE_SUBMARINE, self.protocol.MAV_AUTOPILOT_INVALID, 0, 0, status)
            mav.local_position_ned_send(now_ms, *vehicle['navigation_ned_m'], *vehicle['velocity_ned_mps'])
            mav.attitude_send(now_ms, *vehicle['rpy_rad'], *vehicle['body_rates_rad_s'])

    def close(self) -> None:
        self.link.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, choices=range(1, 9), default=3)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--rating', type=int, choices=(300, 500), default=500)
    parser.add_argument('--incident', choices=('none', 'mechanical', 'marine', 'unknown'), default='mechanical')
    parser.add_argument('--duration', type=float, default=45., help='simulation seconds; 0 runs until stopped')
    parser.add_argument('--speed', type=float, default=1., help='simulation seconds per wall second; 0 runs unpaced')
    parser.add_argument('--jsonl', action='store_true', help='output one SITL snapshot per simulated second')
    parser.add_argument('--mavlink-port', type=int, help='optional outbound loopback UDP port (requires pymavlink)')
    args = parser.parse_args()
    if not all(math.isfinite(n) and n >= 0. for n in (args.duration, args.speed)) or args.seed < 0:
        parser.error('duration, speed and seed must be finite and non-negative')
    if args.mavlink_port is not None and not 1 <= args.mavlink_port <= 65535:
        parser.error('MAVLink port must be in 1–65535')
    mav = None
    if args.mavlink_port is not None:
        try:
            mav = MavlinkOutput(args.mavlink_port)
        except ImportError:
            parser.error('install pymavlink to use --mavlink-port')
    simulation = SwarmSimulation(args.count, args.seed, args.rating, args.incident)
    ticks = math.ceil(args.duration / DT_S)
    started = time.monotonic()
    try:
        while True:
            done = ticks > 0 and simulation.tick >= ticks
            if simulation.tick % 20 == 0 or done:
                state = simulation.snapshot()
                if mav:
                    mav.publish(state)
                if args.jsonl:
                    print(json.dumps(state, separators=(',', ':'), allow_nan=False), flush=True)
                elif done:
                    print(json.dumps(state, indent=2, allow_nan=False))
            if done:
                break
            simulation.step()
            if args.speed:
                delay = started + simulation.now / args.speed - time.monotonic()
                if delay > 0.:
                    time.sleep(delay)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 1
    finally:
        if mav:
            mav.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
