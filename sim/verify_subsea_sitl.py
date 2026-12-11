"""Deterministic model, mission and optional dashboard/MAVLink integration checks."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
import socket
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest
from urllib.request import urlopen

import numpy as np
from scipy.spatial.transform import Rotation

from core.uwmesh.docking import DockStation
from .sitl_runner import DT_S, MavlinkOutput, SwarmSimulation
from .subsea_comms_nav import AcousticChannel, Navigator, NavSample, Packet, dock_transfer, usbl_fix
from .subsea_physics import G, CadHydrostatics, Controls, OceanProfile, SubseaVehicle, coriolis_product
from .subsea_sensors import InspectionPayload, SurveySite
from .threat_forensics import Incident, hear_incident, synthetic_incident


ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.cad = CadHydrostatics.load()
        self.water = OceanProfile(current_scale=0., stratified=False)

    def test_cad_parameters_and_mass_matrix(self):
        self.assertEqual(self.cad.mass_kg, 79.43)
        self.assertEqual(CadHydrostatics.load(300).mass_kg, 75.96)
        np.testing.assert_array_equal(self.cad.cg_body_m, [0., 0., .0148])
        for trim in (-.05, 0., .05):
            matrix, cg = self.cad.mass_matrix(trim)
            np.testing.assert_allclose(matrix, matrix.T)
            self.assertGreater(np.linalg.eigvalsh(matrix).min(), 0.)
            self.assertAlmostEqual(cg[0], 10. / 79.43 * trim)
            velocity = np.array([.4, -.2, .3, .15, -.24, .39])
            self.assertAlmostEqual(velocity @ coriolis_product(matrix, velocity), 0., places=12)

    def test_vehicle_neutral_rest_and_displacement_kinematics(self):
        vehicle = SubseaVehicle(self.cad, self.water, [0., 0., 60.])
        vehicle.step(DT_S, 0., Controls())
        np.testing.assert_allclose(vehicle.position, [0., 0., 60.], atol=1e-10)
        vehicle.velocity[0] = .5
        vehicle.step(DT_S, DT_S, Controls())
        self.assertAlmostEqual(vehicle.position[0], (.5 + vehicle.velocity[0]) / 2 * DT_S, places=9)

    def test_powered_surge_vbe_glide_and_ocean_current(self):
        start = [0., 0., 60.]
        powered = SubseaVehicle(self.cad, self.water, start)
        ascent = SubseaVehicle(self.cad, self.water, start)
        descent = SubseaVehicle(self.cad, self.water, start)
        drift = SubseaVehicle(self.cad, OceanProfile(stratified=False), start)
        for index in range(500):
            t = DT_S * index
            powered.step(DT_S, t, Controls(rpm=660.))
            ascent.step(DT_S, t, Controls(vbe_m3=.00085, trim_m=-.045))
            descent.step(DT_S, t, Controls(vbe_m3=-.00085, trim_m=.045))
            drift.step(DT_S, t, Controls())
        self.assertGreater(powered.position[0], 12.)
        self.assertGreater(ascent.position[0], .5)
        self.assertLess(ascent.position[2], 58.)
        self.assertEqual(ascent.rpm, 0.)
        self.assertGreater(descent.position[2], 62.)
        self.assertGreater(drift.position[0], .12)
        self.assertGreater(OceanProfile().density(100.), OceanProfile().density(10.))

    def test_acoustic_budget_delay_queue_and_loss(self):
        short = (0., 0., 10.)
        far = (150., 0., 10.)
        channel = AcousticChannel(np.random.default_rng(42), stochastic=False)
        first = Packet(1, 2, 'data', None, 16)
        second = Packet(2, 1, 'data', None, 32)
        self.assertTrue(channel.send(0., first, short, far))
        self.assertTrue(channel.send(0., second, far, short))
        self.assertFalse(channel.send(0., first, short, (601., 0., 10.)))
        self.assertFalse(channel.send(0., first, short, far, max_wait_s=0.))
        earliest = .035 + 32 * 8 / 4800 + .1
        self.assertEqual(list(channel.receive(earliest - .001)), [])
        receptions = list(channel.receive(3.))
        self.assertEqual([r.packet for r in receptions], [first, second])
        self.assertAlmostEqual(receptions[0].arrival_s, earliest)
        self.assertGreater(receptions[1].start_s, receptions[0].arrival_s)
        fading = AcousticChannel(np.random.default_rng(42))
        for index in range(100):
            fading.send(index * 5., Packet(1, 2, 'data', None, 192), short, (595., 0., 10.))
        self.assertGreater(fading.stats['dropped'], 0)

    def test_navigation_fusion_and_gating(self):
        truth = np.array([10., 8., 30.])
        nav = Navigator(truth + [2., -2., .9], Rotation.identity())
        nav.step(NavSample(np.zeros(3), np.array([0., 0., -G]), truth[2], np.zeros(3)), DT_S)
        self.assertTrue(nav.dvl_locked)
        initial_error = np.linalg.norm(nav.state[:3] - truth)
        fix = usbl_fix(truth, [12., 12., 60.], np.random.default_rng(12))
        self.assertTrue(nav.apply_delayed_fix(fix, nav.state[:3].copy(), .35))
        self.assertLess(np.linalg.norm(nav.state[:3] - truth), .55 * initial_error)
        self.assertFalse(nav.apply_delayed_fix(replace(fix, position_ned_m=truth + 500.), nav.state[:3], .35))
        nav.step(NavSample(np.zeros(3), np.array([0., 0., -G]), truth[2], None), DT_S)
        self.assertFalse(nav.dvl_locked)
        self.assertGreater(np.linalg.eigvalsh(nav.covariance).min(), 0.)

    def test_inspection_modalities_and_visibility(self):
        site = SurveySite()
        pose = [site.anomaly_north_m, site.pipe_east_m, site.bottom_depth_m - 1.65]
        vehicle = SubseaVehicle(self.cad, self.water, pose)
        payload = InspectionPayload(site, np.random.default_rng(53))
        stream, reports = payload.sample(1., vehicle, pose, vehicle.attitude)
        sonar = stream['side_scan']
        self.assertEqual(len(sonar['port']), len(sonar['starboard']))
        self.assertTrue(all(value == 0. for distance, value in zip(sonar['slant_range_m'], sonar['port']) if distance < 1.65))
        self.assertEqual(len(stream['laser']['line_body_m']), 41)
        kinds = {report['kind'] for report in reports}
        self.assertTrue({'possible_surface_deformation', 'possible_leak_indicator'} <= kinds)
        for fixture in (replace(site, has_pipe_anomaly=False), replace(site, attenuation_per_m=5.)):
            _, clean = InspectionPayload(fixture, np.random.default_rng(53)).sample(1., vehicle, pose, vehicle.attitude)
            self.assertTrue(all(item['kind'] == 'magnetic_corridor_contact' for item in clean))
        near = [20., site.cable_east_m, 61.]
        _, contacts = payload.sample(2., SubseaVehicle(self.cad, self.water, near), near, vehicle.attitude)
        self.assertIn('survey cable', {contact['asset'] for contact in contacts})

    def test_short_range_dock_bearers(self):
        station = DockStation()
        self.assertEqual(dock_transfer(station, 1., 0.), ('optical', 200_000.))
        self.assertEqual(dock_transfer(station, .15, .51), ('inductive', 2_500.))
        self.assertEqual(dock_transfer(station, 4., 0.), (None, 0.))

    def test_incident_corroboration_and_ambiguity(self):
        rng = np.random.default_rng(908)
        for kind, cause in [('mechanical', 'environmental_or_mechanical_failure'),
                            ('marine', 'possible_marine_life_contact'), ('unknown', 'inconclusive')]:
            gasp, trace = synthetic_incident(kind, 3, [.5, 0., 0.])
            observations = {node: hear_incident(3, trace, distance, rng) for node, distance in [(1, 5.), (2, 15.)]}
            incident = Incident(3, 1., gasp, observations)
            self.assertEqual(incident.evaluate()['cause'], cause)
            self.assertFalse(replace(incident, last_gasp=None).evaluate()['corroborated'])
            self.assertFalse(replace(incident, witnesses={1: observations[1]}).evaluate()['corroborated'])


class MissionTests(unittest.TestCase):
    @staticmethod
    def run_scene(**options):
        sim = SwarmSimulation(**options)
        for _ in range(round(32. / DT_S)):
            sim.step()
        return sim.snapshot()

    def test_seeded_end_to_end(self):
        report = self.run_scene()
        self.assertEqual(report, self.run_scene())
        self.assertEqual(report['mode'], 'SITL')
        self.assertEqual(report['t'], 32.)
        self.assertTrue(all(math.isfinite(value) for uuv in report['vehicles'] for value in uuv['position_ned_m']))
        events = report['events']
        self.assertEqual([event['type'] for event in events if event['type'].startswith('dock_')], ['dock_capture', 'dock_release'])
        self.assertEqual(report['vehicles'][0]['offloaded_bytes'], 800_000)
        self.assertGreater(report['vehicles'][1]['peer_packets'], 0)
        self.assertGreater(report['vehicles'][1]['usbl_fixes'], 1)
        alert_kinds = {event['kind'] for event in events if event['type'] == 'inspection_alert'}
        self.assertTrue({'possible_surface_deformation', 'possible_leak_indicator', 'magnetic_corridor_contact'} <= alert_kinds)
        diagnostic, = [event for event in events if event['type'] == 'vehicle_diagnostic']
        self.assertEqual(diagnostic['via'], 'seabed_node')
        self.assertEqual(diagnostic['cause'], 'environmental_or_mechanical_failure')
        self.assertEqual(diagnostic['agreeing_nodes'], [1, 2])
        self.assertEqual(report['vehicles'][2]['mode'], 'lost')

    def test_acoustic_outage_blocks_uplink_but_allows_docking(self):
        report = self.run_scene(acoustic_enabled=False)
        self.assertEqual(report['acoustic']['received'], 0)
        kinds = {event['type'] for event in report['events']}
        self.assertTrue({'vehicle_unreachable', 'dock_release'} <= kinds)
        self.assertFalse({'inspection_alert', 'vehicle_diagnostic'} & kinds)
        self.assertTrue(all(vehicle['usbl_fixes'] == 0 for vehicle in report['vehicles']))


class IntegrationTests(unittest.TestCase):
    def test_mavlink_loopback(self):
        try:
            from pymavlink import mavutil
        except ImportError:
            self.skipTest('optional pymavlink is missing')
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reader:
            reader.bind(('127.0.0.1', 0))
            reader.settimeout(2.)
            output = MavlinkOutput(reader.getsockname()[1])
            try:
                output.publish(SwarmSimulation().snapshot())
                protocol = mavutil.mavlink.MAVLink(None)
                messages = [protocol.parse_char(reader.recv(300)) for _ in range(9)]
            finally:
                output.close()
        types = {'HEARTBEAT', 'ATTITUDE', 'LOCAL_POSITION_NED'}
        self.assertEqual({(msg.get_srcSystem(), msg.get_type()) for msg in messages},
                         {(node, kind) for node in [1, 2, 3] for kind in types})

    def test_rest_socketio_and_command_center(self):
        node = shutil.which('node')
        self.assertIsNotNone(node, 'Node.js is required for the dashboard integration check')
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        env = {**os.environ, 'SITL_PORT': str(port), 'SITL_PYTHON': sys.executable}
        base = f'http://127.0.0.1:{port}'
        with subprocess.Popen([node, 'sim/dashboard.cjs', '--duration', '32', '--speed', '4'],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as server:
            try:
                for _ in range(70):
                    if server.poll() is not None:
                        self.fail(server.stderr.read())
                    try:
                        with urlopen(base + '/health', timeout=.4) as response:
                            self.assertEqual(json.load(response)['mode'], 'SITL')
                        break
                    except OSError:
                        time.sleep(.1)
                else:
                    self.fail('SITL sidecar did not open its loopback port')
                program = """
                    const client = require('./command-center/frontend/node_modules/socket.io-client');
                    const s = client.io(process.argv[1], { transports: ['websocket'], reconnection: false });
                    const timer = setTimeout(() => { console.error('Socket.IO timeout'); process.exit(1); }, 21000);
                    let moving = false, inspection = false;
                    s.on('snapshot', d => { moving ||= d.t > 0 && d.topology.nodes.length === 4; });
                    s.on('event', e => { inspection ||= e.type === 'inspection_alert'; });
                    s.on('sitl', state => {
                      if (state.status !== 'finished') return;
                      if (!moving || !inspection || !state.events.some(e => e.type === 'vehicle_diagnostic')) process.exit(1);
                      clearTimeout(timer);
                      s.disconnect();
                    });
                    s.on('connect_error', e => { console.error(e.message); process.exit(1); });
                """
                subprocess.run([node, '-e', program, base], cwd=ROOT, timeout=23, check=True)
                with urlopen(base + '/api/state', timeout=3.) as response:
                    state = json.load(response)
                    self.assertEqual((state['mode'], state['status'], state['t']), ('SITL', 'finished', 32.))
                with urlopen(base + '/api/mission', timeout=3.) as response:
                    self.assertIn('vehicle', json.load(response))
                with urlopen(base + '/', timeout=3.) as response:
                    self.assertIn(b'/assets/', response.read())
                with urlopen(base + '/sitl/', timeout=3.) as response:
                    self.assertIn(b'Inspection, docking and diagnostics', response.read())
            finally:
                server.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integration', action='store_true', help='also start local dashboard and MAVLink readers')
    args = parser.parse_args()
    cases = [ModelTests, MissionTests]
    if args.integration:
        cases.append(IntegrationTests)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(case) for case in cases)
    return not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == '__main__':
    sys.exit(main())
