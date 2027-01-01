#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for hardware ownership, temperature and service behaviour."""

from __future__ import annotations

import errno
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from unittest import mock

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERVER = os.path.join(ROOT, "package", "app", "server")
sys.path.insert(0, SERVER)

import fanconfig  # noqa: E402
import fancontrold  # noqa: E402
import fandiag  # noqa: E402
import fanhardware  # noqa: E402
import hardwareid  # noqa: E402
import test_hba_temp as hba  # noqa: E402


class _NoEnableChannel:
    def __init__(self):
        self.index = 1
        self.enable_supported = False
        self.profile = fanhardware.profile_for("qnap8528")
        self.duties = []

    def set_auto(self):
        raise OSError(errno.ENOTSUP, "no enable")

    def write_enable(self, _value):
        raise AssertionError("write_enable must not be called when enable_supported is False")

    def write_duty(self, value):
        self.duties.append(value)


class ControlSafetyTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.ctrl = fancontrold.Controller(
            os.path.join(directory.name, "config.json"), lambda _: None)
        self.ch = _NoEnableChannel()
        self.ch.controllable = True
        self.ch.enable = None
        self.ch.duty = 120
        self.ctrl.channels = {1: self.ch}
        self.ctrl.ownership_path = os.path.join(directory.name, "fan-ownership.json")
        self.ctrl.config = fanconfig.normalise({
            "sources": {"hdd": False},
            "fans": [{"channel": 1, "mode": "manual", "manual_duty": 72}],
        })
        self.enterContext(mock.patch.object(fanhardware, "read_cpu", return_value=(30, "CPU")))
        self.boot_id = str(uuid.uuid4())
        read_text = fanhardware.read_text

        def read_with_boot_id(path, limit=None):
            if path == "/proc/sys/kernel/random/boot_id":
                return self.boot_id
            return read_text(path, limit)

        self.enterContext(mock.patch.object(fanhardware, "read_text", read_with_boot_id))

    def test_stale_tick_cannot_write_after_config_or_channel_change(self):
        for change in ("config", "channels", "stop"):
            with self.subTest(change=change):
                self.ctrl.stop_event.clear()
                self.ctrl.channels = {1: self.ch}
                self.ctrl.config = fanconfig.normalise({"fans": [{"channel": 1}]})
                def replace_during_poll():
                    if change == "channels":
                        self.ctrl.channels = {}
                    elif change == "stop":
                        self.ctrl.stop_event.set()
                    else:
                        self.ctrl.apply_config({"fans": []})
                with mock.patch.object(self.ctrl, "_read_sources", replace_during_poll):
                    self.ctrl.tick()
                self.assertEqual(self.ch.duties, [])

    def test_writes_cannot_overlap_probe_or_config_release(self):
        c = self.ctrl
        entered, release, probing = threading.Event(), threading.Event(), threading.Event()
        def write(duty):
            entered.set()
            release.wait(3)
            self.ch.duties.append(duty)
        def probe(*args, **kwargs):
            probing.set()
            release.wait(3)
            return []
        with mock.patch.object(self.ch, "write_duty", write), \
                mock.patch.object(fanhardware, "probe_channels", probe), \
                ThreadPoolExecutor(2) as workers:
            tick = workers.submit(c.tick)
            self.assertTrue(entered.wait(2))
            other = workers.submit(c.probe)
            try:
                self.assertFalse(probing.wait(0.45))
            finally:
                release.set()
            tick.result(3)
            other.result(3)
            self.assertTrue(probing.is_set())
            c.tick()
            release.clear()
            probing.clear()
            other = workers.submit(c.probe)
            self.assertTrue(probing.wait(2))
            apply = workers.submit(c.apply_config, {"fans": []})
            try:
                self.assertRaises(TimeoutError, apply.result, 0.15)
            finally:
                release.set()
            other.result(3)
            apply.result(3)
            self.assertEqual(self.ch.duties[-1], self.ch.duty)

    def test_failed_release_does_not_skip_later_channels_or_change_driver(self):
        c = self.ctrl
        c.driver_preference = "fnos"
        c.chip = "mock"
        c.config["driver_preference"] = c.driver_preference
        fanconfig.save(c.config_path, c.config)
        c.channels = {i: mock.Mock(index=i, controllable=True) for i in (1, 2, 3)}
        for action in ("driver", "remove", "rescan"):
            with self.subTest(action=action):
                c.original = {i: (1, 100) for i in c.channels}
                c._record_ownership(c.original)
                c.applied = dict.fromkeys(c.channels, "manual")
                with mock.patch.object(fanhardware, "restore_channel",
                                       side_effect=["auto", OSError("fault"), "auto"]) as restore, \
                        mock.patch.object(c, "_refresh_hardware_locked") as scan:
                    with self.assertRaises(OSError):
                        if action == "driver":
                            c.set_driver_preference("software")
                        elif action == "remove":
                            c.apply_config(dict(c.config, fans=[]))
                        else:
                            c.refresh_hardware()
                    scan.assert_not_called()
                self.assertEqual([call.args[0].index for call in restore.call_args_list], [1, 2, 3])
                self.assertEqual(c.driver_preference, "fnos")
                self.assertEqual(fanconfig.load(c.config_path)["driver_preference"], "fnos")
                self.assertEqual(set(c.original), {2})
                with open(c.ownership_path) as handle:
                    record = json.load(handle)
                self.assertEqual((record["channels"], record["driver"]), ([2], "fnos"))
                self.assertNotEqual(c.applied.get(1), "manual")
                self.assertNotEqual(c.applied.get(3), "manual")
                self.assertFalse(c.paused.is_set())

    def test_monitor_only_is_never_claimed(self):
        self.ch.controllable = False
        for enabled in (False, True):
            self.ctrl.config["enabled"] = enabled
            self.ctrl.tick()
        self.assertEqual(self.ch.duties, [])
        self.assertFalse(self.ctrl.original)
        self.assertFalse(os.path.exists(self.ctrl.ownership_path))

    def test_shutdown_rejects_queued_hardware_actions(self):
        c = self.ctrl
        with mock.patch.object(fanhardware, "close_active_controller"):
            c.shutdown()
        with mock.patch.object(fanhardware, "probe_channels", return_value=[]) as probe, \
                mock.patch.object(c, "_refresh_hardware_locked") as scan, \
                mock.patch.object(fanhardware, "reset_hardware_identity"):
            for action in (c.probe, c.restore_auto, c.refresh_hardware,
                           lambda: c.set_driver_preference("software"), lambda: c.apply_config(c.config)):
                with self.subTest(action=action), self.assertRaises(OSError):
                    action()
            probe.assert_not_called()
            scan.assert_not_called()
        self.assertFalse(self.ch.duties)

    def test_restore_auto_reports_partial_failure_and_keeps_failed_channel(self):
        c = self.ctrl
        c.tick()
        other = mock.Mock(index=2, controllable=True)
        c.channels[2] = other
        with mock.patch.object(self.ch, "write_duty", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                c.restore_auto()
        self.assertFalse(c.config["enabled"])
        other.set_auto.assert_called_once()
        with open(c.ownership_path) as handle:
            self.assertEqual(json.load(handle)["channels"], [1])

    def test_failed_probe_restore_keeps_only_affected_channel_and_retries(self):
        c = self.ctrl
        c.config["fans"] = []
        self.ch.rpm, self.ch.temp_sel, self.ch.temp_sel_label, self.ch.mode = 300, 0, None, 0
        c.channels[2] = mock.Mock(index=2, controllable=True, rpm=0, duty=100, enable=1,
                                  profile=self.ch.profile)
        snapshots = []
        def write(value):
            with open(c.ownership_path) as handle:
                snapshots.append(json.load(handle)["channels"])
            if len(snapshots) > 2:
                raise OSError("write failed")
        with mock.patch.object(fanhardware, "_sample_steady", side_effect=[500, 0, 0]), \
                mock.patch.object(fanhardware.time, "sleep"), \
                mock.patch.object(self.ch, "write_duty", write), self.assertRaises(OSError):
            c.probe()
        self.assertTrue(snapshots and all(x == [1] for x in snapshots))
        self.assertEqual(c.original, {1: (None, self.ch.duty)})
        self.assertFalse(c.paused.is_set())
        c.channels[2].write_duty.assert_not_called()
        with open(c.ownership_path) as handle:
            self.assertEqual(json.load(handle)["channels"], [1])
        c.tick()
        self.assertEqual(self.ch.duties, [self.ch.duty])
        self.assertFalse(os.path.exists(c.ownership_path))

    def test_shutdown_after_save_returns_owned_channel(self):
        c = self.ctrl
        c.tick()
        c.apply_config(c.config)
        with mock.patch.object(fanhardware, "close_active_controller"):
            c.shutdown()
        self.assertEqual(self.ch.duties, [72, 120])
        self.assertFalse(c.original)

    def test_restore_auto_stays_disabled(self):
        c = self.ctrl
        c.tick()
        handler = object.__new__(fancontrold.Handler)
        handler.server = mock.Mock(controller=c)
        handler.authorise = lambda: None
        handler._relative = lambda: "/api/action"
        handler._read_body = lambda: b'{"action":"restore-auto"}'
        handler._json = mock.Mock()
        with mock.patch.object(fanhardware, "fan_channels", return_value=[self.ch]):
            handler.do_POST()
        c.tick()
        self.assertFalse(c.config["enabled"])
        self.assertFalse(fanconfig.load(c.config_path)["enabled"])
        self.assertNotEqual(self.ch.duties[-1], 72)

    def test_recovery_only_returns_managed_channels(self):
        c = self.ctrl
        directory = os.path.dirname(c.config_path)
        record = os.path.join(directory, "fan-ownership.json")
        c.ownership_path = record
        c.chip = "mock"
        c.tick()
        self.assertTrue(os.path.isfile(record))
        other = _NoEnableChannel()
        other.index, other.controllable = 2, True
        with mock.patch.object(fanhardware, "find_controller", return_value=("hwmon", c.chip, self.ch.profile)), \
                mock.patch.object(fanhardware, "fan_channels", return_value=[self.ch, other]), \
                mock.patch.object(fanhardware, "close_active_controller"):
            paths = {"var": directory}
            args = mock.Mock(managed=True)
            with mock.patch.object(self.ch, "write_duty", side_effect=OSError("busy")):
                self.assertNotEqual(fancontrold.cmd_restore(args, c.log, paths), 0)
            self.assertTrue(os.path.isfile(record))
            self.assertEqual(fancontrold.cmd_restore(args, c.log, paths), 0)
            self.assertFalse(os.path.exists(record))
            self.assertEqual(self.ch.duties, [72, 255])
            self.assertFalse(other.duties)

    def test_unknown_boot_blocks_takeover_until_retry(self):
        c = self.ctrl
        valid = self.boot_id
        for value in (None, "", valid[:-1], str(uuid.UUID(int=0))):
            with self.subTest(value=value):
                self.boot_id = value
                c.tick()
                self.assertFalse(self.ch.duties)
                self.assertFalse(c.original)
                self.assertFalse(os.path.exists(c.ownership_path))
        self.boot_id = valid
        c.tick()
        self.assertEqual(self.ch.duties, [72])

    def test_live_release_keeps_verified_boot_when_proc_becomes_unavailable(self):
        c = self.ctrl
        original_boot = self.boot_id
        other = _NoEnableChannel()
        other.index, other.controllable, other.enable, other.duty = 2, True, None, 140
        c.channels[2] = other
        c.tick()
        c._apply_duty(other, 85)
        self.boot_id = None
        c._release_channels({1})
        self.assertEqual(self.ch.duties, [72, 120])
        for current in (None, str(uuid.uuid4())):
            with self.subTest(current=current):
                self.boot_id = current
                with self.assertRaises(OSError):
                    c._apply_duty(self.ch, 72)
                with open(c.ownership_path) as handle:
                    saved = json.load(handle)
                self.assertEqual((saved["boot"], saved["channels"]), (original_boot, [2]))
                self.assertEqual(set(c.original), {2})
                self.assertEqual(self.ch.duties, [72, 120])
        self.boot_id = None
        c._release_channels(c.original)
        self.assertEqual(other.duties, [85, 140])
        self.assertFalse(os.path.exists(c.ownership_path))

    def test_recovery_requires_two_valid_boot_ids(self):
        c = self.ctrl
        valid = self.boot_id
        paths = {"var": os.path.dirname(c.config_path)}
        args = mock.Mock(managed=True)
        with mock.patch.object(fanhardware, "find_controller") as find, \
                mock.patch.object(fanhardware, "close_active_controller"):
            for invalid in (None, "", valid[:-1], 1, str(uuid.UUID(int=0))):
                for saved, current in ((valid, invalid), (invalid, valid), (invalid, invalid)):
                    with self.subTest(saved=saved, current=current):
                        self.boot_id = current
                        record = {"boot": saved, "channels": [1], "driver": "auto", "chip": "mock"}
                        fanconfig.save(c.ownership_path, record)
                        self.assertEqual(fancontrold.cmd_restore(args, c.log, paths), 1)
                        find.assert_not_called()
                        with open(c.ownership_path) as handle:
                            self.assertEqual(json.load(handle), record)
            self.boot_id = str(uuid.uuid4())
            fanconfig.save(c.ownership_path, {"boot": valid, "channels": [1]})
            self.assertEqual(fancontrold.cmd_restore(args, c.log, paths), 0)
            self.assertFalse(os.path.exists(c.ownership_path))
            find.assert_not_called()

    def test_release_journal_failure_is_retryable(self):
        c = self.ctrl
        c.tick()
        old = dict(c.original)
        with mock.patch.object(c, "_record_ownership", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaises(OSError):
                c.apply_config({"fans": [], "sources": {"hdd": False}})
        self.assertEqual(c.original, old)
        self.assertNotIn(1, c.applied)
        with open(c.ownership_path) as handle:
            self.assertEqual(json.load(handle)["channels"], [1])
        c.tick()
        self.assertFalse(c.original)
        self.assertFalse(os.path.exists(c.ownership_path))

    def test_cli_restore_always_closes_the_raw_controller(self):
        c = self.ctrl
        args = mock.Mock(managed=False)
        for fault in (None, OSError("device busy")):
            with self.subTest(fault=fault), \
                    mock.patch.object(fanhardware, "fan_channels", return_value=[self.ch]), \
                    mock.patch.object(self.ch, "write_duty", side_effect=fault), \
                    mock.patch.object(fanhardware, "close_active_controller") as close:
                rc = fancontrold.cmd_restore(args, c.log, {})
                self.assertEqual(rc, int(fault is not None))
                close.assert_called_once()

    def test_partial_recovery_retains_only_unrestored_channels(self):
        c = self.ctrl
        c.tick()
        c._record_ownership({1, 2})
        other = mock.Mock(index=2, controllable=True)
        with mock.patch.object(fanhardware, "find_controller",
                               return_value=("hwmon", c.chip, self.ch.profile)), \
                mock.patch.object(fanhardware, "fan_channels", return_value=[self.ch, other]), \
                mock.patch.object(fanhardware, "close_active_controller"):
            paths = {"var": os.path.dirname(c.config_path)}
            args = mock.Mock(managed=True)
            with mock.patch.object(self.ch, "write_duty", side_effect=OSError("busy")):
                self.assertEqual(fancontrold.cmd_restore(args, c.log, paths), 1)
            with open(c.ownership_path) as handle:
                self.assertEqual(json.load(handle)["channels"], [1])
            self.assertEqual(fancontrold.cmd_restore(args, c.log, paths), 0)
            other.set_auto.assert_called_once()

    def test_ownership_must_be_recorded_before_first_write(self):
        c = self.ctrl
        c.ownership_path = os.path.join(os.path.dirname(c.config_path), "fan-ownership.json")
        with mock.patch.object(fanconfig, "save", side_effect=OSError("full")):
            c.tick()
            c.tick()
        self.assertEqual(self.ch.duties, [])
        self.assertFalse(c.original)

    def test_cli_status_does_not_control_fans(self):
        c = self.ctrl
        with mock.patch.object(fancontrold, "Controller", return_value=c), \
                mock.patch.object(c, "refresh_hardware"), \
                mock.patch.object(c, "load_config"), \
                mock.patch.object(c, "status", return_value={}), \
                mock.patch.object(fancontrold.sys, "stdout", io.StringIO()):
            fancontrold.cmd_status(None, c.log, {"config": c.config_path})
        self.assertFalse(self.ch.duties)

    def test_missing_bound_gpu_requires_fail_safe_only_when_enabled(self):
        for enabled in (True, False):
            c = self.ctrl
            c.apply_config({"sources": {"hdd": False, "gpus": {"gpu:test": enabled}},
                            "fans": [{"channel": 1, "source": ["cpu", "gpu:test"]}]})
            c.tick()
            self.assertEqual((c.degraded, self.ch.duties[-1]),
                             (enabled, 255 if enabled else 51))


class HbaSafetyTest(unittest.TestCase):
    def setUp(self):
        fanhardware._reset_hba_registry(clear=True)
        self.addCleanup(fanhardware._reset_hba_registry, clear=True)
        self.now = 100.
        self.enterContext(mock.patch.object(fanhardware.time, "monotonic", lambda: self.now))
        self.sensor = fanhardware.MptHbaSensor("test", "mock", "mpt3sas", 0, "HBA")
        self.reply = (hba.build_io_unit_page7(52), "ok", None, (5, 10, 0), False)
        self.read = self.enterContext(mock.patch.object(
            self.sensor, "_read_io_unit_page7", return_value=self.reply))

    def test_busy_after_hard_error_cannot_resurrect_sample(self):
        for err in (errno.EAGAIN, errno.EBUSY, errno.EINTR):
            with self.subTest(err=err):
                self.sensor.reset_circuit_breaker()
                self.read.side_effect = [self.reply, OSError(errno.EIO, "fail"),
                                         OSError(err, "busy"), self.reply]
                for advance, expected in ((0, 52), (11, None), (11, None), (21, 52)):
                    self.now += advance
                    self.assertEqual(hba.sample_sync(self.sensor), expected)

    def test_invalid_payload_and_expiry(self):
        bad = bytearray(self.reply[0])
        bad[2] = 8
        self.read.side_effect = [(bytes(bad), *self.reply[1:]), self.reply]
        self.assertIsNone(hba.sample_sync(self.sensor))
        self.now += 11
        self.assertEqual(hba.sample_sync(self.sensor), 52)
        self.read.assert_called_with(None)
        self.now += 61
        self.assertIsNone(self.sensor.as_dict()["temperature"])

    def test_missing_id_never_reuses_another_hosts_ioc(self):
        for ids in ((None, None), (None, 0), (0, None)):
            with self.subTest(ids=ids), tempfile.TemporaryDirectory() as td:
                fanhardware._reset_hba_registry(clear=True)
                for index, uid in enumerate(ids):
                    hba._make_host(td, "host%d" % index, "mpt3sas", unique_id=uid)
                sensors = fanhardware._discover_hba_sensors(os.path.join(td, "scsi_host", "*"))
                self.assertEqual(len(sensors), 2)
                for s in sensors:
                    with mock.patch.object(s, "_read_io_unit_page7", return_value=self.reply) as read:
                        known = ids[int(s.host[4:])] is not None
                        s.reset_circuit_breaker()
                        self.assertEqual(hba.sample_sync(s), 52 if known else None)
                        self.assertEqual(read.call_count, int(known))
                        if known:
                            self.assertEqual(s.id, "hba:mpt3sas0:temp1")
                        else:
                            self.assertTrue(s.last_error)
                            self.assertEqual(s.cached_reading(), (None, s.last_error))

    def test_trip_while_reading_disks_applies_in_same_tick(self):
        c = self.controller()
        c.config["sources"]["hdd"] = True
        self.now += 11
        self.read.side_effect = OSError(errno.ENODATA, "mock")
        def disk_read(*args):
            self.assertTrue(self.sensor.wait_refresh())
            return 30, "disk"
        with mock.patch.object(fanhardware, "list_disk_sensors", return_value=[]), \
                mock.patch.object(fanhardware, "read_hdd", disk_read):
            c.tick()
        self.assertTrue(c.degraded)
        self.assertEqual(c.fan_state[1]["duty"], 255)

    def controller(self):
        c = fancontrold.Controller(None, lambda _: None)
        ch = _NoEnableChannel()
        ch.controllable, ch.enable, ch.duty = True, None, 120
        c.channels, c.aux = {1: ch}, [self.sensor]
        c.config = fanconfig.normalise({
            "interval": 60,
            "sources": {"hdd": False, "aux": {"aux:test": True}},
            "fans": [{"channel": 1, "source": ["aux:test"]}],
        })
        self.enterContext(mock.patch.object(fanhardware, "read_cpu", return_value=(30, "CPU")))
        self.assertEqual(hba.sample_sync(self.sensor), 52)
        return c

    def test_long_control_interval_keeps_hba_fresh_without_extra_writes(self):
        c = self.controller()
        observed = []
        tick = c.tick
        def inspect_tick():
            tick()
            observed.append((self.now, c.degraded))
            if len(observed) == 3:
                c.stop_event.set()
        def wait(delay):
            self.assertTrue(self.sensor.wait_refresh())
            self.now += delay + 0.05
            return c.stop_event.is_set()
        with mock.patch.object(c, "tick", inspect_tick), \
                mock.patch.object(c.stop_event, "wait", wait), \
                mock.patch.object(time, "time", lambda: self.now):
            c.run()
        self.assertEqual([bad for _, bad in observed], [False] * 3)
        self.assertTrue(all(60 <= b[0] - a[0] < 61 for a, b in zip(observed, observed[1:])))
        self.assertLessEqual(self.read.call_count, 13)


class NiuFanAuditFixesTest(unittest.TestCase):
    def test_qr_sources_require_explicit_input_and_do_not_leak_paths(self):
        import make_donate_qr as qr

        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ), \
                mock.patch.object(qr, "build", side_effect=OSError(root)) as build, \
                mock.patch.object(sys, "stdout", io.StringIO()) as out, \
                mock.patch.object(sys, "stderr", io.StringIO()) as err:
            os.environ.pop("NIUFAN_QR_DIR", None)
            self.assertEqual(qr.main(["qr", root]), 1)
            build.assert_not_called()
            target = os.path.join(root, qr.OUTPUT)
            os.makedirs(os.path.dirname(target))
            with open(target, "w") as handle:
                handle.write("unchanged")
            self.assertEqual(qr.main(["qr", root]), 0)
            build.assert_not_called()
            os.environ["NIUFAN_QR_DIR"] = root
            self.assertEqual(qr.main(["qr", root]), 0)
            build.assert_called_once_with(root)
            override = os.path.join(root, "override")
            self.assertEqual(qr.main(["qr", root, override]), 0)
            build.assert_called_with(override)
            with open(target) as handle:
                self.assertEqual(handle.read(), "unchanged")
            self.assertNotIn(root, out.getvalue() + err.getvalue())

    def test_nf01_tcp_auth_token_blocks_forged_gateway_headers(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = fancontrold.Controller(os.path.join(td, "config.json"), lambda _m: None)
            ctrl.config = fanconfig.build_default_config([], setup_complete=True)
            srv = fancontrold.ThreadingHTTPServer(("127.0.0.1", 0), fancontrold.Handler)
            srv.controller = ctrl
            srv.diagnostics = fandiag.DiagnosticStore(os.path.join(td, "diag"), "niufan", "0.0.0", paths={"var": td})
            srv.log = lambda _m: None
            srv.ui_dir = os.path.join(ROOT, "package", "app", "ui")
            srv.gateway_prefix = "/app/niufan"
            srv.base_path = "/"
            srv.require_admin = True
            srv.bind_host = "0.0.0.0"
            srv.auth_token = "test-secret-token"
            srv.allow_remote_debug = False
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/status", headers={"X-Trim-Userid": "1", "X-Trim-Isadmin": "1"})
                r1 = conn.getresponse()
                r1.read()
                self.assertEqual(r1.status, 403)

                conn.request("GET", "/api/diagnostics/status", headers={"X-Trim-Userid": "1", "X-Trim-Isadmin": "1"})
                r2 = conn.getresponse()
                r2.read()
                self.assertEqual(r2.status, 403)

                conn.request("GET", "/api/status", headers={"Authorization": "Bearer test-secret-token"})
                r3 = conn.getresponse()
                r3.read()
                self.assertEqual(r3.status, 200)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()

    def test_nf02_restore_channel_without_enable_falls_back_to_full_speed(self):
        ch = _NoEnableChannel()
        desc = fanhardware.restore_channel(ch, snapshot=None, log=lambda _m: None)
        self.assertEqual(ch.duties, [255])
        self.assertIn("full speed", desc)

    def test_nf03_and_nf09_probe_serialization_and_default_settle(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = fancontrold.Controller(os.path.join(td, "config.json"), lambda _m: None)
            ctrl.config = fanconfig.build_default_config([], setup_complete=True)
            ctrl.channels = {1: _NoEnableChannel()}
            active = {"n": 0, "max_n": 0}
            guard = threading.Lock()

            def fake_probe(_channels, _log, **_kwargs):
                with guard:
                    active["n"] += 1
                    active["max_n"] = max(active["max_n"], active["n"])
                time.sleep(0.15)
                with guard:
                    active["n"] -= 1
                return [{"channel": 1, "rpm_high": 1000, "rpm_low": 300, "duty_high": 255, "duty_low": 0,
                         "rpm_min": 300, "rpm_max": 1000, "responsive": True, "stops": False, "detected": True}]

            with mock.patch.object(fanhardware, "probe_channels", side_effect=fake_probe):
                t1 = threading.Thread(target=lambda: ctrl.probe(None))
                t2 = threading.Thread(target=lambda: ctrl.probe(None))
                t1.start()
                t2.start()
                t1.join(5)
                t2.join(5)
            self.assertEqual(active["max_n"], 1)
            self.assertFalse(ctrl.paused.is_set())

    def test_lock_directory_is_independent_of_process_environment(self):
        raw = hardwareid.RawSuperIoController
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"TRIM_PKGVAR": td, "HOME": td}):
                first = raw._default_lock_root()
            with mock.patch.dict(os.environ, {"TRIM_PKGVAR": "", "XDG_RUNTIME_DIR": td + "/other"}):
                self.assertEqual(raw._default_lock_root(), first)
            with mock.patch.object(raw, "_default_lock_root", return_value=td), \
                    mock.patch.object(raw, "_open", autospec=True, side_effect=raw._lock):
                first = raw(mock.Mock(), None)
                try:
                    with self.assertRaises(hardwareid.PortAccessError):
                        raw(mock.Mock(), None)
                finally:
                    first.close()

    def test_raw_register_access_and_close_wait_for_active_write(self):
        source = fanhardware.RawControllerSource(
            mock.Mock(raw_kind="it87", io_base=1), mock.Mock())
        backend = source.backend = mock.Mock()
        entered, finish = threading.Event(), threading.Event()
        def write(*args):
            entered.set()
            finish.wait(3)
        backend.write_duty.side_effect = write
        with ThreadPoolExecutor(3) as workers:
            writer = workers.submit(source.write_duty, 1, 72)
            self.assertTrue(entered.wait(2))
            read = workers.submit(source.read_rpm, 1)
            close = workers.submit(source.close)
            try:
                self.assertRaises(TimeoutError, read.result, 0.15)
                self.assertRaises(TimeoutError, close.result, 0.15)
            finally:
                finish.set()
            writer.result(2)
            read.result(2)
            close.result(2)
        with mock.patch.object(hardwareid, "RawSuperIoController") as reopen:
            self.assertIsNone(source.read_duty(1))
            with self.assertRaises(OSError):
                source.write_duty(1, 72)
            reopen.assert_not_called()

    def test_superio_cleanup_does_not_mask_original_error_or_skip_registers(self):
        cls = hardwareid.RawSuperIoController
        ctrl = object.__new__(cls)
        ctrl._closed = False
        ctrl._lock_file = handle = mock.Mock()
        ctrl.kind = "nct6775"
        ctrl.identity = mock.Mock(config_port=0x2e)
        ctrl.io = mock.Mock()
        ctrl.io.close.side_effect = OSError("data port")
        ctrl._config = {"old_enable": 0, "old_lock": 16, "old_ldn": 5}
        config = mock.MagicMock()
        def write(port, value):
            if port == 0x2e and value == 0x30:
                raise OSError("enable")
        config.outb.side_effect = write
        with mock.patch.object(hardwareid, "PortIO") as port:
            port.return_value.open.return_value.__enter__.return_value = config
            ctrl.close()
        handle.close.assert_called_once()
        config.outb.assert_any_call(0x2f, 16)
        config.outb.assert_any_call(0x2f, 5)

    def test_superio_open_faults_restore_registers(self):
        for kind in ("nct6775", "it87"):
            for fault in ("enable", "base", "exit", "data"):
                with self.subTest(kind=kind, fault=fault):
                    initial = {7: 5, 0x28: 16, 0x30: 0, 0x60: 2, 0x61: 0x90}
                    regs = initial.copy()
                    pending = [fault]

                    def inject(stage):
                        if pending and pending[0] == stage:
                            pending.pop()
                            raise OSError(stage)

                    class Port:
                        def open(self, base, length):
                            if base != 0x2e:
                                inject("data")
                            return self

                        def outb(self, port, value):
                            if port == 0x2e:
                                if value == (0xaa if kind == "nct6775" else 2):
                                    inject("exit")
                                self.reg = value
                            elif self.reg != 2:
                                regs[self.reg] = value
                                if self.reg == 0x30:
                                    inject("enable")

                        def inb(self, _port):
                            if self.reg == 0x60:
                                inject("base")
                            return regs[self.reg]

                        def close(self):
                            pass

                        def __enter__(self):
                            return self

                        def __exit__(self, *_):
                            self.close()

                    ident = mock.Mock(config_port=0x2e, raw_kind=kind, chip_id=0xd420)
                    raw = hardwareid.RawSuperIoController
                    with mock.patch.object(hardwareid, "PortIO", Port), \
                            mock.patch.object(raw, "_lock"), self.assertRaises(OSError):
                        raw(ident, None)
                    self.assertFalse(pending)
                    self.assertEqual(regs, initial)

    def test_nf04_nf05_lock_path_and_zero_io_base_guard(self):
        ident = hardwareid.SuperIoIdentity(
            config_port=0x2e, vendor="Nuvoton", chip_id=0xd420, model="NCT6796D",
            profile_key="nct6775", driver="nct6775", ldn=0x0b, io_base=0x295,
            enabled=True, raw_kind="nct6775", pwm_count=7, rpm16=True,
        )

        shared_regs = {0x07: 0x05, 0x28: 0x10, 0x30: 0x00, 0x60: 0x00, 0x61: 0x00}

        class ZeroBasePortIO:
            def __init__(self):
                self.sel = 0

            def open(self, base, _length=2):
                if base not in (0x2e, 0x4e):
                    raise AssertionError("must not open invalid base 0x%x" % base)
                return self

            def outb(self, port, val):
                if port in (0x2e, 0x4e):
                    self.sel = val
                elif port in (0x2f, 0x4f):
                    if self.sel == 0x07:
                        shared_regs[0x07] = val
                    else:
                        shared_regs[self.sel] = val

            def inb(self, _port):
                return shared_regs.get(self.sel, 0)

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                pass

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(hardwareid.RawSuperIoController, "_default_lock_root", return_value=td), \
                 mock.patch.object(hardwareid, "PortIO", ZeroBasePortIO):
                with self.assertRaises(hardwareid.PortAccessError):
                    hardwareid.RawSuperIoController(ident, fanhardware.profile_for("nct6779"))
                self.assertTrue(os.path.exists(os.path.join(td, "niufan-hardware.lock")))
                mode = os.stat(os.path.join(td, "niufan-hardware.lock")).st_mode & 0o777
                self.assertEqual(mode, 0o600)
                # NF-R2-01: all 3 Super-I/O registers MUST be rolled back on base == 0
                self.assertEqual(shared_regs[0x07], 0x05)
                self.assertEqual(shared_regs[0x28], 0x10)
                self.assertEqual(shared_regs[0x30], 0x00)

        # NF-R2-03: lock root fallback never resolves to /.cache/niufan
        with mock.patch.dict(os.environ, {"TRIM_PKGVAR": "", "XDG_RUNTIME_DIR": "", "HOME": "/"}, clear=False):
            lr = hardwareid.RawSuperIoController._default_lock_root()
            self.assertFalse(lr.startswith("/.cache"), "must not fall back to /.cache: %s" % lr)

    def test_nf06_nf07_nf08_fandiag_and_fanconfig_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            var_dir = os.path.join(td, "var")
            os.makedirs(var_dir, exist_ok=True)
            log_path = os.path.join(var_dir, "info.log")
            with open(log_path, "wb") as fh:
                fh.write(b"A" * (1024 * 1024 + 50))
            logs, _ = fandiag.collect_runtime_logs({"var": var_dir})
            self.assertTrue(logs[0]["truncated"])
            out = []
            fandiag._runtime_logs_section({"runtime_logs": logs, "runtime_logs_missing": []}, out, [])
            joined = "".join(out)
            self.assertIn("末尾 1 MiB", joined)
            self.assertNotIn("前 1 MiB", joined)

            out_board = []
            fake_dmi = "Manufacturer: Example\nProduct Name: BoardX\nVersion: 1.0\nSerial Number: SECRET-SN-12345\n"
            with mock.patch.object(fandiag, "run_command", return_value=fake_dmi), \
                 mock.patch.object(fandiag, "read_file", return_value=None):
                fandiag._board_section(out_board, [])
            self.assertNotIn("SECRET-SN-12345", "".join(out_board))

            store = fandiag.DiagnosticStore(os.path.join(td, "diag"), "niufan", "0.0.0")
            with mock.patch("os.replace", side_effect=OSError(errno.ENOSPC, "no space")):
                with self.assertRaises(OSError):
                    store.create("hello")
            leftovers = [f for f in os.listdir(store.directory) if f.startswith(".diag-")]
            self.assertEqual(leftovers, [])

            cfg_dir = os.path.join(td, "etc")
            os.makedirs(cfg_dir, exist_ok=True)
            with mock.patch("os.replace", side_effect=OSError(errno.ENOSPC, "no space")):
                with self.assertRaises(OSError):
                    fanconfig.save(os.path.join(cfg_dir, "config.json"), {"version": 1})
            self.assertEqual([f for f in os.listdir(cfg_dir) if f.startswith(".config-")], [])

    def test_nf12_nvidia_monotonic_and_mpt_cloexec(self):
        s = fanhardware.NvidiaGpuSensor("nv0", 0, "GPU0")
        with mock.patch("time.monotonic", return_value=100.0), \
             mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch("subprocess.run", return_value=mock.Mock(stdout=b"55\n")):
            self.assertEqual(s.temperature(), 55.0)
        with mock.patch("time.monotonic", return_value=105.0), \
             mock.patch("subprocess.run", side_effect=AssertionError("should use cache")):
            self.assertEqual(s.temperature(), 55.0)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
