#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for hardware ownership, temperature and service behaviour."""

from __future__ import annotations

import ctypes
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

    def test_mpt_signed_temp_page_length_reset_reply_and_etime(self):
        # Negative signed 16-bit IOC temperature (-10 C = 0xFFF6) is filtered
        # and falls back to valid BoardTemperature (47 C).
        raw_neg = hba.build_io_unit_page7(ioc_temp=0xFFF6, ioc_unit=2, board_temp=47, board_unit=2)
        self.assertEqual(fanhardware._parse_mpt_io_unit_page7(raw_neg), (47.0, None))

        # Header.PageLength < 5 is rejected even in a 40-byte buffer.
        short_hdr = bytearray(hba.build_io_unit_page7(ioc_temp=55, ioc_unit=2))
        short_hdr[1] = 4
        temp, err = fanhardware._parse_mpt_io_unit_page7(bytes(short_hdr))
        self.assertIsNone(temp)
        self.assertTrue(err)

        # Header.PageLength == 5 (20 bytes) must not read bytes 0x14..0x16 as BoardTemperature.
        five_dw = bytearray(hba.build_io_unit_page7(ioc_temp=0, ioc_unit=0, board_temp=48, board_unit=2))
        five_dw[1] = 5
        temp, err = fanhardware._parse_mpt_io_unit_page7(bytes(five_dw))
        self.assertIsNone(temp)
        self.assertTrue(err)

        # Host-reset zeroed reply frame (ioctl returns 0 without copying reply/data)
        # must be rejected on both PAGE_HEADER and PAGE_READ_CURRENT.
        fanhardware._reset_hba_registry(clear=True)
        now = [100.0]
        sensor = fanhardware.MptHbaSensor("hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "HBA")
        zero_next = [False]
        harness = hba.FakeMptHarness({
            ("/dev/mpt3ctl", 0): {"payload": hba.build_io_unit_page7(54, 2)},
        })

        def wrapped_ioctl(fd, req, cmd, mutate=True):
            if zero_next[0]:
                return 0  # simulates MPT3_CMD_RESET leaving reply_buf/data_buf zeroed
            return harness.fake_ioctl(fd, req, cmd, mutate)

        with mock.patch.object(fanhardware.time, "monotonic", lambda: now[0]), \
                mock.patch.object(fanhardware.os, "open", harness.fake_open), \
                mock.patch.object(fanhardware.os, "close", harness.fake_close), \
                mock.patch.object(fanhardware, "fcntl", hba.FakeFcntl(wrapped_ioctl)), \
                mock.patch.object(fanhardware, "_mpt_ioctl_supported", return_value=True):
            self.assertEqual(hba.sample_sync(sensor), 54.0)
            # Trigger ETIME (driver loading): transient busy keeps cached 54.0 within grace.
            etime = getattr(errno, "ETIME", None)
            if etime is not None:
                now[0] += 11.0
                harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = OSError(etime, "timer expired")
                self.assertEqual(hba.sample_sync(sensor), 54.0)
                self.assertIsNone(sensor.disabled_reason)
                harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = None
            # Host reset zero-reply invalidates cached reading and header.
            now[0] += 25.0
            zero_next[0] = True
            self.assertIsNone(hba.sample_sync(sensor))
            self.assertIn("响应为空", sensor.last_error or "")
            self.assertIsNone(sensor._page_header)
            # INVALID_PAGE (0x0022) reports clear firmware unsupported message.
            zero_next[0] = False
            harness.devices[("/dev/mpt3ctl", 0)]["header_status"] = 0x0022
            now[0] += 25.0
            self.assertIsNone(hba.sample_sync(sensor))
            self.assertIn("IOCStatus=0x0022", sensor.last_error or "")
            self.assertIn("不支持 IO Unit Page 7", sensor.last_error or "")

    def test_mpt_native_hwmon_dedup_high_temp_and_pci_aux_disambiguation(self):
        fanhardware._reset_hba_registry(clear=True)
        self.addCleanup(fanhardware._reset_hba_registry, clear=True)
        with tempfile.TemporaryDirectory() as td:
            # Create one mpt3sas host + matching kernel mpt3sas hwmon on 0000:01:00.0
            # plus two identical PCI NIC hwmon nodes (mlx5_core) on 0000:02:00.0 and 0000:03:00.0.
            hba._make_host(td, "host0", "mpt3sas", unique_id=0,
                           board_name="SAS3008", pci_addr="0000:01:00.0")
            pci1 = os.path.join(td, "devices", "0000:01:00.0")
            pci2 = os.path.join(td, "devices", "0000:02:00.0")
            pci3 = os.path.join(td, "devices", "0000:03:00.0")
            for d in (pci1, pci2, pci3):
                os.makedirs(d, exist_ok=True)
            hw_mpt = os.path.join(td, "hwmon0")
            hw_nic1 = os.path.join(td, "hwmon1")
            hw_nic2 = os.path.join(td, "hwmon2")
            for hw, name, dev, temp in (
                (hw_mpt, "mpt3sas", pci1, 115000),  # 115 C > AUX_MAX_PLAUSIBLE_C (105 C)
                (hw_nic1, "mlx5_core", pci2, 51000),
                (hw_nic2, "mlx5_core", pci3, 53000),
            ):
                os.makedirs(hw, exist_ok=True)
                os.symlink(dev, os.path.join(hw, "device"))
                with open(os.path.join(hw, "name"), "w") as fh:
                    fh.write(name + "\n")
                with open(os.path.join(hw, "temp1_input"), "w") as fh:
                    fh.write("%d\n" % temp)
            with open(os.path.join(hw_mpt, "temp2_input"), "w") as fh:
                fh.write("49000\n")

            fake_nodes = [(hw_mpt, "mpt3sas"), (hw_nic1, "mlx5_core"), (hw_nic2, "mlx5_core")]
            with mock.patch.object(fanhardware, "hwmon_nodes", return_value=fake_nodes), \
                    mock.patch.object(fanhardware, "_SCSI_HOST_GLOB", os.path.join(td, "scsi_host", "*")), \
                    mock.patch.object(fanhardware, "_mpt_config_request", side_effect=AssertionError("must use kernel hwmon")):
                aux = fanhardware.list_aux_sensors()
                ids = [s.id for s in aux]
                # No duplicate mpt3sas hwmon sensor; two mlx5_core cards get distinct PCI IDs.
                self.assertEqual(ids.count("hba:mpt3sas0:temp1"), 1)
                self.assertFalse(any(i.startswith("mpt3sas:") for i in ids))
                self.assertIn("mlx5_core@0000:02:00.0:temp1", ids)
                self.assertIn("mlx5_core@0000:03:00.0:temp1", ids)

                hba_sensor = [s for s in aux if isinstance(s, fanhardware.MptHbaSensor)][0]
                self.assertTrue(hba_sensor.wait_refresh(timeout=2.0))
                self.assertEqual(hba_sensor.cached_reading()[0], 115.0)

                # Removing temp1_input falls back to Board temperature (temp2_input = 49.0 C).
                os.unlink(os.path.join(hw_mpt, "temp1_input"))
                hba_sensor.reset_circuit_breaker()
                self.assertEqual(hba.sample_sync(hba_sensor), 49.0)

                inv = fanhardware.list_temp_inventory(aux)
                mpt_rows = [r for r in inv if r["chip"] == "mpt3sas"]
                self.assertEqual(len(mpt_rows), 1)
                self.assertEqual(mpt_rows[0]["temperature"], 49.0)

    def test_superio_nct679x_ch4_to_ch7_it8613_pinmux_it8622_and_legacy_div(self):
        # 1) NCT6796D CH4-CH7 must target banks 8-B and FAN7 RPM at 0x4ce, with 5-bit temp_sel.
        nct_ident = hardwareid.SuperIoIdentity(
            config_port=0x2e, vendor="Nuvoton", chip_id=0xd420, model="NCT6796D",
            profile_key="nct6775", driver="nct6775", ldn=0x0b, io_base=0x295,
            enabled=True, raw_kind="nct6775", pwm_count=7, rpm16=True,
        )
        written_regs = {}
        bank_state = {"bank": 0, "reg": 0}
        reg_values = {
            (0x04, 0xce): 0x05, (0x04, 0xcf): 0xdc,  # FAN7 = 1500 RPM at 0x4ce
            (0x08, 0x00): 0x10,  # CH4 temp_sel = 16 (PECI Agent 0, 5-bit)
            (0x08, 0x02): 0x40,
            (0x0b, 0x02): 0x40,
        }

        class NctFakePort:
            def open(self, base, length=2):
                self.base = base
                return self

            def outb(self, port, val):
                if port == self.base:
                    bank_state["reg"] = val
                elif bank_state["reg"] == 0x4e:
                    bank_state["bank"] = val
                else:
                    written_regs[(bank_state["bank"], bank_state["reg"])] = val
                    reg_values[(bank_state["bank"], bank_state["reg"])] = val

            def inb(self, _port):
                return reg_values.get((bank_state["bank"], bank_state["reg"]), 0)

            def close(self):
                pass

        ctrl = object.__new__(hardwareid.RawSuperIoController)
        ctrl.identity = nct_ident
        ctrl.kind = "nct6775"
        ctrl.io = NctFakePort().open(0x295, 2)
        ctrl._bank = None
        ctrl.write_enable(4, 1)
        ctrl.write_duty(4, 180)
        ctrl.write_enable(7, 1)
        ctrl.write_duty(7, 210)
        self.assertEqual(written_regs.get((0x08, 0x02)), 0x00)
        self.assertEqual(written_regs.get((0x08, 0x09)), 180)
        self.assertEqual(written_regs.get((0x0b, 0x02)), 0x00)
        self.assertEqual(written_regs.get((0x0b, 0x09)), 210)
        # Never touch banks 4-7 for PWM4-PWM7 control/duty.
        for bad_bank in (0x04, 0x05, 0x06, 0x07):
            self.assertNotIn((bad_bank, 0x02), written_regs)
            self.assertNotIn((bad_bank, 0x09), written_regs)
        self.assertEqual(ctrl.read_rpm(7), 1500)
        self.assertEqual(ctrl.read_temp_sel(4), 16)

        # 2) IT8613E reg27 pinmux: BIT(3)=0x08 disables PWM5, BIT(6)=0x40 disables PWM3.
        for reg27, expected in (
            (0x08, (1, 2, 3)),  # PWM5 (idx 4) skipped; PWM3 (idx 2) kept
            (0x40, (1, 3, 4)),  # PWM3 (idx 2) skipped; PWM5 (idx 4) kept
        ):
            class PinmuxPort:
                regs = {0x07: 0, 0x20: 0x86, 0x21: 0x13, 0x22: 0x10,
                        0x27: reg27, 0x29: 0x00, 0x2a: 0x01, 0x30: 0x01,
                        0x60: 0x0a, 0x61: 0x00}
                def __init__(self):
                    self.sel = 0
                def outb(self, port, val):
                    if port == 0x2e:
                        self.sel = val
                def inb(self, _port):
                    return self.regs.get(self.sel, 0)
            ident = hardwareid._probe_ite(PinmuxPort(), 0x2e)
            self.assertEqual(ident.pwm_indices, expected)

        # 3) IT8622E uses IT87_REG_PWM_8665 (0x1e/0x1f for PWM4/PWM5).
        it8622_ctrl = object.__new__(hardwareid.RawSuperIoController)
        it8622_ctrl.identity = hardwareid.SuperIoIdentity(
            config_port=0x2e, vendor="ITE", chip_id=0x8622, model="IT8622E",
            profile_key="it87", driver="it87", ldn=0x04, io_base=0x290,
            enabled=True, raw_kind="it87", pwm_count=5, rpm16=True,
        )
        it8622_ctrl.kind = "it87"
        self.assertEqual(it8622_ctrl._it_control_register(4), 0x1e)
        self.assertEqual(it8622_ctrl._it_control_register(5), 0x1f)

        # 4) Legacy 8-bit IT87 IT_FAN_DIV decoding for FAN1/FAN2/FAN3 and 0xff overflow.
        leg_regs = {0x0b: 0x51, 0x0d: 100, 0x0e: 100, 0x0f: 100}  # div: 2, 4, 8
        leg_ctrl = object.__new__(hardwareid.RawSuperIoController)
        leg_ctrl.identity = hardwareid.SuperIoIdentity(
            config_port=0x2e, vendor="ITE", chip_id=0x8712, model="IT8712F",
            profile_key="it87", driver="it87", ldn=0x04, io_base=0x290,
            enabled=True, raw_kind="it87", pwm_count=3, rpm16=False,
        )
        leg_ctrl.kind = "it87"
        leg_ctrl._it_read = lambda reg: leg_regs[reg]
        self.assertEqual(leg_ctrl.read_rpm(1), 1350000 // (100 * 2))
        self.assertEqual(leg_ctrl.read_rpm(2), 1350000 // (100 * 4))
        self.assertEqual(leg_ctrl.read_rpm(3), 1350000 // (100 * 8))
        leg_regs[0x0d] = 0xff
        self.assertIsNone(leg_ctrl.read_rpm(1))

    def test_diagnostics_export_never_closes_live_raw_controller(self):
        source = fanhardware.RawControllerSource(
            mock.Mock(raw_kind="it8613", config_port=0x2e, model="IT8613E", io_base=0x290),
            fanhardware.profile_for("it87"),
        )
        source.backend = mock.Mock()
        saved_active = fanhardware._ACTIVE_CONTROLLER
        saved_inv = fanhardware._HARDWARE_INVENTORY
        try:
            fanhardware._ACTIVE_CONTROLLER = source
            fanhardware._HARDWARE_INVENTORY = {"superio": {"devices": [], "problems": []}}
            out = []
            ctx = {
                "status": {
                    "chip": "IT8613E",
                    "driver_mode": "software",
                    "driver_mode_label": "软件驱动",
                    "controller": fanhardware.profile_for("it87").as_dict(),
                },
                "active_identity": {
                    "raw_kind": "it8613",
                    "config_port": "0x2e",
                    "control_interface": "raw-superio",
                },
                "hardware": {"hardware_inventory": {}},
                "channels": [],
                "controllable_fan_controller_count": 1,
            }
            with mock.patch.object(fanhardware, "hwmon_nodes", return_value=[]), \
                    mock.patch.object(fanhardware, "find_controller", side_effect=AssertionError("must not reprobe")):
                fandiag._hwmon_section(ctx, out, [])
            self.assertFalse(source._closed)
            source.write_duty(2, 128)
            source.backend.write_duty.assert_called_once_with(2, 128)
        finally:
            fanhardware._ACTIVE_CONTROLLER = saved_active
            fanhardware._HARDWARE_INVENTORY = saved_inv

    def test_disabled_daemon_does_not_claim_and_it87_auto_falls_back_to_full_speed(self):
        with tempfile.TemporaryDirectory() as td:
            c = fancontrold.Controller(os.path.join(td, "config.json"), lambda _m: None)
            c.ownership_path = os.path.join(td, "fan-ownership.json")
            ch = mock.Mock(
                index=1, controllable=True, enable_supported=True,
                enable=1, duty=120, profile=fanhardware.profile_for("it87"),
            )
            ch.set_auto.side_effect = OSError(errno.EINVAL, "auto unsupported")
            c.channels = {1: ch}
            c.config = fanconfig.normalise({
                "enabled": False,
                "sources": {"hdd": False},
                "fans": [{"channel": 1, "mode": "curve"}],
            })
            with mock.patch.object(fanhardware, "read_cpu", return_value=(40.0, "CPU")):
                c.tick()
            # Disabled daemon must not touch unowned hardware or create ownership journal.
            ch.write_enable.assert_not_called()
            ch.write_duty.assert_not_called()
            ch.set_auto.assert_not_called()
            self.assertFalse(os.path.exists(c.ownership_path))

            # Explicit mode="auto" on IT87 when set_auto() fails falls back to full speed.
            c.config["enabled"] = True
            c.config["fans"][0]["mode"] = "auto"
            c.applied.clear()
            with mock.patch.object(fanhardware, "read_cpu", return_value=(40.0, "CPU")), \
                    mock.patch.object(fanhardware, "read_text", return_value=str(uuid.uuid4())):
                c.tick()
            ch.write_duty.assert_called_with(255)

    def test_source_list_preserves_hba_errors_and_reset_hba_accepts_aux_prefix(self):
        fanhardware._reset_hba_registry(clear=True)
        self.addCleanup(fanhardware._reset_hba_registry, clear=True)
        sensor = fanhardware._get_or_create_hba_sensor(
            ("/dev/mpt3ctl", 0), "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 SAS3008",
        )
        with sensor._lock:
            sensor._trip_circuit_breaker_locked("ENODATA tripped", time.monotonic())
        c = fancontrold.Controller(None, lambda _m: None)
        c.aux = [sensor]
        c.config = fanconfig.normalise({"sources": {"aux": {"aux:hba:mpt3sas0:temp1": True}}})
        items = {item["key"]: item for item in c.source_list()}
        self.assertEqual(items["aux:hba:mpt3sas0:temp1"].get("disabled_reason"), "ENODATA tripped")
        self.assertEqual(items["aux:hba:mpt3sas0:temp1"].get("last_error"), "ENODATA tripped")

        handler = object.__new__(fancontrold.Handler)
        handler.server = mock.Mock(controller=c)
        handler.authorise = lambda: None
        handler._relative = lambda: "/api/action"
        handler._read_body = lambda: b'{"action":"reset-hba","id":"aux:hba:mpt3sas0:temp1"}'
        handler._json = mock.Mock()
        with mock.patch.object(c, "hardware_info", return_value={}), \
                mock.patch.object(sensor, "temperature") as kick:
            handler.do_POST()
        self.assertIsNone(sensor.disabled_reason)
        kick.assert_called_once()
        self.assertEqual(handler._json.call_args[0][0]["reset"], 1)

    def test_hwmon_controller_never_hijacks_gpu_and_smartctl_decodes_packed_temp(self):
        with tempfile.TemporaryDirectory() as td:
            gpu_hw = os.path.join(td, "hwmon0")
            os.makedirs(gpu_hw)
            with open(os.path.join(gpu_hw, "pwm1"), "w") as fh:
                fh.write("128\n")
            with mock.patch.object(fanhardware, "hwmon_nodes", return_value=[(gpu_hw, "amdgpu")]):
                self.assertEqual(fanhardware.hwmon_controller(), (None, None, None))

        packed = json.dumps({
            "ata_smart_attributes": {
                "table": [
                    {"name": "Temperature_Celsius", "raw": {"value": 0x003000140024}}
                ]
            }
        }).encode("utf-8")
        with mock.patch.object(fanhardware.shutil, "which", return_value="/usr/sbin/smartctl"), \
                mock.patch.object(fanhardware.os.path, "exists", return_value=True), \
                mock.patch.object(fanhardware.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=packed)):
            self.assertEqual(fanhardware.smartctl_temperature("sda"), 36)

    def test_disk_discovery_handles_none_block_name_and_profile_prefixes(self):
        self.assertIsNotNone(fanhardware.profile_for("nct6116"))
        self.assertEqual(fanhardware.profile_for("nct6116").key, "nct6775")
        self.assertIsNotNone(fanhardware.profile_for("it8622"))
        self.assertEqual(fanhardware.profile_for("it8622").key, "it87")

        d1 = fanhardware.DiskSensor(None, "/sys/class/hwmon/hwmon9", "nvme", "nvme")
        d2 = fanhardware.DiskSensor("sda", "/sys/class/hwmon/hwmon8", "drivetemp", "sda")
        with mock.patch.object(d1, "temperature", return_value=42.0), \
                mock.patch.object(d2, "temperature", return_value=42.0):
            temp, detail = fanhardware.read_hdd([d1, d2])
            self.assertEqual(temp, 42.0)
            self.assertIn("2 disk(s)", detail)

    def test_restore_channel_write_order_and_nct_bank_write_always(self):
        ops = []

        class OrderChannel:
            index = 1
            enable_supported = True
            profile = fanhardware.profile_for("it87")

            def write_enable(self, val):
                ops.append(("enable", val))

            def write_duty(self, val):
                ops.append(("duty", val))

        fanhardware.restore_channel(OrderChannel(), (1, 150))
        self.assertEqual(ops, [("enable", 1), ("duty", 150)])

        ops.clear()

        class AutoRestoreChannel(OrderChannel):
            def write_duty(self, val):
                ops.append(("duty", val))
                raise OSError(errno.EINVAL, "busy")

        fanhardware.restore_channel(AutoRestoreChannel(), (2, 150))
        self.assertEqual(ops, [("duty", 150), ("enable", 2)])

        # NCT6775 _nct_set_bank must always write 0x4e even on repeated same-bank access,
        # read_rpm filters 0xffff, and write_enable accepts modes 0..5.
        writes = []
        nct = object.__new__(hardwareid.RawSuperIoController)
        nct.kind = "nct6775"
        nct.identity = mock.Mock(pwm_count=7)
        nct._bank = 1
        nct.io = mock.Mock(base=0x295)
        nct.io.outb.side_effect = lambda p, v: writes.append((p, v))
        nct.io.inb.return_value = 0xff
        self.assertIsNone(nct.read_rpm(1))
        writes.clear()
        nct._nct_set_bank(0x109)
        nct._nct_set_bank(0x109)
        self.assertEqual(writes.count((0x295, 0x4e)), 2)
        nct.io.inb.return_value = 0x05
        nct.write_enable(1, 2)  # Thermal Cruise (mode=1)
        nct.write_enable(1, 0)  # Full speed (mode=0 + duty=255)

    def test_config_and_http_reject_non_dict_nan_inf_duplicate_channels_and_nul(self):
        # Duplicate channels & non-positive channels & NaN/Inf in fanconfig.normalise
        cfg = fanconfig.normalise({
            "interval": float("inf"),
            "probe": {"at": float("nan"), "results": 123},
            "fans": [
                {"channel": 0, "manual_duty": 50},
                {"channel": 1, "manual_duty": 60, "points": [[float("nan"), 50], [30, 20], [70, 100]]},
                {"channel": 1, "manual_duty": 200},
            ],
        })
        self.assertEqual(cfg["interval"], 3)
        self.assertIsNone(cfg["probe"]["at"])
        self.assertEqual(cfg["probe"]["results"], [])
        self.assertEqual([f["channel"] for f in cfg["fans"]], [1])
        self.assertEqual(cfg["fans"][0]["manual_duty"], 60)
        self.assertEqual(cfg["fans"][0]["points"], [[30.0, 20.0], [70.0, 100.0]])

        # HTTP server rejects non-dict JSON, NaN/1e309, NUL static path, partial Unix gateway headers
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
            srv.bind_host = "127.0.0.1"
            srv.auth_token = "tok"
            srv.allow_remote_debug = False
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                hdrs = {"Authorization": "Bearer tok", "Content-Type": "application/json"}
                for path, body in (
                    ("/api/config", b"null"),
                    ("/api/config", b"[]"),
                    ("/api/action", b"[1]"),
                    ("/api/config", b'{"interval": NaN}'),
                    ("/api/setup", b'{"channels": [1e309]}'),
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request("POST", path, body=body, headers=hdrs)
                    resp = conn.getresponse()
                    resp.read()
                    conn.close()
                    self.assertEqual(resp.status, 400, (path, body))

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/index.html%00", headers=hdrs)
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 403)
            finally:
                srv.shutdown()
                srv.server_close()

        # Partial gateway headers on Unix socket (X-Trim-Isadmin: 0 without X-Trim-Userid) must be denied.
        h = object.__new__(fancontrold.Handler)
        h.server = mock.Mock(require_admin=True, controller=mock.Mock())
        h.headers = {"X-Trim-Isadmin": "0"}
        h._is_unix_socket_server = lambda: True
        self.assertIsNotNone(h.authorise())
        self.assertIsNotNone(h.authorise_diagnostics())

    def test_restore_auto_restores_hardware_even_if_config_save_fails(self):
        with tempfile.TemporaryDirectory() as td:
            c = fancontrold.Controller(os.path.join(td, "config.json"), lambda _m: None)
            ch = _NoEnableChannel()
            ch.controllable = True
            c.channels = {1: ch}
            c.config = fanconfig.normalise({"enabled": True, "fans": [{"channel": 1}]})
            with mock.patch.object(fanconfig, "save", side_effect=OSError(errno.ENOSPC, "full")):
                with self.assertRaises(OSError):
                    c.restore_auto()
            self.assertFalse(c.config["enabled"])
            self.assertEqual(ch.duties, [255])

    def test_fandiag_redacts_bare_hdd_devices_and_gpu_uuid(self):
        safe = fandiag.sanitise({
            "sources": {
                "hdd_devices": [
                    "ata-WDC_WD40EFRX_WD-WCC7K1234567",
                    "RAWSERIAL9876543210",
                ],
            }
        })
        joined = json.dumps(safe, ensure_ascii=False)
        self.assertNotIn("WCC7K1234567", joined)
        self.assertNotIn("RAWSERIAL9876543210", joined)

        out = []
        with mock.patch.object(
            fandiag, "run_command",
            side_effect=lambda parts, _e=None: (
                "GPU 0: NVIDIA RTX (UUID: GPU-12345678-aaaa-bbbb-cccc-1234567890ab)"
                if parts[0] == "nvidia-smi" else None
            ),
        ):
            fandiag._gpu_section({}, out, [])
        gpu_text = "".join(out)
        self.assertNotIn("GPU-12345678-aaaa-bbbb-cccc-1234567890ab", gpu_text)
        self.assertIn("sha256:", gpu_text)

    def test_partial_channel_detection_preserves_unmapped_fans_on_disk(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "config.json")
            original_cfg = fanconfig.normalise({
                "setup_complete": True,
                "fingerprint": {"cpu": ["TestCPU"], "channels": ["CH1", "CH2"]},
                "fans": [
                    {"channel": 1, "name": "CPU_FAN"},
                    {"channel": 2, "name": "CASE_FAN"},
                ],
            })
            fanconfig.save(cfg_path, original_cfg)
            c = fancontrold.Controller(cfg_path, lambda _m: None)
            ch1 = _NoEnableChannel()
            ch1.index, ch1.controllable, ch1.present = 1, True, True
            c.channels = {1: ch1}
            with mock.patch.object(fanhardware, "cpu_model", return_value="TestCPU"):
                c.load_config()
            on_disk = fanconfig.load(cfg_path, None, None)
            self.assertFalse(on_disk["setup_complete"])
            self.assertEqual([f["channel"] for f in on_disk["fans"]], [1, 2])

    def test_scan_superio_respects_cross_process_hardware_lock(self):
        opened = []

        class TrackingPortIO:
            @classmethod
            def available_reason(cls):
                return None

            def open(self, base, length=2):
                opened.append((base, length))
                return self

            def inb(self, _port):
                return 0xff

            def outb(self, _port, _value):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "niufan-hardware.lock")
            with mock.patch.object(
                hardwareid.RawSuperIoController, "_default_lock_root",
                return_value=td,
            ), mock.patch.object(hardwareid, "PortIO", TrackingPortIO):
                holder = hardwareid._acquire_hardware_lock(lock_path)
                try:
                    result = hardwareid.scan_superio()
                finally:
                    holder.close()
                self.assertEqual(opened, [])
                self.assertEqual(result["devices"], [])
                self.assertTrue(any("另一个硬件控制进程" in p for p in result["problems"]))

                result_after = hardwareid.scan_superio()
                self.assertEqual(opened, [(0x2e, 2), (0x4e, 2)])
                self.assertEqual(result_after["problems"], [])

    def test_probe_channels_stops_early_and_restores_on_stop_event(self):
        restored = []
        stop = threading.Event()

        class SlowChannel:
            index = 1
            controllable = True
            enable_supported = True
            profile = fanhardware.profile_for("nct6775")
            mode = 1
            temp_sel = None
            temp_sel_label = None
            enable = 5
            duty = 90
            rpm = 1200

            def write_enable(self, value):
                self.enable = value
                restored.append(("enable", value))

            def write_duty(self, value):
                self.duty = value
                restored.append(("duty", value))

        ch = SlowChannel()
        timer = threading.Timer(0.05, stop.set)
        timer.start()
        started = time.monotonic()
        try:
            fanhardware.probe_channels(
                [ch], high_settle=10.0, low_settle=10.0, window=5.0,
                stop_event=stop,
            )
        finally:
            timer.cancel()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0)
        self.assertEqual(ch.enable, 5)
        self.assertEqual(ch.duty, 90)
        self.assertIn(("enable", 5), restored)

    def test_duplicate_unique_id_fails_closed_for_both_cards(self):
        fanhardware._reset_hba_registry(clear=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                for host_name in ("host0", "host1"):
                    hdir = os.path.join(td, "scsi_host", host_name)
                    os.makedirs(hdir, exist_ok=True)
                    for k, v in (
                        ("proc_name", "mpt3sas"),
                        ("unique_id", "0"),
                        ("board_name", "SAS9300-8i"),
                    ):
                        with open(os.path.join(hdir, k), "w") as handle:
                            handle.write(v + "\n")
                sensors = fanhardware._discover_hba_sensors(
                    os.path.join(td, "scsi_host", "host*")
                )
                self.assertEqual(len(sensors), 2)
                self.assertTrue(all(s.ioc_number is None for s in sensors))
                self.assertEqual(len({s.id for s in sensors}), 2)
                self.assertEqual(len({s.label for s in sensors}), 2)
                self.assertTrue(all(s.temperature() is None for s in sensors))
                self.assertTrue(all(bool(s.last_error) for s in sensors))
        finally:
            fanhardware._reset_hba_registry(clear=True)

    def test_reset_hba_preserves_healthy_cards_and_validates_id(self):
        fanhardware._reset_hba_registry(clear=True)
        try:
            healthy = fanhardware._get_or_create_hba_sensor(
                ("/dev/mpt3ctl", 0), "hba:mpt3sas0:temp1", "/dev/mpt3ctl",
                "mpt3sas", 0, "阵列卡 HBA0", host="host0",
            )
            tripped = fanhardware._get_or_create_hba_sensor(
                ("/dev/mpt3ctl", 1), "hba:mpt3sas1:temp1", "/dev/mpt3ctl",
                "mpt3sas", 1, "阵列卡 HBA1", host="host1",
            )
            now = time.monotonic()
            healthy._last_good = 55.0
            healthy._last_good_at = now
            healthy.current = 55.0
            healthy._read_at = now
            tripped._trip_circuit_breaker_locked("ENODATA tripped", now)

            reset_count = fanhardware.reset_hba_circuit_breaker(None)
            self.assertEqual(reset_count, 1)
            self.assertEqual(healthy.cached_reading()[0], 55.0)
            self.assertIsNone(tripped.disabled_reason)

            # Empty / non-string id rejected with HTTP 400 on POST /api/action
            c = fancontrold.Controller("/tmp/unused-cfg.json", lambda _m: None)
            for bad_body in (b'{"action":"reset-hba","id":""}',
                             b'{"action":"reset-hba","id":123}'):
                h = object.__new__(fancontrold.Handler)
                h.path = "/api/action"
                h.command = "POST"
                h.headers = {"Content-Length": str(len(bad_body))}
                h.rfile = io.BytesIO(bad_body)
                h.server = type("S", (), {
                    "gateway_prefix": "",
                    "controller": c,
                    "diagnostics": None,
                    "auth_token": None,
                    "bind_host": "127.0.0.1",
                    "allow_remote_debug": False,
                    "require_admin": False,
                })()
                h.authorise = lambda: None
                codes = []
                h._error = lambda code, msg, close=False: codes.append((code, msg))
                h.do_POST()
                self.assertEqual(codes[0][0], 400)
        finally:
            fanhardware._reset_hba_registry(clear=True)

    def test_cold_start_wait_prevents_tick1_false_degraded_and_warmup_label(self):
        fanhardware._reset_hba_registry(clear=True)
        try:
            gate = threading.Event()
            sensor = fanhardware.MptHbaSensor(
                "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 9300-8i",
            )
            page7 = hba.build_io_unit_page7(ioc_temp=54, ioc_unit=2)

            def slow_read(_hdr):
                gate.wait(timeout=1.0)
                return page7, "ok", None, (5, 10, 0), False

            sensor._read_io_unit_page7 = slow_read
            sensor.temperature()
            self.assertTrue(sensor.is_warming_up())
            self.assertEqual(sensor.seconds_until_due(), sensor.CACHE_SECONDS)
            with mock.patch.object(fanhardware, "_discover_hba_sensors", return_value=[sensor]), \
                    mock.patch.object(fanhardware, "hwmon_nodes", return_value=[]):
                inv = fanhardware.list_temp_inventory([sensor])
                row = next(r for r in inv if r["id"] == sensor.id)
                self.assertIn("首次采样", row["reason"])

            with tempfile.TemporaryDirectory() as td:
                ctrl = fancontrold.Controller(os.path.join(td, "config.json"), lambda _m: None)
                ctrl.aux = [sensor]
                timer = threading.Timer(0.05, gate.set)
                timer.start()
                try:
                    ctrl.wait_initial_hba_samples(timeout=1.0)
                finally:
                    timer.cancel()
                self.assertFalse(sensor.is_warming_up())
                self.assertEqual(sensor.cached_reading()[0], 54.0)
        finally:
            fanhardware._reset_hba_registry(clear=True)

    def test_offline_enabled_gpu_and_aux_visible_in_source_list(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl = fancontrold.Controller(os.path.join(td, "config.json"), lambda _m: None)
            ctrl.gpus = []
            ctrl.aux = []
            ctrl.config = fanconfig.normalise({
                "sources": {
                    "cpu": True,
                    "hdd": False,
                    "gpus": {"gpu:0000:01:00.0": True, "gpu:0000:02:00.0": False},
                    "aux": {"aux:hba:mpt3sas0:temp1": True},
                },
                "fans": [{
                    "channel": 1,
                    "name": "FAN1",
                    "mode": "curve",
                    "source": ["cpu", "gpu:0000:01:00.0", "aux:hba:mpt3sas0:temp1"],
                }],
            })
            items = {item["key"]: item for item in ctrl.source_list()}
            self.assertIn("gpu:0000:01:00.0", items)
            self.assertTrue(items["gpu:0000:01:00.0"]["missing"])
            self.assertTrue(items["gpu:0000:01:00.0"]["enabled"])
            self.assertNotIn("gpu:0000:02:00.0", items)
            self.assertIn("aux:hba:mpt3sas0:temp1", items)
            self.assertTrue(items["aux:hba:mpt3sas0:temp1"]["missing"])

    def test_hwmon_host_parent_pairing_oem_placeholder_and_unsupported_backoff(self):
        fanhardware._reset_hba_registry(clear=True)
        try:
            with tempfile.TemporaryDirectory() as td:
                pci_dir = os.path.join(td, "devices", "0000:04:00.0")
                host_dir = os.path.join(pci_dir, "host0")
                os.makedirs(host_dir, exist_ok=True)
                for k, v in (
                    ("proc_name", "mpt3sas"),
                    ("unique_id", "0"),
                    ("board_name", "Unknown\x00"),
                    ("version_product", "SAS3008  IT"),
                ):
                    with open(os.path.join(host_dir, k), "w") as handle:
                        handle.write(v + "\n")
                scsi_dir = os.path.join(td, "scsi_host")
                os.makedirs(scsi_dir, exist_ok=True)
                os.symlink(host_dir, os.path.join(scsi_dir, "host0"))

                hwmon_dir = os.path.join(td, "hwmon0")
                os.makedirs(hwmon_dir, exist_ok=True)
                os.symlink(host_dir, os.path.join(hwmon_dir, "device"))
                with open(os.path.join(hwmon_dir, "name"), "w") as handle:
                    handle.write("mpt3sas\n")
                with open(os.path.join(hwmon_dir, "temp1_input"), "w") as handle:
                    handle.write("61000\n")

                with mock.patch.object(
                    fanhardware, "hwmon_nodes", return_value=[(hwmon_dir, "mpt3sas")]
                ):
                    sensors = fanhardware._discover_hba_sensors(
                        os.path.join(scsi_dir, "host*")
                    )
                self.assertEqual(len(sensors), 1)
                self.assertEqual(sensors[0].hwmon_path, hwmon_dir)
                self.assertEqual(sensors[0].label, "阵列卡 SAS3008 IT")

                # Switching from tripped ioctl sensor to hwmon clears disabled_reason
                sensors[0].hwmon_path = None
                sensors[0]._trip_circuit_breaker_locked("ENODATA", time.monotonic())
                with mock.patch.object(
                    fanhardware, "hwmon_nodes", return_value=[(hwmon_dir, "mpt3sas")]
                ):
                    sensors2 = fanhardware._discover_hba_sensors(
                        os.path.join(scsi_dir, "host*")
                    )
                self.assertIs(sensors2[0], sensors[0])
                self.assertIsNone(sensors2[0].disabled_reason)

            # Unsupported PAGE_HEADER (IOCStatus=0x0022) & dual NOT_PRESENT jump to MAX_BACKOFF_SECONDS
            for mode in ("invalid_page", "no_sensor"):
                s = fanhardware.MptHbaSensor(
                    "hba:mpt2sas0:temp1", "/dev/mpt2ctl", "mpt2sas", 0, "阵列卡 SAS2008",
                )
                if mode == "invalid_page":
                    s._read_io_unit_page7 = lambda _h: (
                        None, "unsupported", "阵列卡固件不支持 IO Unit Page 7（IOCStatus=0x0022）",
                        None, True,
                    )
                else:
                    s._read_io_unit_page7 = lambda _h: (
                        hba.build_io_unit_page7(ioc_temp=0, ioc_unit=0, board_temp=0, board_unit=0),
                        "ok", None, (5, 10, 0), False,
                    )
                hba.sample_sync(s)
                self.assertEqual(s._retry_after, s.MAX_BACKOFF_SECONDS)
        finally:
            fanhardware._reset_hba_registry(clear=True)

    def test_fintek_profiles_mpt_offsets_and_fandiag_hba_errors(self):
        for chip in ("f71858ad", "f81966", "f81968"):
            self.assertEqual(fanhardware.profile_for(chip).key, "f71882fg")
        self.assertEqual(fanhardware.profile_for("f71806f").key, "f71805f")

        # Complete struct mpt3_ioctl_command ABI offset check
        ptr_sz = ctypes.sizeof(ctypes.c_void_p)
        self.assertEqual(fanhardware._MptIoctlCommand.data_in_buf_ptr.offset, 16 + ptr_sz)
        self.assertEqual(fanhardware._MptIoctlCommand.max_reply_bytes.offset, 16 + 4 * ptr_sz)
        self.assertEqual(fanhardware._MptIoctlCommand.data_in_size.offset, 20 + 4 * ptr_sz)
        self.assertEqual(fanhardware._MptIoctlCommand.data_sge_offset.offset, 32 + 4 * ptr_sz)

        # fandiag includes HBA errors, temp_inventory HBA rows, and megaraid_sas/mpi3mr
        self.assertIn("megaraid_sas", fandiag.MODULE_GREP)
        self.assertIn("mpi3mr", fandiag.MODULE_GREP)
        text, _errs = fandiag.build_report({
            "app_name": "niufan",
            "app_title": "NiuFan",
            "version": fancontrold.VERSION,
            "paths": {},
            "status": {
                "source_list": [{
                    "key": "aux:hba:mpt3sas0:temp1",
                    "label": "阵列卡 SAS9300-8i",
                    "temperature": None,
                    "enabled": True,
                    "detail": "阵列卡 SAS9300-8i",
                    "disabled_reason": "/dev/mpt3ctl 触发超时/硬件复位（ENODATA）",
                }],
                "fans": [],
            },
            "hardware": {
                "channels": [],
                "temp_inventory": [{
                    "id": "hba:mpt3sas0:temp1",
                    "chip": "mpt3sas",
                    "label": "阵列卡 SAS9300-8i",
                    "temperature": None,
                    "role": "skipped",
                    "reason": "ENODATA 熔断",
                }],
            },
            "config": None,
            "channels": [],
            "unsupported": [],
            "runtime_logs": [],
            "runtime_logs_missing": [],
            "controllable_fan_controller_count": 0,
        })
        self.assertIn("熔断=/dev/mpt3ctl", text)
        self.assertIn("阵列卡温度清单", text)
        self.assertIn("ENODATA 熔断", text)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
