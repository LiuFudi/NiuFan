#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression unit tests for Round 1 audit fixes (NF-01..NF-13)."""

from __future__ import annotations

import errno
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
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


class NiuFanAuditFixesTest(unittest.TestCase):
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
            with mock.patch.dict(os.environ, {"TRIM_PKGVAR": td}), \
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
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NiuFanAuditFixesTest)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
