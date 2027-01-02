#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LiuFudi
#
# This file is part of niufan, licensed under the GNU General Public
# License version 3 or (at your option) any later version.
# See the LICENSE file for the full text.
"""niufan daemon.

Reads a temperature source (CPU, GPU or disks), runs it through a per-fan
curve and drives the SuperIO PWM output accordingly.  A small HTTP server --
by default on a Unix socket for the fnOS gateway -- serves the web UI and a
JSON API.

Subcommands::

    fancontrold.py run          start the control loop and the HTTP server
    fancontrold.py init-config  write a default config for the detected fans
    fancontrold.py restore      hand every fan back to the BIOS
    fancontrold.py status       print the current status as JSON

The daemon needs root: it writes ``/sys/class/hwmon/*/pwm*`` and may load
kernel modules.
"""

from __future__ import annotations

import argparse
import copy
import hmac
import http.server
import ipaddress
import json
import math
import os
import signal
import socketserver
import sys
import threading
import time
import urllib.parse
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fanconfig  # noqa: E402
import fandiag  # noqa: E402
import fanhardware  # noqa: E402

APP_NAME = "niufan"
#: Name shown to the operator in log lines and --help.  Purely cosmetic: the
#: identifier above stays ``niufan`` because it names the config directory, the
#: gateway path and the value reported by /api/ping.
APP_TITLE = "NiuFan"
#: What the app was called before 2.0.0.  Only used to pick up an existing
#: configuration on the first start after the rename.
LEGACY_APP_NAME = "fn-fancontrol"
# Must be kept in step with the ``version`` field of the package manifest:
# the app center does not export TRIM_APPVER to the daemon.
VERSION = "2.2.5"

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #


class Log:
    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.lock = threading.Lock()

    def __call__(self, message):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            self.stream.write("%s - %s\n" % (stamp, message))
            self.stream.flush()


# --------------------------------------------------------------------------- #
# controller
# --------------------------------------------------------------------------- #


def _reject_json_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _json_loads(raw_bytes):
    return json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)


def _require_boot_id(value):
    """An unreadable or partial ID proves neither a reboot nor a match."""
    try:
        parsed = uuid.UUID(value) if isinstance(value, str) else None
    except ValueError:
        parsed = None
    if parsed is None or not parsed.int or str(parsed) != value:
        raise OSError("cannot verify boot ID for fan recovery")
    return value


def _current_boot_id():
    return _require_boot_id(fanhardware.read_text("/proc/sys/kernel/random/boot_id"))


class Controller:
    """Owns the fan state: it is the only place that writes PWM values."""

    def __init__(self, config_path, log):
        self.config_path = config_path
        self.ownership_path = None
        self._ownership_boot_id = None
        self.log = log
        self.lock = threading.RLock()
        self._op_lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None

        self.channels = {}
        self.chip = None
        self.profile = None
        self.controllable = False
        self.paused = threading.Event()   # set while a probe owns the hardware
        self.config = None
        self.applied = {}       # channel -> "manual" | "auto"
        self.written = {}       # channel -> last duty written
        self.duty_mismatch_at = {}  # channel -> last override log timestamp
        self.hold = {}          # channel -> (temp, duty) used for hysteresis
        self.fan_state = {}     # channel -> last evaluated state
        self.original = {}      # channel -> (enable, duty) before we touched it
        self.mode_at = {}       # channel -> when manual mode was last asserted
        self.probe_results = {} # channel -> latest calibration result
        self.hardware_changes = []  # what changed since the last calibration
        # keyed by source key: "cpu", "hdd", one "gpu:<id>" per GPU and one
        # "aux:<chip>:<tempN>" per extra sensor
        self.sources = {}
        self.disks = []
        self.gpus = []
        self.aux = []
        self.hdd_read_at = 0.0
        self.degraded = False
        self.updated = 0.0
        self.hardware_ready = False
        self.active_identity = None
        self.driver_mode = "unknown"
        self.driver_mode_label = "未识别"
        self.driver_preference = "auto"
        self.last_identity = None

    def record_identity(self, identity):
        """Remember who last came through the gateway, for the UI footer."""
        self.last_identity = {
            "username": identity.get("username"),
            "isadmin": identity.get("isadmin"),
            "at": time.time(),
        }

    # -- hardware ---------------------------------------------------------- #

    @property
    def gpu_keys(self):
        """Source keys for the GPUs present on this machine."""
        return [fanconfig.GPU_PREFIX + gpu.id for gpu in self.gpus]

    @property
    def aux_keys(self):
        """Source keys for the extra sensors present on this machine."""
        return [fanconfig.AUX_PREFIX + sensor.id for sensor in self.aux]

    def hardware_fingerprint(self):
        """The two things that can invalidate a calibration.

        The CPU (headers may be bound to it through PECI) and the set of fan
        headers themselves.  Disks and GPUs are deliberately left out: they come
        and go without the fans caring, and a calibration re-run over a USB
        enclosure plugged in for an afternoon would be noise, not safety.
        """
        with self.lock:
            channels = sorted(self.channels)
        model = fanhardware.cpu_model()
        return {
            "cpu": [model] if model else [],
            "channels": ["CH%d" % index for index in channels],
        }

    def load_driver_preference(self):
        """Read the persisted backend choice before the first hardware scan."""
        preference = "auto"
        try:
            with open(self.config_path, "r") as handle:
                raw = json.load(handle)
            if isinstance(raw, dict):
                candidate = str(raw.get("driver_preference") or "auto")
                if candidate in fanconfig.DRIVER_PREFERENCES:
                    preference = candidate
        except (OSError, ValueError):
            pass
        self.driver_preference = preference
        return preference

    def _require_running(self):
        if self.stop_event.is_set():
            raise OSError("fan controller is stopping")

    def refresh_hardware(self, preference=None, *, passive=False):
        """Re-scan hwmon; safe to call at any time."""
        with self._op_lock:
            self._require_running()
            # A rescan can replace the controller even with the same preference.
            self._release_channels(self.original)
            with self.lock:
                self._clear_outputs()
            return self._refresh_hardware_locked(preference, passive)

    def _refresh_hardware_locked(self, preference, passive):
        preference = preference or self.driver_preference or "auto"
        self.driver_preference = preference
        if passive:
            path, chip, profile = fanhardware.hwmon_controller()
        else:
            loaded = fanhardware.ensure_modules(self.log, preference)
            if loaded:
                self.log("loaded kernel module(s): %s" % ", ".join(loaded))
            path, chip, profile = fanhardware.find_controller(preference)
        # Probe slow / ioctl-backed sensors outside self.lock so UI status
        # polls and the control loop are never blocked while scanning hardware.
        disks = fanhardware.list_disk_sensors()
        gpus = fanhardware.list_gpu_sensors()
        aux = fanhardware.list_aux_sensors()
        with self.lock:
            self.chip = chip
            self.profile = profile
            # Do not let fan_channels() re-discover a controller with its own
            # auto fallback: in "fnOS driver" mode that silently brought back
            # the third-party qnap8528 module this mode is supposed to ignore.
            if path is None or profile is None:
                self.channels = {}
            else:
                self.channels = {
                    c.index: c
                    for c in fanhardware.fan_channels(profile, path)}
            self.hardware_ready = bool(self.channels)
            self.controllable = any(c.controllable
                                    for c in self.channels.values())
            active = fanhardware.hardware_identity()
            self.active_identity = active.as_dict() if active is not None else None
            if (isinstance(path, fanhardware.RawControllerSource)
                    and self.channels and self.controllable):
                self.driver_mode = "software"
                self.driver_mode_label = "软件驱动"
            elif (isinstance(path, str) and profile is not None
                  and profile.software_driver):
                # Third-party kernel modules (qnap8528) are software drivers,
                # not the drivers fnOS itself ships.
                self.driver_mode = "software"
                self.driver_mode_label = "软件驱动"
            elif isinstance(path, str):
                self.driver_mode = "fnos"
                self.driver_mode_label = "飞牛驱动"
            else:
                self.driver_mode = "unknown"
                self.driver_mode_label = "未识别"
            self.disks = disks
            self.gpus = gpus
            self.aux = aux
        if self.aux:
            self.log("extra temperature sensor(s): %s"
                     % ", ".join(sensor.label for sensor in self.aux))
        if not self.hardware_ready:
            self.log("no fan controller with a PWM channel was found")
        elif not self.controllable:
            self.log("fan controller %s (%s) is monitor-only: %s"
                     % (chip, profile.key, profile.note))
        else:
            headers = ["%d%s" % (c.index, "" if c.present else "?")
                       for c in sorted(self.channels.values(), key=lambda x: x.index)]
            self.log("fan controller %s (%s), %d PWM header(s): %s"
                     % (chip, profile.key, len(self.channels), " ".join(headers)))

    def set_driver_preference(self, preference):
        """Persist and immediately apply a user-selected backend."""
        if preference not in ("fnos", "software"):
            raise ValueError("unknown driver preference: %s" % preference)

        with self._op_lock:
            self._require_running()
            config = fanconfig.load(self.config_path, None, None)
            if config is None:
                config = copy.deepcopy(fanconfig.DEFAULT_CONFIG)
            config["driver_preference"] = preference
            config["setup_complete"] = False
            config["probe"] = {"at": None, "results": []}
            for fan in config.get("fans") or []:
                fan["calibration"] = None
            self.paused.set()
            try:
                self._release_channels(self.original)
                fanconfig.save(self.config_path, config)
                with self.lock:
                    self.probe_results = {}
                    self._clear_outputs()
                fanhardware.reset_hardware_identity()
                self.refresh_hardware(preference=preference)
                self.load_config()
            finally:
                self.paused.clear()
            self.log("driver mode preference set to %s" % preference)
            return preference

    # -- config ------------------------------------------------------------ #

    def _migrate_disk_selection(self, config):
        """Rewrite position-derived device names (``sda``) into stable disk ids.

        ``sda`` only means "whichever disk the kernel enumerated first", so a
        configuration that stores it silently starts following a *different*
        drive as soon as disks are re-cabled or the boot order changes.
        Existing selections are upgraded in place using the current mapping.
        """
        selected = (config.get("sources") or {}).get("hdd_devices") or []
        if not selected:
            return config
        by_device = {sensor.device: sensor.id for sensor in self.disks if sensor.device}
        known = {sensor.id for sensor in self.disks}
        migrated = []
        changed = False
        for item in selected:
            if item in known:
                migrated.append(item)
            elif item in by_device and by_device[item] != item:
                migrated.append(by_device[item])
                changed = True
            else:
                migrated.append(item)   # unknown disk: leave it alone
        if changed:
            config["sources"]["hdd_devices"] = migrated
            fanconfig.save(self.config_path, config)
            self.log("disk selection migrated from device names to stable ids")
            for old, new in zip(selected, migrated):
                if old != new:
                    self.log("  %s -> %s" % (old, fandiag.mask_disk_id(new) or new))
        return config

    def _migrate_legacy_config(self):
        """Pull the pre-rename configuration across, once.

        The app used to be called ``fn-fancontrol``.  Its config sits in a
        sibling directory under the same ``@appconf`` volume, so a user who had
        already tuned curves and run a calibration would otherwise meet the
        renamed app with an empty wizard.  Copy it over only when there is
        nothing here yet, and never look at it again.
        """
        if os.path.exists(self.config_path):
            return False
        config_dir = os.path.dirname(os.path.abspath(self.config_path))
        legacy = os.path.join(os.path.dirname(config_dir), LEGACY_APP_NAME,
                              os.path.basename(self.config_path))
        if not os.path.isfile(legacy):
            return False
        try:
            with open(legacy, "rb") as source:
                payload = source.read()
            os.makedirs(config_dir, exist_ok=True)
            with open(self.config_path, "wb") as target:
                target.write(payload)
        except OSError as exc:
            self.log("could not migrate the old configuration: %s" % exc)
            return False
        self.log("migrated the configuration from %s (the app used to be called "
                 "%s)" % (legacy, LEGACY_APP_NAME))
        return True

    def load_config(self, create_if_missing=True):
        channels = list(self.channels.values())
        self._migrate_legacy_config()

        # A config written before the detection wizard existed has no
        # setup_complete key.  Show the wizard once so those users get to pick
        # from every real channel too, then persist the decision.
        legacy = False
        try:
            with open(self.config_path, "r") as handle:
                raw_existing = json.load(handle)
                legacy = isinstance(raw_existing, dict) and "setup_complete" not in raw_existing
        except (OSError, ValueError):
            legacy = False

        config = fanconfig.load(self.config_path, channels, self.gpu_keys)
        if config is None:
            if not create_if_missing:
                return None
            config = fanconfig.build_default_config(channels, gpu_keys=self.gpu_keys)
            fanconfig.save(self.config_path, config)
            self.log("created default config at %s" % self.config_path)
        elif legacy:
            config["setup_complete"] = False
            fanconfig.save(self.config_path, config)
            self.log("config predates the detection wizard; showing it once")

        self._migrate_disk_selection(config)

        # Reload the calibrations that are already stored, so the detection
        # table is populated the moment the UI opens instead of looking empty
        # after every restart or upgrade.
        stored = {}
        probe = config.get("probe") or {}
        for item in probe.get("results") or []:
            try:
                entry = dict(item)
                entry["stored"] = True
                if probe.get("at") is not None and math.isfinite(float(probe["at"])):
                    entry["at"] = int(probe["at"])
                stored[int(entry["channel"])] = entry
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        # Older configs only kept a calibration for the channels being managed;
        # fold those in so an upgrade does not blank the table either.
        for fan in config.get("fans", []):
            if fan["channel"] in stored:
                continue
            result = fanconfig.calibration_as_result(fan["channel"],
                                                     fan.get("calibration"))
            if result:
                result["stored"] = True
                stored[fan["channel"]] = result

        with self.lock:
            self.config = config
            self.probe_results = stored
            preference = config.get("driver_preference") or "auto"
            if preference in fanconfig.DRIVER_PREFERENCES:
                self.driver_preference = preference

        self._check_hardware_change(config)
        return config

    def _persist_metadata(self, **updates):
        """Update metadata fields on disk without discarding unmapped fans."""
        on_disk = fanconfig.load(self.config_path, None, self.gpu_keys)
        if on_disk is None:
            on_disk = copy.deepcopy(self.config or fanconfig.DEFAULT_CONFIG)
        on_disk.update(updates)
        fanconfig.save(self.config_path, on_disk)

    def _check_hardware_change(self, config):
        """Re-open the wizard when the machine is no longer the calibrated one."""
        current = self.hardware_fingerprint()
        stored = config.get("fingerprint")
        if not stored:
            # Nothing on record yet: the config predates this feature, or the
            # calibration was never finished.  Adopt the hardware as it is now
            # -- treating "no record" as "everything changed" would force a
            # pointless re-calibration on every upgrade.
            config["fingerprint"] = current
            try:
                self._persist_metadata(fingerprint=current)
            except OSError as exc:
                self.log("could not record the hardware fingerprint: %s" % exc)
            self.hardware_changes = []
            return []
        changes = fanhardware.describe_hardware_changes(stored, current)
        self.hardware_changes = changes
        if not changes:
            return changes
        if config.get("setup_complete", True):
            config["setup_complete"] = False
            try:
                self._persist_metadata(setup_complete=False)
            except OSError as exc:
                self.log("could not save the re-calibration flag: %s" % exc)
        self.log("hardware changed since the last calibration: %s"
                 % "; ".join(changes))
        return changes

    def _clear_outputs(self):
        # Original hardware snapshots outlive the cache of our most recent writes.
        self.applied.clear()
        self.mode_at.clear()
        self.written.clear()
        self.duty_mismatch_at.clear()
        self.hold.clear()

    def apply_config(self, raw):
        """Validate, persist and immediately apply a new configuration."""
        with self._op_lock:
            self._require_running()
            return self._apply_config_locked(raw)

    def _apply_config_locked(self, raw):
        channels = list(self.channels.values())
        config = fanconfig.normalise(raw, channels, self.gpu_keys)
        self._migrate_disk_selection(config)
        fanconfig.save(self.config_path, config)
        with self.lock:
            managed = {fan["channel"] for fan in config["fans"]}
            if self.config is None or self.config["sources"] != config["sources"]:
                self.hdd_read_at = 0
            self.config = config
            self._clear_outputs()
            self.fan_state = {
                index: state
                for index, state in self.fan_state.items()
                if index in managed
            }

        self._release_channels(self.original.keys() - managed)

        self.log("configuration updated (%d fan(s))" % len(config["fans"]))
        return config

    def restore_auto(self):
        with self._op_lock:
            self._require_running()
            config = dict(self.config or fanconfig.DEFAULT_CONFIG, enabled=False)
            with self.lock:
                self.config = config
                self._clear_outputs()
            expected = {ch.index for ch in self.channels.values() if ch.controllable}
            restored = fanhardware.restore_all_to_auto(self.log, self.channels.values())
            for index in restored:
                self.applied[index] = "auto"
            journal_error = None
            try:
                self._forget_original(restored)
            except OSError as exc:
                journal_error = exc
            save_error = None
            try:
                fanconfig.save(self.config_path, config)
            except OSError as exc:
                save_error = exc
            failed = (expected - set(restored)) | self.original.keys()
            if failed:
                raise OSError("could not restore fan(s) %s" % sorted(failed))
            if journal_error is not None:
                raise journal_error
            if save_error is not None:
                raise save_error
            return restored

    # -- temperature sources ----------------------------------------------- #

    def _read_sources(self, force_disks=False):
        with self.lock:
            config = self.config or fanconfig.DEFAULT_CONFIG
            gpus = list(self.gpus)
            aux = list(self.aux)
            channels = self.channels
            readings = self.sources.copy()
        wanted = config["sources"]
        disks = None
        now = time.monotonic()

        # CPU and GPU are read unconditionally, even when switched off: the UI
        # can then show "43C (not enabled)" rather than a bare dash, which is
        # the difference between "no sensor on this machine" and "you have not
        # turned it on".  The enabled flag only decides who may follow it.
        value, detail = fanhardware.read_cpu()
        readings["cpu"] = {"temperature": value, "detail": detail}

        for gpu in gpus:
            key = fanconfig.GPU_PREFIX + gpu.id
            readings[key] = {
                "temperature": gpu.temperature(),
                "detail": gpu.label or gpu.id,
            }

        # Extra sensors are likewise read whether or not they are switched on.
        for sensor in aux:
            readings[fanconfig.AUX_PREFIX + sensor.id] = {
                "temperature": sensor.temperature(),
                "detail": sensor.label or sensor.id,
            }

        if not wanted.get("hdd"):
            # Disks are different: reading them can spin a sleeping drive up,
            # so a switched-off disk source is genuinely not polled.
            readings["hdd"] = {"temperature": None, "detail": "未启用"}
        elif force_disks or not self.hdd_read_at or now - self.hdd_read_at >= config["hdd_interval"]:
            selected = wanted.get("hdd_devices") or None
            disks = fanhardware.list_disk_sensors()
            value, detail = fanhardware.read_hdd(disks, selected)
            readings["hdd"] = {"temperature": value, "detail": detail}

        with self.lock:
            if channels is self.channels and config is (self.config or fanconfig.DEFAULT_CONFIG):
                self.sources = readings
                if disks is not None:
                    self.disks = disks
                    self.hdd_read_at = now

    @staticmethod
    def _source_enabled(key, wanted, gpu_switches):
        if key.startswith(fanconfig.GPU_PREFIX):
            return bool(gpu_switches.get(key, False))
        if key.startswith(fanconfig.AUX_PREFIX):
            return bool((wanted.get("aux") or {}).get(key, False))
        return bool(wanted.get(key))

    def _source_state(self):
        """Latest readings merged with the configured on/off switches.

        ``enabled`` is taken from the *config*, not from the last poll, so a
        toggle is reflected the moment it is saved rather than up to one control
        interval later.
        """
        with self.lock:
            gpus = list(self.gpus)
            aux = list(self.aux)
            readings = {key: dict(info) for key, info in self.sources.items()}
            config = self.config or fanconfig.DEFAULT_CONFIG
        wanted = config["sources"]
        gpu_switches = wanted.get("gpus") or {}

        # The worker may have finished (or tripped) during a slow disk poll.
        for sensor in aux:
            if not isinstance(sensor, fanhardware.MptHbaSensor):
                continue
            sample = sensor.as_dict()
            info = {"temperature": sample["temperature"], "detail": sensor.label or sensor.id}
            for field in ("last_error", "disabled_reason"):
                if field in sample:
                    info[field] = sample[field]
            readings[fanconfig.AUX_PREFIX + sensor.id] = info

        keys = (["cpu"] + [fanconfig.GPU_PREFIX + g.id for g in gpus] + ["hdd"]
                + [fanconfig.AUX_PREFIX + s.id for s in aux])
        state = {}
        for key in keys:
            info = readings.get(key) or {"temperature": None, "detail": None}
            info["enabled"] = self._source_enabled(key, wanted, gpu_switches)
            state[key] = info
        return state

    def _evaluate_sources(self, keys):
        """Return ``(max_temp, missing_enabled_keys)`` for ``keys``.

        Any *enabled* source bound to a fan that currently reads ``None``
        (including tripped or disappeared sensors) is reported in
        ``missing_enabled_keys`` so curve control degrades safely instead of
        silently following only the remaining cooler sources.
        """
        with self.lock:
            config = self.config or fanconfig.DEFAULT_CONFIG
        wanted = config["sources"]
        gpu_switches = wanted.get("gpus") or {}
        state = self._source_state()
        best = None
        missing = []
        for key in keys:
            info = state.get(key)
            if info is None:
                if self._source_enabled(key, wanted, gpu_switches):
                    missing.append(key)
                continue
            if not info.get("enabled", True):
                continue  # switched off: readable, but not a control input
            value = info.get("temperature")
            if value is None:
                missing.append(key)
                continue
            best = value if best is None else max(best, value)
        return best, missing

    def _effective_temperature(self, keys):
        best, _missing = self._evaluate_sources(keys)
        return best

    # -- control ----------------------------------------------------------- #

    def _record_ownership(self, indexes):
        if not self.ownership_path:
            return
        if not indexes:
            try:
                os.unlink(self.ownership_path)
            except FileNotFoundError:
                pass
            self._ownership_boot_id = None
            return
        # Shrinking a live record must still work if procfs becomes unreadable.
        boot_id = self._ownership_boot_id
        if boot_id is None or any(index not in self.original for index in indexes):
            current = _current_boot_id()
            if boot_id is not None and boot_id != current:
                raise OSError("boot ID changed during fan control")
            boot_id = current
        fanconfig.save(self.ownership_path, {
            "chip": self.chip,
            "driver": self.driver_preference,
            "channels": sorted(indexes),
            "boot": boot_id,
        })
        self._ownership_boot_id = boot_id

    def _remember_original(self, channel, snapshot=None):
        """Snapshot a channel's BIOS state before the first write to it.

        Needed so that removing a fan from the configuration can put the
        channel back exactly as the BIOS had it, instead of forcing auto mode
        onto a header the BIOS deliberately runs in manual mode.
        """
        if channel.index in self.original:
            return
        if snapshot is None:
            snapshot = (channel.enable, channel.duty)
        self._record_ownership(set(self.original) | {channel.index})
        self.original[channel.index] = snapshot

    def _forget_original(self, indexes):
        # If persisting the release fails, keep the snapshots available for retry.
        self._record_ownership(self.original.keys() - indexes)
        for index in indexes:
            self.original.pop(index, None)

    #: Re-assert manual mode this often.  Some boards (ASUS in particular) take
    #: the SuperIO back periodically, which silently drops the fan to the BIOS
    #: curve while we keep believing we are in control.  One register write is
    #: cheap insurance against that.
    REASSERT_SECONDS = 30.0

    def _apply_duty(self, channel, duty):
        if not channel.controllable:
            return
        index = channel.index
        mode = self.applied.get(index)
        now = time.monotonic()
        last_mode_at = self.mode_at.get(index)
        stale = last_mode_at is None or (now - last_mode_at) >= self.REASSERT_SECONDS
        if mode != "manual" or stale:
            previous_enable = None
            if channel.enable_supported and mode == "manual" and stale:
                try:
                    previous_enable = channel.enable
                except OSError:
                    pass
            if mode != "manual":
                self._remember_original(channel)
            if channel.enable_supported:
                # profile.manual, not a hard-coded 1: the value differs per driver
                channel.write_enable(channel.profile.manual)
                if (previous_enable is not None
                        and previous_enable != channel.profile.manual):
                    self.log(
                        "fan%d: firmware/BIOS reset manual mode "
                        "(enable=%s), reasserted" % (index, previous_enable))
            self.applied[index] = "manual"
            self.mode_at[index] = time.monotonic()
            if mode != "manual":
                self.written.pop(index, None)
        actual_duty = None
        try:
            actual_duty = channel.duty
        except OSError:
            pass
        # Allow a small readback error: qnap8528 stores the duty as a
        # percentage and converts back, so writing 180 can read back as 178.
        # Without the tolerance every tick would look like firmware override.
        overridden = (actual_duty is not None
                      and abs(actual_duty - duty) > 2
                      and self.written.get(index) == duty)
        if self.written.get(index) != duty or overridden:
            if overridden:
                now = time.monotonic()
                last_mismatch = self.duty_mismatch_at.get(index)
                if (last_mismatch is None
                        or (now - last_mismatch) >= self.REASSERT_SECONDS):
                    self.log(
                        "fan%d: PWM readback %s != requested %s; "
                        "firmware/BIOS may be overriding, rewrote"
                        % (index, actual_duty, duty))
                    self.duty_mismatch_at[index] = now
            channel.write_duty(duty)
            self.written[index] = duty

    def _apply_auto(self, channel):
        if not channel.controllable or self.applied.get(channel.index) == "auto":
            return
        self._remember_original(channel)
        if not channel.enable_supported:
            # This controller has no pwmN_enable (qnap8528 / QNAP IT8528 EC),
            # so there is no BIOS automatic mode to return to.  Put back the
            # duty that was there before we took over; with no snapshot, full
            # speed is the safe choice -- otherwise the fan would freeze at
            # whatever the last curve value happened to be.
            original = self.original.get(channel.index) or (None, None)
            duty = original[1]
            channel.write_duty(
                255 if duty is None else max(0, min(255, int(duty))))
            self.applied[channel.index] = "auto"
            self.written.pop(channel.index, None)
            return
        try:
            channel.set_auto()
        except OSError as exc:
            # Newer IT87 silicon rejects pwmN_enable=2; never leave a fan
            # stranded at a low manual duty when auto mode is unavailable.
            self.log("fan%d: automatic mode unavailable (%s), falling back to full speed"
                     % (channel.index, exc))
            fanhardware.restore_channel(channel, None, self.log)
        self.applied[channel.index] = "auto"
        self.written.pop(channel.index, None)

    def _release_channels(self, indexes):
        """Try every snapshot, retaining failed ones for the next tick or stop."""
        failed = []
        for index in sorted(indexes):
            try:
                channel = self.channels.get(index)
                if channel is None or not channel.controllable:
                    raise OSError("channel unavailable")
                detail = fanhardware.restore_channel(channel, self.original[index], self.log)
                self.applied.pop(index, None)
                self._forget_original({index})
                self.log("fan%d restored to %s" % (index, detail))
            except OSError as exc:
                failed.append(index)
                self.log("releasing fan%d failed: %s" % (index, exc))
        if failed:
            raise OSError("could not release fan(s) %s" % failed)

    def tick(self):
        if self.paused.is_set() or self.stop_event.is_set():
            return
        with self.lock:
            config = self.config
            channels = self.channels
        if config is None:
            return
        self._read_sources()
        with self._op_lock:
            if (self.paused.is_set() or self.stop_event.is_set()
                    or self.config is not config or self.channels is not channels):
                return
            self._write_fans(config, channels)
            self._release_channels(self.original.keys() - {f["channel"] for f in config["fans"]})

    def _write_fans(self, config, channels):
        for fan in config["fans"]:
            channel = channels.get(fan["channel"])
            if channel is None:
                continue
            state = {
                "channel": fan["channel"],
                "temperature": None,
                "percent": None,
                "duty": None,
                "degraded": False,
                "error": None,
            }
            # Show the bound source even in manual / automatic mode: the fan
            # is not steered by it then, but the reading is still useful on the
            # card (and its absence looked like a broken sensor).
            temperature, missing_sources = self._evaluate_sources(fan["source"])
            state["temperature"] = temperature
            try:
                if not config["enabled"]:
                    if channel.index in self.original:
                        self._release_channels({channel.index})
                    self.applied[channel.index] = "auto"
                    self.written.pop(channel.index, None)
                    state["duty"] = channel.duty
                elif fan["mode"] == "auto":
                    self._apply_auto(channel)
                    state["duty"] = channel.duty
                elif fan["mode"] == "manual":
                    self._apply_duty(channel, fan["manual_duty"])
                    state["percent"] = round(fan["manual_duty"] * 100.0 / 255.0, 1)
                    state["duty"] = fan["manual_duty"]
                else:
                    if temperature is None:
                        # Every configured source is unavailable: fail safe.
                        duty = config["fail_safe_duty"]
                        state["degraded"] = True
                    else:
                        percent = fanconfig.interpolate(fan["points"], temperature)
                        duty = fanconfig.duty_from_percent(
                            percent, fan["min_duty"], fan["max_duty"]
                        )
                        state["curve_percent"] = round(percent, 1)
                        previous = self.hold.get(fan["channel"])
                        if previous is not None:
                            held_temp, held_duty = previous
                            if (duty < held_duty
                                    and temperature > held_temp - config["hysteresis"]):
                                # Not cooled down far enough yet: hold the current
                                # duty AND the reference temperature it belongs to.
                                # Re-seeding the reference every tick would compare
                                # against the previous tick instead of against the
                                # temperature that produced this duty, so the fan
                                # would ratchet up on every transient spike and never
                                # come back down.
                                duty = held_duty
                            elif not missing_sources:
                                self.hold[fan["channel"]] = (temperature, duty)
                        elif not missing_sources:
                            self.hold[fan["channel"]] = (temperature, duty)
                        if missing_sources:
                            # At least one enabled bound source degraded or
                            # tripped: apply at least fail_safe_duty instead of
                            # silently dropping to cooler remaining sources.
                            state["degraded"] = True
                            duty = max(duty, config["fail_safe_duty"])
                    self._apply_duty(channel, duty)
                    state["duty"] = duty
                    # Report what actually reaches the register (hysteresis or
                    # the min/max limits may differ from the raw curve value);
                    # curve_percent keeps the unmodified reading for debugging.
                    state["percent"] = round(duty * 100.0 / 255.0, 1)
            except OSError as exc:
                state["error"] = str(exc)
                channel.last_error = str(exc)
                self.log("fan%d write failed: %s" % (fan["channel"], exc))
            with self.lock:
                self.fan_state[fan["channel"]] = state

        with self.lock:
            self.degraded = any(
                state.get("degraded") for state in self.fan_state.values()
            )
            self.updated = time.time()

    # -- lifecycle --------------------------------------------------------- #

    def wait_initial_hba_samples(self, timeout=1.5):
        """Wait briefly for cold-start HBA probes so tick 1 avoids false fail-safe."""
        with self.lock:
            hbas = [s for s in self.aux if isinstance(s, fanhardware.MptHbaSensor)]
        if not hbas or timeout <= 0:
            return
        deadline = time.monotonic() + float(timeout)
        for sensor in hbas:
            if self.stop_event.is_set() or not sensor.is_warming_up():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sensor.wait_refresh(timeout=remaining)

    def run(self):
        config = self.config or fanconfig.DEFAULT_CONFIG
        self.log("control loop started (interval=%ss, hysteresis=%sC)"
                 % (config["interval"], config["hysteresis"]))
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self.tick()
            except Exception as exc:  # keep the loop alive no matter what
                self.log("control loop error: %r" % (exc,))
            interval = (self.config or {}).get("interval", 3)
            # Maintain the cache independently of long PWM intervals, without
            # blocking on the device or accepting samples beyond the grace period.
            deadline = max(time.monotonic() + 0.5, started + interval)
            while not self.stop_event.is_set():
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0:
                    break
                with self.lock:
                    hbas = [s for s in self.aux if isinstance(s, fanhardware.MptHbaSensor)]
                    is_degraded = self.degraded
                if hbas:
                    dues = [
                        d for d in (s.seconds_until_due(now) for s in hbas)
                        if d is not None
                    ]
                    if dues:
                        delay = min(remaining, max(0.5, min(dues)))
                    else:
                        delay = remaining
                else:
                    delay = remaining
                if self.stop_event.wait(delay) or delay == remaining:
                    break
                woke_for_recovery = False
                for sensor in hbas:
                    val = sensor.temperature()
                    if is_degraded and val is not None:
                        woke_for_recovery = True
                if woke_for_recovery:
                    break
        self.log("control loop stopped")

    def start(self):
        self.thread = threading.Thread(target=self.run, name="fancontrol", daemon=True)
        self.thread.start()

    def shutdown(self):
        """Stop the loop and hand back the channels this app was driving.

        Only channels this app actually wrote to are touched.  A header the
        BIOS runs in manual mode that we never managed must keep its BIOS
        setting -- blanket-writing auto mode to every header changes hardware
        state the user never asked us to touch.
        """
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)

        with self._op_lock:
            try:
                self._release_channels(self.original)
            except OSError:
                pass  # The lifecycle script retries outstanding channels after exit.
            self._clear_outputs()
            fanhardware.close_active_controller()

    # -- first-run detection ----------------------------------------------- #

    def probe(self, settle=None):
        """Pause control and spin every header up to see which ones have a fan.

        Returns one result dict per header.  Every header is put back exactly as
        it was, and the control loop is blocked for the duration so the two
        never fight over the same PWM register.
        """
        with self._op_lock:
            self._require_running()
            with self.lock:
                channels = list(self.channels.values())
            if not channels:
                return []
            owned = set(self.original)

            def before_write(channel, snapshot):
                self._require_running()
                self._remember_original(channel, snapshot)

            def after_restore(channel):
                if channel.index not in owned:
                    self._forget_original({channel.index})

            self.paused.set()
            try:
                settle_label = ("%.1fs" % float(settle)) if settle is not None else "profile default"
                self.log("probing %d header(s), %s each" % (len(channels), settle_label))
                # ``settle`` is the spin-down wait; spinning up is quicker, so the
                # high point gets a proportionally shorter one.
                kwargs = {}
                if settle:
                    kwargs["low_settle"] = float(settle)
                    kwargs["high_settle"] = max(1.2, float(settle) * 0.7)
                results = fanhardware.probe_channels(
                    channels, self.log, before_write=before_write,
                    after_restore=after_restore, stop_event=self.stop_event,
                    **kwargs)
                if self.stop_event.is_set():
                    return results
                with self.lock:
                    self.probe_results = {item["channel"]: item for item in results}
                # Persist the whole result set, not just the channels the user goes
                # on to manage: the detection table reads every header back, and a
                # calibration should not evaporate because a header was left unticked.
                self._store_probe(results)
                return results
            finally:
                self._clear_outputs()
                self.paused.clear()

    def _store_probe(self, results):
        """Write the latest probe results into the configuration."""
        with self.lock:
            config = dict(self.config or fanconfig.DEFAULT_CONFIG)
        config["probe"] = {
            "at": time.time(),
            "results": [
                {key: item.get(key) for key in (
                    "channel", "rpm_high", "rpm_low", "duty_high", "duty_low",
                    "rpm_min", "rpm_max", "responsive", "stops", "detected")}
                for item in results
            ],
        }
        config = fanconfig.normalise(config, list(self.channels.values()), self.gpu_keys)
        try:
            fanconfig.save(self.config_path, config)
        except OSError as exc:
            self.log("could not store the calibration results: %s" % exc)
            return
        with self.lock:
            self.config = config

    def apply_setup(self, selected):
        """Complete the first-run wizard.

        Channels the user already had are kept verbatim, so re-running the
        detection never throws away curves that were already tuned; newly
        selected channels get sensible defaults.
        """
        with self._op_lock:
            self._require_running()
            with self.lock:
                channels = dict(self.channels)
                base_config = copy.deepcopy(self.config or fanconfig.DEFAULT_CONFIG)
                existing = {fan["channel"]: fan
                            for fan in base_config.get("fans", [])}
                probe_snapshot = dict(self.probe_results)
            fans = []
            for index in selected:
                channel = channels.get(index)
                if channel is None:
                    continue
                fan = dict(existing.get(index) or fanconfig.default_fan_for_channel(channel))
                result = probe_snapshot.get(index)
                if (result and result.get("rpm_high") is not None
                        and result.get("rpm_max")
                        and result.get("duty_low") is not None
                        and result.get("duty_high") is not None):
                    fan["calibration"] = {
                        "duty_low": int(result["duty_low"]),
                        "rpm_low": int(result["rpm_low"] or 0),
                        "duty_high": int(result["duty_high"]),
                        "rpm_high": int(result["rpm_high"] or 0),
                        "rpm_min": int(result["rpm_min"] or 0),
                        "rpm_max": int(result["rpm_max"] or 0),
                        "responsive": bool(result.get("responsive")),
                        "stops": bool(result.get("stops")),
                        "at": int(time.time()),
                    }
                fans.append(fan)
            raw = dict(base_config)
            raw["fans"] = fans
            raw["setup_complete"] = True
            # Record the machine this calibration belongs to, so swapping a CPU
            # or headers re-opens the wizard rather than quietly keeping stale
            # calibration numbers.
            raw["fingerprint"] = self.hardware_fingerprint()
            config = self._apply_config_locked(raw)
            self.hardware_changes = []
            self.log("setup complete: channel(s) %s selected" % (selected,))
            return config

    # -- reporting --------------------------------------------------------- #

    def source_list(self):
        """Describe every temperature source for the UI, in display order.

        The frontend renders exactly this list, so a machine with two GPUs just
        gets two cards -- the UI needs no idea how many GPUs exist.  Offline
        GPU/aux keys that are still enabled or bound to a fan are also surfaced
        so the user can see why fail-safe engaged and disable/unbind them.
        """
        with self.lock:
            gpus = list(self.gpus)
            aux = list(self.aux)
            config = self.config or fanconfig.DEFAULT_CONFIG
        sources = self._source_state()
        wanted = config["sources"]
        gpu_switches = wanted.get("gpus") or {}
        aux_switches = wanted.get("aux") or {}

        items = []
        seen_keys = set()

        def add(key, kind, label, info, missing=False):
            seen_keys.add(key)
            item = {
                "key": key,
                "kind": kind,
                "label": label,
                "enabled": bool(info.get("enabled")),
                "temperature": info.get("temperature"),
                "detail": info.get("detail"),
            }
            if missing:
                item["missing"] = True
            for field in ("last_error", "disabled_reason"):
                if info.get(field):
                    item[field] = info[field]
            items.append(item)

        add("cpu", "cpu", "CPU", sources.get("cpu") or {})
        for index, gpu in enumerate(gpus, start=1):
            key = fanconfig.GPU_PREFIX + gpu.id
            label = "显卡%d" % index if len(gpus) > 1 else "显卡"
            add(key, "gpu", label,
                sources.get(key) or {"detail": gpu.label or gpu.id})

        bound_keys = set()
        for fan in config.get("fans") or ():
            for key in fan.get("source") or ():
                bound_keys.add(str(key))

        for key in sorted(set(gpu_switches) | {k for k in bound_keys
                                               if k.startswith(fanconfig.GPU_PREFIX)}):
            if key in seen_keys:
                continue
            enabled = bool(gpu_switches.get(key, False))
            if not enabled and key not in bound_keys:
                continue
            ident = key[len(fanconfig.GPU_PREFIX):]
            add(key, "gpu", "显卡（离线 %s）" % ident, {
                "enabled": enabled,
                "temperature": None,
                "detail": "设备未检测到或已移除，关闭开关并保存可解除失效保护",
            }, missing=True)

        add("hdd", "hdd", "硬盘", sources.get("hdd") or {})
        for sensor in aux:
            key = fanconfig.AUX_PREFIX + sensor.id
            add(key, "aux", sensor.label or sensor.id,
                sources.get(key) or {"detail": sensor.label or sensor.id})

        for key in sorted(set(aux_switches) | {k for k in bound_keys
                                               if k.startswith(fanconfig.AUX_PREFIX)}):
            if key in seen_keys:
                continue
            enabled = bool(aux_switches.get(key, False))
            if not enabled and key not in bound_keys:
                continue
            ident = key[len(fanconfig.AUX_PREFIX):]
            add(key, "aux", "离线传感器（%s）" % ident, {
                "enabled": enabled,
                "temperature": None,
                "detail": "传感器未检测到或已移除，关闭开关并保存可解除失效保护",
            }, missing=True)
        return items

    def status(self):
        with self.lock:
            config = self.config or fanconfig.DEFAULT_CONFIG
            channels = dict(self.channels)
            fans = []
            for fan in config["fans"]:
                channel = channels.get(fan["channel"])
                state = self.fan_state.get(fan["channel"], {})
                if not config["enabled"] or fan["mode"] == "auto":
                    effective = "auto"
                else:
                    effective = fan["mode"]
                fans.append(
                    {
                        "channel": fan["channel"],
                        "name": fan["name"],
                        "mode": fan["mode"],
                        "effective_mode": effective,
                        "source": fan["source"],
                        "points": fan["points"],
                        "min_duty": fan["min_duty"],
                        "max_duty": fan["max_duty"],
                        "manual_duty": fan["manual_duty"],
                        "calibration": fan.get("calibration"),
                        "rpm": channel.rpm if channel else None,
                        "enable": channel.enable if channel else None,
                        "present": channel.present if channel else False,
                        "temperature": state.get("temperature"),
                        "percent": state.get("percent"),
                        "curve_percent": state.get("curve_percent"),
                        "duty": state.get("duty"),
                        "degraded": state.get("degraded", False),
                        "error": state.get("error"),
                    }
                )
            return {
                "ok": True,
                "version": VERSION,
                "app": APP_NAME,
                "enabled": config["enabled"],
                "detail": "running",
                "chip": self.chip,
                "hardware_ready": self.hardware_ready,
                "controllable": self.controllable,
                "controller": self.profile.as_dict() if self.profile else None,
                "active_identity": self.active_identity,
                "driver_mode": self.driver_mode,
                "driver_mode_label": self.driver_mode_label,
                "driver_preference": self.driver_preference,
                "driver_preference_label": {
                    "fnos": "飞牛驱动",
                    "software": "软件驱动",
                    "auto": "自动",
                }.get(self.driver_preference, "自动"),
                "needs_setup": not config.get("setup_complete", True),
                #: What changed since the calibration, so the wizard can say why
                #: it came back instead of just appearing again.
                "hardware_changes": list(self.hardware_changes),
                "probe_at": (config.get("probe") or {}).get("at"),
                "probing": self.paused.is_set(),
                "degraded": self.degraded,
                "updated": self.updated,
                "caller": self.last_identity,
                "unsupported": fanhardware.detect_other_controllers(),
                "third_party_ignored": (
                    fanhardware.third_party_controller()[1]
                    if (not self.hardware_ready
                        and self.driver_preference == "fnos"
                        and fanhardware.third_party_controller()[0] is not None)
                    else None),
                "locked": config["fail_safe_duty"] == 255 and self.degraded,
                "sources": self._source_state(),
                "source_list": self.source_list(),
                "devices": [d.as_dict() for d in self.disks],
                "gpus": [g.as_dict() for g in self.gpus],
                "aux": [s.as_dict() for s in self.aux],
                "fans": fans,
                "config": config,
            }

    def hardware_info(self):
        with self.lock:
            results = {index: dict(item)
                       for index, item in self.probe_results.items()}
            channels = []
            for channel in self.channels.values():
                entry = channel.as_dict()
                # Fold the last calibration back in, so the detection table
                # still reads properly after a restart, an upgrade, or simply
                # reloading the page.
                for key, value in (results.get(channel.index) or {}).items():
                    if key != "channel":
                        entry[key] = value
                channels.append(entry)
            disks = [d.as_dict() for d in self.disks]
            gpus = [g.as_dict() for g in self.gpus]
            aux_sensors = list(self.aux)
            aux = [s.as_dict() for s in aux_sensors]
            chip = self.chip
            profile = self.profile.as_dict() if self.profile else None
            active_identity = self.active_identity
            driver_mode = self.driver_mode
            driver_mode_label = self.driver_mode_label
            driver_preference = self.driver_preference
        return {
            "chip": chip,
            "controller": profile,
            "active_identity": active_identity,
            "driver_mode": driver_mode,
            "driver_mode_label": driver_mode_label,
            "driver_preference": driver_preference,
            "driver_preference_label": {
                "fnos": "飞牛驱动",
                "software": "软件驱动",
                "auto": "自动",
            }.get(driver_preference, "自动"),
            "channels": channels,
            "disks": disks,
            "gpus": gpus,
            "aux": aux,
            "hardware_inventory": fanhardware.hardware_inventory(),
            # Everything the machine exposes, including inputs no source offers,
            # so the detection screen can account for all of them.
            "temp_inventory": fanhardware.list_temp_inventory(aux_sensors),
            "profiles": [p.as_dict() for p in fanhardware.PROFILES],
            "unsupported": fanhardware.detect_other_controllers(),
        }

    # -- diagnostics ------------------------------------------------------- #

    #: Sentences the UI shows when no fan controller can be driven.  They live
    #: here (rather than in the frontend) so the report, the API and the page
    #: cannot drift apart.
    NO_CONTROLLER_WARNING = (
        "未识别到任何可控制的风扇控制器。请点击下方「导出诊断日志」，"
        "并将日志反馈给开发者。"
    )
    MONITOR_ONLY_WARNING = (
        "识别到风扇控制器 %s，但其驱动只提供只读监控，无法用软件调速。"
        "请点击下方「导出诊断日志」，并将日志反馈给开发者。"
    )
    NO_CONTROLLER_REASONS = (
        "可能原因：运行身份权限不足（读写 /sys/class/hwmon 与加载内核模块"
        "都需要 root）、对应内核驱动未加载、主板由 EC 管理风扇，"
        "或芯片型号尚未被支持。"
    )
    MONITOR_ONLY_REASONS = (
        "可能原因：该芯片只有传感器支持、缺少 PWM 寄存器定义，"
        "或当前内核模块版本不提供写入接口。"
    )
    NO_BACKEND_WARNING = (
        "已主动识别到风扇控制器 %s，但当前没有可用的 PWM 控制后端。"
        "请导出诊断日志，确认芯片型号、I/O 基址和进程原始 I/O 权限。"
    )
    NO_BACKEND_REASONS = (
        "可能原因：该型号还没有直接寄存器后端、内核驱动未绑定，"
        "或运行进程缺少 CAP_SYS_RAWIO / /dev/port 权限。"
    )

    def diagnostics_status(self, store=None):
        """What the hardware-detection page needs to decide whether to warn.

        ``controllable_fan_controller_count`` counts controllers this build can
        actually drive: a controller we can only read (``controllable`` false)
        counts as zero, because from the user's point of view nothing can be
        adjusted -- and that is exactly the case the report is meant to explain.
        """
        with self.lock:
            drivable = any(channel.controllable
                           for channel in self.channels.values())
            chip = self.chip
            profile = self.profile.as_dict() if self.profile else None
            channel_count = len(self.channels)
            driver_mode = self.driver_mode
            driver_mode_label = self.driver_mode_label
            driver_preference = self.driver_preference
        names = [name for _path, name in fanhardware.hwmon_nodes()]
        active = fanhardware.hardware_identity()
        warnings = []
        if not drivable:
            third_party = fanhardware.third_party_controller()
            if third_party[0] is not None and driver_preference == "fnos":
                warnings.append(
                    "检测到第三方软件驱动控制器 %s，但当前是「飞牛驱动」模式，"
                    "按设置已忽略。请切换到「软件驱动」后重新检测。"
                    % third_party[1])
            elif active is not None and channel_count == 0:
                warnings.append(self.NO_BACKEND_WARNING % active.identity.model)
                warnings.append(self.NO_BACKEND_REASONS)
            elif chip:
                warnings.append(self.MONITOR_ONLY_WARNING % chip)
                warnings.append(self.MONITOR_ONLY_REASONS)
            else:
                warnings.append(self.NO_CONTROLLER_WARNING)
                warnings.append(self.NO_CONTROLLER_REASONS)
        payload = {
            "ok": True,
            "controllable_fan_controller_count": 1 if drivable else 0,
            "detected_hwmon_names": names,
            "warnings": warnings,
            "chip": chip,
            "controller": profile,
            "active_identity": active.as_dict() if active is not None else None,
            "driver_mode": driver_mode,
            "driver_mode_label": driver_mode_label,
            "driver_preference": driver_preference,
            "driver_preference_label": {
                "fnos": "飞牛驱动",
                "software": "软件驱动",
                "auto": "自动",
            }.get(driver_preference, "自动"),
            "controllable": drivable,
            "pwm_channel_count": channel_count,
            "unsupported": fanhardware.detect_other_controllers(),
            "kernel_conflict_status": fanhardware.kernel_conflict_status(),
            "reports": [],
        }
        if store is not None:
            payload["reports"] = [
                {"file": name, "bytes": size,
                 "at": time.strftime("%Y-%m-%d %H:%M:%S",
                                     time.localtime(mtime))}
                for name, size, mtime in store.listing()
            ]
        return payload

    def export_diagnostics(self, store, note=None):
        """Collect a report, write it to ``store`` and return its metadata."""
        snapshot = self.hardware_info()
        runtime_logs, missing_logs = fandiag.collect_runtime_logs(
            store.paths())
        if not any(item.get("name") == "info.log" for item in runtime_logs):
            raise OSError("未找到 info.log，拒绝生成不完整的诊断包")
        with self.lock:
            config = json.loads(json.dumps(self.config)) if self.config else None
        context = {
            "app_name": APP_NAME,
            "app_title": APP_TITLE,
            "version": VERSION,
            "note": note,
            "paths": store.paths(),
            "status": self.status(),
            "hardware": snapshot,
            "active_identity": snapshot.get("active_identity"),
            "config": config,
            "channels": snapshot.get("channels") or [],
            "unsupported": snapshot.get("unsupported") or [],
            "runtime_logs": runtime_logs,
            "runtime_logs_missing": missing_logs,
            "controllable_fan_controller_count":
                self.diagnostics_status()["controllable_fan_controller_count"],
        }
        text, errors = fandiag.build_report(context)
        name = store.create(text)
        return {
            "ok": True,
            "file": name,
            "bytes": len(text.encode("utf-8")),
            "problems": len(errors),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #


if hasattr(socketserver, "UnixStreamServer"):
    class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 64
else:  # pragma: no cover - only on a Python without AF_UNIX (e.g. Windows)
    #: The gateway socket needs AF_UNIX.  Some Windows Python builds omit it,
    #: which leaves the TCP test mode (``--host``) as the only way to run the
    #: daemon there; the shipping platform (fnOS) always has it.
    UnixHTTPServer = None


def _is_loopback_host(host):
    """Return True only for explicit loopback addresses (127.0.0.0/8, ::1, localhost)."""
    if not host:
        return False
    text = str(host).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "%s/%s" % (APP_NAME, VERSION)
    protocol_version = "HTTP/1.1"
    timeout = 15

    # -- plumbing ---------------------------------------------------------- #

    def address_string(self):
        return "unix"

    def log_message(self, fmt, *args):
        self.server.log("http %s" % (fmt % args))

    def _relative(self):
        path = urllib.parse.urlparse(self.path).path
        prefix = self.server.gateway_prefix
        if prefix and path.startswith(prefix):
            path = path[len(prefix):]
        if not path.startswith("/"):
            path = "/" + path
        return urllib.parse.unquote(path)

    def _respond(self, code, body=b"", ctype="application/json; charset=utf-8", close=False):
        if isinstance(body, str):
            body = body.encode("utf-8")
        if close:
            self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if close or self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload, code=200, close=False):
        self._respond(
            code,
            json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            close=close,
        )

    def _error(self, code, message, close=False):
        self._json({"ok": False, "error": message}, code, close=close)

    def _read_body(self, limit=512 * 1024):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if length <= 0 or length > limit:
            return None
        return self.rfile.read(length)

    # -- authorisation ----------------------------------------------------- #

    def gateway_identity(self):
        """Identity headers injected by the fnOS gateway.

        The gateway authenticates the *session* and forwards who the caller
        is; it does not decide what this application permits, so the policy
        check below is ours to make.
        """
        return {
            "userid": self.headers.get("X-Trim-Userid"),
            "username": self.headers.get("X-Trim-Username"),
            "isadmin": self.headers.get("X-Trim-Isadmin"),
        }

    def _has_valid_auth_token(self):
        expected = getattr(self.server, "auth_token", None)
        if not expected:
            return False
        auth = self.headers.get("Authorization") or ""
        token = None
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        if not token:
            token = (self.headers.get("X-NiuFan-Token") or "").strip()
        if not token:
            return False
        return hmac.compare_digest(token, expected)

    def _is_unix_socket_server(self):
        return UnixHTTPServer is not None and isinstance(self.server, UnixHTTPServer)

    def _check_gateway_identity(self, identity):
        self.server.controller.record_identity(identity)
        if not self.server.require_admin:
            return None
        if str(identity["isadmin"]).strip().lower() in ("1", "true", "yes"):
            return None
        return "需要管理员权限"

    @staticmethod
    def _has_any_gateway_header(identity):
        return any(value is not None for value in identity.values())

    def authorise(self):
        """Return None when the request may proceed, else a rejection reason."""
        identity = self.gateway_identity()

        if self._is_unix_socket_server():
            if not self._has_any_gateway_header(identity):
                # Reached the root-only Unix socket (0600) directly.
                return None
            return self._check_gateway_identity(identity)

        # TCP mode: when auth_token is configured, ALWAYS enforce token auth and
        # never allow forged X-Trim-* gateway headers to bypass it.
        if getattr(self.server, "auth_token", None):
            if self._has_valid_auth_token():
                return None
            return "需要认证令牌"

        bind_host = getattr(self.server, "bind_host", None)
        is_loopback = _is_loopback_host(bind_host)
        if not is_loopback and not getattr(self.server, "allow_remote_debug", False):
            return "需要登录"

        if not self._has_any_gateway_header(identity):
            return None
        return self._check_gateway_identity(identity)

    def authorise_diagnostics(self):
        """Authorisation for the diagnostic endpoints -- fail-closed.

        Same gateway policy as every other API call, minus the local shortcut:
        a request that arrives over TCP without a gateway identity is refused
        instead of trusted (unless a configured auth token matches).
        """
        identity = self.gateway_identity()

        if self._is_unix_socket_server():
            if not self._has_any_gateway_header(identity):
                return None
            return self._check_gateway_identity(identity)

        if getattr(self.server, "auth_token", None):
            if self._has_valid_auth_token():
                return None
            return "需要认证令牌"

        bind_host = getattr(self.server, "bind_host", None)
        if not _is_loopback_host(bind_host):
            return "需要登录"
        if identity["userid"] is None:
            return "需要登录"
        return self._check_gateway_identity(identity)

    # -- static files ------------------------------------------------------ #

    def _serve_static(self, rel):
        if "\x00" in rel:
            self._error(403, "forbidden")
            return
        if rel in ("/", ""):
            rel = "/index.html"
        root = os.path.realpath(self.server.ui_dir)
        try:
            target = os.path.realpath(os.path.join(root, rel.lstrip("/")))
        except ValueError:
            self._error(403, "forbidden")
            return
        # never escape the UI directory
        if target != root and not target.startswith(root + os.sep):
            self._error(403, "forbidden")
            return
        if not os.path.isfile(target):
            self._error(404, "not found")
            return
        ctype = MIME_TYPES.get(os.path.splitext(target)[1].lower(),
                               "application/octet-stream")
        if target.endswith(".html"):
            try:
                with open(target, "r", encoding="utf-8") as handle:
                    text = handle.read()
            except OSError as exc:
                self._error(500, str(exc))
                return
            # The browser always reaches us under the gateway prefix, even when
            # the gateway strips it before forwarding, so inject it directly.
            # The placeholder is deliberately not a substring of
            # ``window.FANCONTROL_BASE`` so a blanket replace stays safe.
            body = text.replace("__FC_BASE__", self.server.base_path).encode("utf-8")
            self._respond(200, body, ctype)
            return
        try:
            with open(target, "rb") as handle:
                body = handle.read()
        except OSError as exc:
            self._error(500, str(exc))
            return
        self._respond(200, body, ctype)

    # -- diagnostic downloads ---------------------------------------------- #

    def _query(self):
        query = urllib.parse.urlparse(self.path).query
        return urllib.parse.parse_qs(query, keep_blank_values=True)

    def _serve_diagnostic(self):
        """Serve one stored report as a download.

        The file name is the only thing the caller controls, and it never
        reaches the filesystem unvalidated: ``DiagnosticStore.resolve`` refuses
        anything that is not a plain ``*.txt`` name inside the diagnostics
        directory, so ``..``, absolute paths and symlink escapes are all
        rejected before a path is built.
        """
        store = self.server.diagnostics
        name = (self._query().get("file") or [""])[0]
        if not name:
            self._error(400, "missing file parameter")
            return
        path = store.resolve(name)
        if path is None:
            # A syntactically invalid name is a rejected request (403); a name
            # that simply is not there any more is a 404.
            if not fandiag.NAME_PATTERN.fullmatch(name):
                self.server.log("diagnostic download refused: %r" % name[:120])
                self._error(403, "非法的文件名")
                return
            self._error(404, "诊断日志不存在或已被清理")
            return
        try:
            with open(path, "rb") as handle:
                body = handle.read()
        except OSError as exc:
            self._error(500, "cannot read diagnostic: %s" % exc)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Disposition",
                         'attachment; filename="%s"' % name)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _export_diagnostic(self):
        """Collect a report, store it and hand the caller its download URL."""
        # The body is optional here and only ever carries a short free-text
        # note for the developer; anything malformed is simply dropped rather
        # than failing the export the user asked for.
        note = None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        has_te = bool((self.headers.get("Transfer-Encoding") or "").strip())
        if has_te or length > 4096:
            # Unconsumed request body would desynchronise an HTTP/1.1 connection.
            self.close_connection = True
        elif length > 0:
            try:
                payload = _json_loads(self.rfile.read(length))
                if isinstance(payload, dict) and payload.get("note") is not None:
                    note = " ".join(str(payload["note"]).split())[:200] or None
            except (ValueError, UnicodeDecodeError, OSError):
                note = None
        try:
            result = self.server.controller.export_diagnostics(
                self.server.diagnostics, note)
        except OSError as exc:
            self.server.log("diagnostic export failed: %s" % exc)
            self._error(500, "无法生成诊断日志：%s" % exc)
            return
        result["url"] = "%sapi/diagnostics/download?file=%s" % (
            self.server.base_path, urllib.parse.quote(result["file"]))
        self._json(result)

    # -- routes ------------------------------------------------------------ #

    def do_GET(self):
        denied = self.authorise()
        if denied:
            self._error(403, denied)
            return
        path = self._relative()
        controller = self.server.controller
        if path == "/api/status":
            self._json(controller.status())
        elif path == "/api/config":
            with controller.lock:
                cfg = copy.deepcopy(controller.config or fanconfig.DEFAULT_CONFIG)
            self._json(cfg)
        elif path == "/api/hardware":
            self._json(controller.hardware_info())
        elif path == "/api/diagnostics/status":
            denied = self.authorise_diagnostics()
            if denied:
                self._error(403, denied)
                return
            self._json(controller.diagnostics_status(self.server.diagnostics))
        elif path == "/api/diagnostics/download":
            denied = self.authorise_diagnostics()
            if denied:
                self._error(403, denied)
                return
            self._serve_diagnostic()
        elif path == "/api/ping":
            self._json({"ok": True, "app": APP_NAME, "version": VERSION})
        elif path.startswith("/api/"):
            self._error(404, "unknown endpoint")
        else:
            self._serve_static(path)

    do_HEAD = do_GET

    def do_POST(self):
        denied = self.authorise()
        if denied:
            self._error(403, denied, close=True)
            return
        path = self._relative()
        controller = self.server.controller

        # The diagnostic export takes no parameters, so it is the one POST that
        # may legitimately arrive with no body at all (``curl -X POST``).  The
        # other endpoints keep needing theirs, because for them an absent body
        # is a malformed request rather than "no options".
        if path == "/api/diagnostics/export":
            denied = self.authorise_diagnostics()
            if denied:
                self._error(403, denied, close=True)
                return
            self._export_diagnostic()
            return

        body = self._read_body()
        if body is None:
            self._error(400, "missing or oversized body", close=True)
            return
        try:
            payload = _json_loads(body)
        except (ValueError, UnicodeDecodeError):
            self._error(400, "invalid JSON")
            return
        if not isinstance(payload, dict):
            self._error(400, "JSON body must be an object")
            return

        if path == "/api/config":
            try:
                config = controller.apply_config(payload)
            except OSError as exc:
                self._error(500, "cannot save config: %s" % exc)
                return
            self._json({"ok": True, "config": config})
        elif path == "/api/probe":
            raw_settle = payload.get("settle", 3.5)
            try:
                settle = 3.5 if isinstance(raw_settle, bool) else float(raw_settle)
                if not math.isfinite(settle):
                    settle = 3.5
            except (TypeError, ValueError, OverflowError):
                settle = 3.5
            settle = max(1.0, min(15.0, settle))
            try:
                results = controller.probe(settle)
            except OSError as exc:
                self._error(500, "cannot probe fans: %s" % exc)
                return
            self._json({"ok": True, "results": results,
                        "hardware": controller.hardware_info()})
        elif path == "/api/setup":
            selected = payload.get("channels")
            if not isinstance(selected, list):
                self._error(400, "channels must be a list")
                return
            try:
                if any(isinstance(item, bool) for item in selected):
                    raise TypeError("boolean channel")
                indexes = sorted({int(item) for item in selected})
            except (TypeError, ValueError, OverflowError):
                self._error(400, "channels must be integers")
                return
            try:
                config = controller.apply_setup(indexes)
            except OSError as exc:
                self._error(500, "cannot save config: %s" % exc)
                return
            self._json({"ok": True, "config": config})
        elif path == "/api/action":
            action = (payload or {}).get("action")
            if action == "restore-auto":
                try:
                    restored = controller.restore_auto()
                except OSError as exc:
                    self._error(500, "cannot restore fans: %s" % exc)
                    return
                self._json({"ok": True, "restored": restored})
            elif action == "skip-setup":
                try:
                    with controller._op_lock:
                        controller.apply_config(dict(controller.config or {}, setup_complete=True))
                except OSError as exc:
                    self._error(500, "cannot save config: %s" % exc)
                    return
                self._json({"ok": True})
            elif action == "refresh-hardware":
                try:
                    with controller._op_lock:
                        controller.refresh_hardware()
                        controller.load_config()
                except OSError as exc:
                    self._error(500, "cannot refresh hardware: %s" % exc)
                    return
                self._json({"ok": True, "hardware": controller.hardware_info()})
            elif action == "reset-hba":
                raw_id = (payload or {}).get("id")
                if raw_id is not None:
                    if not isinstance(raw_id, str) or not raw_id.strip():
                        self._error(400, "id must be a non-empty string")
                        return
                    sensor_id = raw_id.strip()
                    if sensor_id.startswith(fanconfig.AUX_PREFIX):
                        sensor_id = sensor_id[len(fanconfig.AUX_PREFIX):]
                else:
                    sensor_id = None
                try:
                    with controller._op_lock:
                        controller._require_running()
                        reset_count = fanhardware.reset_hba_circuit_breaker(sensor_id)
                        with controller.lock:
                            hbas = [
                                s for s in controller.aux
                                if isinstance(s, fanhardware.MptHbaSensor)
                                and (sensor_id is None or s.id == sensor_id)
                            ]
                        for sensor in hbas:
                            if sensor_id is not None or sensor.cached_reading()[0] is None:
                                sensor.temperature()
                        deadline = time.monotonic() + 0.5
                        for sensor in hbas:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            sensor.wait_refresh(timeout=remaining)
                except OSError as exc:
                    self._error(500, "cannot reset HBA: %s" % exc)
                    return
                self._json({"ok": True, "reset": reset_count,
                            "status": controller.status(),
                            "hardware": controller.hardware_info()})
            elif action == "driver-mode":
                mode = str((payload or {}).get("mode") or "")
                if mode not in ("fnos", "software"):
                    self._error(400, "mode must be fnos or software")
                    return
                try:
                    controller.set_driver_preference(mode)
                except (OSError, ValueError) as exc:
                    self._error(500, "cannot switch driver mode: %s" % exc)
                    return
                self._json({
                    "ok": True,
                    "mode": mode,
                    "status": controller.status(),
                    "hardware": controller.hardware_info(),
                })
            else:
                self._error(400, "unknown action")
        else:
            self._error(404, "unknown endpoint")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def resolve_paths(args):
    here = os.path.dirname(os.path.abspath(__file__))
    appdest = (
        getattr(args, "appdest", None)
        or os.environ.get("TRIM_APPDEST")
        or os.path.dirname(here)
    )
    etc = (
        getattr(args, "etc", None)
        or os.environ.get("TRIM_PKGETC")
        or os.path.join(appdest, "etc")
    )
    # Runtime data (logs, diagnostic exports) belongs in var/, never in etc/,
    # so an upgrade or a reinstall can never take the user's configuration with
    # it and a growing spool of reports can never sit next to config.json.
    var = (
        getattr(args, "var", None)
        or os.environ.get("TRIM_PKGVAR")
        or os.path.join(appdest, "var")
    )
    return {
        "appdest": appdest,
        "etc": etc,
        "var": var,
        "config": os.path.join(etc, "config.json"),
        "diagnostics": os.path.join(var, "diagnostics"),
        "ui": getattr(args, "ui", None) or os.path.join(appdest, "ui"),
        "socket": (
            getattr(args, "socket", None)
            or os.environ.get("FANCONTROL_SOCKET")
            or os.path.join(appdest, "app.sock")
        ),
    }


def cmd_init_config(args, log, paths):
    controller = Controller(paths["config"], log)
    controller.load_driver_preference()
    controller.refresh_hardware()
    existing = controller.load_config(create_if_missing=False)
    if existing is not None and not args.force:
        log("config already exists at %s (use --force to overwrite)" % paths["config"])
        return 0
    config = fanconfig.build_default_config(list(controller.channels.values()),
                                            setup_complete=False)

    # Switch on exactly the sources this machine can actually read, so a fresh
    # install never starts with a working sensor silently turned off.
    config["sources"]["cpu"] = fanhardware.read_cpu()[1] is not None
    config["sources"]["hdd"] = fanhardware.read_hdd(controller.disks)[1] is not None
    config["sources"]["gpus"] = {
        fanconfig.GPU_PREFIX + gpu.id: gpu.temperature() is not None
        for gpu in controller.gpus
    }
    log("detected temperature sources: cpu=%s hdd=%s gpus=%s"
        % (config["sources"]["cpu"], config["sources"]["hdd"],
           [k for k, v in config["sources"]["gpus"].items() if v] or "none"))

    fanconfig.save(paths["config"], config)
    log("wrote %s with %d fan(s): %s"
        % (paths["config"], len(config["fans"]),
           ", ".join("fan%d=%s" % (f["channel"], f["name"]) for f in config["fans"])
           or "none detected"))
    return 0


def cmd_restore(args, log, paths):
    try:
        if not getattr(args, "managed", False):
            channels = None
            cfg_path = paths.get("config") if isinstance(paths, dict) else None
            if cfg_path and os.path.isfile(cfg_path):
                pref = Controller(cfg_path, log).load_driver_preference()
                if pref != "auto":
                    path, _chip, profile = fanhardware.find_controller(pref)
                    channels = fanhardware.fan_channels(profile, path) if path and profile else []
            if channels is None:
                channels = fanhardware.fan_channels()
            restored = fanhardware.restore_all_to_auto(log, channels)
            log("restored automatic control or full speed on header(s): %s" % (restored,))
            return int(set(restored) != {ch.index for ch in channels if ch.controllable})

        record = os.path.join(paths["var"], "fan-ownership.json")
        try:
            with open(record, "r") as handle:
                saved = json.load(handle)
        except FileNotFoundError:
            return 0
        if _require_boot_id(saved.get("boot")) != _current_boot_id():
            os.unlink(record)
            return 0
        expected = set(saved["channels"])
        path, chip, profile = fanhardware.find_controller(saved["driver"])
        if not path or not profile or chip != saved["chip"]:
            log("cannot identify the previous fan controller")
            return 1
        channels = [ch for ch in fanhardware.fan_channels(profile, path) if ch.index in expected]
        restored = fanhardware.restore_all_to_auto(log, channels)
        remaining = expected - set(restored)
        if remaining:
            if restored:
                saved["channels"] = sorted(remaining)
                fanconfig.save(record, saved)
            log("incomplete recovery, retaining failed channels: %s" % sorted(remaining))
            return 1
        os.unlink(record)
        return 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        log("fan recovery failed: %s" % exc)
        return 1
    finally:
        fanhardware.close_active_controller()


def cmd_status(args, log, paths):
    controller = Controller(paths["config"], log)
    controller.load_driver_preference()
    controller.refresh_hardware(passive=True)
    controller.config = fanconfig.load(paths["config"], list(controller.channels.values()),
                                       controller.gpu_keys)
    controller._read_sources()
    for sensor in controller.aux:
        if isinstance(sensor, fanhardware.MptHbaSensor):
            sensor.wait_refresh(timeout=2.0)
    json.dump(controller.status(), sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


def cmd_run(args, log, paths):
    ui_dir = args.ui or paths["ui"]
    if not os.path.isdir(ui_dir):
        log("warning: UI directory %s is missing" % ui_dir)

    auth_token = (
        getattr(args, "auth_token", None)
        or os.environ.get("NIUFAN_AUTH_TOKEN")
        or ""
    ).strip() or None
    allow_remote_debug = bool(getattr(args, "allow_remote_debug", False))
    if args.host:
        if (not _is_loopback_host(args.host)
                and not auth_token and not allow_remote_debug):
            log("ERROR: refusing to bind non-loopback --host %s without "
                "--auth-token (or NIUFAN_AUTH_TOKEN) or explicit "
                "--allow-remote-debug" % args.host)
            return 2
        if (not _is_loopback_host(args.host)
                and allow_remote_debug and not auth_token):
            log("WARNING: --host %s bound with --allow-remote-debug and no "
                "auth token" % args.host)

    diagnostics = fandiag.DiagnosticStore(
        paths["diagnostics"], APP_NAME, VERSION, log, paths=paths)

    controller = Controller(paths["config"], log)
    controller.ownership_path = os.path.join(paths["var"], "fan-ownership.json")
    controller.load_driver_preference()
    controller.refresh_hardware()
    controller.load_config()
    controller.wait_initial_hba_samples(timeout=1.5)

    gateway_prefix = args.gateway_prefix

    if args.host:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        endpoint = "http://%s:%d" % (args.host, args.port)
        base_path = "/"
    else:
        if UnixHTTPServer is None:
            log("ERROR: this Python has no AF_UNIX support; "
                "use --host 127.0.0.1 for local testing")
            return 1
        socket_path = paths["socket"]
        try:
            os.unlink(socket_path)
        except FileNotFoundError:
            pass
        os.makedirs(os.path.dirname(os.path.abspath(socket_path)), exist_ok=True)
        # Restrict umask before bind() so the socket is never world-accessible.
        old_umask = os.umask(0o177)
        try:
            server = UnixHTTPServer(socket_path, Handler)
            os.chmod(socket_path, 0o600)
        finally:
            os.umask(old_umask)
        endpoint = "unix:%s" % socket_path
        base_path = gateway_prefix.rstrip("/") + "/"

    server.controller = controller
    server.diagnostics = diagnostics
    server.log = log
    server.ui_dir = ui_dir
    server.gateway_prefix = gateway_prefix
    server.base_path = base_path
    server.require_admin = getattr(args, "require_admin", True)
    server.bind_host = args.host
    server.auth_token = auth_token
    server.allow_remote_debug = allow_remote_debug
    server.timeout = 1

    stopping = threading.Event()
    received_signal = [None]

    def handle_signal(signum, _frame):
        # Never call log() inside a signal handler: Log.lock is non-reentrant
        # and sys.stderr writes from a signal handler can deadlock or raise.
        if received_signal[0] is None:
            received_signal[0] = signum
        stopping.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handle_signal)

    log("%s %s listening on %s (ui=%s)" % (APP_TITLE, VERSION, endpoint, ui_dir))
    http_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.5},
                                   name="http", daemon=True)
    controller.start()
    http_thread.start()

    while not stopping.is_set():
        stopping.wait(1.0)
    if received_signal[0] is not None:
        log("received signal %d, shutting down" % received_signal[0])

    server.shutdown()
    server.server_close()
    if not args.host and os.path.exists(paths["socket"]):
        try:
            os.unlink(paths["socket"])
        except OSError:
            pass
    controller.shutdown()
    log("stopped")
    return 0


def _add_command(sub, name, help_text, extra=()):
    parser = sub.add_parser(name, help=help_text)
    parser.add_argument("--appdest", help="installed app dir (default $TRIM_APPDEST)")
    parser.add_argument("--etc", help="config dir (default $TRIM_PKGETC)")
    parser.add_argument("--var", help="runtime data dir (default $TRIM_PKGVAR)")
    for flag, kwargs in extra:
        parser.add_argument(flag, **kwargs)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog="fancontrold", description="%s daemon" % APP_TITLE)
    sub = parser.add_subparsers(dest="command")

    _add_command(
        sub,
        "run",
        "run the control loop and the HTTP server",
        (
            ("--ui", {"help": "directory holding the web UI"}),
            ("--socket", {"help": "gateway socket path"}),
            (
                "--gateway-prefix",
                {
                    "default": "/app/" + APP_NAME,
                    "help": "path prefix prepended by the fnOS gateway",
                },
            ),
            ("--host", {"help": "serve on TCP instead of a Unix socket (testing)"}),
            ("--port", {"type": int, "default": 8099}),
            (
                "--auth-token",
                {
                    "default": None,
                    "help": "bearer/X-NiuFan-Token required for TCP requests "
                            "without gateway identity (or $NIUFAN_AUTH_TOKEN)",
                },
            ),
            (
                "--allow-remote-debug",
                {
                    "action": "store_true",
                    "default": False,
                    "help": "allow non-loopback --host without --auth-token "
                            "(unsafe, debug only)",
                },
            ),
            (
                "--require-admin",
                {
                    "action": "store_true",
                    "default": True,
                    "dest": "require_admin",
                    "help": "only accept the fnOS administrator flag (default)",
                },
            ),
            (
                "--allow-non-admin",
                {
                    "action": "store_false",
                    "dest": "require_admin",
                    "help": "let any logged-in fnOS user control the fans",
                },
            ),
        ),
    )
    _add_command(
        sub,
        "init-config",
        "write a default configuration",
        (("--force", {"action": "store_true"}),),
    )
    _add_command(sub, "restore", "hand fans back to the BIOS", (
        ("--managed", {"action": "store_true", "help": "recover only channels owned by this service"}),
    ))
    _add_command(sub, "status", "print status as JSON")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["run"] + argv
    args = build_parser().parse_args(argv)

    log = Log()
    paths = resolve_paths(args)
    handlers = {
        "run": cmd_run,
        "init-config": cmd_init_config,
        "restore": cmd_restore,
        "status": cmd_status,
    }
    try:
        return handlers[args.command](args, log, paths)
    except KeyboardInterrupt:
        return 0
    finally:
        # Also covers init-config and startup failures before normal shutdown.
        if fanhardware.hardware_identity() is not None:
            fanhardware.close_active_controller()


if __name__ == "__main__":
    sys.exit(main())
