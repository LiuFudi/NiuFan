#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 LiuFudi
#
# This file is part of niufan, licensed under the GNU General Public
# License version 3 or (at your option) any later version.
# See the LICENSE file for the full text.
"""Unit checks for Broadcom / LSI Fusion-MPT HBA temperature monitoring."""

from __future__ import annotations

import ctypes
import errno
import os
import random
import shutil
import struct
import sys
import tempfile
import threading

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERVER = os.path.join(ROOT, "package", "app", "server")
sys.path.insert(0, SERVER)

import fanconfig  # noqa: E402
import fancontrold  # noqa: E402
import fandiag  # noqa: E402
import fanhardware  # noqa: E402


class Check:
    def __init__(self):
        self.problems = []

    def case(self, condition, message):
        print(("  ok    " if condition else "  FAIL  ") + message)
        if not condition:
            self.problems.append(message)

    def finish(self):
        print("MPT HBA 温度监控检查: %s" % (
            "全部通过" if not self.problems
            else "%d 项不通过" % len(self.problems)))
        return 1 if self.problems else 0


def build_io_unit_page7(ioc_temp=57, ioc_unit=2, board_temp=0, board_unit=0,
                        version=5, length_dwords=10):
    """Build a synthetic MPI2_CONFIG_PAGE_IO_UNIT_7 buffer."""
    buf = bytearray(length_dwords * 4)
    buf[0] = version
    buf[1] = length_dwords
    buf[2] = 7
    buf[3] = 0
    if len(buf) >= 0x13:
        struct.pack_into("<HB", buf, 0x10, ioc_temp, ioc_unit)
    if len(buf) >= 0x17:
        struct.pack_into("<HB", buf, 0x14, board_temp, board_unit)
    return bytes(buf)


class FakeMptHarness:
    """In-memory emulator for /dev/mpt3ctl and /dev/mpt2ctl ioctls."""

    def __init__(self, devices=None, real_open=None, real_close=None):
        # devices: {(path, ioc_number): {
        #   "version": 5, "length": 10, "header_status": 0, "read_status": 0,
        #   "payload": bytes, "open_error": OSError | None,
        #   "ioctl_error": OSError | None
        # }}
        self.devices = devices or {}
        self._real_open = real_open or os.open
        self._real_close = real_close or os.close
        self.open_calls = []
        self.close_calls = []
        self.ioctl_calls = []
        self._next_fd = 10000
        self._open_fds = {}

    def fake_open(self, path, flags, *args, **kwargs):
        if not (isinstance(path, str) and path.startswith("/dev/mpt")):
            return self._real_open(path, flags, *args, **kwargs)
        self.open_calls.append((path, flags))
        accmode = getattr(os, "O_ACCMODE", 3)
        if (flags & accmode) != os.O_RDONLY:
            raise AssertionError("expected read-only open, got %r" % (flags,))
        matched = [cfg for (dev, _ioc), cfg in self.devices.items() if dev == path]
        if not matched:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        err = matched[0].get("open_error")
        if err is not None:
            raise err
        fd = self._next_fd
        self._next_fd += 1
        self._open_fds[fd] = path
        return fd

    def fake_close(self, fd):
        if fd not in self._open_fds:
            return self._real_close(fd)
        self.close_calls.append(fd)
        self._open_fds.pop(fd, None)

    def fake_ioctl(self, fd, req, cmd, mutate=True):
        path = self._open_fds[fd]
        ioc = int(cmd.hdr.ioc_number)
        mf = bytes(cmd.mf)
        action = mf[0x00]
        func = mf[0x03]
        page_ver = mf[0x14]
        page_len = mf[0x15]
        page_num = mf[0x16]
        page_type = mf[0x17]
        self.ioctl_calls.append({
            "path": path,
            "req": req,
            "ioc_number": ioc,
            "timeout": int(cmd.timeout),
            "action": action,
            "function": func,
            "page_version": page_ver,
            "page_length": page_len,
            "page_number": page_num,
            "page_type": page_type,
            "data_sge_offset": int(cmd.data_sge_offset),
            "data_in_size": int(cmd.data_in_size),
            "max_reply_bytes": int(cmd.max_reply_bytes),
            "mutate": mutate,
        })

        cfg = self.devices.get((path, ioc))
        if cfg is None:
            raise OSError(errno.ENODEV, "No such device")
        if cfg.get("ioctl_error") is not None:
            raise cfg["ioctl_error"]

        reply = bytearray(cmd.max_reply_bytes)
        reply[0x00] = action
        reply[0x03] = func
        if action == fanhardware._MPI2_CONFIG_ACTION_PAGE_HEADER:
            status = cfg.get("header_status", 0)
            struct.pack_into("<H", reply, 0x0E, status)
            reply[0x14] = cfg.get("version", 5)
            reply[0x15] = cfg.get("length", 10)
            reply[0x16] = cfg.get("reply_page_number", page_num)
            reply[0x17] = cfg.get("reply_page_type", page_type)
        elif action == fanhardware._MPI2_CONFIG_ACTION_PAGE_READ_CURRENT:
            status = cfg.get("read_status", 0)
            struct.pack_into("<H", reply, 0x0E, status)
            reply[0x14] = page_ver
            reply[0x15] = page_len
            reply[0x16] = page_num
            reply[0x17] = page_type
            payload = cfg.get("payload", b"")
            if cmd.data_in_buf_ptr and cmd.data_in_size:
                copy_len = min(len(payload), int(cmd.data_in_size))
                ctypes.memmove(cmd.data_in_buf_ptr, payload, copy_len)
        else:
            raise AssertionError("unexpected MPI2 config action: %r" % action)

        ctypes.memmove(cmd.reply_frame_buf_ptr, bytes(reply), len(reply))
        return 0


class FakeFcntl:
    def __init__(self, handler):
        self.ioctl = handler


def _make_host(root, host_name, proc_name, unique_id=None, board_name=None,
               version_product=None, pci_addr=None):
    if pci_addr:
        host_dir = os.path.join(root, "devices", pci_addr, host_name)
        os.makedirs(host_dir, exist_ok=True)
        link_dir = os.path.join(root, "scsi_host")
        os.makedirs(link_dir, exist_ok=True)
        path = os.path.join(link_dir, host_name)
        os.symlink(host_dir, path)
    else:
        path = os.path.join(root, "scsi_host", host_name)
        os.makedirs(path, exist_ok=True)

    attrs = {
        "proc_name": proc_name,
        "unique_id": unique_id,
        "board_name": board_name,
        "version_product": version_product,
    }
    for key, val in attrs.items():
        if val is None:
            continue
        with open(os.path.join(path, key), "w", encoding="utf-8") as handle:
            handle.write(str(val) + "\n")
    return path


def check_abi_and_parsing(check):
    check.case(
        ctypes.sizeof(fanhardware._MptIoctlHeader) == 12,
        "_MptIoctlHeader 大小为 12 字节",
    )
    check.case(
        fanhardware._MptIoctlCommand.timeout.offset == 12
        and fanhardware._MptConfigCommand.timeout.offset == 12
        and fanhardware._MptIoctlCommand.reply_frame_buf_ptr.offset == 16,
        "_MptIoctlCommand 与 _MptConfigCommand 的 timeout 偏移为 12、reply_frame_buf_ptr 偏移为 16",
    )
    check.case(
        fanhardware._MptIoctlCommand.mf.offset
        == fanhardware._MptConfigCommand.mf.offset,
        "_MptConfigCommand 与 _MptIoctlCommand 的 mf 字段偏移一致（%d）"
        % fanhardware._MptIoctlCommand.mf.offset,
    )
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        check.case(
            ctypes.sizeof(fanhardware._MptIoctlCommand) == 72,
            "64 位平台 struct mpt3_ioctl_command 为 72 字节",
        )
        check.case(
            fanhardware._MPT_IOCTL_COMMAND == 0xC0484C14,
            "64 位平台 MPT3COMMAND 编码为 0xC0484C14",
        )

    # Celsius
    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=58, ioc_unit=2)
    )
    check.case(temp == 58.0 and err is None,
               "IO Unit Page 7 摄氏温度解析正确（58.0 C）")

    # Fahrenheit conversion
    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=131, ioc_unit=1)
    )
    check.case(temp == 55.0 and err is None,
               "IO Unit Page 7 华氏温度换算正确（131 F -> 55.0 C）")

    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=135, ioc_unit=1)
    )
    check.case(temp == 57.2 and err is None,
               "IO Unit Page 7 华氏温度四舍五入正确（135 F -> 57.2 C）")

    # NOT_PRESENT -> fallback to BoardTemperature (Celsius & Fahrenheit)
    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=0, ioc_unit=0, board_temp=46, board_unit=2)
    )
    check.case(temp == 46.0 and err is None,
               "IOC 温度不存在时回退到 BoardTemperature（摄氏 46.0 C）")

    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=0, ioc_unit=0, board_temp=122, board_unit=1)
    )
    check.case(temp == 50.0 and err is None,
               "IOC 温度不存在时回退到 BoardTemperature（华氏 122 F -> 50.0 C）")

    # Both NOT_PRESENT
    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=0, ioc_unit=0, board_temp=0, board_unit=0)
    )
    check.case(temp is None and bool(err),
               "IOC 与 Board 温度均不存在时返回 None 并给出原因")

    # Out-of-range guards (low & high)
    max_plausible = getattr(fanhardware, "MPT_MAX_PLAUSIBLE_C", 125.0)
    for bad_val, label in ((0, "0 C"), (4, "4 C"),
                           (int(max_plausible) + 1, "%d C" % (int(max_plausible) + 1)),
                           (65535, "0xFFFF")):
        temp, err = fanhardware._parse_mpt_io_unit_page7(
            build_io_unit_page7(ioc_temp=bad_val, ioc_unit=2)
        )
        check.case(temp is None and bool(err),
                   "越界读数 %s 被合理性保护过滤" % label)

    # High HBA temperatures above motherboard thermistor cutoff (105 C) up to
    # MPT_MAX_PLAUSIBLE_C (125 C) must remain valid so fans do not slow down.
    for hot_val in (106, 115, int(max_plausible)):
        temp, err = fanhardware._parse_mpt_io_unit_page7(
            build_io_unit_page7(ioc_temp=hot_val, ioc_unit=2)
        )
        check.case(temp == float(hot_val) and err is None,
                   "HBA 高温读数 %d C 正常通过，不被 105 C 悬空热敏电阻上限误杀" % hot_val)

    # Boundary plausible values
    temp_lo, err_lo = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=5, ioc_unit=2)
    )
    temp_hi, err_hi = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=int(max_plausible), ioc_unit=2)
    )
    check.case(
        hasattr(fanhardware, "MPT_MAX_PLAUSIBLE_C")
        and fanhardware.MPT_MAX_PLAUSIBLE_C >= 120.0
        and temp_lo == 5.0 and err_lo is None
        and temp_hi == fanhardware.MPT_MAX_PLAUSIBLE_C and err_hi is None,
        "边界合理值（5 C 与 MPT_MAX_PLAUSIBLE_C）正常通过",
    )

    # Invalid / out-of-range / unknown-unit IOC falls back to valid BoardTemperature
    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=0, ioc_unit=2, board_temp=48, board_unit=2)
    )
    check.case(temp == 48.0 and err is None,
               "IOC 报告摄氏 0 C 时自动回退到有效 BoardTemperature（48.0 C）")

    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=200, ioc_unit=2, board_temp=122, board_unit=1)
    )
    check.case(temp == 50.0 and err is None,
               "IOC 读数越界时自动回退到有效 BoardTemperature（122 F -> 50.0 C）")

    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=55, ioc_unit=9, board_temp=49, board_unit=2)
    )
    check.case(temp == 49.0 and err is None,
               "IOC 单位编码未知时自动回退到有效 BoardTemperature（49.0 C）")

    # Unknown unit & short payload
    temp, err = fanhardware._parse_mpt_io_unit_page7(
        build_io_unit_page7(ioc_temp=55, ioc_unit=9)
    )
    check.case(temp is None and bool(err), "未知单位编码返回 None")

    temp, err = fanhardware._parse_mpt_io_unit_page7(b"\x00" * 10)
    check.case(temp is None and bool(err), "过短的 Page 7 数据返回 None")

    # P3-4: Mismatched PageNumber / PageType header in data payload is rejected
    bad_page_num = bytearray(build_io_unit_page7(ioc_temp=55, ioc_unit=2))
    bad_page_num[2] = 8
    temp, err = fanhardware._parse_mpt_io_unit_page7(bytes(bad_page_num))
    check.case(temp is None and bool(err),
               "Page 7 响应页头 PageNumber 不匹配时拒绝解析")

    bad_page_type = bytearray(build_io_unit_page7(ioc_temp=55, ioc_unit=2))
    bad_page_type[3] = 0x01  # IOC page type instead of IO Unit (0x00)
    temp, err = fanhardware._parse_mpt_io_unit_page7(bytes(bad_page_type))
    check.case(temp is None and bool(err),
               "Page 7 响应页头 PageType 不匹配时拒绝解析")

    # PageType with upper attribute bits (e.g. 0x20) but low nibble 0x00 is valid
    attr_page_type = bytearray(build_io_unit_page7(ioc_temp=56, ioc_unit=2))
    attr_page_type[3] = 0x20
    temp, err = fanhardware._parse_mpt_io_unit_page7(bytes(attr_page_type))
    check.case(temp == 56.0 and err is None,
               "Page 7 响应页头含属性高位（0x20）且低 4 位为 IO_UNIT 时正常解析")

    # P3-6: Non-generic Linux ioctl architectures must be rejected cleanly
    if hasattr(fanhardware, "_mpt_ioctl_supported") and hasattr(fanhardware, "platform"):
        saved_machine = fanhardware.platform.machine
        try:
            fanhardware.platform.machine = lambda: "ppc64le"
            ppc_ok = not fanhardware._mpt_ioctl_supported()
            fanhardware.platform.machine = lambda: "mips64"
            mips_ok = not fanhardware._mpt_ioctl_supported()
            fanhardware.platform.machine = lambda: "x86_64"
            x86_ok = fanhardware._mpt_ioctl_supported()
            fanhardware.platform.machine = lambda: "aarch64"
            arm_ok = fanhardware._mpt_ioctl_supported()
        finally:
            fanhardware.platform.machine = saved_machine
        check.case(
            ppc_ok and mips_ok and x86_ok and arm_ok,
            "非通用 ioctl 编码架构（ppc64le/mips64）被拒绝，x86_64/aarch64 正常允许",
        )
    else:
        check.case(False, "存在 _mpt_ioctl_supported() 架构编码保护")

    # Property / randomized invariant checks on IO Unit Page 7 parser
    rng = random.Random(20261230)
    parser_invariants_ok = True
    for _ in range(200):
        ioc_raw = rng.choice([0, 4, 5, 45, 106, 115, 125, 126, 200, 65535,
                              rng.randint(0, 300)])
        ioc_unit = rng.choice([0, 1, 2, 3, 9])
        brd_raw = rng.choice([0, 4, 5, 48, 122, 125, 126, 260, 65535,
                              rng.randint(0, 300)])
        brd_unit = rng.choice([0, 1, 2, 3, 9])
        val, err = fanhardware._parse_mpt_io_unit_page7(
            build_io_unit_page7(ioc_temp=ioc_raw, ioc_unit=ioc_unit,
                                board_temp=brd_raw, board_unit=brd_unit)
        )
        if (val is None) != bool(err):
            parser_invariants_ok = False
            break
        expected_ioc = fanhardware._decode_mpt_temp(ioc_raw, ioc_unit)
        expected_brd = fanhardware._decode_mpt_temp(brd_raw, brd_unit)
        expected = expected_ioc if expected_ioc is not None else expected_brd
        if val != expected:
            parser_invariants_ok = False
            break
        if val is not None and not (
            fanhardware.MPT_MIN_PLAUSIBLE_C <= val <= max_plausible
        ):
            parser_invariants_ok = False
            break
    check.case(
        parser_invariants_ok,
        "200 组随机 IO Unit Page 7 样本满足解析与回退不变量",
    )


def check_discovery(check, tmpdir):
    _make_host(tmpdir, "host0", "ahci", unique_id=0, board_name="AHCI")
    _make_host(tmpdir, "host1", "mpt3sas", unique_id=0,
               board_name="Example HBA A", version_product="Example Controller A")
    _make_host(tmpdir, "host2", "mpt2sas", unique_id=None,
               board_name=None, version_product="LSISAS2008")
    _make_host(tmpdir, "host3", "nvme", unique_id=1)

    glob_pat = os.path.join(tmpdir, "scsi_host", "host*")
    sensors = fanhardware._discover_hba_sensors(glob_pat)
    check.case(len(sensors) == 2,
               "sysfs 发现 mpt3sas 与 mpt2sas，忽略 ahci/nvme（发现 %d 个）"
               % len(sensors))

    by_driver = {s.driver: s for s in sensors}
    s3 = by_driver.get("mpt3sas")
    s2 = by_driver.get("mpt2sas")
    check.case(
        s3 is not None and s3.ctl_device == "/dev/mpt3ctl"
        and s3.ioc_number == 0 and s3.kind == "other"
        and s3.label == "阵列卡 Example HBA A"
        and s3.id == "hba:mpt3sas0:temp1",
        "mpt3sas 映射为 /dev/mpt3ctl、unique_id=0、标签「阵列卡 Example HBA A」",
    )
    check.case(
        s2 is not None and s2.ctl_device == "/dev/mpt2ctl"
        and s2.ioc_number == 0 and s2.kind == "other"
        and s2.label == "阵列卡 LSISAS2008"
        and s2.id == "hba:mpt2sas0:temp1",
        "mpt2sas 无 unique_id 默认 0，无 board_name 回退 version_product",
    )

    # Dual identical HBA disambiguation + PCI fallback when board/product absent
    dual_dir = os.path.join(tmpdir, "dual")
    _make_host(dual_dir, "host0", "mpt3sas", unique_id=0, board_name="Example HBA A")
    _make_host(dual_dir, "host1", "mpt3sas", unique_id=1, board_name="Example HBA A")
    _make_host(dual_dir, "host2", "mpt2sas", unique_id=0, pci_addr="0000:05:00.0")

    saved_pci_label = fanhardware._pci_label
    try:
        fanhardware._pci_label = (
            lambda addr: "Broadcom SAS2008 (%s)" % addr if addr else None
        )
        dual = fanhardware._discover_hba_sensors(
            os.path.join(dual_dir, "scsi_host", "host*")
        )
    finally:
        fanhardware._pci_label = saved_pci_label

    labels = [s.label for s in dual]
    check.case(
        "阵列卡 Example HBA A #0" in labels and "阵列卡 Example HBA A #1" in labels,
        "双同型号阵列卡自动追加 IOC 编号区分（%s）" % labels,
    )
    check.case(
        any("Broadcom SAS2008 (0000:05:00.0)" in lbl for lbl in labels),
        "无 board_name/version_product 时回退 PCI 标签",
    )

    # Mixed mpt2sas + mpt3sas with same board_name (both unique_id=0)
    mixed_dir = os.path.join(tmpdir, "mixed")
    _make_host(mixed_dir, "host0", "mpt2sas", unique_id=0, board_name="OEM-SAS")
    _make_host(mixed_dir, "host1", "mpt3sas", unique_id=0, board_name="OEM-SAS")
    mixed = fanhardware._discover_hba_sensors(
        os.path.join(mixed_dir, "scsi_host", "host*")
    )
    check.case(
        len(mixed) == 2
        and len({s.label for s in mixed}) == 2
        and len({s.id for s in mixed}) == 2,
        "混插 mpt2sas 与 mpt3sas 同型号且 unique_id 均为 0 时标签不重名（%s）"
        % [s.label for s in mixed],
    )

    # Same driver with missing unique_id (both default to 0) and empty names
    nodid_dir = os.path.join(tmpdir, "nodid")
    _make_host(nodid_dir, "host0", "mpt3sas", unique_id=None)
    _make_host(nodid_dir, "host1", "mpt3sas", unique_id=None)
    saved_pci_label = fanhardware._pci_label
    try:
        fanhardware._pci_label = lambda _addr: None
        nodid = fanhardware._discover_hba_sensors(
            os.path.join(nodid_dir, "scsi_host", "host*")
        )
    finally:
        fanhardware._pci_label = saved_pci_label
    check.case(
        len(nodid) == 2
        and len({s.id for s in nodid}) == 2
        and all(s.id.startswith("hba:") for s in nodid)
        and len({s.label for s in nodid}) == 2
        and all("#0 #0" not in s.label for s in nodid),
        "同驱动缺失 unique_id 且无型号名时 ID 保持 hba: 前缀且标签唯一（%s / %s）"
        % ([s.id for s in nodid], [s.label for s in nodid]),
    )

    # Cross-group label collision: existing "Example HBA A #0" alongside two "Example HBA A"
    xgroup_dir = os.path.join(tmpdir, "xgroup")
    _make_host(xgroup_dir, "host0", "mpt3sas", unique_id=0, board_name="Example HBA A")
    _make_host(xgroup_dir, "host1", "mpt3sas", unique_id=1, board_name="Example HBA A")
    _make_host(xgroup_dir, "host2", "mpt3sas", unique_id=2, board_name="Example HBA A #0")
    xgroup = fanhardware._discover_hba_sensors(
        os.path.join(xgroup_dir, "scsi_host", "host*")
    )
    check.case(
        len(xgroup) == 3 and len({s.label for s in xgroup}) == 3,
        "跨组已有 '#0' 后缀型号时消歧不发生撞名（%s）" % [s.label for s in xgroup],
    )

    # Randomized discovery topology invariant: IDs and labels always unique
    rng = random.Random(20261230)
    topo_ok = True
    saved_pci_label = fanhardware._pci_label
    try:
        fanhardware._pci_label = lambda _addr: None
        for trial in range(30):
            tdir = os.path.join(tmpdir, "rand_topo_%d" % trial)
            n_hosts = rng.randint(1, 5)
            for idx in range(n_hosts):
                drv = rng.choice(["mpt2sas", "mpt3sas"])
                uid = rng.choice([None, 0, 1])
                bname = rng.choice([None, "OEM-HBA", "Example HBA A"])
                _make_host(tdir, "host%d" % idx, drv, unique_id=uid,
                           board_name=bname)
            found = fanhardware._discover_hba_sensors(
                os.path.join(tdir, "scsi_host", "host*")
            )
            if (len(found) != n_hosts
                    or len({s.id for s in found}) != n_hosts
                    or len({s.label for s in found}) != n_hosts
                    or not all(s.id.startswith("hba:") for s in found)):
                topo_ok = False
                break
    finally:
        fanhardware._pci_label = saved_pci_label
    check.case(
        topo_ok,
        "30 组随机多卡拓扑均满足 ID（hba: 前缀）与显示标签全局唯一不变量",
    )


def check_ioctl_protocol_and_caching(check):
    harness = FakeMptHarness({
        ("/dev/mpt3ctl", 0): {
            "version": 5,
            "length": 10,
            "header_status": 0,
            "read_status": 0,
            "payload": build_io_unit_page7(ioc_temp=57, ioc_unit=2),
        }
    })
    now = [1000.0]
    wall = [1700000000.0]

    saved_open = fanhardware.os.open
    saved_close = fanhardware.os.close
    saved_fcntl = fanhardware.fcntl
    saved_time = fanhardware.time.time
    saved_monotonic = fanhardware.time.monotonic
    try:
        fanhardware.os.open = harness.fake_open
        fanhardware.os.close = harness.fake_close
        fanhardware.fcntl = FakeFcntl(harness.fake_ioctl)
        fanhardware.time.time = lambda: wall[0]
        fanhardware.time.monotonic = lambda: now[0]

        sensor = fanhardware.MptHbaSensor(
            "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 Example HBA A"
        )
        t1 = sensor.temperature()
        check.case(t1 == 57.0 and sensor.current == 57.0,
                   "首次读取返回 57.0 C")
        check.case(
            len(harness.ioctl_calls) == 2
            and harness.ioctl_calls[0]["timeout"] == 10
            and harness.ioctl_calls[0]["action"] == 0x00
            and harness.ioctl_calls[0]["function"] == 0x04
            and harness.ioctl_calls[0]["page_number"] == 7
            and harness.ioctl_calls[0]["page_type"] == 0
            and harness.ioctl_calls[0]["data_sge_offset"] == 7
            and harness.ioctl_calls[1]["timeout"] == 10
            and harness.ioctl_calls[1]["action"] == 0x01
            and harness.ioctl_calls[1]["page_version"] == 5
            and harness.ioctl_calls[1]["page_length"] == 10
            and harness.ioctl_calls[1]["data_in_size"] == 40,
            "首次查询按序发送 PAGE_HEADER 与 PAGE_READ_CURRENT 并携带正确字段（含 timeout=10）",
        )
        expected_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        check.case(
            len(harness.open_calls) == 1
            and harness.open_calls[0] == ("/dev/mpt3ctl", expected_flags)
            and len(harness.close_calls) == 1
            and not harness._open_fds,
            "以 O_RDONLY | O_NONBLOCK 打开设备且读后立即关闭 fd",
        )

        # Within CACHE_SECONDS (10.0s): must return cached temperature without ioctl
        now[0] += 5.0
        harness.devices[("/dev/mpt3ctl", 0)]["payload"] = build_io_unit_page7(
            ioc_temp=62, ioc_unit=2
        )
        t2 = sensor.temperature()
        check.case(t2 == 57.0 and len(harness.ioctl_calls) == 2,
                   "10 秒缓存期内复用上次读数，不重复调用固件 ioctl")

        # After CACHE_SECONDS (even if system wall clock stepped backwards by 1h)
        wall[0] -= 3600.0
        now[0] += 6.0
        t3 = sensor.temperature()
        check.case(
            t3 == 62.0 and len(harness.ioctl_calls) == 3
            and harness.ioctl_calls[2]["action"] == 0x01
            and harness.ioctl_calls[2]["page_version"] == 5
            and harness.ioctl_calls[2]["page_length"] == 10,
            "缓存使用单调时钟，系统壁钟回拨 1 小时后过期仍正常刷新（62.0 C）",
        )

        # Slow ioctl taking 10s: cache window starts after completion, not before
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["payload"] = build_io_unit_page7(
            ioc_temp=65, ioc_unit=2
        )
        base_ioctl = harness.fake_ioctl

        def slow_ioctl(fd, req, cmd, mutate=True):
            now[0] += 10.0
            return base_ioctl(fd, req, cmd, mutate)

        fanhardware.fcntl = FakeFcntl(slow_ioctl)
        t_slow = sensor.temperature()
        fanhardware.fcntl = FakeFcntl(harness.fake_ioctl)
        calls_after_slow = len(harness.ioctl_calls)
        now[0] += 5.0
        t_slow_cached = sensor.temperature()
        check.case(
            t_slow == 65.0 and t_slow_cached == 65.0
            and len(harness.ioctl_calls) == calls_after_slow,
            "慢 ioctl 结束后缓存窗口从完成时刻起算，避免下一周期立刻重复阻塞",
        )

        # IOCStatus with LOG_INFO_AVAILABLE flag (0x8000) + success (0x0000) still works
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["read_status"] = 0x8000
        harness.devices[("/dev/mpt3ctl", 0)]["payload"] = build_io_unit_page7(
            ioc_temp=58, ioc_unit=2
        )
        t4 = sensor.temperature()
        check.case(t4 == 58.0,
                   "IOCStatus 仅置位 0x8000（LOG_INFO_AVAILABLE）时仍按成功处理")

        # Non-zero IOCStatus on READ_CURRENT -> returns None and clears header cache
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["read_status"] = 0x0022
        t5 = sensor.temperature()
        check.case(
            t5 is None and sensor._page_header is None and "0x0022" in (sensor.last_error or ""),
            "READ_CURRENT 返回非零 IOCStatus 时返回 None 并清空头缓存",
        )

        # Next read after cache cleared must re-query PAGE_HEADER
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["read_status"] = 0
        before = len(harness.ioctl_calls)
        t6 = sensor.temperature()
        check.case(
            t6 == 58.0 and len(harness.ioctl_calls) == before + 2
            and harness.ioctl_calls[before]["action"] == 0x00
            and harness.ioctl_calls[before + 1]["action"] == 0x01,
            "头缓存清空后下次读取自动重新查询 PAGE_HEADER",
        )

        # Non-zero IOCStatus on PAGE_HEADER
        sensor._page_header = None
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["header_status"] = 0x0021
        t7 = sensor.temperature()
        check.case(t7 is None and sensor._page_header is None,
                   "PAGE_HEADER 返回非零 IOCStatus 时安全返回 None")
        harness.devices[("/dev/mpt3ctl", 0)]["header_status"] = 0

        # Invalid short page length from PAGE_HEADER
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["length"] = 3
        t8 = sensor.temperature()
        check.case(t8 is None and sensor._page_header is None,
                   "PAGE_HEADER 返回过短长度（< 5 DWORD）时安全返回 None")
        harness.devices[("/dev/mpt3ctl", 0)]["length"] = 10

        # OSError during ioctl closes fd and clears header cache
        now[0] += 11.0
        sensor.temperature()  # re-prime header cache
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = OSError(errno.EIO, "I/O error")
        t9 = sensor.temperature()
        check.case(
            t9 is None and sensor._page_header is None and not harness._open_fds,
            "ioctl 抛 OSError 时返回 None、清空头缓存且关闭 fd",
        )
        harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = None

        # P3-4: PAGE_HEADER returning PageType with attribute bits (0x20) is echoed back
        attr_harness = FakeMptHarness({
            ("/dev/mpt3ctl", 0): {
                "version": 5,
                "length": 10,
                "reply_page_type": 0x20,
                "payload": build_io_unit_page7(ioc_temp=59, ioc_unit=2),
            }
        })
        fanhardware.os.open = attr_harness.fake_open
        fanhardware.os.close = attr_harness.fake_close
        fanhardware.fcntl = FakeFcntl(attr_harness.fake_ioctl)
        attr_sensor = fanhardware.MptHbaSensor(
            "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 Example HBA A"
        )
        t_attr = attr_sensor.temperature()
        check.case(
            t_attr == 59.0
            and len(attr_harness.ioctl_calls) == 2
            and attr_harness.ioctl_calls[1]["page_type"] == 0x20,
            "PAGE_READ_CURRENT 原样回填 PAGE_HEADER 返回的 PageType 属性位（0x20）",
        )
        fanhardware.os.open = harness.fake_open
        fanhardware.os.close = harness.fake_close
        fanhardware.fcntl = FakeFcntl(harness.fake_ioctl)

        # P2-3: Transient EAGAIN/EBUSY keeps last good reading within 60s grace window
        # without dropping _page_header cache; expires to None after grace window.
        busy_sensor = fanhardware.MptHbaSensor(
            "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 Example HBA A"
        )
        harness.devices[("/dev/mpt3ctl", 0)]["payload"] = build_io_unit_page7(
            ioc_temp=68, ioc_unit=2
        )
        check.case(busy_sensor.temperature() == 68.0, "建立基线有效读数 68.0 C 用于瞬时忙态测试")
        saved_header = busy_sensor._page_header
        harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = BlockingIOError(
            errno.EAGAIN, "Resource temporarily unavailable"
        )
        now[0] += 11.0
        t_busy_1 = busy_sensor.temperature()
        check.case(
            t_busy_1 == 68.0 and busy_sensor._page_header == saved_header
            and bool(busy_sensor.last_error),
            "瞬时 EAGAIN 在 60 秒宽限期内沿用上次有效读数（68.0 C）且保留页头缓存",
        )
        now[0] += 65.0
        t_busy_expired = busy_sensor.temperature()
        check.case(
            t_busy_expired is None and bool(busy_sensor.last_error),
            "持续 EAGAIN 超过 60 秒宽限期后转为 None 以便触发安全降级",
        )
        harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = None
        now[0] += 11.0
        check.case(busy_sensor.temperature() == 68.0, "EAGAIN 恢复后立即恢复正常读数")

        # P2-1: Consecutive hard errors trigger exponential backoff (10 -> 20 -> 40 -> ... -> 300s)
        backoff_sensor = fanhardware.MptHbaSensor(
            "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 Example HBA A"
        )
        harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = OSError(errno.ENODATA, "No data available")
        c0 = len(harness.ioctl_calls)
        backoff_sensor.temperature()  # fail #1 -> retry after 10s
        c1 = len(harness.ioctl_calls)
        now[0] += 11.0
        backoff_sensor.temperature()  # fail #2 -> retry after 20s
        c2 = len(harness.ioctl_calls)
        now[0] += 15.0  # < 20s: must NOT retry yet
        backoff_sensor.temperature()
        c3 = len(harness.ioctl_calls)
        now[0] += 10.0  # total 25s >= 20s: retries -> fail #3 -> retry after 40s
        backoff_sensor.temperature()
        c4 = len(harness.ioctl_calls)
        now[0] += 30.0  # < 40s: must NOT retry yet
        backoff_sensor.temperature()
        c5 = len(harness.ioctl_calls)
        harness.devices[("/dev/mpt3ctl", 0)]["ioctl_error"] = None
        now[0] += 15.0  # total 45s >= 40s: succeeds and resets backoff to 10s
        t_rec = backoff_sensor.temperature()
        c6 = len(harness.ioctl_calls)
        now[0] += 11.0
        backoff_sensor.temperature()
        c7 = len(harness.ioctl_calls)
        check.case(
            c1 > c0 and c2 > c1 and c3 == c2 and c4 > c3 and c5 == c4
            and t_rec == 68.0 and c6 > c5 and c7 > c6,
            "连续硬错误触发指数退避（10s -> 20s -> 40s），恢复后重置回 10s",
        )

        # P3-1: Unexpected non-OSError exception is caught inside temperature()
        boom_sensor = fanhardware.MptHbaSensor(
            "hba:mpt3sas0:temp1", "/dev/mpt3ctl", "mpt3sas", 0, "阵列卡 Example HBA A"
        )
        boom_sensor._read_io_unit_page7 = lambda: (_ for _ in ()).throw(ValueError("boom"))
        try:
            t_boom = boom_sensor.temperature()
            caught_boom = (t_boom is None and "boom" in (boom_sensor.last_error or ""))
        except Exception:
            caught_boom = False
        check.case(caught_boom, "非 OSError 异常在 temperature() 内被兜底捕获不逃逸")

        # PermissionError / FileNotFoundError on open
        now[0] += 11.0
        harness.devices[("/dev/mpt3ctl", 0)]["open_error"] = PermissionError(
            errno.EACCES, "Permission denied", "/dev/mpt3ctl"
        )
        t10 = sensor.temperature()
        check.case(t10 is None and "无法打开" in (sensor.last_error or ""),
                   "PermissionError 时安全返回 None 并记录错误原因")

        missing = fanhardware.MptHbaSensor(
            "hba:mpt2sas0:temp1", "/dev/mpt2ctl", "mpt2sas", 0, "阵列卡 LSISAS2008"
        )
        check.case(missing.temperature() is None and "无法打开" in (missing.last_error or ""),
                   "设备节点缺失（FileNotFoundError）时安全返回 None")
    finally:
        fanhardware.os.open = saved_open
        fanhardware.os.close = saved_close
        fanhardware.fcntl = saved_fcntl
        fanhardware.time.time = saved_time
        fanhardware.time.monotonic = saved_monotonic


def check_integration(check, tmpdir):
    scsi_root = os.path.join(tmpdir, "integration")
    _make_host(scsi_root, "host0", "mpt3sas", unique_id=0,
               board_name="Example HBA A", version_product="Example Controller A")
    _make_host(scsi_root, "host1", "mpt2sas", unique_id=0,
               board_name="SAS9211-8i")

    # Fake hwmon with one motherboard sensor so we test aux merging & ordering
    hwmon_dir = os.path.join(tmpdir, "hwmon0")
    os.makedirs(hwmon_dir, exist_ok=True)
    for name, value in (
        ("name", "nct6796"),
        ("pwm1", "128"),
        ("pwm1_enable", "1"),
        ("fan1_input", "1000"),
        ("temp1_input", "36000"),
        ("temp1_label", "SYSTIN"),
    ):
        with open(os.path.join(hwmon_dir, name), "w", encoding="utf-8") as handle:
            handle.write(value)

    harness = FakeMptHarness({
        ("/dev/mpt3ctl", 0): {
            "version": 5,
            "length": 10,
            "payload": build_io_unit_page7(ioc_temp=57, ioc_unit=2),
        },
        ("/dev/mpt2ctl", 0): {
            "open_error": PermissionError(errno.EACCES, "Permission denied", "/dev/mpt2ctl"),
        },
    })

    saved = {
        "open": fanhardware.os.open,
        "close": fanhardware.os.close,
        "fcntl": fanhardware.fcntl,
        "glob": fanhardware._SCSI_HOST_GLOB,
        "hwmon_nodes": fanhardware.hwmon_nodes,
        "find_controller": fanhardware.find_controller,
        "ensure_modules": fanhardware.ensure_modules,
        "list_disk_sensors": fanhardware.list_disk_sensors,
        "list_gpu_sensors": fanhardware.list_gpu_sensors,
        "read_cpu": fanhardware.read_cpu,
        "detect_other_controllers": fanhardware.detect_other_controllers,
    }
    try:
        fanhardware.os.open = harness.fake_open
        fanhardware.os.close = harness.fake_close
        fanhardware.fcntl = FakeFcntl(harness.fake_ioctl)
        fanhardware._SCSI_HOST_GLOB = os.path.join(scsi_root, "scsi_host", "host*")
        fanhardware.hwmon_nodes = lambda: [(hwmon_dir, "nct6796")]
        profile = fanhardware.profile_for("nct6796")
        fanhardware.find_controller = lambda *_a, **_kw: (hwmon_dir, "nct6796", profile)
        fanhardware.ensure_modules = lambda *_a, **_kw: []
        fanhardware.list_disk_sensors = lambda: []
        fanhardware.list_gpu_sensors = lambda: []
        fanhardware.read_cpu = lambda: (40.0, "coretemp (hwmon)")
        fanhardware.detect_other_controllers = lambda: []

        # 1. list_hba_sensors() returns only readable HBA
        hbas = fanhardware.list_hba_sensors()
        check.case(
            len(hbas) == 1 and hbas[0].id == "hba:mpt3sas0:temp1"
            and hbas[0].current == 57.0,
            "list_hba_sensors 只返回可读的阵列卡传感器，自动忽略权限不足的节点",
        )

        # 2. list_aux_sensors() merges motherboard + HBA in AUX_KIND_ORDER
        aux = fanhardware.list_aux_sensors()
        aux_ids = [s.id for s in aux]
        check.case(
            len(aux) == 2 and aux[0].kind == "board"
            and aux[1].id == "hba:mpt3sas0:temp1" and aux[1].kind == "other",
            "list_aux_sensors 按 board -> other 顺序合并主板与阵列卡传感器（%s）" % aux_ids,
        )

        # 3. list_temp_inventory() lists both readable (aux) and unreadable (skipped) HBA
        inv = fanhardware.list_temp_inventory()
        by_id = {row["id"]: row for row in inv}
        row_ok = by_id.get("hba:mpt3sas0:temp1")
        row_denied = by_id.get("hba:mpt2sas0:temp1")
        check.case(
            row_ok is not None and row_ok["role"] == "aux"
            and row_ok["temperature"] == 57.0 and row_ok["reason"] is None
            and row_ok["chip"] == "mpt3sas",
            "list_temp_inventory 正常列出可读阵列卡（role=aux, 57.0 C）",
        )
        check.case(
            row_denied is not None and row_denied["role"] == "skipped"
            and row_denied["temperature"] is None and bool(row_denied["reason"])
            and row_denied["chip"] == "mpt2sas",
            "list_temp_inventory 将不可读阵列卡标记为 skipped 并附原因",
        )

        # 4. Controller + fanconfig + fandiag end-to-end integration
        etc_dir = os.path.join(tmpdir, "etc")
        os.makedirs(etc_dir, exist_ok=True)
        cfg_path = os.path.join(etc_dir, "config.json")
        ctrl = fancontrold.Controller(cfg_path, lambda _m: None)

        # P1-2: refresh_hardware() must NOT hold ctrl.lock while probing HBA sensors.
        # ctrl.lock is an RLock, so test contention from a separate thread.
        lock_free_during_probe = [False]
        real_list_aux = fanhardware.list_aux_sensors

        def probe_checking_lock():
            def try_lock():
                if ctrl.lock.acquire(blocking=False):
                    lock_free_during_probe[0] = True
                    ctrl.lock.release()
            t = threading.Thread(target=try_lock)
            t.start()
            t.join(timeout=2.0)
            return real_list_aux()

        fanhardware.list_aux_sensors = probe_checking_lock
        try:
            ctrl.refresh_hardware()
        finally:
            fanhardware.list_aux_sensors = real_list_aux
        check.case(
            lock_free_during_probe[0],
            "Controller.refresh_hardware() 探测传感器时不持有 Controller.lock",
        )
        ctrl.load_config()

        hba_key = fanconfig.AUX_PREFIX + "hba:mpt3sas0:temp1"
        raw_cfg = dict(ctrl.config)
        raw_cfg["sources"] = dict(raw_cfg["sources"])
        raw_cfg["sources"]["aux"] = {hba_key: True}
        raw_cfg["fans"] = [{
            "channel": 1,
            "name": "HBA_FAN",
            "mode": "curve",
            "source": [hba_key],
            "points": [[40, 30], [60, 80], [75, 100]],
            "min_duty": 50,
            "max_duty": 255,
            "manual_duty": 128,
        }]
        applied = ctrl.apply_config(raw_cfg)
        check.case(
            applied["sources"]["aux"].get(hba_key) is True
            and applied["fans"][0]["source"] == [hba_key],
            "fanconfig.normalise 正确保留阵列卡温度源开关与风扇绑定",
        )

        ctrl._read_sources()
        eff = ctrl._effective_temperature([hba_key])
        check.case(eff == 57.0,
                   "Controller._effective_temperature 能按阵列卡温度驱动曲线（57.0 C）")

        # Multi-source binding: when HBA climbs to 110 C (> 105 C) while CPU is
        # 40 C, effective temperature must follow the hot HBA (not drop to CPU).
        harness.devices[("/dev/mpt3ctl", 0)]["payload"] = build_io_unit_page7(
            ioc_temp=110, ioc_unit=2
        )
        for s in ctrl.aux:
            if s.id == "hba:mpt3sas0:temp1":
                s._read_at = None
        ctrl._read_sources()
        eff_hot = ctrl._effective_temperature(["cpu", hba_key])
        check.case(
            eff_hot == 110.0,
            "多源联动下 HBA 升至 110 C 时有效温度跟踪 110.0 C 而非回落 CPU 40 C",
        )
        # Restore 57 C for remaining status/report assertions
        harness.devices[("/dev/mpt3ctl", 0)]["payload"] = build_io_unit_page7(
            ioc_temp=57, ioc_unit=2
        )
        for s in ctrl.aux:
            if s.id == "hba:mpt3sas0:temp1":
                s._read_at = None
        ctrl._read_sources()

        status = ctrl.status()
        src_map = {item["key"]: item for item in status["source_list"]}
        check.case(
            hba_key in src_map and src_map[hba_key]["kind"] == "aux"
            and src_map[hba_key]["label"] == "阵列卡 Example HBA A"
            and src_map[hba_key]["temperature"] == 57.0
            and src_map[hba_key]["enabled"] is True,
            "status.source_list 暴露阵列卡温度源供前端「其它温度源」直接渲染",
        )

        # P2-2: tick() must re-check paused after _read_sources() so probe does not race PWM writes
        wrote_pwm = [False]
        orig_apply = ctrl._apply_duty
        orig_read_sources = ctrl._read_sources

        def read_sources_then_pause(*args, **kwargs):
            orig_read_sources(*args, **kwargs)
            ctrl.paused.set()

        def spy_apply(*args, **kwargs):
            wrote_pwm[0] = True
            return orig_apply(*args, **kwargs)

        ctrl._read_sources = read_sources_then_pause
        ctrl._apply_duty = spy_apply
        try:
            ctrl.tick()
        finally:
            ctrl.paused.clear()
            ctrl._read_sources = orig_read_sources
            ctrl._apply_duty = orig_apply
        check.case(
            not wrote_pwm[0],
            "tick() 在 _read_sources() 期间收到 paused 信号后不会继续写入 PWM",
        )

        # P2-1: hardware_info() reuses cached HBA sensor in list_temp_inventory() (0 extra ioctl for online HBA)
        calls_before_hw = len(harness.ioctl_calls)
        hw = ctrl.hardware_info()
        calls_after_hw = len(harness.ioctl_calls)
        check.case(
            any(row["id"] == "hba:mpt3sas0:temp1" for row in hw["temp_inventory"])
            and calls_after_hw == calls_before_hw,
            "hardware_info.temp_inventory 包含阵列卡条目且复用在线传感器缓存（0 次额外 ioctl）",
        )

        report_text, _errors = fandiag.build_report({
            "app_name": "niufan",
            "app_title": "NiuFan",
            "version": fancontrold.VERSION,
            "paths": {},
            "status": status,
            "hardware": hw,
            "config": applied,
            "channels": hw["channels"],
            "unsupported": [],
            "runtime_logs": [],
            "runtime_logs_missing": [],
            "controllable_fan_controller_count": 1,
        })
        check.case(
            "阵列卡 Example HBA A" in report_text and hba_key in report_text,
            "诊断报告包含阵列卡温度源读数",
        )

        # 5. Non-HBA machine: empty scsi_host has zero impact
        empty_dir = os.path.join(tmpdir, "empty_scsi")
        os.makedirs(empty_dir, exist_ok=True)
        fanhardware._SCSI_HOST_GLOB = os.path.join(empty_dir, "host*")
        check.case(
            fanhardware.list_hba_sensors() == [],
            "无阵列卡机器上 list_hba_sensors 返回空列表且零副作用",
        )
    finally:
        fanhardware.os.open = saved["open"]
        fanhardware.os.close = saved["close"]
        fanhardware.fcntl = saved["fcntl"]
        fanhardware._SCSI_HOST_GLOB = saved["glob"]
        fanhardware.hwmon_nodes = saved["hwmon_nodes"]
        fanhardware.find_controller = saved["find_controller"]
        fanhardware.ensure_modules = saved["ensure_modules"]
        fanhardware.list_disk_sensors = saved["list_disk_sensors"]
        fanhardware.list_gpu_sensors = saved["list_gpu_sensors"]
        fanhardware.read_cpu = saved["read_cpu"]
        fanhardware.detect_other_controllers = saved["detect_other_controllers"]


def main():
    check = Check()
    tmpdir = tempfile.mkdtemp(prefix="niufan-hba-test-")
    try:
        check_abi_and_parsing(check)
        check_discovery(check, tmpdir)
        check_ioctl_protocol_and_caching(check)
        check_integration(check, tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return check.finish()


if __name__ == "__main__":
    sys.exit(main())
