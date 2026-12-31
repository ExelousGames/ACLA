"""Read-only Assetto Corsa (original game) shared-memory capture for Electron."""

import ctypes
from ctypes import wintypes
import json
import math
import struct
import sys
import time

from capture_clock import capture_time_us


# Kunos AC Shared Memory, SPageFilePhysics / Graphic / Static (AC 1.16).
# Windows pack(4), little-endian, UTF-16 strings. Only copy fields used by
# the adapter. Offsets are in bytes, including the alignment after wchar arrays.
PHYSICS = (
    (0, 'i', 'packetId'), (4, 'f', 'gas'), (8, 'f', 'brake'), (12, 'f', 'fuel'),
    (16, 'i', 'gear'), (20, 'i', 'rpms'), (24, 'f', 'steerAngle'), (28, 'f', 'speedKmh'),
    (32, '3f', 'velocity'), (44, '3f', 'accG'), (56, '4f', 'wheelSlip'),
    (88, '4f', 'wheelsPressure'), (104, '4f', 'wheelAngularSpeed'),
    (152, '4f', 'tyreCoreTemperature'), (184, '4f', 'suspensionTravel'),
    (204, 'f', 'tc'), (208, 'f', 'heading'), (212, 'f', 'pitch'), (216, 'f', 'roll'),
    (224, '4f', 'carDamage'), (244, 'i', 'numberOfTyresOut'), (248, 'i', 'pitLimiterOn'), (252, 'f', 'abs'),
    (264, 'i', 'autoShifterOn'), (276, 'f', 'turboBoost'), (288, 'f', 'airTemp'),
    (292, 'f', 'roadTemp'), (296, '3f', 'localAngularVel'), (308, 'f', 'finalFF'),
    (348, '4f', 'brakeTemp'), (364, 'f', 'clutch'), (368, '4f', 'tyreTempI'),
    (384, '4f', 'tyreTempM'), (400, '4f', 'tyreTempO'), (416, 'i', 'isAIControlled'),
    (420, '12f', 'tyreContactPoint'), (468, '12f', 'tyreContactNormal'),
    (516, '12f', 'tyreContactHeading'), (564, 'f', 'brakeBias'), (568, '3f', 'localVelocity'),
)
GRAPHICS = (
    (0, 'i', 'packetId'), (4, 'i', 'status'), (8, 'i', 'session'),
    (12, '30s', 'currentTime'), (42, '30s', 'lastTime'), (72, '30s', 'bestTime'),
    (132, 'i', 'completedLaps'), (136, 'i', 'position'), (140, 'i', 'iCurrentTime'),
    (144, 'i', 'iLastTime'), (148, 'i', 'iBestTime'), (152, 'f', 'sessionTimeLeft'),
    (156, 'f', 'distanceTraveled'), (160, 'i', 'isInPit'), (164, 'i', 'currentSectorIndex'),
    (168, 'i', 'lastSectorTime'), (172, 'i', 'numberOfLaps'), (176, '66s', 'tyreCompound'),
    (248, 'f', 'normalizedCarPosition'), (252, '3f', 'carCoordinates'),
    (264, 'f', 'penaltyTime'), (268, 'i', 'flag'), (272, 'i', 'idealLineOn'),
    (276, 'i', 'isInPitLane'), (284, 'i', 'mandatoryPitDone'), (288, 'f', 'windSpeed'),
    (292, 'f', 'windDirection'),
)
STATIC = (
    (0, '30s', 'smVersion'), (30, '30s', 'acVersion'), (60, 'i', 'numberOfSessions'),
    (64, 'i', 'numCars'), (68, '66s', 'carModel'), (134, '66s', 'track'),
    (200, '66s', 'playerName'), (266, '66s', 'playerSurname'), (332, '66s', 'playerNick'),
    (400, 'i', 'sectorCount'), (412, 'i', 'maxRpm'), (416, 'f', 'maxFuel'),
    (464, 'i', 'penaltiesEnabled'), (468, 'f', 'aidFuelRate'), (472, 'f', 'aidTireRate'),
    (476, 'f', 'aidMechanicalDamage'), (484, 'f', 'aidStability'), (488, 'i', 'aidAutoClutch'),
    (524, '66s', 'trackConfiguration'), (676, 'i', 'pitWindowStart'),
    (680, 'i', 'pitWindowEnd'), (684, 'i', 'isOnline'),
)
PAGE_SIZES = {'physics': 592, 'graphics': 304, 'static': 688}
AC_OFF, AC_REPLAY, AC_LIVE, AC_PAUSE = range(4)
FILE_MAP_READ = 4


def decode_page(data, fields):
    values = {}
    for offset, fmt, name in fields:
        items = struct.unpack_from('<' + fmt, data, offset)
        if fmt.endswith('s'):
            value = items[0].decode('utf-16-le', errors='replace').split('\0', 1)[0].strip()
            if value:
                values[name] = value
        elif all(math.isfinite(item) for item in items):
            values[name] = items[0] if len(items) == 1 else list(items)
    return values


class AcSharedMemory:
    def __init__(self, prefix=r'Local\acpmf'):
        if sys.platform != 'win32':
            raise OSError('Assetto Corsa live telemetry requires Windows.')
        self.prefix = prefix
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'OpenFileMappingW': ([wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            'MapViewOfFile': ([wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t], ctypes.c_void_p),
            'UnmapViewOfFile': ([ctypes.c_void_p], wintypes.BOOL),
            'CloseHandle': ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.kernel, name)
            function.argtypes = arguments
            function.restype = result
        self.views = {}
        self.last_packet = None
        self.last_status = None
        self.last_update = 0
        self.session_key = None

    def _open(self):
        # mmap(-1, tagname=...) can create missing game pages. Open existing
        # mappings only, and release partially opened sets while AC loads.
        try:
            for name, size in PAGE_SIZES.items():
                handle = self.kernel.OpenFileMappingW(FILE_MAP_READ, False, self.prefix + '_' + name)
                if not handle:
                    if ctypes.get_last_error() == 2:  # ERROR_FILE_NOT_FOUND
                        return False
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    view = self.kernel.MapViewOfFile(handle, FILE_MAP_READ, 0, 0, size)
                    if not view:
                        raise ctypes.WinError(ctypes.get_last_error())
                    self.views[name] = view
                finally:
                    self.kernel.CloseHandle(handle)
            return True
        finally:
            if len(self.views) != len(PAGE_SIZES):
                self.close()

    def close(self):
        for view in self.views.values():
            self.kernel.UnmapViewOfFile(view)
        self.views.clear()

    def _inactive(self, status):
        self.close()
        self.last_packet = None
        if self.last_status is None or self.last_status == status:
            return None
        self.last_status = status
        return {'type': 'sample', 'sharedMemory': {'Graphics': {'status': status}}}

    def snapshot(self):
        # OFF ends the recording. Never append a new game to the previous
        # session while the renderer flushes its final video frames.
        if self.last_status == AC_OFF:
            return None
        if not self.views and not self._open():
            return self._inactive(AC_OFF)
        graphics = ctypes.string_at(self.views['graphics'], PAGE_SIZES['graphics'])
        physics = ctypes.string_at(self.views['physics'], PAGE_SIZES['physics'])
        captured_at_us = capture_time_us()
        # Both pages advance independently. Discard an overlapping update and
        # retry without consuming the physics packet or pairing it with video.
        if (physics[:4] != ctypes.string_at(self.views['physics'], 4)
                or graphics[:8] != ctypes.string_at(self.views['graphics'], 8)):
            return None
        status = struct.unpack_from('<i', graphics, 4)[0]
        if status in (AC_OFF, AC_REPLAY, AC_PAUSE):
            return self._inactive(status)
        if status != AC_LIVE:
            raise ValueError('Invalid Assetto Corsa shared-memory status.')
        # ACC reuses these mapping names but writes an active-car count here
        # instead of AC's world X float. Refuse to decode the wrong layout.
        if 1 <= struct.unpack_from('<i', graphics, 252)[0] <= 60:
            raise ValueError('Found Competizione telemetry instead of Assetto Corsa.')
        if physics[:4] == self.last_packet:
            # A mapped view can keep the last game pages alive after AC exits.
            if time.monotonic() - self.last_update > 1:
                self.close()
            return None
        statics = decode_page(ctypes.string_at(self.views['static'], PAGE_SIZES['static']), STATIC)
        if not statics.get('carModel') or not statics.get('track'):
            return None
        session_key = (statics['track'], statics.get('trackConfiguration'), statics['carModel'])
        if self.session_key is not None and session_key != self.session_key:
            return self._inactive(AC_OFF)
        self.session_key = session_key
        self.last_packet = physics[:4]
        self.last_status = status
        self.last_update = time.monotonic()
        return {
            'type': 'sample', 'capturedAtUs': captured_at_us,
            'sharedMemory': {
                'Physics': decode_page(physics, PHYSICS),
                'Graphics': decode_page(graphics, GRAPHICS),
                'Static': statics,
            },
        }


def stream():
    memory = AcSharedMemory()
    next_poll = time.perf_counter()
    deadline = next_poll + 5
    try:
        while True:
            packet = memory.snapshot()
            if memory.last_status is None and time.perf_counter() >= deadline:
                raise RuntimeError('Enter a live Assetto Corsa driving session and start recording again.')
            # Keep detecting a closed parent pipe even while the game is idle.
            print(json.dumps(packet or {'available': False}, allow_nan=False, separators=(',', ':')), flush=True)
            # Accumulate deadlines so Windows timer granularity and the time
            # spent decoding each packet don't compound over a recording.
            interval = 1 / 60 if memory.last_status == AC_LIVE else 0.1
            now = time.perf_counter()
            next_poll = max(next_poll + interval, now)
            time.sleep(next_poll - now)
    finally:
        memory.close()


if __name__ == '__main__':
    if sys.argv[1:] != ['--stream']:
        raise SystemExit('Use --stream to capture Assetto Corsa telemetry.')
    try:
        stream()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception as error:
        raise SystemExit(str(error))
