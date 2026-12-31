"""Read physical controllers through SDL (HID, DirectInput and XInput).

Use the joystick interface, not SDL's standardized game-controller mappings:
wheels, separate pedals and unrecognized controller layouts must work too.
"""
import ctypes as ct
from contextlib import redirect_stdout
from dataclasses import dataclass
import sys
from uuid import uuid4


HAT_DIRECTIONS = (1, 2, 4, 8)


def decode(value):
    return value.decode("utf-8", errors="replace") if value else ""


@dataclass
class ButtonPressState:
    native_button_count: int
    hats: list[int]
    counts: list[int]


class PhysicalControllers:
    def __init__(self, api=None):
        if api is None:
            try:
                # Library diagnostics must not corrupt the JSON-lines protocol.
                with redirect_stdout(sys.stderr):
                    import sdl2 as api
            except (ImportError, RuntimeError) as error:
                raise RuntimeError("Controller input support is missing. Run npm run setup:python "
                                   "for development or reinstall the updated desktop app.") from error
        self.api = api
        self.handles = {}
        self.press_states = {}
        self.session_id = uuid4().hex
        self.closed = False
        # SDL's Windows RawInput backend delivers sticks/buttons through window
        # messages, while triggers may be polled through XInput. Its native event
        # pump needs the video subsystem even though we never create a window.
        self.subsystems = api.SDL_INIT_VIDEO | api.SDL_INIT_JOYSTICK
        api.SDL_SetHint(b"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", b"1")
        if api.SDL_InitSubSystem(self.subsystems) != 0:
            raise RuntimeError("Cannot initialize controller input: " + decode(api.SDL_GetError()))
        self.capture_presses = api.SDL_JoystickEventState(api.SDL_ENABLE) == api.SDL_ENABLE

    def pump(self):
        # Run on the same thread as initialization (the bridge's main thread).
        self.api.SDL_PumpEvents()
        self._collect_button_presses()

    def _collect_button_presses(self):
        if not self.capture_presses:
            return
        api = self.api
        events = (api.SDL_Event * 32)()
        # PeepEvents drains the queue without pumping the OS again per event.
        while True:
            count = api.SDL_PeepEvents(events, len(events), api.SDL_GETEVENT, api.SDL_FIRSTEVENT, api.SDL_LASTEVENT)
            if count < 0:
                raise RuntimeError("Cannot read controller events: " + decode(api.SDL_GetError()))
            if count == 0:
                break
            for index in range(count):
                event = events[index]
                if event.type == api.SDL_JOYBUTTONDOWN:
                    button = event.jbutton
                    state = self.press_states.get(button.which)
                    if state is not None and button.button < state.native_button_count:
                        state.counts[button.button] += 1
                elif event.type == api.SDL_JOYHATMOTION:
                    hat = event.jhat
                    state = self.press_states.get(hat.which)
                    if state is not None and hat.hat < len(state.hats):
                        newly_pressed = hat.value & ~state.hats[hat.hat]
                        state.hats[hat.hat] = hat.value
                        offset = state.native_button_count + hat.hat * len(HAT_DIRECTIONS)
                        for direction_index, direction in enumerate(HAT_DIRECTIONS):
                            if newly_pressed & direction:
                                state.counts[offset + direction_index] += 1

    def _close_handle(self, instance):
        self.api.SDL_JoystickClose(self.handles.pop(instance))
        self.press_states.pop(instance, None)

    def read(self):
        self.pump()
        # SDL can discover hardware asynchronously. Keep indices stable between
        # inspecting a device (including the vJoy filter) and opening its handle.
        self.api.SDL_LockJoysticks()
        try:
            return self._read()
        finally:
            self.api.SDL_UnlockJoysticks()

    def _read(self):
        api = self.api
        api.SDL_JoystickUpdate()
        count = api.SDL_NumJoysticks()
        if count < 0:
            raise RuntimeError("Cannot enumerate controllers: " + decode(api.SDL_GetError()))
        for instance, handle in list(self.handles.items()):
            if not api.SDL_JoystickGetAttached(handle):
                self._close_handle(instance)
        for index in range(count):
            instance = api.SDL_JoystickGetDeviceInstanceID(index)
            if instance < 0 or instance in self.handles:
                continue
            name = decode(api.SDL_JoystickNameForIndex(index))
            vendor = api.SDL_JoystickGetDeviceVendor(index)
            product = api.SDL_JoystickGetDeviceProduct(index)
            # Exclude all vJoy outputs, including renamed devices, to avoid feedback.
            if "vjoy" in name.lower() or (vendor, product) == (0x1234, 0xBEAD):
                continue
            handle = api.SDL_JoystickOpen(index)
            if handle:
                self.handles[instance] = handle
        api.SDL_JoystickUpdate()  # Also refresh newly opened devices before reading.
        self._collect_button_presses()
        devices = []
        for instance, handle in list(self.handles.items()):
            if not api.SDL_JoystickGetAttached(handle):
                self._close_handle(instance)
                continue
            guid = ct.create_string_buffer(33)
            api.SDL_JoystickGetGUIDString(api.SDL_JoystickGetGUID(handle), guid, len(guid))
            # Enumeration indices change when other devices unplug. Prefer the
            # hardware path/serial; a GUID alone aliases identical controllers.
            identity = (decode(api.SDL_JoystickPath(handle))
                        or decode(api.SDL_JoystickGetSerial(handle))
                        or f"instance:{self.session_id}:{instance}")
            axes = {}
            for axis in range(api.SDL_JoystickNumAxes(handle)):
                raw = api.SDL_JoystickGetAxis(handle, axis)
                axes[f"axis{axis}"] = (raw / (32768 if raw < 0 else 32767) + 1) / 2
            native_button_count = api.SDL_JoystickNumButtons(handle)
            buttons = [bool(api.SDL_JoystickGetButton(handle, button)) for button in range(native_button_count)]
            # Expose hat/D-pad directions as mappable buttons after native buttons.
            hats = [api.SDL_JoystickGetHat(handle, hat) for hat in range(api.SDL_JoystickNumHats(handle))]
            for value in hats:
                buttons.extend(bool(value & direction) for direction in HAT_DIRECTIONS)
            # A disconnect during a sample must never return stale or neutral input.
            if api.SDL_JoystickGetAttached(handle):
                device = {
                    "id": f"sdl:{decode(guid.value)}:{identity}",
                    "name": decode(api.SDL_JoystickName(handle)) or "Controller",
                    "axes": axes, "buttons": buttons,
                }
                if self.capture_presses:
                    # A newly opened controller starts with its current state, not a synthetic press.
                    if instance not in self.press_states:
                        self.press_states[instance] = ButtonPressState(native_button_count, hats, [0] * len(buttons))
                    device["buttonPressCounts"] = self.press_states[instance].counts.copy()
                    device["buttonPressEpoch"] = f"{self.session_id}:{instance}"
                devices.append(device)
        return devices

    def close(self):
        if self.closed:
            return
        self.closed = True
        for handle in self.handles.values():
            self.api.SDL_JoystickClose(handle)
        self.handles.clear()
        self.press_states.clear()
        self.api.SDL_QuitSubSystem(self.subsystems)
