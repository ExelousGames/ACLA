import { detectAxisBinding, detectButtonBinding, DrivingControlSelector, ManualMapping, mapManualControls, PhysicalController } from './driving-control';

const devices: PhysicalController[] = [
    { id: 'wheel', name: 'Wheel', axes: { axis0: 0.75 }, buttons: [false, false, false, false] },
    { id: 'pedals', name: 'Pedals', axes: { axis1: 0.2, axis2: 0.7 }, buttons: [] },
];
const mapping: ManualMapping = {
    steering: { deviceId: 'wheel', axis: 'axis0', inverted: false },
    throttle: { deviceId: 'pedals', axis: 'axis1', inverted: true },
    brake: { deviceId: 'pedals', axis: 'axis2', inverted: true },
    shiftUp: { deviceId: 'wheel', button: 0 }, shiftDown: { deviceId: 'wheel', button: 1 },
    toggleControl: { deviceId: 'wheel', button: 2 },
};

function wheelWithPressCount(count: number, epoch = 'wheel-session'): PhysicalController {
    return { ...devices[0], buttonPressEpoch: epoch, buttonPressCounts: [0, 0, count, 0] };
}

const neutral = { action: { steering: 0, throttle: 0, brake: 0 }, toggleControl: false };

it.each<[number, number, boolean]>([[0, 0.8, false], [1, 0.2, true], [0.5, 0.9, false], [0.5, 0.1, true]])(
    'detects axis movement from %s to %s and infers inversion %s', (start, end, inverted) => {
        const before: PhysicalController[] = [{ ...devices[1], axes: { axis1: start } }, devices[0]];
        const after: PhysicalController[] = [{ ...devices[0], axes: { axis0: 0.76 } }, { ...devices[1], axes: { axis1: end } }];
        expect(detectAxisBinding(before, after)).toEqual({ deviceId: 'pedals', axis: 'axis1', inverted });
    });

it('ignores jitter, ambiguous movement, invalid readings and devices without a baseline', () => {
    expect(detectAxisBinding(devices, [{ ...devices[0], axes: { axis0: 0.76 } }])).toBeNull();
    expect(detectAxisBinding(devices, [{ ...devices[1], axes: { axis1: 0.7, axis2: 0.2 } }])).toBeNull();
    expect(detectAxisBinding(devices, [{ ...devices[0], axes: { axis0: NaN, axis1: 1 } }])).toBeNull();
    expect(detectAxisBinding(devices, [{ ...devices[0], axes: { axis0: 2 } }])).toBeNull();
    expect(detectAxisBinding([], devices)).toBeNull();
});

it('detects one new button press by device identity, ignoring held, released and simultaneous buttons', () => {
    const pressed = [{ ...devices[0], buttons: [true, false, false, false] }];
    expect(detectButtonBinding([devices[1], devices[0]], pressed)).toEqual({ deviceId: 'wheel', button: 0 });
    expect(detectButtonBinding(pressed, pressed)).toBeNull();
    expect(detectButtonBinding(pressed, devices)).toBeNull();
    expect(detectButtonBinding(devices, [{ ...devices[0], buttons: [true, true, false, false] }])).toBeNull();
    expect(detectButtonBinding([], pressed)).toBeNull();
});

it('maps a tap released between detection reads and ignores counts from a reconnected controller', () => {
    const previous = [wheelWithPressCount(3)];
    expect(detectButtonBinding(previous, [wheelWithPressCount(4)])).toEqual({ deviceId: 'wheel', button: 2 });
    expect(detectButtonBinding(previous, [wheelWithPressCount(4, 'new-session')])).toBeNull();
});

it('maps separate pedals, axis inversion and calibrated steering without changing the model observation', () => {
    const result = mapManualControls(devices, mapping);
    expect(result.action.throttle).toBeCloseTo(0.8);
    expect(result.action.brake).toBeCloseTo(0.3);
    expect(result.action.steering).toBeCloseTo(0.5);
    expect(result).toMatchObject({ toggleControl: false, action: { shiftUp: false, shiftDown: false } });
});

it.each([false, true])('passes steering through linearly, including tiny center movements (inverted=%s)', (inverted) => {
    const binding = { ...mapping, steering: { ...mapping.steering!, inverted } };
    for (const [raw, expected] of [[0, -1], [0.25, -0.5], [0.499, -0.002], [0.5, 0], [0.501, 0.002], [0.75, 0.5], [1, 1]]) {
        const input = [{ ...devices[0], axes: { axis0: raw } }, devices[1]];
        expect(mapManualControls(input, binding).action.steering).toBeCloseTo(inverted ? -expected : expected, 10);
    }
});

it('rejects unplugged devices, unavailable axes/buttons and conflicting handover buttons', () => {
    expect(() => mapManualControls([devices[0]], mapping)).toThrow(/disconnected/);
    expect(() => mapManualControls(devices, { ...mapping, throttle: { ...mapping.throttle!, axis: 'axis5' } })).toThrow(/unavailable/);
    expect(() => mapManualControls(devices, { ...mapping, toggleControl: { deviceId: 'wheel', button: 6 } })).toThrow(/unavailable/);
    expect(() => mapManualControls(devices, { ...mapping, toggleControl: mapping.shiftUp })).toThrow(/different button/);
});

it.each([['steering', -0.2], ['steering', 0.2], ['throttle', 0.15], ['brake', 0.12]] as const)(
    'takes over on the first active %s sample (%s), even without valid AI inputs', (axis, value) => {
        const selector = new DrivingControlSelector();
        const action = { ...neutral.action, [axis]: value };
        expect(selector.select({ ...neutral, action }, false)).toEqual({ source: 'manual', action: { ...action, shiftUp: false, shiftDown: false } });
        expect(selector.select(neutral).source).toBe('manual');
    });

it('ignores axis jitter and button-only input while AI has control', () => {
    const selector = new DrivingControlSelector();
    expect(selector.select({ action: { steering: -0.01, throttle: 0.01, brake: 0.01, shiftUp: true }, toggleControl: true }))
        .toEqual({ source: 'ai', action: undefined });
    expect(selector.select(neutral).source).toBe('ai');
});

it('passes through small manual movements, detects paddle edges and suppresses opposing shifts', () => {
    const selector = new DrivingControlSelector();
    const input = mapManualControls(devices, mapping);
    expect(selector.select(input).source).toBe('manual');
    const shifted = { ...input, action: { ...neutral.action, steering: 0.001, shiftUp: true } };
    expect(selector.select(shifted).action).toMatchObject({ steering: 0.001, shiftUp: true });
    expect(selector.select(shifted).action!.shiftUp).toBe(false);
    expect(selector.select({ ...shifted, action: { ...shifted.action, shiftDown: true } }).action)
        .toMatchObject({ shiftUp: false, shiftDown: false });
    expect(() => selector.select(null)).toThrow(/unavailable/);
});

it('keeps already-held axes from retaking control after an explicit return, without blocking other axes', () => {
    const selector = new DrivingControlSelector();
    const input = mapManualControls(devices, mapping);
    expect(selector.select(input).source).toBe('manual');
    selector.source = 'ai';
    expect(selector.select(input).source).toBe('ai');
    // Return only the brake to rest, then use it again with steering and throttle still held.
    expect(selector.select({ ...input, action: { ...input.action, brake: 0 } }).source).toBe('ai');
    expect(selector.select(input).source).toBe('manual');
});

it('leaves idle axes armed when returning and consumes blocked hardware return presses until released', () => {
    const selector = new DrivingControlSelector();
    const input = { ...neutral, action: { ...neutral.action, throttle: 0.3 } };
    const pressed = { ...input, toggleControl: true };
    expect(selector.select(input, false).source).toBe('manual');
    expect(selector.select(pressed, false).source).toBe('manual');
    expect(selector.select(pressed, true).source).toBe('manual');
    selector.select(input);
    expect(selector.select(pressed).source).toBe('ai');
    expect(selector.select(pressed).source).toBe('ai');
    expect(selector.select({ ...pressed, action: { ...pressed.action, brake: 0.3 } }).source).toBe('manual');
});

it('uses captured taps only for returning to AI, once per press', () => {
    const selector = new DrivingControlSelector();
    const read = (count: number, active = false, epoch?: string) => {
        const controls = mapManualControls([wheelWithPressCount(count, epoch), devices[1]], mapping);
        return active ? controls : { ...controls, action: neutral.action };
    };
    expect(selector.select(read(5)).source).toBe('ai'); // Presses made before the session.
    expect(selector.select(read(6)).source).toBe('ai');
    expect(selector.select(read(6, true)).source).toBe('manual');
    expect(selector.select(read(6)).source).toBe('manual');
    expect(selector.select(read(7), false).source).toBe('manual');
    expect(selector.select(read(7)).source).toBe('manual');
    expect(selector.select(read(8)).source).toBe('ai');
    expect(selector.select(read(20, false, 'new-session')).source).toBe('ai');
    expect(selector.select(read(21, false, 'new-session')).source).toBe('ai');
});
