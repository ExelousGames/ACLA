import type { ControllerAction } from './virtual-controller';

export interface PhysicalController {
    id: string;
    name: string;
    /** Device axes normalized to 0–1, with centered sticks at 0.5. */
    axes: Record<string, number>;
    buttons: boolean[];
    /** Counts of presses, including taps released between reads. Resets with the epoch. */
    buttonPressCounts?: number[];
    buttonPressEpoch?: string;
}
export interface AxisBinding { deviceId: string; axis: string; inverted: boolean }
export interface ButtonBinding { deviceId: string; button: number }
export interface ManualMapping {
    steering?: AxisBinding;
    throttle?: AxisBinding;
    brake?: AxisBinding;
    shiftUp?: ButtonBinding;
    shiftDown?: ButtonBinding;
    /** Optional Return to AI binding; keep the storage key used by existing mappings. */
    toggleControl?: ButtonBinding;
}
interface ButtonPressSample { epoch: string; count: number }
export interface ManualControls {
    action: ControllerAction;
    toggleControl: boolean;
    toggleControlPress?: ButtonPressSample;
}
export type ControlSource = 'ai' | 'manual';

/** Detect deliberate movement from rest, ignoring axis jitter and ambiguous inputs. */
export function detectAxisBinding(baseline: PhysicalController[], devices: PhysicalController[]): AxisBinding | null {
    const candidates: { binding: AxisBinding; movement: number }[] = [];
    for (const device of devices) {
        const before = baseline.find((candidate) => candidate.id === device.id);
        if (!before) continue;
        for (const [axis, value] of Object.entries(device.axes)) {
            const start = before.axes[axis];
            if (![start, value].every((sample) => Number.isFinite(sample) && sample >= 0 && sample <= 1)) continue;
            const delta = value - start;
            if (Math.abs(delta) >= 0.2) candidates.push({
                binding: { deviceId: device.id, axis, inverted: delta < 0 }, movement: Math.abs(delta),
            });
        }
    }
    candidates.sort((a, b) => b.movement - a.movement);
    if (!candidates.length || (candidates[1] && candidates[0].movement - candidates[1].movement < 0.1)) return null;
    return candidates[0].binding;
}

function buttonPressSample(device: PhysicalController, button: number): ButtonPressSample | undefined {
    const count = device.buttonPressCounts?.[button];
    if (!device.buttonPressEpoch || typeof count !== 'number' || !Number.isSafeInteger(count) || count < 0) return;
    return { epoch: device.buttonPressEpoch, count };
}

function hasNewPress(previous: ButtonPressSample | undefined, current: ButtonPressSample): boolean {
    return previous?.epoch === current.epoch && current.count > previous.count;
}

/** Detect a fresh press on a device already present when detection started. */
export function detectButtonBinding(previous: PhysicalController[], devices: PhysicalController[]): ButtonBinding | null {
    const candidates: ButtonBinding[] = [];
    for (const device of devices) {
        const before = previous.find((candidate) => candidate.id === device.id);
        if (!before) continue;
        device.buttons.forEach((pressed, button) => {
            const currentPress = buttonPressSample(device, button);
            const fresh = currentPress ? hasNewPress(buttonPressSample(before, button), currentPress)
                : pressed && before.buttons[button] === false;
            if (fresh) candidates.push({ deviceId: device.id, button });
        });
    }
    return candidates.length === 1 ? candidates[0] : null;
}

export function mapManualControls(devices: PhysicalController[], mapping: ManualMapping): ManualControls {
    const device = (id: string) => {
        const found = devices.find((candidate) => candidate.id === id);
        if (!found) throw new Error('Mapped controller disconnected.');
        return found;
    };
    const axis = (key: 'steering' | 'throttle' | 'brake') => {
        const binding = mapping[key];
        if (!binding) throw new Error('Map steering, throttle and brake before enabling takeover.');
        const raw = device(binding.deviceId).axes[binding.axis];
        if (!Number.isFinite(raw) || raw < 0 || raw > 1) throw new Error(`Mapped ${key} axis is unavailable.`);
        const value = binding.inverted ? 1 - raw : raw;
        if (key !== 'steering') return value;
        return value * 2 - 1;
    };
    const button = (key: 'shiftUp' | 'shiftDown' | 'toggleControl') => {
        const binding = mapping[key];
        if (!binding) return false;
        const pressed = device(binding.deviceId).buttons[binding.button];
        if (typeof pressed !== 'boolean') throw new Error(`Mapped ${key} button is unavailable.`);
        return pressed;
    };
    const bindings = [mapping.shiftUp, mapping.shiftDown, mapping.toggleControl].filter(Boolean);
    if (new Set(bindings.map((binding) => JSON.stringify([binding!.deviceId, binding!.button]))).size !== bindings.length) {
        throw new Error('Use a different button for each shift and Return to AI.');
    }
    const action = { steering: axis('steering'), throttle: axis('throttle'), brake: axis('brake'),
        shiftUp: button('shiftUp'), shiftDown: button('shiftDown') };
    const toggleControl = button('toggleControl');
    const binding = mapping.toggleControl;
    const toggleControlPress = binding && buttonPressSample(device(binding.deviceId), binding.button);
    return toggleControlPress ? { action, toggleControl, toggleControlPress } : { action, toggleControl };
}

/** One latched owner of the output. Physical input is never an observation feature. */
export class DrivingControlSelector {
    private owner: ControlSource = 'ai';
    private held = { toggleControl: false, shiftUp: false, shiftDown: false };
    private lastTogglePress?: ButtonPressSample;
    private activeAxes: (typeof TAKEOVER_AXES)[number][] = [];
    private awaitingRelease: (typeof TAKEOVER_AXES)[number][] = [];

    get source() { return this.owner; }

    set source(next: ControlSource) {
        if (this.owner === 'manual' && next === 'ai') this.awaitingRelease = this.activeAxes;
        this.owner = next;
    }

    select(input: ManualControls | null, allowAI: boolean | (() => boolean) = true): { source: ControlSource; action?: ControllerAction } {
        if (!input) {
            this.lastTogglePress = undefined;
            if (this.source === 'manual') throw new Error('Manual controller is unavailable. Controls released.');
            return { source: 'ai' };
        }
        // Baseline each new press stream and consume each update even if returning is blocked.
        const press = input.toggleControlPress;
        const returnPressed = press ? hasNewPress(this.lastTogglePress, press) : input.toggleControl && !this.held.toggleControl;
        this.lastTogglePress = press;
        this.activeAxes = TAKEOVER_AXES.filter((axis) => Math.abs(input.action[axis]) > TAKEOVER_NOISE_FLOOR);
        if (this.source === 'manual') {
            if (returnPressed && (typeof allowAI === 'function' ? allowAI() : allowAI)) this.source = 'ai';
        } else {
            // Returning control with an axis still held is not a new takeover. Other axes remain armed.
            this.awaitingRelease = this.awaitingRelease.filter((axis) => this.activeAxes.includes(axis));
            if (this.activeAxes.some((axis) => !this.awaitingRelease.includes(axis))) this.source = 'manual';
        }
        const shiftUp = Boolean(input.action.shiftUp), shiftDown = Boolean(input.action.shiftDown);
        const action = { ...input.action,
            shiftUp: shiftUp && !shiftDown && !this.held.shiftUp,
            shiftDown: shiftDown && !shiftUp && !this.held.shiftDown };
        this.held = { toggleControl: input.toggleControl, shiftUp, shiftDown };
        return { source: this.source, action: this.source === 'manual' ? action : undefined };
    }
}

const TAKEOVER_AXES = ['steering', 'throttle', 'brake'] as const;
// Ignore analog jitter for ownership only; the manual output is not dead-zoned.
const TAKEOVER_NOISE_FLOOR = 0.02;
