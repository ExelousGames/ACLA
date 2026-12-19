import type { ControllerAction } from './virtual-controller';
import { DEFAULT_DRIVING_CONFIG } from './driving-model-config';

export type ControlChanges = { steering: number; pedal: number };
export const NO_CONTROL_CHANGES: Readonly<ControlChanges> = { steering: 0, pedal: 0 };
export const PEDAL_CHANGE_REFERENCE_MS = 100;

/** Brake takes priority when both physical pedals are pressed. */
export function signedPedalValue({ throttle, brake }: Pick<ControllerAction, 'throttle' | 'brake'>): number {
    return brake > 0 ? -brake : throttle;
}

class SteeringMovement {
    private direction = 0;
    private start = 0;
    private cost = 0;

    record(from: number, to: number, elapsedMs: number) {
        const direction = Math.sign(to - from);
        if (direction === 0) {
            if (elapsedMs > 0) this.direction = 0;
            return 0;
        }

        // Settle the preceding movement once, when a reversal or restart confirms an interruption.
        const interrupted = direction !== this.direction;
        const charge = interrupted ? this.cost : 0;
        if (interrupted) this.start = from;
        this.direction = direction;
        this.cost = (to - this.start) ** 2;
        return charge;
    }
}

class PedalMovement {
    private direction = 0;
    private sinceReversalMs = Infinity;
    private cost = 0;

    record(delta: number, elapsedMs: number, reversalWindowMs: number) {
        this.sinceReversalMs += Math.max(0, elapsedMs);
        const direction = Math.sign(delta);
        if (direction === 0) return 0;

        let charge = 0;
        if (this.direction !== 0 && direction !== this.direction) {
            if (this.sinceReversalMs < reversalWindowMs) charge = this.cost;
            this.sinceReversalMs = 0;
            this.cost = 0;
        }
        this.direction = direction;
        // Commands can be acknowledged in the same millisecond.
        this.cost += delta ** 2 * PEDAL_CHANGE_REFERENCE_MS / (elapsedMs > 0 ? elapsedMs : 1);
        return charge;
    }
}

export class DrivingControlChanges {
    private steering = new SteeringMovement();
    private pedal = new PedalMovement();

    record(previous: ControllerAction, current: ControllerAction, elapsedMs: number,
        pedalReversalWindowMs = DEFAULT_DRIVING_CONFIG.reward.pedalReversalWindowMs): ControlChanges {
        return {
            steering: this.steering.record(previous.steering, current.steering, elapsedMs),
            pedal: this.pedal.record(signedPedalValue(current) - signedPedalValue(previous), elapsedMs, pedalReversalWindowMs),
        };
    }
}
