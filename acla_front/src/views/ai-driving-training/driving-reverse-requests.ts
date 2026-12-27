import type { DrivingTelemetrySample } from './driving-observation';
import { highGearReverseCost } from './driving-plan-costs';
import { DRIVING_MIN_GEAR } from './driving-model-config';

/** The telemetry and controller clocks can both run ahead of the paired camera frame.
 * Keep changes until their interval is scored, including shifts between frames. */
export class DrivingReverseRequests {
    private changes: { at: number; gear?: number; reverse?: boolean }[] = [];
    private latestReading?: { at: number; gear: number };
    private requested = false;
    private gear = 0;
    private reverse = false;

    observe({ measuredAt: at, gear, gearAvailable }: DrivingTelemetrySample) {
        if (this.latestReading && at < this.latestReading.at) return;
        if (gearAvailable === false) gear = 0;
        if (gear !== this.latestReading?.gear) this.changes.push({ at, gear });
        this.latestReading = { at, gear };
    }

    acknowledge(at: number, direction: number) {
        const reverse = direction === DRIVING_MIN_GEAR;
        if (reverse !== this.requested) this.changes.push({ at, reverse });
        this.requested = reverse;
    }

    consumeCost(start: number, end: number) {
        let cost = 0, at = start;
        this.changes.sort((a, b) => a.at - b.at);
        let count = 0;
        for (const change of this.changes) {
            if (change.at >= end) break;
            const next = Math.max(at, change.at);
            if (this.reverse) cost += highGearReverseCost(this.gear, next - at);
            this.gear = change.gear ?? this.gear;
            this.reverse = change.reverse ?? this.reverse;
            at = next;
            count++;
        }
        this.changes.splice(0, count);
        return cost + (this.reverse ? highGearReverseCost(this.gear, end - at) : 0);
    }
}
