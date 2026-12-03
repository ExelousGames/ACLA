import type { DrivingTelemetrySample } from './driving-observation';

const RAMP_MS = 450;
const VELOCITY_AVERAGE_MS = 75;
const AVERAGE_SETTLE_MS = 2 * VELOCITY_AVERAGE_MS;
const MAX_SAMPLE_GAP_MS = 250;
const PENALTY_PER_SECOND = 2;
const BUMP_WINDOW_MS = 2000;
const MIN_REPEAT_MS = 150;
const MAX_BUMP_HOLD_MS = 750;
const MIN_LATERAL_SWING_MPS = 0.25;
const MIN_STEERING = 0.04;
const MIN_THROTTLE = 0.05;
const LONGITUDINAL_RECOVERY_MS = 500;
const LONGITUDINAL_BLOCKED_SPEED_KMH = 5;
const DIRECTION_CHANGE_GRACE_MS = 500;
const FORWARD_BLOCKED_MS = 500;
const MAX_FORWARD_BLOCKED_SPEED_KMH = 3;
const MAX_FORWARD_BLOCKED_BRAKE = 0.05;
const MIN_TURN_RATE_RAD_S = 0.05;
const CONSISTENT_TURN_FRACTION = 0.75;

export type BlockedMotionPenalties = { vertical: number; horizontal: number };

interface MotionSample {
    at: number;
    sampleIndex?: number;
    lateralVelocity: number;
    yawRate: number;
    steeringDirection: number;
    steeringSince: number;
    driveDirection: number;
    lastEngagedDirection: number;
    directionChangeUntil?: number;
    speed: number;
    explorationForceMatches: boolean;
    explorationAcceleratingSince?: number;
    movingInGearSince?: number;
    longitudinalBlockedSince?: number;
    forwardBlockedSince?: number;
    lateralBlockedSince?: number;
}

function hasRepeatedLateralBumps(samples: MotionSample[]) {
    let start = samples.length - 1;
    const { at: now, steeringSince } = samples[start];
    // Initial settling from the seed sample is not evidence of a rebound.
    const evidenceStart = Math.max(steeringSince + AVERAGE_SETTLE_MS, now - BUMP_WINDOW_MS);
    while (start > 0 && samples[start - 1].at >= evidenceStart) start--;

    let low = samples[start].lateralVelocity, high = low;
    let direction: 'rise' | 'fall' | undefined;
    const lastSwingIndex: { rise?: number; fall?: number } = {};
    let repeatStart: number | undefined;
    for (let i = start + 1; i < samples.length; i++) {
        const value = samples[i].lateralVelocity;
        low = Math.min(low, value);
        high = Math.max(high, value);
        if (direction !== 'rise' && value - low >= MIN_LATERAL_SWING_MPS) {
            direction = 'rise';
            high = value;
        } else if (direction !== 'fall' && high - value >= MIN_LATERAL_SWING_MPS) {
            direction = 'fall';
            low = value;
        } else continue;
        // The return from one jolt is an opposite swing. Look for another swing
        // in the original direction, allowing time for a distinct rebound.
        const at = samples[i].at, previous = lastSwingIndex[direction];
        // Compare adjacent swings so rapid jitter cannot build up to the minimum period.
        lastSwingIndex[direction] = i;
        if (previous !== undefined) {
            const period = at - samples[previous].at;
            if (period < MIN_REPEAT_MS) continue;
            const holdMs = Math.min(MAX_BUMP_HOLD_MS, Math.max(MAX_SAMPLE_GAP_MS, period));
            if (now - at <= holdMs) repeatStart = previous;
        }
    }
    if (repeatStart === undefined) return false;
    // Judge the turn over the rebounds themselves. A straight approach to a bumpy
    // corner can otherwise dilute the corner's yaw over the longer search window.
    let positiveYawMs = 0, negativeYawMs = 0;
    for (let i = repeatStart; i < samples.length - 1; i++) {
        const elapsed = samples[i + 1].at - samples[i].at;
        if (samples[i].yawRate >= MIN_TURN_RATE_RAD_S) positiveYawMs += elapsed;
        if (samples[i].yawRate <= -MIN_TURN_RATE_RAD_S) negativeYawMs += elapsed;
    }
    const duration = now - samples[repeatStart].at;
    return Math.max(positiveYawMs, negativeYawMs) < CONSISTENT_TURN_FRACTION * duration;
}

// Area under the penalty ramp, expressed in milliseconds at full strength.
function integratedStrength(elapsedMs: number) {
    const ramp = Math.min(Math.max(0, elapsedMs), RAMP_MS);
    return ramp ** 2 / (2 * RAMP_MS) + Math.max(0, elapsedMs - RAMP_MS);
}

function blockedPenalty(since: number, start: number, end: number) {
    if (end <= start) return 0;
    return -PENALTY_PER_SECOND * (integratedStrength(end - since) - integratedStrength(start - since)) / 1000;
}

/** Keep the sustained response history on the telemetry clock. */
export class DrivingBlockedMotionMonitor {
    private samples: MotionSample[] = [];

    reset() { this.samples = []; }

    observe({ measuredAt: at, sampleIndex, context, controls, localVelocity, gForce, speed, gear, gearAvailable, yawRate }: DrivingTelemetrySample) {
        const last = this.samples[this.samples.length - 1];
        // Queued live frames can share a receipt time. Keep distinct frames in source order.
        if (last && (at < last.at || (at === last.at
            && (sampleIndex === undefined || last.sampleIndex === undefined || sampleIndex <= last.sampleIndex)))) return;
        const previous = last && at - last.at <= MAX_SAMPLE_GAP_MS ? last : undefined;
        const longitudinalAxis = context.game === 'iracing' ? 2 : 1;
        const longitudinalVelocity = localVelocity[longitudinalAxis];
        const gearDirection = gearAvailable === false ? 0 : Math.sign(gear);
        const lastEngagedDirection = gearDirection || previous?.lastEngagedDirection || 0;
        const checkThrottle = controls.throttle > MIN_THROTTLE;
        const scoreLongitudinal = checkThrottle && gearAvailable !== false;
        let movingInGearSince: number | undefined;
        if (scoreLongitudinal && gearDirection * longitudinalVelocity > 0) {
            movingInGearSince = (previous?.driveDirection === gearDirection ? previous.movingInGearSince : undefined) ?? at;
        }
        const longitudinalRecovered = movingInGearSince !== undefined && at - movingInGearSince >= LONGITUDINAL_RECOVERY_MS;
        // Remember the last engaged direction through neutral to recognize a reversal.
        const changedDirection = gearDirection !== 0 && previous?.lastEngagedDirection === -gearDirection;
        const directionChangeUntil = changedDirection ? at + DIRECTION_CHANGE_GRACE_MS : previous?.directionChangeUntil;
        const changingDirection = directionChangeUntil !== undefined && at < directionChangeUntil;
        const longitudinalBlocked = scoreLongitudinal && !longitudinalRecovered && !changingDirection
            && (speed < LONGITUDINAL_BLOCKED_SPEED_KMH || previous?.longitudinalBlockedSince !== undefined);

        // Automatic reverse exploration still checks for acceleration before reversing.
        const driveDirection = gearAvailable === false ? Math.sign(longitudinalVelocity) : gearDirection;
        const explorationForceMatches = checkThrottle && driveDirection * gForce[longitudinalAxis] < 0;
        const explorationAcceleratingSince = explorationForceMatches && previous?.explorationForceMatches
            && previous.driveDirection === driveDirection && speed > previous.speed
            ? previous.explorationAcceleratingSince ?? previous.at : undefined;
        const forwardBlocked = checkThrottle && gearDirection > 0
            && speed <= MAX_FORWARD_BLOCKED_SPEED_KMH && controls.brake <= MAX_FORWARD_BLOCKED_BRAKE
            && (explorationAcceleratingSince === undefined || at - explorationAcceleratingSince < FORWARD_BLOCKED_MS);

        const steeringDirection = Math.abs(controls.steering) >= MIN_STEERING ? Math.sign(controls.steering) : 0;
        let steeringSince = at;
        let lateralVelocity = localVelocity[0];
        if (previous?.steeringDirection === steeringDirection) {
            // Weight by elapsed time so the average behaves similarly at different sample rates.
            const weight = 1 - Math.exp(-(at - previous.at) / VELOCITY_AVERAGE_MS);
            lateralVelocity = previous.lateralVelocity + weight * (lateralVelocity - previous.lateralVelocity);
            steeringSince = previous.steeringSince;
        }
        const current: MotionSample = {
            at, sampleIndex, lateralVelocity, yawRate, steeringDirection, steeringSince, driveDirection,
            lastEngagedDirection, directionChangeUntil, speed, explorationForceMatches, explorationAcceleratingSince, movingInGearSince,
            longitudinalBlockedSince: longitudinalBlocked ? previous?.longitudinalBlockedSince ?? at : undefined,
            forwardBlockedSince: forwardBlocked ? previous?.forwardBlockedSince ?? at : undefined,
        };
        this.samples.push(current);
        if (this.samples.length > 512) this.samples.shift();
        if (steeringDirection && hasRepeatedLateralBumps(this.samples)) {
            current.lateralBlockedSince = previous?.lateralBlockedSince ?? at;
        }
    }

    isForwardBlocked(now: number): boolean {
        const last = this.samples[this.samples.length - 1];
        return last?.forwardBlockedSince !== undefined && last.explorationAcceleratingSince === undefined
            && last.at - last.forwardBlockedSince >= FORWARD_BLOCKED_MS
            && now >= last.at && now - last.at <= MAX_SAMPLE_GAP_MS;
    }

    penaltyBetween(start: number, end: number): BlockedMotionPenalties {
        const penalty = { vertical: 0, horizontal: 0 };
        for (let i = 1; i < this.samples.length; i++) {
            const from = this.samples[i - 1], to = this.samples[i];
            if (from.at >= end) break;
            const overlapStart = Math.max(start, from.at);
            const overlapEnd = Math.min(end, to.at);
            if (overlapEnd <= overlapStart || to.at - from.at > MAX_SAMPLE_GAP_MS) continue;
            if (from.longitudinalBlockedSince !== undefined) {
                // Recovery can land between telemetry samples. Score up to the exact deadline.
                const blockedUntil = to.movingInGearSince === undefined
                    ? overlapEnd : Math.min(overlapEnd, to.movingInGearSince + LONGITUDINAL_RECOVERY_MS);
                penalty.vertical += blockedPenalty(from.longitudinalBlockedSince, overlapStart, blockedUntil);
            }
            if (from.lateralBlockedSince !== undefined && from.lateralBlockedSince === to.lateralBlockedSince) {
                penalty.horizontal += blockedPenalty(from.lateralBlockedSince, overlapStart, overlapEnd);
            }
        }
        return penalty;
    }
}
