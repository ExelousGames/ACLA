import type { DesktopGame } from 'contexts/DesktopGameContext';
import type { DrivingPolicyInput } from './driving-memory';
import { DEFAULT_DRIVING_CONFIG } from './driving-model-config';
import type { DrivingPolicy } from './driving-policy';
import { recordedPlayerTrajectory, type RecordedDrivingRow } from './recorded-driving-session';

/** Right, forward and up in the car's frame, in metres per second. */
export type EvaluationLocalVelocity = readonly [number, number, number];

export interface RecordedClipPlanValue {
    pedal: number;
    steering: number;
    speedKmh: number;
    localVelocityMps: EvaluationLocalVelocity | null;
}

export interface RecordedClipPlanStep {
    timeSeconds: number;
    predicted: RecordedClipPlanValue & { gear: number };
    recorded: RecordedClipPlanValue | null;
}

export interface RecordedClipPlan {
    issuedAtSeconds: number;
    steps: readonly RecordedClipPlanStep[];
}

export interface RecordedClipForecasts {
    id: string;
    title: string;
    plans: readonly RecordedClipPlan[];
}

export interface RecordedClipEvaluation {
    clips: readonly RecordedClipForecasts[];
}

export interface RecordedClipEvaluationOrigin {
    id: string;
    title: string;
    issuedAtSeconds: number;
    game: DesktopGame;
}

export interface RecordedClipEvaluationTarget {
    step: number;
    pedal: number;
    steering: number;
    speedKmh: number;
    trajectoryLocalVelocity?: EvaluationLocalVelocity;
}

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

/** Differentiate the preceding trajectory segment in the current car's frame. The positions stay on the evaluation side. */
export function recordedTrajectoryVelocity(game: DesktopGame, before: RecordedDrivingRow | undefined, current: RecordedDrivingRow,
    maxGapSeconds = DEFAULT_DRIVING_CONFIG.runtime.maxTransitionSeconds): EvaluationLocalVelocity | null {
    // ACC positions and angles share a world frame. iRacing IBT positions use true north, while its recorded yaw uses track axes.
    if (game !== 'acc' || !before || before.segment !== current.segment) return null;
    const elapsed = current.timeSeconds - before.timeSeconds;
    if (!finite(elapsed) || elapsed <= 0 || elapsed > maxGapSeconds) return null;
    const previous = recordedPlayerTrajectory(before), next = recordedPlayerTrajectory(current);
    if (!previous || !next || previous.playerId !== next.playerId) return null;
    const { position: start } = previous;
    const { position: end, heading, pitch, roll } = next;
    if (!finite(heading) || !finite(pitch) || !finite(roll)) return null;

    const x = (end.x - start.x) / elapsed, y = (end.y - start.y) / elapsed, z = (end.z - start.z) / elapsed;
    if (!finite(x) || !finite(y) || !finite(z)) return null;

    // The ACC adapter applies Rz(heading) Rx(pitch) Ry(roll) to body vectors.
    const cosHeading = Math.cos(heading), sinHeading = Math.sin(heading);
    const cosPitch = Math.cos(pitch), sinPitch = Math.sin(pitch);
    const cosRoll = Math.cos(roll), sinRoll = Math.sin(roll);
    const unyawedX = cosHeading * x + sinHeading * y;
    const unyawedY = -sinHeading * x + cosHeading * y;
    const forward = cosPitch * unyawedY + sinPitch * z;
    const unpitchedZ = -sinPitch * unyawedY + cosPitch * z;
    const bodyX = cosRoll * unyawedX - sinRoll * unpitchedZ;
    const up = sinRoll * unyawedX + cosRoll * unpitchedZ;
    return [-bodyX, forward, up];
}

function predictedLocalVelocity(game: DesktopGame, [x, y, z]: EvaluationLocalVelocity): EvaluationLocalVelocity | null {
    if (![x, y, z].every(finite)) return null;
    return game === 'iracing' ? [x, z, y] : [-x, y, z];
}

/** Compare deterministic forecasts with the aligned samples from the same clip. */
export class RecordedDrivingEvaluation {
    private readonly clips = new Map<string, { title: string; plans: RecordedClipPlan[] }>();

    constructor(private readonly policy: Pick<DrivingPolicy, 'predictRecordedPlanAsync'>) {}

    get result(): RecordedClipEvaluation {
        return { clips: Array.from(this.clips, ([id, { title, plans }]) => ({
            id,
            title,
            plans: plans.slice().sort((a, b) => a.issuedAtSeconds - b.issuedAtSeconds),
        })) };
    }

    async consume(input: DrivingPolicyInput, targets: readonly RecordedClipEvaluationTarget[], origin: RecordedClipEvaluationOrigin,
        active = () => true): Promise<void> {
        if (!targets.length || !active()) return;
        const plan = await this.policy.predictRecordedPlanAsync(input);
        if (!plan.length || !active()) return;

        const byStep = new Map(targets.map(target => [target.step, target]));
        const steps = plan.map(({ timeSeconds, action, speedKmh, localVelocity }, index): RecordedClipPlanStep => {
            const target = byStep.get(index);
            return {
                timeSeconds,
                predicted: { ...action, speedKmh, localVelocityMps: predictedLocalVelocity(origin.game, localVelocity) },
                recorded: target ? {
                    pedal: target.pedal,
                    steering: target.steering,
                    speedKmh: target.speedKmh,
                    localVelocityMps: target.trajectoryLocalVelocity ?? null,
                } : null,
            };
        });
        const clip = this.clips.get(origin.id) ?? { title: origin.title, plans: [] };
        clip.plans.push({ issuedAtSeconds: origin.issuedAtSeconds, steps });
        this.clips.set(origin.id, clip);
    }
}
