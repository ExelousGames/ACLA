import type { DesktopGame } from 'contexts/DesktopGameContext';
import type { DrivingPolicyInput } from './driving-memory';
import { DEFAULT_DRIVING_CONFIG, RECORDED_SAMPLING_CATEGORIES } from './driving-model-config';
import type { DrivingPolicy } from './driving-policy';
import type { RecordedClipLabels } from './recorded-clip-labels';
import { recordedSamplingCategories } from './recorded-driving-balance';
import { recordedPlayerTrajectory, type RecordedClipOutcome, type RecordedDrivingRow } from './recorded-driving-session';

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

interface RecordedEvaluationClip {
    id: string;
    label?: string;
    clipLabels?: RecordedClipLabels;
    outcome?: RecordedClipOutcome;
    title: string;
}

export interface RecordedClipForecasts extends RecordedEvaluationClip {
    plans: readonly RecordedClipPlan[];
}

export interface RecordedClipEvaluation {
    clips: readonly RecordedClipForecasts[];
}

export interface RecordedClipEvaluationOrigin extends RecordedEvaluationClip {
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

function labelCoverage(preparedLabels: readonly (string | null)[], evaluated: Set<string>, complete: Set<string>) {
    // Summaries already list individual labels. Only a legacy blank or unknown entry represents an entirely unlabeled clip.
    const labels = Array.from(new Set(preparedLabels.flatMap(label => {
        const name = label?.trim().toLowerCase();
        const category = RECORDED_SAMPLING_CATEGORIES.find(key => key.toLowerCase() === name);
        return category ? [category] : recordedSamplingCategories();
    })));
    const missing = labels.filter(label => !evaluated.has(label));
    const partial = labels.filter(label => evaluated.has(label) && !complete.has(label));
    return ` Evaluated ${labels.length - missing.length} of ${labels.length} prepared maneuver ${labels.length === 1 ? 'label' : 'labels'}.`
        + (missing.length ? ` No evaluation plans for ${missing.join(', ')}.` : '')
        + (partial.length ? ` Only partial plans for ${partial.join(', ')}.` : '');
}

// Keep imitation error on successful examples separate from differences on failed maneuvers.
export function recordedEvaluationSummary({ clips }: RecordedClipEvaluation, horizon: number, preparedLabels?: readonly (string | null)[]) {
    const planCount = clips.reduce((count, clip) => count + clip.plans.length, 0);
    const total = `Clip evaluation complete. ${planCount.toLocaleString()} ${planCount === 1 ? 'plan' : 'plans'} across ${clips.length.toLocaleString()} ${clips.length === 1 ? 'clip' : 'clips'}.`;
    const evaluated = new Set<string>();
    const complete = new Set<string>();
    const groups = new Set(clips.map(clip => clip.outcome));
    const summaries = Array.from(groups, outcome => {
        const fullPlans = clips.filter(clip => clip.outcome === outcome).flatMap(clip => {
            const plans = clip.plans.filter(({ steps }) => steps.length === horizon && steps.every(({ recorded }) => recorded !== null));
            for (const category of recordedSamplingCategories(clip.clipLabels, clip.label)) {
                if (clip.plans.length) evaluated.add(category);
                if (plans.length) complete.add(category);
            }
            return plans;
        });
        const label = outcome === 'failed' ? ' Failed clips.' : outcome === 'success' ? ' Successful clips.'
            : groups.size > 1 ? ' Unspecified clips.' : '';
        const metric = outcome === 'failed' ? 'Mean absolute difference from failed driving' : 'Mean absolute error across those plans';
        let coverage = ' The held-out clips cover only part of the forecast horizon.';
        if (fullPlans.length) {
            let pedalError = 0;
            let steeringError = 0;
            let speedError = 0;
            for (const { steps } of fullPlans) {
                for (const { predicted, recorded } of steps) {
                    pedalError += Math.abs(predicted.pedal - recorded!.pedal);
                    steeringError += Math.abs(predicted.steering - recorded!.steering);
                    speedError += Math.abs(predicted.speedKmh - recorded!.speedKmh);
                }
            }
            const count = fullPlans.length * horizon;
            coverage = ` ${fullPlans.length.toLocaleString()} ${fullPlans.length === 1 ? 'plan covers' : 'plans cover'} the full forecast horizon.`
                + ` ${metric} is ${(100 * pedalError / count).toFixed(1)} percentage points for pedal`
                + `, ${(100 * steeringError / count).toFixed(1)} percentage points for steering,`
                + ` and ${(speedError / count).toFixed(1)} km/h for speed.`;
        }
        return label + coverage;
    });
    return total + (preparedLabels?.length ? labelCoverage(preparedLabels, evaluated, complete) : '') + summaries.join('');
}

/** Compare deterministic forecasts with the aligned samples from the same clip. */
export class RecordedDrivingEvaluation {
    private readonly clips = new Map<string, RecordedEvaluationClip & { plans: RecordedClipPlan[] }>();

    constructor(private readonly policy: Pick<DrivingPolicy, 'predictRecordedPlanAsync'>) {}

    get result(): RecordedClipEvaluation {
        return { clips: Array.from(this.clips.values(), clip => ({
            ...clip,
            plans: clip.plans.slice().sort((a, b) => a.issuedAtSeconds - b.issuedAtSeconds),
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
        const { id, title, label, clipLabels, outcome } = origin;
        const clip = this.clips.get(id) ?? { id, title, label, clipLabels, outcome, plans: [] };
        clip.plans.push({ issuedAtSeconds: origin.issuedAtSeconds, steps });
        this.clips.set(id, clip);
    }
}
