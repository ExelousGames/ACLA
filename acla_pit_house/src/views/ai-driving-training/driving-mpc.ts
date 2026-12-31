import type { DrivingPolicyInput } from './driving-memory';
import { DRIVING_MAX_GEAR, drivingFeatureEncoding, drivingFeatureSizes, drivingObservationInputs, isDrivingGear, isDrivingTargetGear, MAX_DRIVING_PLAN_STEPS,
    type DrivingModelConfig } from './driving-model-config';
import type { DrivingAction } from './driving-observation';
import { drivingPlanCosts, drivingPlanOrigin, planCostTiming } from './driving-plan-costs';
import { DRIVING_REWARD } from './driving-reward-settings';
import type { PlannedAction } from './driving-policy';

type TimedDrivingAction = Pick<PlannedAction, 'timeSeconds' | 'action'>;

export const DRIVING_MPC_HORIZON_SECONDS = 0.4;
export const DRIVING_MPC_STEP_SECONDS = 0.1;
export const DRIVING_MPC_WARMUP_SAMPLES = 64;
const MIN_SAMPLE_SECONDS = 0.015;
const MAX_TRAINING_SPANS = 128;
const MAX_MOTION_ADJOINT = 5;
const MAX_EVALUATION_ROLLOUT_STEPS = 16;
const TRAINING_SLICE_MS = 6;
const HIDDEN_UNITS = 24;
const WEIGHT_LIMIT = 16;
const CONTROL_OFFSET = 0.12;
const CONTROL_PENALTY = 0.02;
const MIN_IMPROVEMENT = 1e-4;
const AXES = ['pedal', 'steering'] as const;
const MOTION_GROUPS = ['localVelocity', 'speed', 'controls', 'gear', 'rpm', 'yawRate', 'gForce'] as const;
const CONTEXT_SIZE = 4; // Aggression and three relative track turning angles.

type DynamicsInput = Pick<DrivingPolicyInput, 'features'>;
type ControlBounds = [number, number];

export interface DrivingDynamicsState {
    version: 2;
    featureEncoding: string;
    steps: number;
    inputWeights: number[][];
    outputWeights: number[][];
    rewardErrorSquared: number;
    minControl: ControlBounds;
    maxControl: ControlBounds;
}

export interface DrivingMpcLimits {
    currentGear?: number;
    throttleLimited?: boolean;
    interpolate?: boolean;
}

export interface DrivingDynamicsObservation {
    motion: readonly number[];
    context: readonly number[];
    /** Measured gearbox state, including neutral and higher forward gears. */
    gear?: number;
}

export interface DrivingDynamicsCommand {
    action: DrivingAction;
    durationSeconds: number;
}

interface DynamicsPrediction {
    inputs: number[];
    hidden: number[];
    encoded: number[];
    outputs: number[];
}

interface DynamicsTrainingFrame {
    prediction: DynamicsPrediction;
    scale: number;
    rawMotion: number[];
    rawReward: number;
}

const clamp = (value: number, min = -1, max = 1) => Math.max(min, Math.min(max, value));
function dot(weights: readonly number[], values: readonly number[]) {
    let sum = 0;
    for (let index = 0; index < weights.length; index++) sum += weights[index] * values[index];
    return sum;
}

function dimensions(config: DrivingModelConfig) {
    const sizes = drivingFeatureSizes(config);
    const motion = MOTION_GROUPS.reduce((sum, name) => sum + sizes[name], 0);
    const inputs = motion + CONTEXT_SIZE + 4; // Pedal, steering, drive direction and bias.
    return { sizes, motion, inputs };
}

function matrix(value: unknown, rows: number, columns: number): value is number[][] {
    return Array.isArray(value) && value.length === rows && Array.from(value).every((row) =>
        Array.isArray(row) && row.length === columns && Array.from(row).every((weight) =>
            typeof weight === 'number' && Number.isFinite(weight) && Math.abs(weight) <= WEIGHT_LIMIT));
}

function controlBounds(value: unknown): value is ControlBounds {
    return Array.isArray(value) && value.length === AXES.length && Array.from(value).every((control) =>
        typeof control === 'number' && Number.isFinite(control) && Math.abs(control) <= 1);
}

export function readDrivingDynamicsState(value: unknown, config: DrivingModelConfig): DrivingDynamicsState {
    const state = value as DrivingDynamicsState | null;
    const { motion, inputs } = dimensions(config);
    if (!state || state.version !== 2 || state.featureEncoding !== drivingFeatureEncoding(config)
        || !Number.isSafeInteger(state.steps) || state.steps < 0
        || !matrix(state.inputWeights, HIDDEN_UNITS, inputs)
        || !matrix(state.outputWeights, motion + 1, inputs + HIDDEN_UNITS)
        || !Number.isFinite(state.rewardErrorSquared) || state.rewardErrorSquared < 0
        || !controlBounds(state.minControl) || !controlBounds(state.maxControl)
        || (state.steps > 0 && state.minControl.some((min, index) => min > state.maxControl[index]))) {
        throw new Error('Invalid or incompatible learned driving dynamics checkpoint.');
    }
    return copyState(state);
}

function copyState(state: DrivingDynamicsState): DrivingDynamicsState {
    return { version: state.version, featureEncoding: state.featureEncoding, steps: state.steps,
        inputWeights: state.inputWeights.map((row) => row.slice()), outputWeights: state.outputWeights.map((row) => row.slice()),
        rewardErrorSquared: state.rewardErrorSquared, minControl: [...state.minControl], maxControl: [...state.maxControl] };
}

function validAction({ pedal, steering, gear }: DrivingAction) {
    return Number.isFinite(pedal) && Math.abs(pedal) <= 1 && Number.isFinite(steering) && Math.abs(steering) <= 1
        && isDrivingTargetGear(gear);
}

/** Learns telemetry changes and observed reward under acknowledged controls. MPC
 * scores timed SAC training plans and uses a short preview for live evaluation. */
export class DrivingDynamicsModel {
    private readonly state: DrivingDynamicsState;
    private readonly motionColumns: (number | undefined)[];
    private readonly featureOffsets = new Map<string, number>();
    private readonly observationInputs: number;
    private readonly motionGearIndex: number;

    constructor(private readonly config: DrivingModelConfig, checkpoint?: DrivingDynamicsState) {
        const { sizes, motion, inputs } = dimensions(config);
        let offset = 0;
        for (const name of config.observation.features) {
            this.featureOffsets.set(name, offset);
            offset += sizes[name];
        }
        this.observationInputs = drivingObservationInputs(config);
        this.motionColumns = MOTION_GROUPS.flatMap((name) => {
            const start = this.featureOffsets.get(name);
            return Array.from({ length: sizes[name] }, (_, index) => start === undefined ? undefined : start + index);
        });
        const gearOffset = this.featureOffsets.get('gear');
        this.motionGearIndex = gearOffset === undefined ? -1 : this.motionColumns.indexOf(gearOffset);
        if (checkpoint) {
            this.state = readDrivingDynamicsState(checkpoint, config);
            return;
        }
        // A reproducible seed keeps dynamics initialization independent of SAC's random stream.
        let seed = 0x1f16b8ab;
        const initialWeight = () => {
            seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
            return (seed / 2 ** 31 - 1) / Math.sqrt(inputs);
        };
        this.state = { version: 2, featureEncoding: drivingFeatureEncoding(config), steps: 0, rewardErrorSquared: 0,
            inputWeights: Array.from({ length: HIDDEN_UNITS }, () => Array.from({ length: inputs }, initialWeight)),
            outputWeights: Array.from({ length: motion + 1 }, () => Array<number>(inputs + HIDDEN_UNITS).fill(0)),
            minControl: [1, 1], maxControl: [-1, -1] };
    }

    get steps() { return this.state.steps; }
    get ready() { return this.steps >= DRIVING_MPC_WARMUP_SAMPLES; }

    checkpoint(): DrivingDynamicsState { return copyState(this.state); }

    encode({ features }: DynamicsInput, gear?: number): DrivingDynamicsObservation | undefined {
        // An allowlist reads current motion and relative map geometry.
        if (features.length !== this.observationInputs) return;
        const motion = this.motionColumns.map((column) => column === undefined ? 0 : features[column]);
        const aggression = this.featureOffsets.get('aggression');
        const centerline = this.featureOffsets.get('centerline');
        const turns = [0, 0, 0];
        if (centerline !== undefined) {
            // Only signed turning angles are retained. The map coordinates have
            // already been expressed as offsets from the sampled centerline.
            const steps = this.config.observation.centerlineStepsPerSide;
            const forward = centerline + steps * 3;
            const x = features[forward], z = features[forward + 2];
            [0.2, 0.5, 1].forEach((fraction, index) => {
                const ahead = forward + Math.round((steps - 1) * fraction) * 3;
                const xAhead = features[ahead], zAhead = features[ahead + 2];
                turns[index] = Math.atan2(x * zAhead - z * xAhead, x * xAhead + z * zAhead) / Math.PI;
            });
        }
        const context = [aggression === undefined ? 0 : features[aggression], ...turns];
        if (![...motion, ...context].every(Number.isFinite)) return;
        const boundedMotion = motion.map((value) => clamp(value));
        const boundedContext = context.map((value) => clamp(value));
        if (gear !== undefined && isDrivingGear(gear)) {
            if (this.motionGearIndex >= 0) {
                const scale = Math.max(this.config.observation.gearScale, DRIVING_MAX_GEAR);
                boundedMotion[this.motionGearIndex] = clamp(gear / scale);
            }
            return { motion: boundedMotion, context: boundedContext, gear };
        }
        return { motion: boundedMotion, context: boundedContext };
    }

    private predict({ motion, context }: DrivingDynamicsObservation, action: DrivingAction): DynamicsPrediction {
        const inputs = [...motion, ...context, action.pedal, action.steering, action.gear, 1];
        const hidden = this.state.inputWeights.map((row) => Math.tanh(dot(row, inputs)));
        const encoded = [...inputs, ...hidden];
        return { inputs, hidden, encoded, outputs: this.state.outputWeights.map((row) => dot(row, encoded)) };
    }

    observe(input: DynamicsInput, action: DrivingAction, next: DynamicsInput, reward: number, elapsedSeconds: number): boolean {
        const current = this.encode(input), following = this.encode(next);
        return Boolean(current && following && this.observeEncoded(current, action, following, reward, elapsedSeconds));
    }

    /** Fit one measured interval from its ordered held controls and final observation. */
    observeCommands(input: DynamicsInput, commands: readonly DrivingDynamicsCommand[], next: DynamicsInput, reward: number,
        currentGear?: number, nextGear?: number): boolean {
        if (!commands.length || commands.length > MAX_TRAINING_SPANS) return false;
        const merged: DrivingDynamicsCommand[] = [];
        let elapsedSeconds = 0;
        for (const { action, durationSeconds } of commands) {
            if (!validAction(action) || !Number.isFinite(durationSeconds) || durationSeconds <= 0) return false;
            elapsedSeconds += durationSeconds;
            const previous = merged[merged.length - 1];
            if (previous && previous.action.pedal === action.pedal && previous.action.steering === action.steering
                && previous.action.gear === action.gear) {
                previous.durationSeconds += durationSeconds;
            } else merged.push({ action, durationSeconds });
        }
        const maxSeconds = this.config.runtime.maxTransitionSeconds;
        if (!Number.isFinite(elapsedSeconds) || elapsedSeconds > maxSeconds + 1e-9) return false;
        elapsedSeconds = Math.min(elapsedSeconds, maxSeconds);
        if (!this.validSample(reward, elapsedSeconds)) return false;
        const current = this.encode(input, currentGear), following = this.encode(next, nextGear);
        if (!current || !following) return false;
        if (merged.length === 1) return this.observeEncoded(current, merged[0].action, following, reward, elapsedSeconds);
        return this.fitCommandSequence(current, merged, following, reward, elapsedSeconds);
    }

    private validSample(reward: number, elapsedSeconds: number) {
        return Number.isFinite(reward) && Number.isFinite(elapsedSeconds) && elapsedSeconds >= MIN_SAMPLE_SECONDS
            && elapsedSeconds <= this.config.runtime.maxTransitionSeconds && this.steps < Number.MAX_SAFE_INTEGER;
    }

    private validObservation({ motion, context }: DrivingDynamicsObservation) {
        return motion.length === this.motionColumns.length && context.length === CONTEXT_SIZE
            && [...motion, ...context].every((value) => Number.isFinite(value) && Math.abs(value) <= 1);
    }

    observeEncoded(current: DrivingDynamicsObservation, action: DrivingAction, following: DrivingDynamicsObservation,
        reward: number, elapsedSeconds: number): boolean {
        if (!validAction(action) || !this.validSample(reward, elapsedSeconds)
            || !this.validObservation(current) || !this.validObservation(following)) return false;
        const { inputs, hidden, encoded, outputs } = this.predict(current, action);
        const duration = elapsedSeconds / DRIVING_MPC_STEP_SECONDS;
        const targets = following.motion.map((value, index) => value - current.motion[index]);
        targets.push(clamp(reward, -DRIVING_REWARD.totalLimit, DRIVING_REWARD.totalLimit));
        const errors = outputs.map((value, index) => duration * value - targets[index]);
        // Normalize the gradient for long or dense transitions. Short samples
        // naturally have less influence on rates and are more sensitive to jitter.
        const rate = 0.08 * duration / (Math.max(1, duration ** 2) * dot(encoded, encoded));
        const gradients = errors.map((error) => rate * clamp(error));
        const hiddenGradients = hidden.map((value, index) => (1 - value ** 2) * this.state.outputWeights.reduce(
            (sum, row, output) => sum + row[inputs.length + index] * gradients[output], 0));
        this.state.outputWeights.forEach((row, output) => row.forEach((weight, index) => {
            row[index] = clamp(weight - gradients[output] * encoded[index], -WEIGHT_LIMIT, WEIGHT_LIMIT);
        }));
        this.state.inputWeights.forEach((row, unit) => row.forEach((weight, index) => {
            row[index] = clamp(weight - hiddenGradients[unit] * inputs[index], -WEIGHT_LIMIT, WEIGHT_LIMIT);
        }));
        this.recordSample(errors[errors.length - 1], duration, [action]);
        return true;
    }

    private fitCommandSequence(current: DrivingDynamicsObservation, commands: readonly DrivingDynamicsCommand[],
        following: DrivingDynamicsObservation, reward: number, elapsedSeconds: number): boolean {
        const motionSize = current.motion.length;
        const rewardLimit = DRIVING_REWARD.totalLimit;
        const frames: DynamicsTrainingFrame[] = [];
        let motion = current.motion, predictedReward = 0, inputEnergy = 1;
        for (const { action, durationSeconds } of commands) {
            for (let remaining = durationSeconds; remaining > 0;) {
                if (frames.length >= MAX_TRAINING_SPANS) return false;
                const seconds = Math.min(remaining, DRIVING_MPC_STEP_SECONDS);
                const scale = seconds / DRIVING_MPC_STEP_SECONDS;
                const prediction = this.predict({ motion, context: current.context }, action);
                const rawMotion = motion.map((feature, index) => feature + prediction.outputs[index] * scale);
                const rawReward = prediction.outputs[motionSize] * scale;
                frames.push({ prediction, scale, rawMotion, rawReward });
                motion = rawMotion.map((feature) => clamp(feature));
                predictedReward += clamp(rawReward, -rewardLimit, rewardLimit);
                inputEnergy = Math.max(inputEnergy, dot(prediction.encoded, prediction.encoded));
                remaining = remaining - seconds < 1e-9 ? 0 : remaining - seconds;
            }
        }
        const observedReward = clamp(reward, -rewardLimit, rewardLimit);
        const rewardError = clamp(predictedReward, -rewardLimit, rewardLimit) - observedReward;
        const rewardAdjoint = clamp(rewardError);
        let motionAdjoints = motion.map((feature, index) => clamp(feature - following.motion[index]));
        const inputUpdates = this.state.inputWeights.map((row) => row.map(() => 0));
        const outputUpdates = this.state.outputWeights.map((row) => row.map(() => 0));
        const totalScale = elapsedSeconds / DRIVING_MPC_STEP_SECONDS;
        const rate = 0.08 / (Math.max(1, totalScale ** 2) * inputEnergy);
        // The observed endpoint and aggregate reward are the only labels. Carry
        // their gradients backward through the intermediate predicted states.
        for (let frame = frames.length - 1; frame >= 0; frame--) {
            const { prediction, scale, rawMotion, rawReward } = frames[frame];
            const { inputs, hidden, encoded } = prediction;
            const motionDerivatives = motionAdjoints.map((adjoint, index) => Math.abs(rawMotion[index]) <= 1 ? adjoint : 0);
            const outputAdjoints = motionDerivatives.map((adjoint) => scale * adjoint);
            // Back off saturation when the measured reward calls for a smaller
            // prediction; do not propagate a gradient further into saturation.
            outputAdjoints.push(Math.abs(rawReward) <= rewardLimit || rawReward * rewardAdjoint > 0 ? scale * rewardAdjoint : 0);
            const featureAdjoints = encoded.map(() => 0);
            this.state.outputWeights.forEach((row, output) => row.forEach((weight, index) => {
                featureAdjoints[index] += outputAdjoints[output] * weight;
                outputUpdates[output][index] += rate * outputAdjoints[output] * encoded[index];
            }));
            this.state.inputWeights.forEach((row, unit) => {
                const activationAdjoint = (1 - hidden[unit] ** 2) * featureAdjoints[inputs.length + unit];
                row.forEach((weight, index) => {
                    featureAdjoints[index] += activationAdjoint * weight;
                    inputUpdates[unit][index] += rate * activationAdjoint * inputs[index];
                });
            });
            // The residual connection carries the observation itself forward.
            motionAdjoints = motionDerivatives.map((adjoint, index) => clamp(adjoint + featureAdjoints[index],
                -MAX_MOTION_ADJOINT, MAX_MOTION_ADJOINT));
        }
        this.state.outputWeights.forEach((row, output) => row.forEach((weight, index) => {
            row[index] = clamp(weight - outputUpdates[output][index], -WEIGHT_LIMIT, WEIGHT_LIMIT);
        }));
        this.state.inputWeights.forEach((row, unit) => row.forEach((weight, index) => {
            row[index] = clamp(weight - inputUpdates[unit][index], -WEIGHT_LIMIT, WEIGHT_LIMIT);
        }));
        this.recordSample(rewardError, totalScale, commands.map(({ action }) => action));
        return true;
    }

    private recordSample(rewardError: number, duration: number, actions: readonly DrivingAction[]) {
        const normalizedError = rewardError / Math.max(duration, 0.25);
        const decay = this.state.steps === 0 ? 0 : 0.98;
        this.state.rewardErrorSquared = decay * this.state.rewardErrorSquared + (1 - decay) * normalizedError ** 2;
        actions.forEach((action) => AXES.forEach((axis, index) => {
            this.state.minControl[index] = Math.min(this.state.minControl[index], action[axis]);
            this.state.maxControl[index] = Math.max(this.state.maxControl[index], action[axis]);
        }));
        this.state.steps++;
    }

    private forecast({ motion, context }: DrivingDynamicsObservation, action: DrivingAction, scale: number) {
        const { outputs } = this.predict({ motion, context }, action);
        return {
            motion: motion.map((feature, column) => clamp(feature + outputs[column] * scale)),
            rewardRate: outputs[motion.length],
        };
    }

    private previewAction(actions: readonly TimedDrivingAction[], knot: number, nextWeight: number): DrivingAction {
        const action = actions[knot].action, next = actions[knot + 1]?.action;
        if (!nextWeight || !next) return action;
        return { pedal: action.pedal + (next.pedal - action.pedal) * nextWeight,
            steering: action.steering + (next.steering - action.steering) * nextWeight, gear: action.gear };
    }

    private limitThrottle(action: DrivingAction, preferred: DrivingAction): DrivingAction {
        const pedal = Math.min(action.pedal, Math.max(0, preferred.pedal));
        return pedal === action.pedal ? action : { ...action, pedal };
    }

    private inControlBounds(action: DrivingAction) {
        return AXES.every((axis, index) => action[axis] >= this.state.minControl[index] && action[axis] <= this.state.maxControl[index]);
    }

    private scoreWindow(initial: DrivingDynamicsObservation, intervals: readonly PreviewInterval[], actions: readonly TimedDrivingAction[],
        nominal: readonly TimedDrivingAction[], throttleLimited: boolean, reference?: readonly number[]) {
        let motion = initial.motion, value = 0;
        const rewardRates: number[] = [];
        for (let i = 0; i < intervals.length; i++) {
            const { scale, knot, nextWeight, discount } = intervals[i];
            const preferred = this.previewAction(nominal, knot, nextWeight);
            const proposed = this.previewAction(actions, knot, nextWeight);
            const action = throttleLimited ? this.limitThrottle(proposed, preferred) : proposed;
            const forecast = this.forecast({ motion, context: initial.context }, action, scale);
            // Check rates so the guarantee also covers a shorter earlier window
            // ending partway through this same substep.
            if (reference && forecast.rewardRate + 1e-9 < reference[i]) return { value: -Infinity, rewardRates };
            rewardRates.push(forecast.rewardRate);
            const reward = clamp(forecast.rewardRate * scale, -DRIVING_REWARD.totalLimit, DRIVING_REWARD.totalLimit);
            const penalty = CONTROL_PENALTY * scale * ((action.pedal - preferred.pedal) ** 2 + (action.steering - preferred.steering) ** 2);
            motion = forecast.motion;
            value += discount * (reward - penalty);
        }
        return { value, rewardRates };
    }

    private previewWindow(nominal: readonly TimedDrivingAction[], durations: readonly number[], index: number,
        firstKnot: number, interpolate: boolean): PreviewInterval[] {
        const intervals: PreviewInterval[] = [];
        const { discount, discountIntervalSeconds } = this.config.learning;
        const gear = nominal[index].action.gear;
        let elapsed = 0;
        for (let knot = firstKnot; knot < nominal.length && (interpolate || nominal[knot].action.gear === gear); knot++) {
            // Scored training rolls the changed ramp through the final hold.
            // Evaluation applies only the first command before planning again.
            const duration = interpolate ? durations[knot] : Math.min(durations[knot], DRIVING_MPC_HORIZON_SECONDS - elapsed);
            for (let offset = 0; offset < duration - 1e-9 && (interpolate || intervals.length < MAX_EVALUATION_ROLLOUT_STEPS);) {
                const seconds = Math.min(duration - offset, DRIVING_MPC_STEP_SECONDS);
                // A linear ramp's mean command over a substep is its midpoint.
                const nextWeight = interpolate ? (offset + seconds / 2) / durations[knot] : 0;
                intervals.push({ scale: seconds / DRIVING_MPC_STEP_SECONDS, knot, nextWeight,
                    discount: discount ** (elapsed / discountIntervalSeconds) });
                offset += seconds;
                elapsed += seconds;
            }
            if (!interpolate && (elapsed >= DRIVING_MPC_HORIZON_SECONDS - 1e-9
                || intervals.length === MAX_EVALUATION_ROLLOUT_STEPS)) break;
        }
        return intervals;
    }

    private advanceSpan(state: DrivingDynamicsObservation, actions: readonly TimedDrivingAction[], knot: number,
        duration: number, interpolate: boolean, throttleReference?: readonly TimedDrivingAction[]) {
        let { motion } = state;
        for (let offset = 0; offset < duration - 1e-9;) {
            const seconds = Math.min(duration - offset, DRIVING_MPC_STEP_SECONDS);
            const nextWeight = interpolate ? (offset + seconds / 2) / duration : 0;
            const proposed = this.previewAction(actions, knot, nextWeight);
            const action = throttleReference ? this.limitThrottle(proposed, this.previewAction(throttleReference, knot, nextWeight)) : proposed;
            motion = this.forecast({ motion, context: state.context }, action, seconds / DRIVING_MPC_STEP_SECONDS).motion;
            offset += seconds;
        }
        return motion;
    }

    plan(input: DynamicsInput, actorPlan: readonly TimedDrivingAction[], limits: DrivingMpcLimits): DrivingAction[] | undefined {
        const candidates = this.planCandidates(input, actorPlan, limits);
        let next = candidates.next();
        while (!next.done) next = candidates.next();
        return next.value;
    }

    async planTrainingAsync(input: DynamicsInput, actorPlan: readonly TimedDrivingAction[], limits: Omit<DrivingMpcLimits, 'interpolate'>,
        active: () => boolean): Promise<DrivingAction[] | undefined> {
        if (!this.ready || !active()) return;
        // Live telemetry may continue updating this model while planning yields.
        const snapshot = new DrivingDynamicsModel(this.config, this.state);
        const candidates = snapshot.planCandidates(input, actorPlan, { ...limits, interpolate: true });
        let deadline = performance.now() + TRAINING_SLICE_MS;
        while (active()) {
            const next = candidates.next();
            if (next.done) return next.value;
            if (performance.now() < deadline) continue;
            await new Promise<void>((resolve) => setTimeout(resolve, 0));
            deadline = performance.now() + TRAINING_SLICE_MS;
        }
    }

    private *planCandidates(input: DynamicsInput, actorPlan: readonly TimedDrivingAction[], limits: DrivingMpcLimits):
        Generator<void, DrivingAction[] | undefined> {
        const planTimes = this.config.actions.planTimesSeconds;
        if (!this.ready || actorPlan.length > MAX_DRIVING_PLAN_STEPS || actorPlan[0]?.timeSeconds !== 0
            || !actorPlan.every(({ timeSeconds, action }, index) => Number.isFinite(timeSeconds)
                && timeSeconds <= planTimes[planTimes.length - 1] && (index === 0 || timeSeconds > actorPlan[index - 1].timeSeconds)
                && validAction(action))) return;
        const { currentGear, interpolate = false, throttleLimited = false } = limits;
        const initial = this.encode(input, currentGear);
        if (!initial) return;
        const origin = drivingPlanOrigin(this.config, input.features, currentGear);
        const durations = actorPlan.map(({ timeSeconds }, index) => actorPlan[index + 1]
            ? actorPlan[index + 1].timeSeconds - timeSeconds
            : DRIVING_MPC_STEP_SECONDS);
        const throttleReference = throttleLimited ? actorPlan : undefined;
        const minimumGain = Math.max(MIN_IMPROVEMENT, 0.15 * Math.sqrt(this.state.rewardErrorSquared));
        const refined = actorPlan.map(({ timeSeconds, action }) => ({ timeSeconds, action }));
        let previewDirection = initial.gear === undefined ? undefined : Math.sign(initial.gear);
        let motion = initial.motion;
        let previousStart = motion;
        for (let index = 0; index < actorPlan.length; index++) {
            const preferred = actorPlan[index].action;
            let action = preferred;
            const includesPrevious = interpolate && actorPlan[index - 1]?.action.gear === preferred.gear;
            if (preferred.gear !== previewDirection) {
                // Preserve the planned controls at direction changes. The
                // measured gearbox state then evolves through the learned forecast.
                previewDirection = preferred.gear;
            } else if (this.inControlBounds(preferred)) {
                const first = includesPrevious ? index - 1 : index;
                const intervals = this.previewWindow(actorPlan, durations, index, first, interpolate);
                const state = { motion: includesPrevious ? previousStart : motion, context: initial.context };
                // Discount the local forecast to the same origin as the complete plan.
                // A changed knot can trigger reversals beyond the learned preview.
                const { factor } = planCostTiming(this.config, actorPlan[first].timeSeconds);
                const score = (rates?: readonly number[]) => {
                    const { value, rewardRates } = this.scoreWindow(state, intervals, refined, actorPlan, throttleLimited, rates);
                    return { rewardRates, value: value === -Infinity ? value
                        : factor * value - drivingPlanCosts(refined, this.config, origin).total };
                };
                const reference = score();
                yield;
                let bestValue = reference.value;
                for (let axisIndex = 0; axisIndex < AXES.length; axisIndex++) {
                    const axis = AXES[axisIndex];
                    const min = this.state.minControl[axisIndex];
                    const throttleMax = axis === 'pedal' && throttleLimited ? Math.max(0, preferred.pedal) : 1;
                    const max = Math.min(throttleMax, this.state.maxControl[axisIndex]);
                    const previous = action;
                    for (const direction of [-1, 1]) {
                        const control = clamp(preferred[axis] + direction * CONTROL_OFFSET, min, max);
                        if (control === preferred[axis]) continue;
                        const candidate = { ...previous, [axis]: control };
                        refined[index].action = candidate;
                        const { value } = score(reference.rewardRates);
                        if (value > bestValue) {
                            action = candidate;
                            bestValue = value;
                        }
                        yield;
                    }
                }
                if (bestValue - reference.value <= factor * minimumGain) action = preferred;
            }
            refined[index].action = action;
            // Recalculate only the affected preceding span, then advance the
            // accepted prefix using the current ramp.
            if (includesPrevious && action !== preferred) {
                motion = this.advanceSpan({ motion: previousStart, context: initial.context }, refined,
                    index - 1, durations[index - 1], interpolate, throttleReference);
            }
            previousStart = motion;
            if (index + 1 < actorPlan.length) {
                motion = this.advanceSpan({ motion, context: initial.context }, refined, index, durations[index], interpolate,
                    throttleReference);
            }
            yield;
        }
        return refined.some(({ action }, index) => action !== actorPlan[index].action)
            ? refined.map(({ action }) => action) : undefined;
    }
}

interface PreviewInterval {
    scale: number;
    discount: number;
    knot: number;
    nextWeight: number;
}
