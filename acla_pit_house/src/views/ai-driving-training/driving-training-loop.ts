import { drivingControllerAction, DrivingObservation, DrivingReward, DrivingTelemetrySample, drivingReward,
    NEUTRAL, ObservationResult } from './driving-observation';
import { ControlChanges, DrivingControlChanges, NO_CONTROL_CHANGES } from './driving-control-changes';
import { DrivingPolicy, PlannedAction, PolicyDecision } from './driving-policy';
import { drivingPlanOrigin, drivingPlanScore, type DrivingPlanScore } from './driving-plan-costs';
import { ControlSource, DrivingControlSelector, ManualControls } from './driving-control';
import { ControlLease, DrivingControlOutput } from './driving-control-output';
import { DrivingMemory, DrivingPolicyInput } from './driving-memory';
import { DrivingModelTimer } from './driving-model-timing';
import { DRIVING_PLAN_REFRESH_SECONDS, drivingPlanControlsDiffer } from './driving-plan-agreement';
import { DRIVING_MPC_STEP_SECONDS } from './driving-mpc';
import type { ControllerAction } from './virtual-controller';
import type { DrivingImpact } from './driving-impact';
import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';
import { DrivingReverseRequests } from './driving-reverse-requests';

import { DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES, DRIVING_MIN_GEAR, drivingTargetGear, isDrivingGear } from './driving-model-config';

const PLAN_CONTROL_INTERVAL_MS = 20;
const AUTOMATIC_DIRECTIONS = { max: 1 };

export interface TrainingState {
    mode: 'idle' | 'manual' | 'evaluation' | 'exploration';
    status: string;
    action: ControllerAction;
    plan: PlannedAction[] | null;
    planScore?: DrivingPlanScore;
    backgroundError?: string;
    source: ControlSource | null;
    steps: number;
    episodeReward: number;
    reward: DrivingReward | null;
}
export const initialTrainingState: TrainingState = {
    mode: 'idle', status: 'Connect vJoy, then choose human driving or prepare the AI inputs.', action: NEUTRAL,
    source: null, steps: 0, episodeReward: 0, reward: null, plan: null,
};

interface LiveSample {
    observation: DrivingObservation;
    input: DrivingPolicyInput;
}

interface ExecutedPlan {
    steps: PolicyDecision['plan'];
    score?: DrivingPlanScore;
    mpcPlan?: boolean;
    explorationGearAt?: PolicyDecision['explorationGearAt'];
    reverseIntervalSeconds?: number;
    /** When the first forecast action is due on the paired observation's clock. */
    forecastAt: number;
    /** First controller acknowledgement, or activation time while a human drives. */
    startedAt: number;
    lastStep?: number;
    /** Avoid replacing a sampled command early, even with a newer forecast. */
    holdUntil?: number;
}

export class DrivingTrainingLoop {
    state = { ...initialTrainingState };
    private get config() { return this.policy?.configuration ?? DEFAULT_DRIVING_CONFIG; }
    private previous?: LiveSample;
    private activePlan?: ExecutedPlan;
    private pendingPlan?: ExecutedPlan;
    private installingPlan = false;
    private planWrite?: Promise<boolean>;
    private boundary?: DrivingObservation;
    private selector = new DrivingControlSelector();
    private controlChangedAt = -Infinity;
    private inputsValidAfter = -Infinity;
    private lastFrame = -Infinity;
    private lastInferenceFrame = -Infinity;
    private generation = 0;
    private controlBusy = false;
    private physicalBusy = false;
    private modelBusy = false;
    private modelRevision = 0;
    private placingCar = false;
    private starting = false;
    private timer?: ReturnType<typeof setInterval>;
    private shiftReleaseAt = 0;
    private lease?: ControlLease;
    private policy?: DrivingPolicy;
    private memory = new DrivingMemory();
    private profilingEnabled = false;
    private modelTiming?: DrivingModelTimer;
    private measuredSpeedKmh = 0;
    private measuredGear?: Pick<DrivingTelemetrySample, 'gear' | 'gearAvailable' | 'measuredAt'>;
    private uncommandedNeutralAt?: number;
    private lastShift?: { gear: number; appliedAt: number };
    private gearShiftReadyAt = 0;
    private blockedMotion = new DrivingBlockedMotionMonitor();
    private reverseRequests = new DrivingReverseRequests();
    private forwardBlockHandled = false;
    private controlChanges = new DrivingControlChanges();
    private lastCommand?: { at: number; controls: ControllerAction };
    private pendingChanges: (ControlChanges & { at: number })[] = [];

    constructor(private output: DrivingControlOutput, private read: () => ObservationResult,
        private publish: (state: TrainingState) => void, private now = Date.now,
        private readManual?: (owner: ControlSource) => Promise<ManualControls | null>,
        private readImpact?: (previous: DrivingObservation, current: DrivingObservation) => DrivingImpact | undefined) {}

    setProfilingEnabled(enabled: boolean) {
        this.profilingEnabled = enabled;
        if (!enabled) {
            this.modelTiming?.finish(false);
            this.modelTiming = undefined;
        }
    }

    getModelTimingSnapshot() { return this.modelTiming?.snapshot(); }

    getObservationHistoryLength(observation: DrivingObservation) {
        if (!this.previous) return;
        const { observation: accepted, input } = this.previous;
        if (accepted.capturedAt === observation.capturedAt && accepted.measuredAt === observation.measuredAt
            && accepted.session === observation.session && accepted.centerlineKey === observation.centerlineKey && accepted.vision === observation.vision) {
            return input.history.length;
        }
    }

    private positionJumped(previous: number | null, current: number | null) {
        if (previous === null || current === null) return false;
        const progress = Math.abs(current - previous);
        return Math.min(progress, 1 - progress) > this.config.runtime.maxPositionJump;
    }

    /** The telemetry subscription runs independently of controller and GPU work. */
    recordTelemetry(sample: DrivingTelemetrySample) {
        if (this.placingCar || this.state.source !== 'ai' || sample.session !== this.boundary?.session
            || sample.measuredAt <= this.controlChangedAt) return;
        this.blockedMotion.observe(sample);
        this.reverseRequests.observe(sample);
        if (this.forwardBlockHandled && !this.blockedMotion.isForwardBlocked(this.now())) this.forwardBlockHandled = false;
    }

    setControlSource(source: ControlSource) {
        if (!this.state.source) return;
        if (source === 'ai') {
            if (!this.policy) throw new Error('Run a trained model before handing control to AI.');
            const input = this.read();
            const error = this.observationError(input) ?? this.state.backgroundError;
            if (error) throw new Error(error);
        }
        this.changeSource(source);
    }

    async start(policy: DrivingPolicy, mode: false | 'random' = false) {
        // Reject obsolete callers before touching the GPU or taking control.
        if (mode !== false && mode !== 'random') throw new Error('Training is available only for recorded sessions.');
        if (this.starting || (this.state.mode !== 'idle' && this.state.mode !== 'manual')) throw new Error('Stop the current session before starting another.');
        this.starting = true;
        const generation = this.generation;
        try {
            await policy.initializeGpu();
            if (generation !== this.generation) return;
            let input = this.read();
            // Allow the first complete camera/telemetry pair to arrive after GPU startup.
            const deadline = performance.now() + 5000;
            while (!input.observation && input.waitingForFreshInputs && performance.now() < deadline) {
                await new Promise<void>((resolve) => setTimeout(resolve, 50));
                if (generation !== this.generation) return;
                input = this.read();
            }
            if (!input.observation) throw new Error(input.error);
            if (!policy.matches(input.observation)) throw new Error('Live input layout or encoding differs from the model configuration.');
            this.begin(policy, input.observation, mode);
        } finally { this.starting = false; }
    }

    startManual() { this.begin(); }

    get drivingAC() {
        return this.boundary?.context.game === 'ac' && this.aiOutputEnabled && !!this.lastCommand && !!this.state.plan;
    }

    /** Revoke outstanding GPU work and vJoy writes before CSP moves the car. */
    async suspendForPlacement() {
        if (this.state.source !== 'ai' || this.boundary?.context.game !== 'ac') return false;
        this.placingCar = true;
        this.generation++;
        this.modelTiming?.finish(false);
        this.discardPrevious();
        this.memory.reset();
        const lease = this.lease = this.output.acquire('ai');
        if (!await lease.apply(NEUTRAL) || lease !== this.lease) return false;
        this.state = { ...this.state, action: NEUTRAL, reward: null, episodeReward: 0, status: 'Waiting for CSP to reposition the car.' };
        this.publish(this.state);
        return true;
    }

    resumeAfterPlacement() {
        if (!this.placingCar) return;
        this.placingCar = false;
        // Also reject cached camera frames and telemetry from before placement.
        this.inputsValidAfter = this.controlChangedAt = this.now();
    }

    private begin(policy?: DrivingPolicy, boundary?: DrivingObservation, mode: false | 'random' = false) {
        const humanDriving = this.state.mode === 'manual';
        if ((!humanDriving && (this.state.mode !== 'idle' || this.controlBusy || this.physicalBusy || this.modelBusy))
            || (humanDriving && !policy)) {
            throw new Error('Stop the current session before starting another.');
        }
        clearInterval(this.timer);
        this.discardPrevious();
        this.policy = policy;
        policy?.resetExploration();
        this.memory = new DrivingMemory(this.config);
        this.modelTiming = undefined;
        this.boundary = boundary;
        if (!humanDriving) this.selector = new DrivingControlSelector();
        this.selector.source = !policy || humanDriving ? 'manual' : 'ai';
        this.lease = this.output.acquire(this.selector.source);
        this.controlChangedAt = -Infinity;
        this.inputsValidAfter = -Infinity;
        this.lastFrame = -Infinity;
        this.shiftReleaseAt = 0;
        this.generation++;
        this.state = { ...initialTrainingState, mode: !policy ? 'manual' : mode === 'random' ? 'exploration' : 'evaluation',
            source: this.selector.source, steps: policy?.steps ?? this.state.steps };
        this.state.status = this.driverStatus();
        this.publish(this.state);
        const interval = this.readManual ? this.config.runtime.manualControlIntervalMs : this.config.runtime.controlIntervalMs;
        // Sample the plan between its 100 ms knots, including while GPU work is pending.
        this.timer = setInterval(() => { void this.tick(policy); }, policy ? Math.min(interval, PLAN_CONTROL_INTERVAL_MS) : interval);
        void this.tick(policy);
    }

    async stop(status = 'Stopped. Controller released.'): Promise<void> {
        this.placingCar = false;
        this.generation++;
        this.modelRevision++;
        clearInterval(this.timer);
        this.modelTiming?.finish(false);
        this.discardPrevious();
        this.lease = undefined;
        this.memory.reset();
        this.state = { ...this.state, mode: 'idle', status, action: NEUTRAL, source: null };
        this.policy = undefined;
        this.publish(this.state);
        const generation = this.generation;
        try { await this.output.release(); }
        catch (error) {
            if (generation !== this.generation) return;
            this.state = { ...this.state, status: `${status} ${error instanceof Error ? error.message : 'Controller disconnected.'}` };
            this.publish(this.state);
        }
    }

    private driverStatus() {
        if (this.state.source === 'ai' && this.state.mode === 'exploration') return 'AI control • random exploration • learning off';
        return this.state.source === 'manual' ? 'Human control • learning off' : 'AI control • fixed policy';
    }

    private discardPrevious() {
        this.policy?.resetExploration();
        this.discardPlans();
        this.previous = undefined;
        this.lastInferenceFrame = -Infinity;
        this.measuredGear = undefined;
    }

    private discardPlans() {
        this.resetControlTracking();
        this.activePlan = undefined;
        this.pendingPlan = undefined;
        this.state = { ...this.state, plan: null, planScore: undefined, backgroundError: undefined };
    }

    private resetControlTracking() {
        if (this.activePlan) this.activePlan.holdUntil = undefined;
        this.blockedMotion.reset();
        this.reverseRequests = new DrivingReverseRequests();
        this.forwardBlockHandled = false;
        this.uncommandedNeutralAt = undefined;
        this.lastShift = undefined;
        this.gearShiftReadyAt = 0;
        this.controlChanges = new DrivingControlChanges();
        this.pendingChanges = [];
        this.lastCommand = undefined;
    }

    private get aiOutputEnabled() {
        return this.state.source === 'ai' && this.controlChangedAt !== Infinity;
    }

    private changeSource(source: ControlSource, firstAction?: ControllerAction) {
        if (source === this.state.source) return;
        this.resumeAfterPlacement();
        const lease = this.output.acquire(source);
        const firstWrite = firstAction && lease.apply(firstAction);
        this.selector.source = source;
        // Keep the live forecast and frame history across changes of driver.
        if (this.activePlan?.reverseIntervalSeconds !== undefined) {
            // Only the AI's blocked-car recovery is specific to the outgoing driver.
            this.discardPlans();
            this.lastInferenceFrame = -Infinity;
        } else this.resetControlTracking();
        this.shiftReleaseAt = 0;
        this.lease = lease;
        this.controlChangedAt = this.now();
        if (source === 'ai') {
            // Keep planning while queued manual writes drain. Sample the due step
            // only after neutral is acknowledged, even between camera frames.
            this.controlChangedAt = Infinity;
            void lease.apply(NEUTRAL).then((applied) => {
                if (!applied || lease !== this.lease) return;
                this.controlChangedAt = this.now();
                if (!this.controlBusy) void this.tick(this.policy);
            }).catch((error) => {
                if (lease === this.lease) return this.stop(error instanceof Error ? error.message : 'Controller failed.');
            });
        }
        this.state = { ...this.state, source, action: NEUTRAL, reward: null };
        this.state.status = this.driverStatus();
        this.publish(this.state);
        return firstWrite;
    }

    private observationError(input: ObservationResult): string | undefined {
        if (input.telemetry && input.telemetry.session !== this.boundary?.session) {
            return 'Live session changed. Stop and restart to use the same model in the current session.';
        }
        if (!input.observation) return input.error || 'Waiting for live inputs.';
        if (!this.policy?.matches(input.observation)) return 'Observation configuration changed. Waiting for matching model inputs.';
        if (!input.observation.features.every(Number.isFinite)) return 'Invalid policy observation.';
        if (input.observation.session !== this.boundary?.session) return 'Live session changed. Stop and restart to use the same model in the current session.';
        if ((['game', 'car', 'map'] as const).some((key) => input.observation!.context[key] !== this.boundary?.context[key])) {
            return 'Game, car or map changed during this episode. Stop and restart to continue with the same model.';
        }
        if (input.observation.centerlineKey !== this.boundary?.centerlineKey) return 'Live Map centerline changed. Waiting for the original centerline.';
        if (this.previous) {
            const elapsedSeconds = (input.observation.measuredAt - this.previous.observation.measuredAt) / 1000;
            if (elapsedSeconds > 0 && elapsedSeconds <= this.config.runtime.maxTransitionSeconds
                && this.positionJumped(this.previous.observation.normalizedPosition, input.observation.normalizedPosition)) {
                return 'Lap position jumped. Waiting for fresh telemetry.';
            }
        }
    }

    private async releasePaddles(lease: ControlLease) {
        const action = { ...this.state.action, shiftUp: false, shiftDown: false };
        if (!await lease.apply(action) || lease !== this.lease) return false;
        // Give the simulator time to see the released buttons before another press.
        if (this.state.source === 'ai') this.gearShiftReadyAt = this.now() + PLAN_CONTROL_INTERVAL_MS;
        this.state = { ...this.state, action };
        this.publish(this.state);
        return true;
    }

    private async pollPhysical(policy: DrivingPolicy | undefined, readInputError: () => string | undefined) {
        let lease = this.lease;
        if (this.physicalBusy || !lease) return false;
        this.physicalBusy = true;
        const generation = this.generation;
        try {
            const manual = this.readManual ? await this.readManual(this.selector.source) : null;
            if (generation !== this.generation || lease !== this.lease) return false;
            const selected = this.selector.select(manual, () => Boolean(policy && !readInputError() && !this.state.backgroundError));
            const firstWrite = this.changeSource(selected.source, selected.action);
            lease = this.lease;
            if (!lease || !selected.action) return Boolean(lease);

            const newShift = selected.action.shiftUp || selected.action.shiftDown;
            let action = selected.action;
            if (!firstWrite) {
                // A fresh pull interrupts the old pulse so rapid pulls remain distinct presses.
                if (newShift && (this.state.action.shiftUp || this.state.action.shiftDown)
                    && !await this.releasePaddles(lease)) return false;
                action = { ...action,
                    shiftUp: Boolean(this.state.action.shiftUp || action.shiftUp),
                    shiftDown: Boolean(this.state.action.shiftDown || action.shiftDown) };
            }
            if (!await (firstWrite ?? lease.apply(action)) || generation !== this.generation || lease !== this.lease) return false;
            if (newShift) this.shiftReleaseAt = this.now() + this.config.actions.shiftPulseMs;
            const inputError = readInputError() ?? this.state.backgroundError;
            const status = this.driverStatus();
            this.state = { ...this.state, action, status: inputError ? `${status} • ${inputError}` : status };
            this.publish(this.state);
            return true;
        } catch (error) {
            if (generation === this.generation && lease === this.lease) await this.stop(error instanceof Error ? error.message : 'Controller failed.');
            return false;
        } finally { this.physicalBusy = false; }
    }

    private async tick(policy?: DrivingPolicy) {
        if (!this.lease) return;
        let sampled: { input: ObservationResult; error?: string } | undefined;
        const readInputs = () => {
            if (!sampled) {
                const input = policy ? this.read() : { error: 'AI not started.' };
                sampled = { input, error: policy ? this.observationError(input) : undefined };
            }
            return sampled;
        };
        if (this.controlBusy) {
            // AI writes may be waiting on vJoy. Keep sampling for takeover so the
            // human command can revoke the AI lease and be queued immediately.
            if (this.readManual && this.state.source === 'ai') await this.pollPhysical(policy, () => readInputs().error);
            return;
        }
        this.controlBusy = true;
        const generation = this.generation;
        let lease = this.lease;
        try {
            // Keep the shift pulse on the output clock even if the next physical read stalls.
            if (!this.placingCar && !this.installingPlan && (this.state.action.shiftUp || this.state.action.shiftDown)
                && this.now() >= this.shiftReleaseAt) {
                this.planWrite = this.releasePaddles(lease);
                if (!await this.planWrite) return;
            }
            if ((this.readManual || this.state.source === 'manual') && !await this.pollPhysical(policy, () => readInputs().error)) return;
            lease = this.lease;
            if (generation !== this.generation || !lease || !policy || this.installingPlan || this.placingCar) return;
            const { input, error: inputError } = readInputs();
            if (inputError || !input.observation) {
                // Keep polling with the same policy, but discard the interrupted transition.
                this.modelRevision++;
                this.modelTiming?.finish(false);
                this.discardPrevious();
                this.memory.reset();
                if (!this.aiOutputEnabled) {
                    this.inputsValidAfter = this.now();
                    this.publish(this.state);
                    return;
                }
                if (!await lease.apply(NEUTRAL) || generation !== this.generation || lease !== this.lease) return;
                this.controlChangedAt = this.now();
                this.inputsValidAfter = this.controlChangedAt;
                this.shiftReleaseAt = 0;
                this.state = { ...this.state, action: NEUTRAL, reward: null,
                    status: `AI control • waiting for valid inputs; retrying: ${inputError ?? input.error}` };
                this.publish(this.state);
                return;
            }
            const observation = { ...input.observation };
            const telemetry = input.telemetry;
            const gearReading = telemetry && telemetry.measuredAt >= observation.measuredAt ? telemetry : observation;
            if (this.aiOutputEnabled) {
                this.reverseRequests.observe(observation);
                if (gearReading !== observation) this.reverseRequests.observe(gearReading);
            }
            if (gearReading.measuredAt > this.inputsValidAfter && (!this.measuredGear || gearReading.measuredAt >= this.measuredGear.measuredAt)) {
                this.measuredSpeedKmh = gearReading.speed;
                if (gearReading.gear !== 0 || gearReading.gearAvailable === false) {
                    this.uncommandedNeutralAt = undefined;
                } else if (this.measuredGear && this.measuredGear.gearAvailable !== false && this.measuredGear.gear > 0) {
                    const shift = this.lastShift;
                    const selectedNeutral = shift?.gear === 1 && gearReading.measuredAt > shift.appliedAt
                        && gearReading.measuredAt - shift.appliedAt < this.shiftRetryDelay();
                    // The automatic gearbox may report neutral briefly between forward gears.
                    if (!selectedNeutral) this.uncommandedNeutralAt = gearReading.measuredAt;
                }
                this.measuredGear = gearReading;
            }
            const previous = this.previous;
            const fresh = observation.capturedAt > this.lastFrame && observation.capturedAt > this.inputsValidAfter
                && observation.measuredAt > this.inputsValidAfter
                && (!previous || (observation.capturedAt > previous.observation.measuredAt
                    && observation.measuredAt > previous.observation.measuredAt));
            // Score fresh observations and keep history current during pending inference.
            if (fresh) this.collectObservation(policy, observation, input.historicalObservations);
            if (this.previous && this.previous.input.history.length < DRIVING_HISTORY_FRAMES) {
                if (!this.aiOutputEnabled) {
                    this.publish(this.state);
                    return;
                }
                if (!await lease.apply(NEUTRAL) || generation !== this.generation || lease !== this.lease) return;
                this.state = { ...this.state, action: NEUTRAL,
                    status: 'AI control • waiting for three consecutive previous frames' };
                this.publish(this.state);
                return;
            }
            // Advance the current plan on the control clock, including during GPU work.
            if (this.activePlan) {
                if (this.pendingPlan && this.swapDue(this.activePlan, this.now())) {
                    this.activePlan = this.pendingPlan;
                    this.pendingPlan = undefined;
                }
                const previewChanged = !this.aiOutputEnabled && this.activePlan.lastStep === undefined;
                this.planWrite = this.applyPlan(this.activePlan, lease);
                if (!await this.planWrite) return;
                if (previewChanged) this.publish(this.state);
            }
            if (this.modelBusy) return;
            const sample = this.previous;
            if (!sample || !this.planRefreshDue(sample, observation)) {
                if (!this.aiOutputEnabled || (!this.activePlan && !await lease.apply(this.state.action))) return;
                if (generation === this.generation) this.publish(this.state);
                return;
            }
            void this.runInference(policy, sample);
        } catch (error) {
            if (generation === this.generation && lease === this.lease) await this.stop(error instanceof Error ? error.message : 'Controller failed.');
        } finally { this.controlBusy = false; this.planWrite = undefined; }
    }

    private get timedSwaps() {
        return this.config.runtime.inferencePlanSwapIntervalSeconds > 0;
    }

    private swapDue(plan: ExecutedPlan, now: number) {
        if (!this.timedSwaps) return plan.holdUntil === undefined || now >= plan.holdUntil;
        return now - plan.startedAt >= this.config.runtime.inferencePlanSwapIntervalSeconds * 1000;
    }

    private planRefreshDue(sample: LiveSample, observation: DrivingObservation) {
        const plan = this.activePlan;
        const unused = sample.observation.capturedAt > this.lastInferenceFrame;
        if (this.state.mode === 'exploration' && plan) {
            // A blocked car can start or finish its reverse interval between camera frames.
            const validFrame = sample.observation.capturedAt === observation.capturedAt;
            if (plan.reverseIntervalSeconds !== undefined) {
                return (unused || validFrame) && this.now() - plan.startedAt >= plan.reverseIntervalSeconds * 1000;
            }
            return unused || (validFrame && this.shouldExploreReverse(this.now()));
        }
        if (!unused) return false;
        if (!plan?.mpcPlan || this.timedSwaps) return true;
        const firstStepSeconds = Math.min(plan.steps[1]?.timeSeconds ?? Infinity, DRIVING_MPC_STEP_SECONDS);
        return sample.observation.measuredAt - plan.startedAt >= firstStepSeconds * 1000;
    }

    private shouldExploreReverse(now: number) {
        if (this.state.mode !== 'exploration' || !this.config.learning.reverseExplorationEnabled
            || this.forwardBlockHandled || !this.blockedMotion.isForwardBlocked(now)) return false;
        const reading = this.availableGear();
        return reading !== undefined && reading.gear > 0 && now - reading.measuredAt <= this.config.runtime.telemetryMaxAgeMs;
    }

    private throttleExplorationLimited() {
        return this.state.mode === 'exploration' && this.measuredSpeedKmh >= this.config.learning.throttleExplorationSpeedLimitKmh;
    }

    private availableGear(reading = this.measuredGear) {
        if (reading && reading.gearAvailable !== false && isDrivingGear(reading.gear)) return reading;
    }

    private shiftRetryDelay() { return Math.max(250, 2 * this.config.actions.shiftPulseMs); }

    private gearForNextPulse(target: number) {
        const now = this.now();
        const reading = this.availableGear();
        if (!reading || drivingTargetGear(reading.gear) === target
            || this.state.action.shiftUp || this.state.action.shiftDown || now < this.gearShiftReadyAt) return;
        const retryDelay = this.shiftRetryDelay();
        if (this.uncommandedNeutralAt !== undefined && now - this.uncommandedNeutralAt < retryDelay) return;
        const last = this.lastShift;
        if (last) {
            if (reading.measuredAt <= last.appliedAt || (reading.gear === last.gear && now - last.appliedAt < retryDelay)) return;
        }
        return reading.gear;
    }

    private advancePlan(plan: ExecutedPlan, step: number, at: number) {
        if (plan.lastStep === undefined) {
            plan.startedAt = at;
            this.state = { ...this.state, planScore: plan.score,
                plan: plan.steps.map(({ timeSeconds, action, speedKmh, localVelocity }) => ({
                    timeSeconds, action: { ...action }, speedKmh, localVelocity: [...localVelocity],
                })) };
        }
        if (this.state.mode === 'exploration' && this.aiOutputEnabled && plan.reverseIntervalSeconds === undefined
            && (plan.lastStep !== step || plan.holdUntil === undefined)) {
            // Hold each independent sample for a full interval from acknowledgement.
            // A late prediction still starts at the step due on the capture clock.
            const next = plan.steps[step + 1];
            const seconds = next ? next.timeSeconds - plan.steps[step].timeSeconds
                : plan.steps[1]?.timeSeconds ?? this.config.runtime.controlIntervalMs / 1000;
            // Round to the controller clock so e.g. 4.2 - 4.1 never costs an extra tick.
            plan.holdUntil = at + Math.round(seconds * 1000);
        }
        plan.lastStep = step;
    }

    private async applyPlan(plan: ExecutedPlan, lease: ControlLease) {
        const now = this.now();
        const elapsed = Math.max(0, (now - plan.forecastAt) / 1000);
        const receding = this.state.mode === 'evaluation' && plan.mpcPlan;
        // Untimed MPC holds a command only while AI continuously owns the output.
        const holdingSample = plan.holdUntil !== undefined && now < plan.holdUntil;
        const heldStep = holdingSample || (receding && !this.timedSwaps && this.lastCommand) ? plan.lastStep : undefined;
        let step = heldStep ?? 0;
        if (heldStep === undefined) {
            while (step + 1 < plan.steps.length && plan.steps[step + 1].timeSeconds <= elapsed) step++;
        }
        if (!this.aiOutputEnabled) {
            this.advancePlan(plan, step, now);
            return true;
        }
        const selected = plan.steps[step];
        const next = receding || this.state.mode === 'exploration' ? undefined : plan.steps[step + 1];
        const nextWeight = next ? (elapsed - selected.timeSeconds) / (next.timeSeconds - selected.timeSeconds) : 0;
        const gear = plan.explorationGearAt?.(elapsed) ?? selected.action.gear;
        const action = {
            pedal: next ? selected.action.pedal + (next.action.pedal - selected.action.pedal) * nextWeight : selected.action.pedal,
            steering: next ? selected.action.steering + (next.action.steering - selected.action.steering) * nextWeight : selected.action.steering,
            gear,
        };
        if (action.pedal > 0 && this.throttleExplorationLimited()) {
            // Cap the extra throttle from sampling, preserving the policy's own command.
            const preferred = Math.tanh(selected.means[0]);
            const nextPreferred = next ? Math.tanh(next.means[0]) : preferred;
            action.pedal = Math.min(action.pedal, Math.max(0, preferred + (nextPreferred - preferred) * nextWeight));
        }
        const fromGear = this.gearForNextPulse(gear);
        const controls = { ...drivingControllerAction(action),
            shiftUp: Boolean(this.state.action.shiftUp || (fromGear !== undefined && gear > fromGear)),
            shiftDown: Boolean(this.state.action.shiftDown || (fromGear !== undefined && gear < fromGear)) };
        if (!await lease.apply(controls) || lease !== this.lease || plan !== this.activePlan) return false;
        const appliedAt = this.now();
        this.reverseRequests.acknowledge(appliedAt, gear);
        if (this.lastCommand) {
            const changes = this.controlChanges.record(this.lastCommand.controls, controls, appliedAt - this.lastCommand.at);
            if (changes.steering || changes.pedal) this.pendingChanges.push({ at: appliedAt, ...changes });
        }
        this.lastCommand = { at: appliedAt, controls };
        this.advancePlan(plan, step, appliedAt);
        if (fromGear !== undefined) {
            this.lastShift = { gear: fromGear, appliedAt };
            this.shiftReleaseAt = appliedAt + this.config.actions.shiftPulseMs;
        }
        this.state = { ...this.state, action: controls };
        this.publish(this.state);
        return true;
    }

    private async refreshPlan(policy: DrivingPolicy, sample: LiveSample,
        active: () => boolean, timing?: DrivingModelTimer) {
        this.lastInferenceFrame = sample.observation.capturedAt;
        timing?.start('inference');
        const exploring = this.state.mode === 'exploration';
        const decision = await policy.decideAsync(sample.input, exploring ? 'random' : false, AUTOMATIC_DIRECTIONS,
            { throttleLimited: this.throttleExplorationLimited(), currentGear: this.availableGear(sample.observation)?.gear });
        // The plan is already on the CPU. Live driving never needs a backward pass.
        policy.releaseDecision(decision);
        if (!active()) return false;
        this.installingPlan = true;
        if (this.aiOutputEnabled) timing?.start('control');
        else timing?.end();
        try {
            // Finish an acknowledged plan step before checking its remaining tail.
            await this.planWrite;
            if (!active() || !this.lease) return false;
            const now = this.now();
            // The capture clock includes Track Vision and policy latency. applyPlan
            // selects the due controls, holding the final step beyond the horizon.
            const forecastAt = sample.observation.capturedAt + (decision.forecastLeadMs ?? 0);
            const plan: ExecutedPlan = { steps: decision.plan, score: decision.planScore, mpcPlan: decision.mpcPlan, forecastAt, startedAt: now };
            const outgoing = this.activePlan;
            if (outgoing?.reverseIntervalSeconds === undefined && this.shouldExploreReverse(now)) {
                const { reverseExplorationDurationSeconds, reverseSteeringExploration } = this.config.learning;
                const steering = (2 * Math.random() - 1) * reverseSteeringExploration;
                plan.steps = decision.plan.map((step) => ({ ...step, action: { pedal: 0.35, steering, gear: DRIVING_MIN_GEAR } }));
                // The recovery override no longer matches the proposal the critic saw.
                plan.score = drivingPlanScore(plan.steps, this.config,
                    drivingPlanOrigin(this.config, sample.input.features, this.availableGear()?.gear));
                plan.reverseIntervalSeconds = reverseExplorationDurationSeconds;
                this.forwardBlockHandled = true;
            } else if (exploring) {
                plan.explorationGearAt = decision.explorationGearAt;
            }

            // Blocked-car recovery starts immediately and ends on its own reverse timer.
            const tolerance = this.config.runtime.inferencePlanTolerance;
            if ((this.timedSwaps || exploring) && outgoing && outgoing.reverseIntervalSeconds === undefined
                && plan.reverseIntervalSeconds === undefined) {
                // Only the newest completed forecast matters. A late result can take over immediately.
                if (!this.swapDue(outgoing, now)) {
                    this.pendingPlan = plan;
                    return true;
                }
            } else if (!exploring && outgoing && tolerance > 0 && !outgoing.mpcPlan && !decision.mpcPlan) {
                const elapsed = (now - forecastAt) / 1000;
                const outgoingElapsed = (now - outgoing.forecastAt) / 1000;
                if (now - outgoing.startedAt < DRIVING_PLAN_REFRESH_SECONDS * 1000 && !drivingPlanControlsDiffer(
                    outgoing.steps, outgoingElapsed, decision.plan, tolerance,
                    outgoing.lastStep, elapsed)) {
                    return true;
                }
            }
            this.pendingPlan = undefined;
            this.activePlan = plan;
            return await this.applyPlan(plan, this.lease) && active();
        } finally { this.installingPlan = false; }
    }

    /** Controller polling continues while the next plan is computed. */
    private async runInference(policy: DrivingPolicy, sample: LiveSample) {
        this.modelBusy = true;
        const generation = this.generation, revision = this.modelRevision;
        const active = () => generation === this.generation && revision === this.modelRevision;
        const timing = this.profilingEnabled && this.state.source
            ? new DrivingModelTimer(sample.observation.capturedAt, this.state.source, this.state.mode === 'exploration') : undefined;
        this.modelTiming = timing;
        try {
            if (timing) timing.historyLength = sample.input.history.length;
            if (!await this.refreshPlan(policy, sample, active, timing) || !active()) return;
            timing?.end();
            this.state = { ...this.state, status: this.driverStatus(), backgroundError: undefined };
            this.publish(this.state);
            if (active()) timing?.finish(true);
        } catch (error) {
            if (!active()) return;
            const message = error instanceof Error ? error.message : 'Inference failed.';
            if (this.state.source === 'manual') {
                this.discardPlans();
                this.state = { ...this.state, backgroundError: message, status: `${this.driverStatus()} • ${message}` };
                this.publish(this.state);
            } else await this.stop(message);
        } finally { timing?.finish(false); this.modelBusy = false; }
    }

    private collectObservation(policy: DrivingPolicy, observation: DrivingObservation,
        history?: ObservationResult['historicalObservations']) {
        const previous = this.previous;
        const preceding = history?.map((frame, index) => {
            const next = index + 1 === history.length ? observation : history[index + 1];
            return frame && next && frame.capturedAt > this.inputsValidAfter && frame.measuredAt > this.inputsValidAfter
                && !this.positionJumped(frame.normalizedPosition, next.normalizedPosition) ? frame : null;
        });
        const input = this.memory.encode(observation, preceding, { historyByFrame: true });
        this.previous = { observation, input };
        this.lastFrame = observation.capturedAt;
        if (!previous) return;
        const elapsed = observation.measuredAt - previous.observation.measuredAt;
        if (previous.input.history.length === DRIVING_HISTORY_FRAMES && input.history.length < DRIVING_HISTORY_FRAMES) {
            this.modelRevision++;
            this.modelTiming?.finish(false);
            this.discardPlans();
            policy.resetExploration();
            this.state = { ...this.state, reward: null };
            return;
        }
        if (previous.input.history.length < DRIVING_HISTORY_FRAMES || !this.aiOutputEnabled
            || previous.observation.capturedAt <= this.controlChangedAt || previous.observation.measuredAt <= this.controlChangedAt) return;
        // A long unobserved interval cannot supply a reliable reward.
        const maxTransitionMs = this.config.runtime.maxTransitionSeconds * 1000;
        if (elapsed > maxTransitionMs || observation.capturedAt - previous.observation.capturedAt > maxTransitionMs) {
            this.controlChanges = new DrivingControlChanges();
            this.pendingChanges = this.pendingChanges.filter(({ at }) => at >= observation.measuredAt);
            this.state = { ...this.state, reward: null };
            return;
        }
        // An acknowledged change belongs to the first telemetry interval that spans it.
        const controlChanges = { ...NO_CONTROL_CHANGES };
        this.pendingChanges = this.pendingChanges.filter(({ at, steering, pedal }) => {
            if (at >= observation.measuredAt) return true;
            if (at >= previous.observation.measuredAt) {
                controlChanges.steering += steering;
                controlChanges.pedal += pedal;
            }
            return false;
        });
        const reward = drivingReward(previous.observation, observation, this.config,
            this.readImpact?.(previous.observation, observation), controlChanges,
            this.blockedMotion.penaltyBetween(previous.observation.measuredAt, observation.measuredAt),
            this.reverseRequests.consumeCost(previous.observation.measuredAt, observation.measuredAt));
        this.state = { ...this.state, reward, episodeReward: this.state.episodeReward + reward.total };
        this.publish(this.state);
    }
}
