import { DrivingAction, drivingControllerAction, DrivingObservation, DrivingReward, DrivingTelemetrySample, drivingReward,
    NEUTRAL, ObservationResult } from './driving-observation';
import { ControlChanges, DrivingControlChanges } from './driving-control-changes';
import { DrivingPolicy, PlannedAction, PlanStepCredit, PolicyDecision, type DrivingPlanStateTarget,
    type DrivingTrainingTarget } from './driving-policy';
import { ControlSource, DrivingControlSelector, ManualControls } from './driving-control';
import { ControlLease, DrivingControlOutput } from './driving-control-output';
import { DrivingMemory, DrivingPolicyInput } from './driving-memory';
import { DrivingConsequenceBatch, DrivingConsequenceBuffer } from './driving-consequence-buffer';
import { DrivingModelTimer } from './driving-model-timing';
import { DRIVING_PLAN_REFRESH_SECONDS, drivingPlanControlsDiffer } from './driving-plan-agreement';
import { DRIVING_MPC_STEP_SECONDS } from './driving-mpc';
import type { ControllerAction } from './virtual-controller';
import type { DrivingImpact } from './driving-impact';
import { DrivingBlockedMotionMonitor } from './driving-blocked-motion';

import { DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES, DRIVING_MIN_GEAR, drivingTargetGear, isDrivingGear } from './driving-model-config';

const PLAN_CONTROL_INTERVAL_MS = 20;
const AUTOMATIC_DIRECTIONS = { max: 1 };

export interface TrainingState {
    mode: 'idle' | 'manual' | 'training' | 'evaluation' | 'finishing';
    status: string;
    action: ControllerAction;
    plan: PlannedAction[] | null;
    /** Null while stopped or finishing a stopped training session. */
    source: ControlSource | null;
    finishingHandoff: boolean;
    steps: number;
    episodeReward: number;
    reward: DrivingReward | null;
}
export const initialTrainingState: TrainingState = {
    mode: 'idle', status: 'Connect vJoy, then choose human driving or prepare the AI inputs.', action: NEUTRAL,
    source: null, finishingHandoff: false, steps: 0, episodeReward: 0, reward: null, plan: null,
};

interface TrainingSample {
    observation: DrivingObservation;
    input: DrivingPolicyInput;
}

interface ExecutedPlan {
    decision: PolicyDecision;
    reverseIntervalSeconds?: number;
    startedAt: number;
    endedAt?: number;
    nextStateStep: number;
    executions: (Omit<PlanStepCredit, 'weight'> & { appliedAt: number; action: DrivingAction; nextWeight: number;
        gearWeight: number; controlChanges: ControlChanges })[];
}

export class DrivingTrainingLoop {
    state = { ...initialTrainingState };
    private get config() { return this.policy?.configuration ?? DEFAULT_DRIVING_CONFIG; }
    private previous?: TrainingSample;
    private activePlan?: ExecutedPlan;
    private plans: ExecutedPlan[] = [];
    private consequences = new DrivingConsequenceBuffer(DEFAULT_DRIVING_CONFIG.learning.sequenceSeconds);
    private learningDecisions = new Set<PolicyDecision>();
    private installingPlan = false;
    private planWrite?: Promise<boolean>;
    private boundary?: DrivingObservation;
    private selector = new DrivingControlSelector();
    private controlChangedAt = -Infinity;
    private lastFrame = -Infinity;
    private lastInferenceFrame = -Infinity;
    private generation = 0;
    private controlBusy = false;
    private physicalBusy = false;
    private modelLease?: ControlLease;
    private modelWork?: Promise<void>;
    private handoffWork?: Promise<void>;
    private finishing?: Promise<void>;
    private modelRevision = 0;
    private learningRevision = 0;
    private starting = false;
    private timer?: ReturnType<typeof setInterval>;
    private shiftReleaseAt = 0;
    private lease?: ControlLease;
    private policy?: DrivingPolicy;
    private trainingTarget: DrivingTrainingTarget = 'standard';
    private memory = new DrivingMemory();
    private profilingEnabled = false;
    private modelTiming?: DrivingModelTimer;
    private measuredSpeedKmh = 0;
    private measuredGear?: Pick<DrivingTelemetrySample, 'gear' | 'gearAvailable' | 'measuredAt'>;
    private uncommandedNeutralAt?: number;
    private lastShift?: { gear: number; appliedAt: number };
    private gearShiftReadyAt = 0;
    private blockedMotion = new DrivingBlockedMotionMonitor();
    private forwardBlockHandled = false;
    private controlChanges = new DrivingControlChanges();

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
            && accepted.session === observation.session && accepted.reference === observation.reference && accepted.vision === observation.vision) {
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
        if (this.state.source !== 'ai' || sample.session !== this.boundary?.session
            || sample.measuredAt <= this.controlChangedAt) return;
        this.blockedMotion.observe(sample);
        if (this.forwardBlockHandled && !this.blockedMotion.isForwardBlocked(this.now())) this.forwardBlockHandled = false;
    }

    setControlSource(source: ControlSource) {
        if (!this.state.source || (source === 'ai' && this.state.finishingHandoff)) return;
        if (source === 'ai') {
            if (!this.policy) throw new Error('Start training or run a trained model before handing control to AI.');
            const input = this.read();
            const error = this.observationError(input);
            if (error) throw new Error(error);
        }
        this.changeSource(source);
    }

    async start(policy: DrivingPolicy, train: boolean, trainingTarget: DrivingTrainingTarget = 'standard') {
        if (this.starting || (this.state.mode !== 'idle' && this.state.mode !== 'manual')) throw new Error('Stop the current session before starting another.');
        this.starting = true;
        const generation = this.generation;
        try {
            await policy.initializeGpu();
            if (generation !== this.generation) return;
            let input = this.read();
            // Loading/copying weights and GPU preparation can block renderer event delivery
            // longer than the freshness limit. Yield until new inputs arrive, without
            // accepting stale observations or taking control while startup is pending.
            const deadline = performance.now() + 5000;
            while (!input.observation && input.waitingForFreshInputs && performance.now() < deadline) {
                await new Promise<void>((resolve) => setTimeout(resolve, 50));
                if (generation !== this.generation) return;
                input = this.read();
            }
            if (!input.observation) throw new Error(input.error);
            if (!policy.matches(input.observation)) throw new Error('Live input layout or encoding differs from the model configuration.');
            this.begin(policy, train, input.observation, trainingTarget);
        } finally { this.starting = false; }
    }

    startManual() { this.begin(); }

    private begin(policy?: DrivingPolicy, train = false, boundary?: DrivingObservation, trainingTarget: DrivingTrainingTarget = 'standard') {
        const humanDriving = this.state.mode === 'manual';
        if ((!humanDriving && (this.state.mode !== 'idle' || this.controlBusy || this.physicalBusy || this.modelLease || this.handoffWork))
            || (humanDriving && !policy)) {
            throw new Error('Stop the current session before starting another.');
        }
        clearInterval(this.timer);
        this.discardPrevious();
        this.policy = policy;
        this.trainingTarget = trainingTarget;
        policy?.resetExploration();
        this.memory = new DrivingMemory(this.config);
        this.consequences = new DrivingConsequenceBuffer(this.config.learning.sequenceSeconds);
        this.modelTiming = undefined;
        this.boundary = boundary;
        if (!humanDriving) this.selector = new DrivingControlSelector();
        this.selector.source = !policy || humanDriving ? 'manual' : 'ai';
        this.lease = this.output.acquire(this.selector.source);
        this.controlChangedAt = -Infinity;
        this.lastFrame = -Infinity;
        this.shiftReleaseAt = 0;
        this.generation++;
        this.state = { ...initialTrainingState, mode: policy ? train ? 'training' : 'evaluation' : 'manual',
            source: this.selector.source, steps: policy?.steps ?? this.state.steps };
        this.state.status = this.driverStatus();
        this.publish(this.state);
        const interval = this.readManual ? this.config.runtime.manualControlIntervalMs : this.config.runtime.controlIntervalMs;
        // Sample the plan between its 100 ms knots, including while GPU work is pending.
        this.timer = setInterval(() => { void this.tick(policy); }, policy ? Math.min(interval, PLAN_CONTROL_INTERVAL_MS) : interval);
        void this.tick(policy);
    }

    /** The Stop button releases the wheel while the captured training segment finishes. */
    finishTraining(): Promise<void> {
        if (this.finishing) return this.finishing;
        if (this.state.mode !== 'training' || !this.policy) return this.stop();
        const generation = this.generation;
        const policy = this.policy;
        clearInterval(this.timer);
        this.lease = undefined;
        this.activePlan = undefined;
        this.modelRevision++;
        this.modelTiming?.finish(false);
        this.state = { ...this.state, mode: 'finishing', status: 'Finishing training…', action: NEUTRAL, source: null,
            finishingHandoff: false, plan: null };
        this.finishing = this.output.release().then(async () => {
            if (generation !== this.generation) return;
            await this.finishBufferedTraining(policy);
            if (generation === this.generation) this.endSession('Training finished. Controller released.', policy.steps);
        }).catch(async (error) => {
            if (generation === this.generation) await this.stop(error instanceof Error ? error.message : 'Controller failed.');
        });
        this.publish(this.state);
        return this.finishing;
    }

    private endSession(status: string, steps = this.state.steps) {
        this.generation++;
        this.finishing = undefined;
        this.modelRevision++;
        this.learningRevision++;
        clearInterval(this.timer);
        this.modelTiming?.finish(false);
        this.discardPrevious();
        this.lease = undefined;
        this.memory.reset();
        this.state = { ...this.state, mode: 'idle', status, steps, action: NEUTRAL, source: null,
            finishingHandoff: false, plan: null };
        this.policy = undefined;
        this.publish(this.state);
    }

    async stop(status = 'Stopped. Controller released.'): Promise<void> {
        this.endSession(status);
        const generation = this.generation;
        try { await this.output.release(); }
        catch (error) {
            if (generation !== this.generation) return;
            this.state = { ...this.state, status: `${status} ${error instanceof Error ? error.message : 'Controller disconnected.'}` };
            this.publish(this.state);
        }
    }

    private driverStatus() {
        if (this.state.source === 'manual') return this.state.finishingHandoff
            ? 'Human control • finishing earlier AI learning' : 'Human control • learning off';
        if (this.state.mode === 'training' && this.trainingTarget === 'dynamics-only') return 'AI control • dynamics training';
        return this.state.mode === 'training' ? 'AI control • soft actor–critic' : 'AI control • fixed policy';
    }

    private discardPrevious() {
        this.policy?.resetExploration();
        this.discardPlans();
        this.blockedMotion.reset();
        this.previous = undefined;
        this.lastInferenceFrame = -Infinity;
        this.measuredGear = undefined;
        this.uncommandedNeutralAt = undefined;
        this.lastShift = undefined;
        this.gearShiftReadyAt = 0;
    }

    private discardPlans() {
        this.forwardBlockHandled = false;
        this.controlChanges = new DrivingControlChanges();
        this.consequences.reset();
        for (const plan of this.plans) {
            if (!this.learningDecisions.has(plan.decision)) this.policy?.releaseDecision(plan.decision);
        }
        this.plans = [];
        this.activePlan = undefined;
    }

    private changeSource(source: ControlSource, firstAction?: ControllerAction) {
        if (source === this.state.source) return;
        const lease = this.output.acquire(source);
        const firstWrite = firstAction && lease.apply(firstAction);
        const learning = source === 'manual' && this.policy && this.state.mode === 'training'
            ? this.finishBufferedTraining(this.policy, firstWrite) : undefined;
        this.modelRevision++;
        this.modelTiming?.finish(false);
        this.selector.source = source;
        this.discardPrevious();
        this.memory.reset();
        this.shiftReleaseAt = 0;
        // Drain captured AI training independently of the human's controller lease.
        this.grantControl(source, lease, Boolean(learning));
        if (learning) {
            const generation = this.generation;
            void learning.then(() => {
                if (generation !== this.generation || !this.state.finishingHandoff) return;
                this.state = { ...this.state, finishingHandoff: false };
                this.state.status = this.driverStatus();
                this.publish(this.state);
            });
        }
        return firstWrite;
    }

    private grantControl(source: ControlSource, lease: ControlLease, finishingHandoff: boolean) {
        const returningToAI = this.state.source === 'manual' && source === 'ai';
        this.lease = lease;
        this.controlChangedAt = this.now();
        if (returningToAI) {
            // A queued manual write can outlast the ownership change. Wait for the
            // neutral output before accepting telemetry or camera samples for AI.
            this.controlChangedAt = Infinity;
            void lease.apply(NEUTRAL).then((applied) => {
                if (applied && lease === this.lease) this.controlChangedAt = this.now();
            }).catch((error) => {
                if (lease === this.lease) return this.stop(error instanceof Error ? error.message : 'Controller failed.');
            });
        }
        this.state = { ...this.state, source, finishingHandoff, action: NEUTRAL, plan: null, reward: null };
        this.state.status = this.driverStatus();
        this.publish(this.state);
    }

    private finishBufferedTraining(policy: DrivingPolicy, firstManualWrite?: Promise<boolean>) {
        const pending = this.handoffWork ?? (this.modelLease && this.modelWork);
        const batches = this.consequences.finish();
        if (!pending && !batches.length) return;
        const generation = this.generation, revision = this.learningRevision;
        const active = () => generation === this.generation && revision === this.learningRevision;
        let work!: Promise<void>;
        work = (async () => {
            try {
                // Give vJoy the triggering input before submitting any buffered training.
                // The control path handles write errors and cancels this work if necessary.
                if (firstManualWrite) await firstManualWrite.catch(() => undefined);
                await pending;
                if (!active()) return;
                for (const batch of batches) {
                    if (!active()) return;
                    await this.trainConsequences(policy, batch, active);
                }
                if (active()) {
                    this.state = { ...this.state, steps: policy.steps };
                    this.publish(this.state);
                }
            } catch (error) {
                if (active()) await this.stop(error instanceof Error ? error.message : 'Training failed.');
            } finally {
                if (this.handoffWork === work) this.handoffWork = undefined;
            }
        })();
        this.handoffWork = work;
        return work;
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
        if (input.observation.reference !== this.boundary?.reference) return 'Live Map reference changed. Waiting for the original reference.';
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
            const selected = this.selector.select(manual, () => Boolean(policy && !this.state.finishingHandoff && !readInputError()));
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
            const inputError = readInputError();
            const status = this.driverStatus();
            this.state = { ...this.state, action, status: inputError ? `${status} • ${inputError}` : status };
            this.publish(this.state);
            return false;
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
            if (!this.installingPlan && (this.state.action.shiftUp || this.state.action.shiftDown) && this.now() >= this.shiftReleaseAt) {
                this.planWrite = this.releasePaddles(lease);
                if (!await this.planWrite) return;
            }
            if ((this.readManual || this.state.source === 'manual') && !await this.pollPhysical(policy, () => readInputs().error)) return;
            lease = this.lease;
            if (generation !== this.generation || !lease || this.state.source !== 'ai' || this.installingPlan) return;
            const { input, error: inputError } = readInputs();
            if (this.controlChangedAt === Infinity) return;
            if (inputError || !input.observation) {
                // Keep polling with the same policy, but discard the interrupted transition.
                this.modelRevision++;
                this.learningRevision++;
                this.modelTiming?.finish(false);
                this.discardPrevious();
                this.memory.reset();
                if (!await lease.apply(NEUTRAL) || generation !== this.generation || lease !== this.lease) return;
                this.controlChangedAt = this.now();
                this.shiftReleaseAt = 0;
                this.state = { ...this.state, action: NEUTRAL, reward: null, plan: null,
                    status: `AI control • waiting for valid inputs; retrying: ${inputError ?? input.error}` };
                this.publish(this.state);
                return;
            }
            const observation = { ...input.observation };
            const telemetry = input.telemetry && input.telemetry.measuredAt > this.controlChangedAt ? input.telemetry : undefined;
            this.measuredSpeedKmh = telemetry?.speed ?? observation.speed;
            const gearReading = telemetry && telemetry.measuredAt >= observation.measuredAt ? telemetry : observation;
            if (gearReading.measuredAt > this.controlChangedAt && (!this.measuredGear || gearReading.measuredAt >= this.measuredGear.measuredAt)) {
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
            const fresh = observation.capturedAt > this.lastFrame && observation.capturedAt > this.controlChangedAt
                && observation.measuredAt > this.controlChangedAt
                && (!previous || (observation.capturedAt > previous.observation.measuredAt
                    && observation.measuredAt > previous.observation.measuredAt));
            // Consequences and history advance on every fresh observation, even
            // while the model is waiting for training or inference to finish.
            if (fresh && policy) this.collectConsequences(policy, observation, input.historicalObservations);
            if (this.previous && this.previous.input.history.length < DRIVING_HISTORY_FRAMES) {
                if (!await lease.apply(NEUTRAL) || generation !== this.generation || lease !== this.lease) return;
                this.state = { ...this.state, action: NEUTRAL, plan: null,
                    status: 'AI control • waiting for three consecutive previous frames' };
                this.publish(this.state);
                return;
            }
            // Advance the current plan on the control clock, including during GPU work.
            if (this.activePlan) {
                this.planWrite = this.applyPlan(this.activePlan, lease);
                if (!await this.planWrite) return;
            }
            // An old owner's model work may still be finishing.
            if (this.modelLease || this.handoffWork) {
                if (this.modelLease !== lease) await lease.apply(this.state.action);
                return;
            }
            const training = this.state.mode === 'training';
            const sample = this.previous;
            // A reverse plan can start or expire between camera frames. Reuse the
            // last sample for those changes only while the input accepts its frame.
            const frameStillValid = sample?.observation.capturedAt === observation.capturedAt;
            const reversing = this.activePlan?.reverseIntervalSeconds !== undefined;
            const startReverse = frameStillValid && !reversing && this.shouldExploreReverse(this.now());
            const infer = sample !== undefined && (startReverse || ((sample.observation.capturedAt > this.lastInferenceFrame
                || (frameStillValid && reversing)) && this.planRefreshDue(sample, training)));
            // Learning stays on its own schedule even when no new plan is due.
            if (!sample || (!infer && !(training && this.consequences.hasReady))) {
                if (!this.activePlan && !await lease.apply(this.state.action)) return;
                if (generation === this.generation) this.publish(this.state);
                return;
            }
            if (!policy) return;
            this.modelWork = this.updateModel(policy, sample, lease, infer);
        } catch (error) {
            if (generation === this.generation && lease === this.lease) await this.stop(error instanceof Error ? error.message : 'Controller failed.');
        } finally { this.controlBusy = false; this.planWrite = undefined; }
    }

    private planRefreshDue(sample: TrainingSample, training: boolean) {
        const plan = this.activePlan;
        if (!plan) return true;
        if (!training) {
            if (!plan.decision.mpcPlan) return true;
            const firstStepSeconds = Math.min(plan.decision.plan[1]?.timeSeconds ?? Infinity, DRIVING_MPC_STEP_SECONDS);
            return sample.observation.measuredAt - plan.startedAt >= firstStepSeconds * 1000;
        }
        const interval = plan.reverseIntervalSeconds ?? this.config.learning.explorationPlanIntervalSeconds;
        return this.now() - plan.startedAt >= interval * 1000;
    }

    private shouldExploreReverse(now: number) {
        if (this.state.mode !== 'training' || !this.config.learning.reverseExplorationEnabled
            || this.forwardBlockHandled || !this.blockedMotion.isForwardBlocked(now)) return false;
        const reading = this.freshMeasuredGear(now);
        return reading !== undefined && reading.gear > 0;
    }

    private scoreReward(previous: DrivingObservation, current: DrivingObservation,
        controlChanges?: ControlChanges) {
        return drivingReward(previous, current, this.config, this.readImpact?.(previous, current), controlChanges,
            this.blockedMotion.penaltyBetween(previous.measuredAt, current.measuredAt));
    }

    private freshMeasuredGear(now: number) {
        const reading = this.measuredGear;
        if (reading && reading.gearAvailable !== false && isDrivingGear(reading.gear)
            && now - reading.measuredAt <= this.config.runtime.telemetryMaxAgeMs) return reading;
    }

    private shiftRetryDelay() { return Math.max(250, 2 * this.config.actions.shiftPulseMs); }

    private gearForNextPulse(target: number) {
        const now = this.now();
        const reading = this.freshMeasuredGear(now);
        // Let the automatic gearbox reach first before requesting reverse.
        if (!reading || reading.gear > 1 || drivingTargetGear(reading.gear) === target
            || this.state.action.shiftUp || this.state.action.shiftDown || now < this.gearShiftReadyAt) return;
        const retryDelay = this.shiftRetryDelay();
        if (this.uncommandedNeutralAt !== undefined && now - this.uncommandedNeutralAt < retryDelay) return;
        const last = this.lastShift;
        if (last) {
            if (reading.measuredAt <= last.appliedAt || (reading.gear === last.gear && now - last.appliedAt < retryDelay)) return;
        }
        return reading.gear;
    }

    private throttleExplorationLimited() {
        return this.state.mode === 'training' && this.measuredSpeedKmh >= this.config.learning.throttleExplorationSpeedLimitKmh;
    }

    private async applyPlan(plan: ExecutedPlan, lease: ControlLease) {
        const now = this.now();
        const elapsed = Math.max(0, (now - plan.startedAt) / 1000);
        const receding = this.state.mode === 'evaluation' && plan.decision.mpcPlan;
        let step = 0;
        if (!receding) {
            while (step + 1 < plan.decision.plan.length && plan.decision.plan[step + 1].timeSeconds <= elapsed) step++;
        }
        const previous = plan.executions[plan.executions.length - 1];
        const sameStep = step === previous?.step;
        const selected = plan.decision.plan[step];
        const next = receding ? undefined : plan.decision.plan[step + 1];
        const nextWeight = next ? (elapsed - selected.timeSeconds) / (next.timeSeconds - selected.timeSeconds) : 0;
        const outgoing = this.plans[this.plans.length - 1];
        const previousCommand = previous ?? outgoing?.executions[outgoing.executions.length - 1];
        const gear = plan.decision.explorationGearAt?.(elapsed) ?? selected.action.gear;
        const action = {
            pedal: next ? selected.action.pedal + (next.action.pedal - selected.action.pedal) * nextWeight : selected.action.pedal,
            steering: next ? selected.action.steering + (next.action.steering - selected.action.steering) * nextWeight : selected.action.steering,
            gear,
        };
        if (action.pedal > 0 && this.throttleExplorationLimited()) {
            const preferred = Math.tanh(selected.means[0]);
            const nextPreferred = next ? Math.tanh(next.means[0]) : preferred;
            action.pedal = Math.min(action.pedal, Math.max(0, preferred + (nextPreferred - preferred) * nextWeight));
        }
        const fromGear = this.gearForNextPulse(gear);
        const controls = { ...drivingControllerAction(action),
            shiftUp: Boolean(this.state.action.shiftUp || (fromGear !== undefined && gear > fromGear)),
            shiftDown: Boolean(this.state.action.shiftDown || (fromGear !== undefined && gear < fromGear)) };
        if (!await lease.apply(controls) || plan !== this.activePlan) return false;
        const appliedAt = this.now();
        const controlChanges = previousCommand ? this.controlChanges.record(drivingControllerAction(previousCommand.action),
            controls, appliedAt - previousCommand.appliedAt) : NEUTRAL;
        if (previousCommand?.appliedAt === appliedAt) {
            // Only the final command acknowledged in a tick receives duration credit.
            controlChanges.steering += previousCommand.controlChanges.steering;
            controlChanges.throttle += previousCommand.controlChanges.throttle;
        }
        if (!plan.executions.length) plan.startedAt = appliedAt;
        const gearWeight = sameStep && previous?.gear === gear ? 0 : 1;
        plan.executions.push({ step, appliedAt, gear, gears: selected.gears, action, nextWeight, controlChanges, gearWeight });
        if (fromGear !== undefined) {
            this.lastShift = { gear: fromGear, appliedAt };
            this.shiftReleaseAt = appliedAt + this.config.actions.shiftPulseMs;
        }
        this.state = { ...this.state, action: controls };
        this.publish(this.state);
        return true;
    }

    /** Attribute each observed interval to acknowledged controls, including an old
     * plan's tail while its replacement was being computed. */
    private planCredits(from: number, until: number) {
        return this.plans.flatMap((plan) => {
            const intervals = plan.executions.map((execution, i) => {
                const end = plan.executions[i + 1]?.appliedAt ?? plan.endedAt ?? until;
                const startedAt = Math.max(from, execution.appliedAt);
                const duration = Math.max(0, Math.min(end, until) - startedAt);
                return { execution, startedAt, duration };
            }).filter(({ duration }) => duration > 0);
            return intervals.map(({ execution, startedAt, duration }) => {
                const { step, gear, gears, action, appliedAt, nextWeight, gearWeight } = execution;
                const changed = appliedAt >= from;
                // Each acknowledged command has its own consequence clock.
                const credits: PlanStepCredit[] = [{ step, gear, gears, action, appliedAt, weight: 1 - nextWeight,
                    gearWeight: changed ? gearWeight : 0 },
                    ...(nextWeight > 0 ? [{ step: step + 1, gear, gears,
                        action, appliedAt, weight: nextWeight, gearWeight: 0 }] : [])];
                return { plan, startedAt, duration, credits, action, controlChanges: changed ? execution.controlChanges : NEUTRAL };
            });
        });
    }

    private async refreshPlan(policy: DrivingPolicy, sample: TrainingSample, lease: ControlLease,
        active: () => boolean, timing?: DrivingModelTimer) {
        this.lastInferenceFrame = sample.observation.capturedAt;
        const training = this.state.mode === 'training';
        timing?.start('inference');
        const decision = await policy.decideAsync(sample.input, training, AUTOMATIC_DIRECTIONS,
            { throttleLimited: this.throttleExplorationLimited(), currentGear: this.freshMeasuredGear(this.now())?.gear });
        if (!active()) { policy.releaseDecision(decision); return false; }
        this.installingPlan = true;
        timing?.start('control');
        try {
            // Finish an acknowledged plan step before checking its remaining tail.
            await this.planWrite;
            if (!active()) { policy.releaseDecision(decision); return false; }
            const outgoing = this.activePlan;
            const tolerance = this.config.runtime.inferencePlanTolerance;
            if (!training && outgoing && tolerance > 0 && !outgoing.decision.mpcPlan && !decision.mpcPlan) {
                const elapsed = Math.max(0, (this.now() - outgoing.startedAt) / 1000);
                if (elapsed < DRIVING_PLAN_REFRESH_SECONDS && !drivingPlanControlsDiffer(outgoing.decision.plan, elapsed,
                    decision.plan, tolerance, outgoing.executions[outgoing.executions.length - 1]?.step)) {
                    policy.releaseDecision(decision);
                    return true;
                }
            }
            const now = this.now();
            const plan: ExecutedPlan = { decision, startedAt: now, nextStateStep: 0, executions: [] };
            if (outgoing?.reverseIntervalSeconds === undefined && this.shouldExploreReverse(now)) {
                const { reverseExplorationDurationSeconds, reverseSteeringExploration } = this.config.learning;
                const steering = (2 * Math.random() - 1) * reverseSteeringExploration;
                decision.plan = decision.plan.map((step) => ({ ...step, action: { pedal: 0.35, steering, gear: DRIVING_MIN_GEAR } }));
                // Use the gear in each plan knot instead of the general sampler's gear buckets.
                decision.explorationGearAt = undefined;
                decision.mpcPlan = undefined;
                plan.reverseIntervalSeconds = reverseExplorationDurationSeconds;
                this.forwardBlockHandled = true;
            }
            this.activePlan = plan;
            if (!await this.applyPlan(plan, lease) || !active()) { policy.releaseDecision(decision); return false; }
            if (outgoing) outgoing.endedAt = plan.startedAt;
            this.plans.push(plan);
            this.state = { ...this.state,
                plan: decision.plan.map(({ timeSeconds, action, speedKmh, localVelocity }) => ({
                    timeSeconds, action: { ...action }, speedKmh, localVelocity: [...localVelocity],
                })) };
            return true;
        } catch (error) { policy.releaseDecision(decision); throw error; }
        finally { this.installingPlan = false; }
    }

    /** Only one model operation runs at a time; controller polling never awaits it. */
    private async updateModel(policy: DrivingPolicy, sample: TrainingSample, lease: ControlLease, infer: boolean) {
        this.modelLease = lease;
        const generation = this.generation, revision = this.modelRevision;
        const active = () => generation === this.generation && lease === this.lease && revision === this.modelRevision;
        const learningRevision = this.learningRevision;
        const learningActive = () => generation === this.generation && learningRevision === this.learningRevision;
        const timing = this.profilingEnabled
            ? new DrivingModelTimer(sample.observation.capturedAt, 'ai', this.state.mode === 'training') : undefined;
        this.modelTiming = timing;
        try {
            if (timing) timing.historyLength = sample.input.history.length;
            if (!active()) return;
            // Refresh control before learning from earlier executed actions.
            if (infer) {
                if (!await this.refreshPlan(policy, sample, lease, active, timing) || !active()) return;
                timing?.end();
                this.state = { ...this.state, status: this.driverStatus() };
                this.publish(this.state);
            }
            // The controller continues advancing the selected plan while this
            // bounded update consumes a previous action's rolling consequences.
            const batch = this.state.mode === 'training' ? this.consequences.take() : undefined;
            if (batch) {
                timing?.start('learning');
                await this.trainConsequences(policy, batch, learningActive, timing && (() => timing.start('learningWait')));
                timing?.end();
            }
            if (active()) timing?.finish(true);
        } catch (error) {
            if (active() || (learningActive() && (this.handoffWork || this.state.mode === 'finishing'))) {
                await this.stop(error instanceof Error ? error.message : 'Training failed.');
            }
        } finally { timing?.finish(false); this.modelLease = undefined; this.installingPlan = false; }
    }

    private async trainConsequences(policy: DrivingPolicy, batch: DrivingConsequenceBatch, active: () => boolean, onSubmitted?: () => void) {
        const decisions = new Set(batch.sequence.flatMap(({ samples }) => samples.map(({ decision }) => decision)));
        decisions.forEach((decision) => this.learningDecisions.add(decision));
        try {
            await policy.trainBatchAsync(() => policy.learnSequenceAsync(batch.sequence, batch.input, active), onSubmitted);
            if (active()) {
                this.state = { ...this.state, steps: policy.steps };
                this.publish(this.state);
            }
        } finally {
            decisions.forEach((decision) => {
                this.learningDecisions.delete(decision);
                policy.releaseDecision(decision);
            });
        }
    }

    /** Sample actual motion at knots reached while this plan was in control. */
    private collectPlanStates(plan: ExecutedPlan, previous: DrivingObservation, current: DrivingObservation): DrivingPlanStateTarget[] {
        const targets: DrivingPlanStateTarget[] = [];
        const until = Math.min(current.measuredAt, plan.endedAt ?? Infinity);
        const interval = current.measuredAt - previous.measuredAt;
        while (plan.nextStateStep < plan.decision.plan.length) {
            const step = plan.nextStateStep;
            const due = plan.startedAt + plan.decision.plan[step].timeSeconds * 1000;
            if (due > until) break;
            plan.nextStateStep++;
            if (due < previous.measuredAt) continue;
            const fraction = (due - previous.measuredAt) / interval;
            const interpolate = (from: number, to: number) => from + (to - from) * fraction;
            const [x, y, z] = previous.localVelocity;
            const [nextX, nextY, nextZ] = current.localVelocity;
            targets.push({ step, speedKmh: interpolate(previous.speed, current.speed),
                localVelocity: [interpolate(x, nextX), interpolate(y, nextY), interpolate(z, nextZ)] });
        }
        return targets;
    }

    private collectConsequences(policy: DrivingPolicy, observation: DrivingObservation,
        history?: ObservationResult['historicalObservations']) {
        const previous = this.previous;
        const preceding = history?.map((frame, index) => {
            const next = index + 1 === history.length ? observation : history[index + 1];
            return frame && next && frame.capturedAt > this.controlChangedAt && frame.measuredAt > this.controlChangedAt
                && !this.positionJumped(frame.normalizedPosition, next.normalizedPosition) ? frame : null;
        });
        const input = this.memory.encode(observation, preceding);
        this.previous = { observation, input };
        this.lastFrame = observation.capturedAt;
        if (!previous) return;
        const elapsed = observation.measuredAt - previous.observation.measuredAt;
        if ((previous.input.history.length === DRIVING_HISTORY_FRAMES && input.history.length < DRIVING_HISTORY_FRAMES)
            || elapsed > this.config.runtime.maxTransitionSeconds * 1000
            || observation.capturedAt - previous.observation.capturedAt > this.config.runtime.maxTransitionSeconds * 1000) {
            this.modelRevision++;
            this.learningRevision++;
            this.modelTiming?.finish(false);
            this.discardPlans();
            policy.resetExploration();
            this.state = { ...this.state, reward: null, plan: null };
            return;
        }
        if (previous.input.history.length < DRIVING_HISTORY_FRAMES) return;
        const samples = this.planCredits(previous.observation.measuredAt, observation.measuredAt);
        const duration = samples.reduce((sum, sample) => sum + sample.duration, 0);
        const controlChanges = samples.reduce((sum, { controlChanges }) => ({
            steering: sum.steering + controlChanges.steering, throttle: sum.throttle + controlChanges.throttle,
            brake: sum.brake + controlChanges.brake,
        }), { steering: 0, throttle: 0, brake: 0 });
        const reward = this.scoreReward(previous.observation, observation, controlChanges);
        // Keep the requested gear in each acknowledged command and the actual
        // gear in the observation, including while the simulator is shifting.
        if (this.state.mode === 'training' && duration >= elapsed * 0.9 && previous.observation.gearAvailable !== false
            && observation.gearAvailable !== false && isDrivingGear(previous.observation.gear) && isDrivingGear(observation.gear)) {
            const spans = samples.map(({ action, duration }) => ({ action, durationSeconds: duration / 1000 }));
            policy.observeDynamicsSequence({ input: previous.input, next: input, reward: reward.total, elapsedSeconds: elapsed / 1000,
                spans, currentGear: previous.observation.gear, nextGear: observation.gear });
        }
        if (samples.length && this.state.mode === 'training' && this.trainingTarget === 'standard') this.consequences.add({
            startedAt: previous.observation.measuredAt, endedAt: observation.measuredAt, reward: reward.total,
            input: previous.input, next: input, nextGears: AUTOMATIC_DIRECTIONS, terminal: false,
            samples: samples.map(({ plan, startedAt, credits, duration: held }) => {
                const planStates = this.collectPlanStates(plan, previous.observation, observation);
                return { decision: plan.decision, startedAt, credits, rewardShare: held / duration,
                    ...(planStates.length ? { planStates } : {}) };
            }),
        }, input);
        this.state = { ...this.state, reward, episodeReward: this.state.episodeReward + reward.total };
        this.publish(this.state);
        this.plans = this.plans.filter((plan) => {
            if (plan.endedAt !== undefined && plan.endedAt <= observation.measuredAt) {
                if (!this.learningDecisions.has(plan.decision)) policy.releaseDecision(plan.decision);
                return false;
            }
            // Retain the last acknowledged command at the boundary for its held
            // duration, plus newer commands if the observation arrived late.
            const next = plan.executions.findIndex(({ appliedAt }) => appliedAt > observation.measuredAt);
            const keep = next < 0 ? plan.executions.length - 1 : Math.max(0, next - 1);
            plan.executions = plan.executions.slice(keep);
            return true;
        });
    }
}
