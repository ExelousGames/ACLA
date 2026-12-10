import { ACC_STATUS } from 'data/live-analysis/live-map-data';
import type { LiveTelemetrySnapshot } from 'views/live-session/live-telemetry-store';
import { DEFAULT_DRIVING_CONFIG, drivingFeatureEncoding, drivingFeatureSizes } from './driving-model-config';
import type { TopLapReferenceEntry } from 'services/topLapReferenceService';
import { selectLiveMapReference } from 'views/live-session/live-map-reference';
import { DrivingReference, inspectDrivingReference, normalizedAggression, ReferenceSpeedTargets, referenceSpeedTargets } from './driving-reference';
import { isDrivingVisionFrame, sameDrivingVisionLabels, type DrivingVisionFrame } from './driving-vision-frame';
import { detectDrivingImpact, DrivingImpact, ImpactSample, IMPACT_PENALTY_WEIGHT } from './driving-impact';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { detectDrivingOffTrack, OFF_TRACK_PENALTY_PER_SECOND, ON_TRACK_REWARD_PER_SECOND } from './driving-off-track';
import { drivingCenterlineInput } from './driving-centerline';
import type { ControllerAction } from './virtual-controller';
import type { BlockedMotionPenalties } from './driving-blocked-motion';
import type { DrivingHistoryCapture } from './driving-memory';
import { ControlChanges, DrivingControlChanges } from './driving-control-changes';

export { PEDAL_CHANGE_REFERENCE_MS } from './driving-control-changes';

export interface DrivingAction {
    /** -1 is full brake, 0 is coast, and +1 is full throttle. */
    pedal: number;
    steering: number;
    /** Direction requested by the policy: reverse (-1) or forward (1). */
    gear: number;
}

export const NEUTRAL: ControllerAction = { throttle: 0, brake: 0, steering: 0 };

export function drivingControllerAction({ pedal, steering }: Pick<DrivingAction, 'pedal' | 'steering'>): ControllerAction {
    return { steering, throttle: Math.max(0, pedal), brake: Math.max(0, -pedal) };
}

/** Four nonnegative control magnitudes for recorded imitation and validation. */
export function splitDrivingAction({ pedal, steering }: Pick<DrivingAction, 'pedal' | 'steering'>) {
    return { throttle: Math.max(0, pedal), brake: Math.max(0, -pedal),
        left: Math.max(0, -steering), right: Math.max(0, steering) };
}

/** Encode human controls with brake priority when both pedals are pressed. */
export function encodeDrivingAction({ throttle, brake, steering }: ControllerAction, gear: number): DrivingAction {
    return { steering, pedal: brake > 0 ? -brake : throttle, gear };
}
export const clamp = (value: number, low = -1, high = 1) => Math.max(low, Math.min(high, value));
export interface DrivingObservation {
    capturedAt: number;
    measuredAt: number;
    session: string;
    context: { game: string; car: string; map: string };
    featureEncoding: string;
    features: number[];
    vision: DrivingVisionFrame;
    centerlineAvailable?: boolean;
    /** Lap progress for reward and replay bookkeeping when supplied. */
    normalizedPosition: number | null;
    speed: number;
    /** Adapter-local X/Y/Z velocity in m/s: ACC right/forward/up; iRacing right/up/forward. */
    localVelocity: [number, number, number];
    /** Adapter XYZ acceleration in g, preserving source signs and gravity contribution. */
    gForce: [number, number, number];
    /** Signed yaw rate in rad/s: ACC adapter-local Z; iRacing adapter-local Y. */
    yawRate: number;
    /** Forward gears start at 1; neutral is 0 and reverse is -1. */
    gear: number;
    /** False when the source did not provide a valid gear reading. */
    gearAvailable?: boolean;
    rpm: number;
    controls: ControllerAction;
    reference: DrivingReference;
    aggression: number;
    speedTargets: ReferenceSpeedTargets | null;
    offTrack: boolean | null;
}
export type DrivingTelemetrySample = Pick<DrivingObservation, 'measuredAt' | 'session' | 'context' | 'normalizedPosition'
    | 'speed' | 'localVelocity' | 'gForce' | 'yawRate' | 'gear' | 'gearAvailable' | 'rpm' | 'controls'> & { sampleIndex?: number };
export type DrivingObservationMetadata = Omit<DrivingObservation, 'vision'>;

export interface DrivingVisionObservationFrame {
    capturedAt: number;
    telemetry?: LiveTelemetrySnapshot;
    vision?: DrivingVisionFrame;
    visionError?: string;
}
type ObservationReading<T> = ({
    observation: T; error?: never;
} | { error: string; observation?: never }) & {
    /** Current telemetry is collected independently of the vision frame's capture-time pair. */
    telemetry?: DrivingTelemetrySample;
    /** Startup may retry a delayed telemetry/camera delivery after loading model weights. */
    waitingForFreshInputs?: boolean;
};
export type ObservationResult = ObservationReading<DrivingObservation> & {
    /** Preceding vision captures with metadata for checking continuity. An unusable capture breaks the sequence. */
    historicalObservations?: readonly (LiveDrivingHistoryCapture | null)[];
};
export type LiveDrivingHistoryCapture = DrivingHistoryCapture & Pick<DrivingObservation, 'normalizedPosition'>;
export type ObservationMetadataResult = ObservationReading<DrivingObservationMetadata>;
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const lapProgress = (value: unknown): number | null => finite(value) && value >= 0 && value <= 1 ? value : null;
const gearAvailable = (gear: number | undefined): boolean => gear !== undefined && Number.isInteger(gear) && gear >= 0;

// A deterministic encoding preserves categorical inputs across saved policies.
function category(value: string, bits: number): number[] {
    let hash = 2166136261;
    for (let i = 0; i < value.length; i++) hash = Math.imul(hash ^ value.charCodeAt(i), 16777619);
    return Array.from({ length: bits }, (_, i) => (hash >>> i) & 1);
}

export function readDrivingObservation(live: LiveTelemetrySnapshot, frame: DrivingVisionObservationFrame | null,
    referenceLap: TopLapReferenceEntry | null, aggression = DEFAULT_DRIVING_CONFIG.aggression, now = Date.now(), config = DEFAULT_DRIVING_CONFIG,
    circuitMap: CircuitMapDto | null = null): ObservationResult {
    const result = readDrivingObservationMetadata(live, frame, referenceLap, aggression, now, config, circuitMap);
    if (!result.observation) return result;
    if (frame?.visionError) return { error: frame.visionError, telemetry: result.telemetry };
    if (!frame?.vision) return { error: 'Waiting for segmentation and relative depth from the same capture.',
        waitingForFreshInputs: true, telemetry: result.telemetry };
    if (!isDrivingVisionFrame(frame.vision)) return { error: 'Invalid segmentation and depth features.', telemetry: result.telemetry };
    if (config.segmentationLabels.length && !sameDrivingVisionLabels(config.segmentationLabels, frame.vision.classNames)) {
        return { error: 'Track Vision segmentation labels or their order differ from this Kestrel checkpoint.', telemetry: result.telemetry };
    }
    return { ...result, observation: { ...result.observation, vision: frame.vision } };
}

/** Read paired observation metadata independently of the vision features. */
export function readDrivingObservationMetadata(live: LiveTelemetrySnapshot, frame: Pick<DrivingVisionObservationFrame, 'capturedAt' | 'telemetry'> | null,
    referenceLap: TopLapReferenceEntry | null, aggression = DEFAULT_DRIVING_CONFIG.aggression, now = Date.now(), config = DEFAULT_DRIVING_CONFIG,
    circuitMap: CircuitMapDto | null = null): ObservationMetadataResult {
    const telemetry = readDrivingTelemetry(live, now, config);
    return { ...readPairedMetadata(live, frame, referenceLap, aggression, now, config, circuitMap),
        ...(telemetry && { telemetry }) };
}

export function readDrivingTelemetry(live: LiveTelemetrySnapshot, now = Date.now(), config = DEFAULT_DRIVING_CONFIG): DrivingTelemetrySample | undefined {
    if (live.telemetryStatus !== ACC_STATUS.ACC_LIVE || !finite(live.receivedAt)
        || now - live.receivedAt > config.runtime.telemetryMaxAgeMs || now < live.receivedAt) return;
    const sample = live.currentTelemetry;
    const game = live.game, car = sample.Static_car_model, map = sample.Static_track;
    const localVelocity = [sample.Physics_local_velocity_x, sample.Physics_local_velocity_y, sample.Physics_local_velocity_z];
    const gForce = [sample.Physics_g_force_x, sample.Physics_g_force_y, sample.Physics_g_force_z];
    const yawRate = game === 'iracing' ? sample.Physics_local_angular_vel_y : sample.Physics_local_angular_vel_z;
    const throttle = sample.Physics_gas, brake = sample.Physics_brake, steering = sample.Physics_steer_angle;
    const speed = sample.Physics_speed_kmh;
    if (!game || !car || !map
        || ![...localVelocity, ...gForce, yawRate, throttle, brake, steering, speed].every(finite) || speed! < 0
        || throttle! < 0 || throttle! > 1 || brake! < 0 || brake! > 1 || Math.abs(steering!) > 1) return;
    return { measuredAt: live.receivedAt, sampleIndex: live.sampleIndex,
        session: JSON.stringify([live.sessionGeneration, live.streamGeneration, game, car, map]), context: { game, car, map },
        normalizedPosition: lapProgress(sample.Graphics_normalized_car_position), speed: speed!, localVelocity: localVelocity as [number, number, number],
        gForce: gForce as [number, number, number], yawRate: yawRate!,
        gear: finite(sample.Physics_gear) ? sample.Physics_gear - 1 : 0, gearAvailable: gearAvailable(sample.Physics_gear),
        rpm: finite(sample.Physics_rpm) ? sample.Physics_rpm : 0,
        controls: { throttle: throttle!, brake: brake!, steering: steering! } };
}

function readPairedMetadata(live: LiveTelemetrySnapshot, frame: Pick<DrivingVisionObservationFrame, 'capturedAt' | 'telemetry'> | null,
    referenceLap: TopLapReferenceEntry | null, aggression: number, now: number, config: typeof DEFAULT_DRIVING_CONFIG,
    circuitMap: CircuitMapDto | null): ObservationMetadataResult {
    const o = config.observation;
    if (live.telemetryStatus !== ACC_STATUS.ACC_LIVE) return { error: 'Waiting for fresh, running live telemetry.' };
    if (!finite(live.receivedAt) || now - live.receivedAt > config.runtime.telemetryMaxAgeMs || now < live.receivedAt) {
        return { error: 'Waiting for fresh, running live telemetry.', waitingForFreshInputs: true };
    }
    if (!frame || !finite(frame.capturedAt) || now - frame.capturedAt > config.runtime.visionMaxAgeMs || now < frame.capturedAt) {
        return { error: 'Waiting for fresh Track Vision. Add Track Vision in Live Session, enable segmentation and depth, and share the game screen.', waitingForFreshInputs: true };
    }
    const paired = frame.telemetry;
    if (!paired || paired.telemetryStatus !== ACC_STATUS.ACC_LIVE || !finite(paired.receivedAt)
        || frame.capturedAt - paired.receivedAt > config.runtime.telemetryMaxAgeMs || frame.capturedAt < paired.receivedAt
        || paired.sessionGeneration !== live.sessionGeneration || paired.streamGeneration !== live.streamGeneration
        || paired.game !== live.game || paired.currentTelemetry.Static_track !== live.currentTelemetry.Static_track
        || paired.currentTelemetry.Static_car_model !== live.currentTelemetry.Static_car_model) {
        return { error: 'Waiting for screen capture and telemetry from the same live session.', waitingForFreshInputs: true };
    }
    const sample = paired.currentTelemetry;
    const game = paired.game, car = sample.Static_car_model, map = sample.Static_track;
    if (!game || !car || !map) return { error: 'Game, car and map are required.' };
    // Preserve adapter XYZ order and signs. ACC has already swapped Y/Z at capture.
    const velocity = [sample.Physics_local_velocity_x, sample.Physics_local_velocity_y, sample.Physics_local_velocity_z];
    const gForce = [sample.Physics_g_force_x, sample.Physics_g_force_y, sample.Physics_g_force_z];
    const yawRate = game === 'iracing' ? sample.Physics_local_angular_vel_y : sample.Physics_local_angular_vel_z;
    const controls = [sample.Physics_gas, sample.Physics_brake, sample.Physics_steer_angle];
    const speed = sample.Physics_speed_kmh, position = lapProgress(sample.Graphics_normalized_car_position);
    // Both readers use ACC indexing: reverse = 0, neutral = 1, first = 2.
    // Gear/RPM must not block stalled-engine observations; keep missing readings finite for the policy.
    const gear = finite(sample.Physics_gear) ? sample.Physics_gear : 1;
    const rpm = finite(sample.Physics_rpm) ? sample.Physics_rpm : 0;
    if (![...velocity, ...gForce, yawRate, ...controls, speed].every(finite)) {
        return { error: 'Local velocity, g-force XYZ, speed, yaw rate, steering, throttle and brake are required.' };
    }
    if (speed! < 0 || controls[0]! < 0 || controls[0]! > 1
        || controls[1]! < 0 || controls[1]! > 1 || Math.abs(controls[2]!) > 1) return { error: 'Telemetry inputs are outside their valid ranges.' };
    if (referenceLap && !selectLiveMapReference([referenceLap], game, map, car, sample.Graphics_track_grip_status)) {
        return { error: 'Live Map reference lap does not match the current game, car or circuit. Load a matching reference lap in Live Session.' };
    }
    const prepared = inspectDrivingReference(referenceLap, circuitMap);
    if (!prepared.reference) return { error: prepared.error };
    const reference = prepared.reference;
    if (!finite(aggression) || aggression < 0 || aggression > 100) return { error: 'Driving aggression must be between 0 and 100.' };
    const speedTargets = position === null ? null : referenceSpeedTargets(reference, position, aggression);
    // A cyclic encoding keeps the lap boundary continuous. A zero pair means progress is unavailable.
    const lapAngle = position === null ? null : (position % 1) * 2 * Math.PI;
    // Reserve headroom for aggression to raise the target by up to 50%.
    const encodeReferenceSpeed = (value: number | undefined) => finite(value) ? clamp(value / o.speedScale, 0, 1.5) : 0;
    const action = { throttle: controls[0]!, brake: controls[1]!, steering: controls[2]! };
    const sizes = drivingFeatureSizes(config);
    const centerline = position === null || !o.features.includes('centerline') ? null
        : drivingCenterlineInput(circuitMap, game, map, position, config);
    const groups: Record<string, number[]> = {
        localVelocity: (velocity as number[]).map((v) => clamp(v / o.velocityScale)), speed: [clamp(speed! / o.speedScale, 0, 1)],
        game: category(game, o.categoryBits), car: category(car, o.categoryBits), map: category(map, o.categoryBits),
        position: lapAngle === null ? [0, 0] : [Math.sin(lapAngle), Math.cos(lapAngle)],
        controls: controls as number[],
        gear: [clamp((gear - 1) / o.gearScale)], rpm: [clamp(rpm / o.rpmScale, 0, 1)], yawRate: [clamp(yawRate! / o.yawRateScale)],
        gForce: (gForce as number[]).map((v) => clamp(v / o.gForceScale)),
        vision: [],
        centerline: centerline ?? new Array<number>(sizes.centerline).fill(0),
        aggression: [normalizedAggression(aggression)],
        referenceSpeed: [encodeReferenceSpeed(speedTargets?.reference)],
        targetSpeed: [encodeReferenceSpeed(speedTargets?.target)],
    };
    return { observation: {
        capturedAt: frame.capturedAt,
        measuredAt: paired.receivedAt,
        session: JSON.stringify([paired.sessionGeneration, paired.streamGeneration, game, car, map]),
        context: { game, car, map },
        featureEncoding: drivingFeatureEncoding(config),
        features: o.features.flatMap((name) => groups[name]),
        centerlineAvailable: centerline !== null,
        normalizedPosition: position,
        speed: speed!, gear: gear - 1, gearAvailable: gearAvailable(sample.Physics_gear), rpm, controls: action,
        localVelocity: velocity as [number, number, number], yawRate: yawRate!,
        gForce: gForce as [number, number, number],
        reference, aggression, speedTargets,
        offTrack: detectDrivingOffTrack(game, sample, circuitMap),
    } };
}

export interface DrivingReward {
    timing: number; progress: number; impact: number; blockedMotion: BlockedMotionPenalties; onTrack: number; offTrack: number;
    steeringChange: number; throttleChange: number; brakeChange: number; total: number;
    offTrackDetected: boolean | null;
    impactEstimate: DrivingImpact;
    speedComparison: ReferenceSpeedTargets & { aggression: number;
        /** Signed speed in km/h, with reverse motion scored as negative. */
        measured: number;
        /** Integrated speed gap used for scoring, in (km/h)·s. */
        speedGapTime: number;
        /** Change in signed speed over this transition, in m/s². */
        measuredAcceleration: number; referenceAcceleration: number; targetAcceleration: number } | null;
}

export function longitudinalVelocity({ context, localVelocity }: DrivingObservationMetadata): number {
    return localVelocity[context.game === 'iracing' ? 2 : 1];
}

function signedSpeed(observation: DrivingObservationMetadata): number {
    const { speed, gear } = observation;
    return speed > 0 && (gear < 0 || longitudinalVelocity(observation) < 0) ? -speed : speed;
}

function compareReferenceSpeeds(previous: DrivingObservationMetadata, current: DrivingObservationMetadata,
    positionChange: number, measuredSeconds: number): DrivingReward['speedComparison'] {
    if (previous.normalizedPosition === null || current.normalizedPosition === null) return null;
    // Keep both ends of the speed profile on the settings that produced the action.
    const start = referenceSpeedTargets(previous.reference, previous.normalizedPosition, previous.aggression);
    const speeds = referenceSpeedTargets(previous.reference, current.normalizedPosition, previous.aggression);
    const previousSpeed = signedSpeed(previous), currentSpeed = signedSpeed(current);
    const startError = previousSpeed - start.target, endError = currentSpeed - speeds.target;
    const startGap = Math.abs(startError), endGap = Math.abs(endError);
    // Integrate the linearly interpolated error, splitting it at any target crossing.
    const averageGap = startError * endError < 0
        ? (startGap ** 2 + endGap ** 2) / (2 * (startGap + endGap)) : (startGap + endGap) / 2;
    const minimumGap = positionChange > 0 ? 0 : (start.target + speeds.target) / 2;
    const accelerationScale = 3.6 * measuredSeconds;
    return { ...speeds, measured: currentSpeed, aggression: previous.aggression,
        speedGapTime: Math.max(averageGap, minimumGap) * measuredSeconds,
        measuredAcceleration: (currentSpeed - previousSpeed) / accelerationScale,
        referenceAcceleration: (speeds.reference - start.reference) / accelerationScale,
        targetAcceleration: (speeds.target - start.target) / accelerationScale };
}

export function drivingReward(previous: DrivingObservationMetadata, current: DrivingObservationMetadata,
    config = DEFAULT_DRIVING_CONFIG, telemetryImpact?: DrivingImpact,
    controlChanges?: ControlChanges, blockedMotion: BlockedMotionPenalties = { vertical: 0, horizontal: 0 }): DrivingReward {
    const r = config.reward;
    const dt = (current.capturedAt - previous.capturedAt) / 1000;
    if (dt <= 0 || dt > config.runtime.maxTransitionSeconds || previous.session !== current.session) throw new Error('Training transition crossed a session boundary or data gap.');
    const measuredSeconds = (current.measuredAt - previous.measuredAt) / 1000;
    if (!Number.isFinite(measuredSeconds) || measuredSeconds <= 0) throw new Error('Speed timing requires fresh, increasing telemetry timestamps.');
    let positionChange = current.normalizedPosition === null || previous.normalizedPosition === null
        ? 0 : current.normalizedPosition - previous.normalizedPosition;
    if (positionChange < -0.5) positionChange += 1;
    if (positionChange > 0.5) positionChange -= 1;
    if (Math.abs(positionChange) > config.runtime.maxPositionJump) throw new Error('Lap position jumped. Reposition the car and start a new episode.');
    if (previous.reference !== current.reference) throw new Error('Live Map reference changed. Start a new episode.');
    const currentSpeed = signedSpeed(current);
    const movingForward = currentSpeed > 0 && positionChange > 0;
    const forwardProgress = movingForward ? Math.min(positionChange, r.progressLimit) : 0;
    const progressPerSecond = Math.abs(positionChange / measuredSeconds);
    // Half strength at 0.01 lap/second; faster progress approaches 0.25 * progressWeight per lap.
    // Weight by signed distance so extra samples do not earn extra reward at the same rate.
    const signedProgress = positionChange < 0 ? clamp(positionChange, -r.progressLimit, 0) : forwardProgress;
    const distanceReward = 0.25 * r.progressWeight * signedProgress * progressPerSecond / (progressPerSecond + 0.01);
    const stationaryPenalty = -0.25 * r.progressWeight * 0.01 * measuredSeconds;
    // Reversing incurs at least the stationary penalty, even when lap position increases.
    const progress = current.speed < 1 ? stationaryPenalty
        : currentSpeed < 0 ? Math.min(distanceReward, stationaryPenalty) : distanceReward;
    const speedComparison = compareReferenceSpeeds(previous, current, positionChange, measuredSeconds);
    const speedGapTime = speedComparison?.speedGapTime ?? 0;
    const timing = speedGapTime > 0 && r.timingWeight > 0 ? -r.timingWeight * speedGapTime / r.speedTolerance : 0;
    const impactSample = (observation: DrivingObservationMetadata): ImpactSample => ({ measuredAt: observation.measuredAt,
        velocity: [observation.localVelocity[0], longitudinalVelocity(observation)],
        steering: observation.controls.steering, brake: observation.controls.brake });
    const impactEstimate = telemetryImpact ?? detectDrivingImpact(impactSample(previous), impactSample(current));
    const impact = impactEstimate.detected ? -IMPACT_PENALTY_WEIGHT * impactEstimate.confidence * impactEstimate.severity : 0;
    const offTrack = current.offTrack === true ? -OFF_TRACK_PENALTY_PER_SECOND * measuredSeconds : 0;
    // Reward confirmed on-track driving without paying the policy to park or reverse.
    const onTrack = current.offTrack === false && forwardProgress > 0 ? ON_TRACK_REWARD_PER_SECOND * measuredSeconds : 0;
    const changes = controlChanges ?? new DrivingControlChanges().record(previous.controls, current.controls, measuredSeconds * 1000);
    const penalty = (weight: number, change: number) => weight > 0 && change > 0 ? -weight * change : 0;
    const steeringChange = penalty(r.steeringChangeWeight, changes.steering);
    const throttleChange = penalty(r.throttleChangeWeight, changes.throttle);
    const brakeChange = penalty(r.brakeChangeWeight, changes.brake);
    return { timing, progress, impact, impactEstimate, blockedMotion, onTrack, offTrack,
        steeringChange, throttleChange, brakeChange,
        offTrackDetected: current.offTrack,
        speedComparison,
        total: clamp(timing + progress + impact + blockedMotion.vertical + blockedMotion.horizontal
            + onTrack + offTrack + steeringChange + throttleChange + brakeChange,
            -r.totalLimit, r.totalLimit) };
}
