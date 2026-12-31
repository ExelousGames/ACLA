import type { DrivingHistoryCapture, DrivingPolicyInput } from './driving-memory';
import { DRIVING_HISTORY_FRAMES, MAX_DRIVING_PLAN_STEPS, drivingFeatureEncoding, isDrivingTargetGear,
    recordedForecastTimes, type DrivingModelConfig } from './driving-model-config';
import type { DrivingObservationMetadata } from './driving-observation';
import type { RecordedManeuverStep } from './driving-policy';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import { restoreRecordedVisionFrame, type ArchivedDrivingVisionFrame, type RecordedInputReads } from './driving-recorded-input-archive';
import type { DrivingReference } from './driving-reference';
import { drivingVisionInputs, sameDrivingVisionLabels, validDrivingVisionLabels } from './driving-vision-frame';
import { isRecordedClipLabels, type RecordedClipLabels } from './recorded-clip-labels';
import { recordedSamplingCategories } from './recorded-driving-balance';
import { isRecordedClipOutcome, type RecordedClipOutcome } from './recorded-driving-session';

type HistoryMetadata = Omit<DrivingHistoryCapture, 'vision'>;

export interface PreparedRecordedFrame {
    recordingId: string;
    recordingName?: string;
    sourceId: string;
    telemetrySourceId?: string;
    clipId?: string;
    clipLabel?: string;
    clipLabels?: RecordedClipLabels;
    clipOutcome?: RecordedClipOutcome;
    videoSeconds: number;
    sampleSeconds?: number;
    clipStartSeconds?: number;
    clipEndSeconds?: number;
    videoSampleTime?: number;
    telemetryIndex?: number;
    startsRange: boolean;
    historyOnly: boolean;
    observation?: DrivingObservationMetadata;
    /** Recorded reference for clip evaluation. Never part of the policy observation. */
    trajectoryLocalVelocity?: readonly [number, number, number];
    history?: HistoryMetadata;
    vision?: ArchivedDrivingVisionFrame;
    error?: string;
    visionError?: string;
}

export interface PreparedRecordedInput {
    frame: number;
    history: number[];
}

export interface PreparedRecordedTarget {
    step: number;
    frame: number;
}

/** Legacy archive payload. QR-SAC recomputes returns from telemetry and aligned targets. */
type PreparedRecordedSac = { reward: number; plan: readonly RecordedManeuverStep[] };

export interface PreparedRecordedSample {
    partition: RecordedEpochPartition;
    input: PreparedRecordedInput;
    startSeconds: number;
    endSeconds: number;
    targets: PreparedRecordedTarget[];
    sac?: PreparedRecordedSac;
}

export interface PreparedRecordedSamples {
    frames: PreparedRecordedFrame[];
    labels: string[];
    clipLabels?: (string | null)[];
    /** Split assignments in frame order. Null marks frames omitted from both partitions. */
    partitions: (RecordedEpochPartition | null)[];
    samples: PreparedRecordedSample[];
}

export async function readPreparedRecordedInput(frames: readonly PreparedRecordedFrame[], input: PreparedRecordedInput,
    reads: RecordedInputReads = new Map()): Promise<DrivingPolicyInput> {
    const read = (index: number) => restoreRecordedVisionFrame(frames[index].vision!, reads);
    const observation = frames[input.frame].observation!;
    const [vision, history] = await Promise.all([
        read(input.frame),
        Promise.all(input.history.map(async (index) => {
            const { capturedAt, features } = (frames[index].history ?? frames[index].observation)!;
            return { capturedAt, features: features.slice(), vision: await read(index) };
        })),
    ]);
    return { vision, history, features: observation.features.slice(),
        recurrent: { capturedAt: observation.capturedAt, episode: observation.reference } };
}

export interface PreparedRecordedSamplesSummary { sampleCount: number; labels: string[] }
type SavedReference = Omit<DrivingReference, 'targetSpeeds'> & { speedProfiles: [number, readonly number[]][] };
type SavedManifest = PreparedRecordedSamplesSummary & {
    version: typeof VERSION;
    key: string;
    frameCount: number;
    references: unknown[];
    clipLabels?: (string | null)[];
    partitions: PreparedRecordedSamples['partitions'];
};
type SavedObservation<T extends HistoryMetadata> = Omit<T, 'reference'> & { reference: number };
type SavedFrame = Omit<PreparedRecordedFrame, 'observation' | 'history' | 'vision' | 'sampleSeconds' | 'clipStartSeconds' | 'clipEndSeconds'> & {
    observation?: SavedObservation<DrivingObservationMetadata>;
    history?: SavedObservation<HistoryMetadata>;
    vision?: ArrayBuffer | number;
};

const VERSION = 7;
const FRAME_BATCH_SIZE = 16;
const SAMPLE_BATCH_SIZE = 128;
const invalidSamples = () => new Error('The prepared training samples are incomplete or unsupported. Select the original annotations and click Start to rebuild them.');
const incompatibleSamples = () => new Error('The prepared training samples were made with different settings. Select the original annotations and click Start to rebuild them.');

/** Settings used to assemble and split the recorded examples. */
export function recordedPreparationKey(config: DrivingModelConfig): string {
    const { runtime } = config;
    return JSON.stringify([drivingFeatureEncoding(config), config.aggression, recordedForecastTimes(config),
        runtime.maxTransitionSeconds, runtime.maxPositionJump, config.learning.discount, config.learning.discountIntervalSeconds]);
}

function matchesPreparationKey(saved: string, expected: string): boolean {
    if (saved === expected) return true;
    // Older archives included the model's reward settings. Training recomputes scores from telemetry.
    try {
        const fields = JSON.parse(saved);
        if (!Array.isArray(fields) || fields.length !== 8 || !object(fields[5])) return false;
        fields.splice(5, 1);
        return JSON.stringify(fields) === expected;
    } catch { return false; }
}

function bridge() {
    if (!window.preparedDrivingSamples) throw new Error('Saving prepared training samples requires the Kestrel desktop app.');
    return window.preparedDrivingSamples;
}

function archiveReferences() {
    const references: SavedReference[] = [];
    const indices = new Map<DrivingReference, number>();
    const archive = <T extends HistoryMetadata>(observation: T): SavedObservation<T> => {
        const { reference, ...metadata } = observation;
        let index = indices.get(reference);
        if (index === undefined) {
            index = references.length;
            indices.set(reference, index);
            references.push({ points: reference.points, length: reference.length, speedProfiles: [] });
        }
        const { speedProfiles } = references[index];
        if ('aggression' in metadata && typeof metadata.aggression === 'number') {
            const { aggression } = metadata;
            if (!speedProfiles.some(([value]) => value === aggression)) speedProfiles.push([aggression, reference.targetSpeeds(aggression)]);
        }
        return { ...metadata, reference: index };
    };
    return { references, archive };
}

async function visionBytes(vision: ArchivedDrivingVisionFrame, labels: readonly string[]): Promise<ArrayBuffer> {
    if (!sameDrivingVisionLabels(vision.classNames, labels)) throw invalidSamples();
    const { features } = await restoreRecordedVisionFrame(vision);
    return features.buffer as ArrayBuffer;
}

export async function savePreparedRecordedSamples(folder: string, key: string, samples: PreparedRecordedSamples,
    active = () => true): Promise<PreparedRecordedSamplesSummary | null> {
    if (!active()) return null;
    const api = bridge();
    const { references, archive } = archiveReferences();
    const { frames, labels, clipLabels, partitions, samples: windows } = samples;
    const sampleCount = windows.length;
    if (!validDrivingVisionLabels(labels) || !validPartitions(partitions, frames.length)
        || frames.some(frame => (frame.clipOutcome !== undefined && !isRecordedClipOutcome(frame.clipOutcome))
            || (frame.clipLabels !== undefined && !isRecordedClipLabels(frame.clipLabels)))
        || !validSamples(windows, partitions, frames)) throw invalidSamples();
    const visionIndices = new WeakMap<ArchivedDrivingVisionFrame, number>();
    const writeFrame = async (index: number): Promise<SavedFrame> => {
        const { observation, history, vision, sampleSeconds: _, clipStartSeconds: __, clipEndSeconds: ___, ...frame } = frames[index];
        const saved: SavedFrame = { ...frame, observation: observation && archive(observation), history: history && archive(history) };
        if (vision) {
            const prior = visionIndices.get(vision);
            if (prior === undefined) {
                visionIndices.set(vision, index);
                saved.vision = await visionBytes(vision, labels);
            } else {
                saved.vision = prior;
            }
        }
        return saved;
    };

    const token = await api.begin(folder);
    let committed = false;
    try {
        for (let offset = 0; offset < frames.length && active(); offset += FRAME_BATCH_SIZE) {
            const batch = await Promise.all(Array.from({ length: Math.min(FRAME_BATCH_SIZE, frames.length - offset) },
                (_, index) => writeFrame(offset + index)));
            if (!active()) return null;
            await api.append(token, batch);
        }
        for (let offset = 0; offset < windows.length && active(); offset += SAMPLE_BATCH_SIZE) {
            await api.append(token, windows.slice(offset, offset + SAMPLE_BATCH_SIZE));
        }
        if (!active()) return null;
        const metadata: SavedManifest = {
            version: VERSION, key, sampleCount, labels, frameCount: frames.length, references, clipLabels, partitions,
        };
        await api.commit(token, metadata);
        committed = true;
        return { sampleCount, labels };
    } finally {
        if (!committed) await api.cancel(token).catch(() => undefined);
    }
}

function object(value: unknown): Record<string, unknown> | undefined {
    return value !== null && typeof value === 'object' ? value as Record<string, unknown> : undefined;
}
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const count = (value: unknown): value is number => finite(value) && Number.isSafeInteger(value) && value >= 0;
const optionalString = (value: unknown) => value === undefined || typeof value === 'string';
const finiteArray = (value: unknown): value is number[] => Array.isArray(value) && value.every(finite);

function validPartitions(value: unknown, frameCount: number): value is PreparedRecordedSamples['partitions'] {
    if (!Array.isArray(value) || value.length !== frameCount) return false;
    for (const partition of value) {
        if (partition !== null && partition !== 'train' && partition !== 'validation') return false;
    }
    return true;
}

function validAction(value: unknown): boolean {
    const action = object(value);
    return Boolean(action && isDrivingTargetGear(action.gear as number)
        && finite(action.pedal) && Math.abs(action.pedal) <= 1 && finite(action.steering) && Math.abs(action.steering) <= 1);
}

function validSamples(value: unknown, partitions: PreparedRecordedSamples['partitions'],
    frames: readonly PreparedRecordedFrame[]): value is PreparedRecordedSample[] {
    if (!Array.isArray(value) || !value.length) return false;
    for (const entry of value) {
        const sample = object(entry);
        if (!sample || (sample.partition !== 'train' && sample.partition !== 'validation')
            || !finite(sample.startSeconds) || !finite(sample.endSeconds) || sample.endSeconds <= sample.startSeconds
            || !Array.isArray(sample.targets) || !sample.targets.length) return false;
        const samePartition = (index: unknown): index is number => count(index) && partitions[index] === sample.partition;
        const validInput = (value: unknown) => {
            const input = object(value);
            if (!input || !samePartition(input.frame) || !Array.isArray(input.history)
                || input.history.length !== DRIVING_HISTORY_FRAMES) return false;
            const frame = frames[input.frame];
            if (!frame.observation || !frame.vision || frame.historyOnly) return false;
            let previous = -1;
            for (const index of input.history) {
                if (!samePartition(index) || index <= previous || index >= input.frame) return false;
                const prior = frames[index];
                const capture = prior.history ?? prior.observation;
                if (!prior.vision || capture?.features?.length !== frame.observation.features.length) return false;
                previous = index;
            }
            return true;
        };
        if (!validInput(sample.input)) return false;
        const origin = (sample.input as PreparedRecordedInput).frame;
        let consecutiveTargets = 0;
        let lastStep = -1;
        let lastFrame = origin;
        for (const entry of sample.targets) {
            const target = object(entry);
            if (!target || !count(target.step) || target.step <= lastStep || target.step >= MAX_DRIVING_PLAN_STEPS
                || !samePartition(target.frame) || target.frame <= origin || target.frame < lastFrame
                || !frames[target.frame].observation || frames[target.frame].historyOnly) return false;
            if (target.step === consecutiveTargets && target.frame > lastFrame) consecutiveTargets++;
            lastStep = target.step;
            lastFrame = target.frame;
        }
        if (sample.sac === undefined) continue;
        const sac = object(sample.sac);
        if (sample.partition !== 'train' || !sac || !finite(sac.reward)
            || !Array.isArray(sac.plan) || !sac.plan.length || sac.plan.length > consecutiveTargets) return false;
        for (let index = 0; index < sac.plan.length; index++) {
            const step = object(sac.plan[index]);
            if (!step || step.step !== index || !validAction(step.action) || !finite(step.speedKmh)
                || !finiteArray(step.localVelocity) || step.localVelocity.length !== 3) return false;
        }
    }
    return true;
}

function readManifest(metadata: unknown, batchCount: number): SavedManifest {
    const saved = object(metadata);
    if (!saved || saved.version !== VERSION || typeof saved.key !== 'string'
        || !count(saved.sampleCount) || !saved.sampleCount || !count(saved.frameCount) || saved.sampleCount > saved.frameCount
        || batchCount !== Math.ceil(saved.frameCount / FRAME_BATCH_SIZE) + Math.ceil(saved.sampleCount / SAMPLE_BATCH_SIZE)
        || !validDrivingVisionLabels(saved.labels)
        || !Array.isArray(saved.references)) throw invalidSamples();
    const { version, key, sampleCount, labels, frameCount, references, clipLabels, partitions } = saved;
    if (clipLabels !== undefined && (!Array.isArray(clipLabels)
        || clipLabels.some(label => label !== null && (typeof label !== 'string' || !label.trim())))) throw invalidSamples();
    if (!validPartitions(partitions, frameCount)) throw invalidSamples();
    return { version, key, sampleCount, labels, frameCount, references, clipLabels, partitions };
}

export async function readPreparedRecordedSamplesSummary(folder: string, key: string): Promise<PreparedRecordedSamplesSummary | null> {
    const api = bridge();
    const file = await api.open(folder);
    if (!file) return null;
    try {
        const { key: savedKey, sampleCount, labels } = readManifest(file.metadata, file.batchCount);
        return matchesPreparationKey(savedKey, key) ? { sampleCount, labels } : null;
    } finally {
        await api.close(file.token);
    }
}

function restoreReferences(stored: unknown[]): DrivingReference[] {
    return stored.map((entry) => {
        const saved = object(entry);
        if (!saved || !finite(saved.length) || saved.length <= 0 || !Array.isArray(saved.points) || saved.points.length < 2
            || !Array.isArray(saved.speedProfiles)) throw invalidSamples();
        const { points, length, speedProfiles } = saved as SavedReference;
        if (points.some((point, index) => !point || !finite(point.position) || !finite(point.speed)
            || point.position < 0 || point.position > 1 || point.speed < 0
            || (index > 0 && point.position <= points[index - 1].position))) throw invalidSamples();
        for (const profile of speedProfiles) {
            if (!Array.isArray(profile) || profile.length !== 2 || !finite(profile[0]) || profile[0] < 0 || profile[0] > 100
                || !finiteArray(profile[1]) || profile[1].length !== points.length) {
                throw invalidSamples();
            }
        }
        const profiles = new Map(speedProfiles);
        return { points, length, targetSpeeds: (aggression) => {
            const speeds = profiles.get(aggression);
            if (!speeds) throw invalidSamples();
            return speeds;
        } };
    });
}

function restoreObservation(value: unknown, references: DrivingReference[], history: true): HistoryMetadata;
function restoreObservation(value: unknown, references: DrivingReference[], history?: false): DrivingObservationMetadata;
function restoreObservation(value: unknown, references: DrivingReference[], history?: boolean): HistoryMetadata | DrivingObservationMetadata {
    const saved = object(value);
    const context = object(saved?.context);
    if (!saved || !count(saved.reference) || !references[saved.reference] || !finite(saved.capturedAt) || !finite(saved.measuredAt)
        || !finiteArray(saved.features) || !saved.features.length
        || typeof saved.session !== 'string' || !context || typeof context.game !== 'string'
        || typeof context.car !== 'string' || typeof context.map !== 'string') throw invalidSamples();
    const reference = references[saved.reference];
    if (history) {
        const { capturedAt, measuredAt, session, context, features } = saved as SavedObservation<HistoryMetadata>;
        return { capturedAt, measuredAt, session, context, reference, features };
    }
    const controls = object(saved.controls);
    if (typeof saved.featureEncoding !== 'string'
        || !finiteArray(saved.localVelocity) || saved.localVelocity.length !== 3 || !finiteArray(saved.gForce) || saved.gForce.length !== 3
        || ![saved.speed, saved.yawRate, saved.gear, saved.rpm, saved.aggression].every(finite)
        || (saved.normalizedPosition !== null && !finite(saved.normalizedPosition))
        || !controls || ![controls.throttle, controls.brake, controls.steering].every(finite)) throw invalidSamples();
    return { ...saved as SavedObservation<DrivingObservationMetadata>, reference };
}

function restoreVision(bytes: unknown, labels: string[]): ArchivedDrivingVisionFrame {
    if (!labels.length || Object.prototype.toString.call(bytes) !== '[object ArrayBuffer]') throw invalidSamples();
    const features = new Uint8Array(bytes as ArrayBuffer);
    if (features.byteLength !== Float32Array.BYTES_PER_ELEMENT * drivingVisionInputs(labels.length)) throw invalidSamples();
    return { classNames: labels, features: new Blob([features]) };
}

function restoreFrame(value: unknown, references: DrivingReference[], labels: string[],
    preceding: readonly PreparedRecordedFrame[]): PreparedRecordedFrame {
    const saved = object(value);
    if (!saved || typeof saved.recordingId !== 'string' || typeof saved.sourceId !== 'string' || !finite(saved.videoSeconds)
        || (saved.videoSampleTime !== undefined && !finite(saved.videoSampleTime))
        || !optionalString(saved.recordingName) || !optionalString(saved.telemetrySourceId)
        || !optionalString(saved.clipId) || !optionalString(saved.clipLabel)
        || (saved.clipLabels !== undefined && !isRecordedClipLabels(saved.clipLabels))
        || (saved.clipOutcome !== undefined && !isRecordedClipOutcome(saved.clipOutcome))
        || !optionalString(saved.error) || !optionalString(saved.visionError)
        || (saved.trajectoryLocalVelocity !== undefined
            && (!finiteArray(saved.trajectoryLocalVelocity) || saved.trajectoryLocalVelocity.length !== 3))
        || typeof saved.startsRange !== 'boolean' || typeof saved.historyOnly !== 'boolean'
        || (saved.telemetryIndex !== undefined && !count(saved.telemetryIndex))) throw invalidSamples();
    const { recordingId, recordingName, sourceId, telemetrySourceId, clipId, clipLabel, clipLabels, clipOutcome, videoSeconds, videoSampleTime, telemetryIndex,
        startsRange, historyOnly, observation, trajectoryLocalVelocity, history, vision, error, visionError } = saved as SavedFrame;
    let restoredVision: ArchivedDrivingVisionFrame | undefined;
    if (typeof vision === 'number') {
        restoredVision = count(vision) ? preceding[vision]?.vision : undefined;
        if (!restoredVision) throw invalidSamples();
    } else if (vision !== undefined) {
        restoredVision = restoreVision(vision, labels);
    }
    if (history !== undefined && (!historyOnly || observation !== undefined || !restoredVision)) throw invalidSamples();
    return { recordingId, recordingName, sourceId, telemetrySourceId, clipId, clipLabel, clipLabels, clipOutcome, videoSeconds, videoSampleTime, telemetryIndex,
        startsRange, historyOnly, error, visionError, vision: restoredVision, trajectoryLocalVelocity,
        observation: observation === undefined ? undefined : restoreObservation(observation, references),
        history: history === undefined ? undefined : restoreObservation(history, references, true) };
}

export function preparedRecordedLabelsMatch(prepared: readonly string[], configured: readonly string[]): boolean {
    return !prepared.length || !configured.length || sameDrivingVisionLabels(prepared, configured);
}

export async function loadPreparedRecordedSamples(folder: string, key: string,
    active = () => true, onProgress?: (completed: number, total: number) => void): Promise<(PreparedRecordedSamples & PreparedRecordedSamplesSummary) | null> {
    if (!active()) return null;
    const api = bridge();
    const file = await api.open(folder);
    if (!file) return null;
    try {
        const manifest = readManifest(file.metadata, file.batchCount);
        if (!matchesPreparationKey(manifest.key, key)) throw incompatibleSamples();
        if (!active()) return null;
        onProgress?.(0, file.batchCount);
        const { labels, frameCount, sampleCount, clipLabels, partitions } = manifest;
        const references = restoreReferences(manifest.references);
        const frames: PreparedRecordedFrame[] = [];
        const frameBatchCount = Math.ceil(frameCount / FRAME_BATCH_SIZE);
        for (let index = 0; index < frameBatchCount && active(); index++) {
            const batch = await api.read(file.token, index);
            if (!active()) return null;
            if (!Array.isArray(batch) || batch.length !== Math.min(FRAME_BATCH_SIZE, frameCount - frames.length)) throw invalidSamples();
            for (const frame of batch) frames.push(restoreFrame(frame, references, labels, frames));
            onProgress?.(index + 1, file.batchCount);
        }
        const samples: PreparedRecordedSample[] = [];
        for (let index = frameBatchCount; index < file.batchCount && active(); index++) {
            const batch = await api.read(file.token, index);
            if (!active()) return null;
            if (!Array.isArray(batch) || batch.length !== Math.min(SAMPLE_BATCH_SIZE, sampleCount - samples.length)
                || !validSamples(batch, partitions, frames)) throw invalidSamples();
            samples.push(...batch);
            onProgress?.(index + 1, file.batchCount);
        }
        if (!active()) return null;
        // Older summaries omitted blank fields on partially labeled clips.
        // Keep their entries for clips that have no aligned sample origins.
        const coverage = clipLabels && new Set(clipLabels);
        if (coverage) {
            for (const { input } of samples) {
                const frame = frames[input.frame];
                for (const label of recordedSamplingCategories(frame.clipLabels, frame.clipLabel)) coverage.add(label);
            }
        }
        return { labels, frames, sampleCount, clipLabels: coverage && Array.from(coverage), partitions, samples };
    } finally {
        await api.close(file.token);
    }
}
