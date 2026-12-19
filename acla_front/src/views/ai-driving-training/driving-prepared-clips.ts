import { isDesktopGame } from 'contexts/DesktopGameContext';
import { ACC_STATUS } from 'data/live-analysis/live-map-data';
import { validateLiveTelemetryRow } from 'data/live-telemetry-dataset';
import type { PreparedDrivingSamplesBridge } from 'common/prepared-driving-samples';
import { DEFAULT_DRIVING_CONFIG, type DrivingModelConfig } from './driving-model-config';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import type { ArchivedDrivingVisionFrame } from './driving-recorded-input-archive';
import { drivingVisionInputs, sameDrivingVisionLabels, validDrivingVisionLabels } from './driving-vision-frame';
import { splitRecordedClips, type ClipSplit, type RecordedSplitClip } from './driving-recorded-split';
import { findRecordedFrameTelemetry, isRecordedClipOutcome, type RecordedClipOutcome, type RecordedDrivingRow,
    type RecordedDrivingSession } from './recorded-driving-session';

export interface PreparedRecordedClip {
    recordingId: string;
    recordingName: string;
    sourceId: string;
    telemetrySourceId: string;
    clipId: string;
    clipLabel?: string;
    clipOutcome?: RecordedClipOutcome;
    startSeconds: number;
    endSeconds: number;
    session: RecordedDrivingSession;
}

export interface PreparedClipFrameMetadata {
    videoSampleTime: number;
    vision?: ArchivedDrivingVisionFrame;
    visionError?: string;
}

export interface PreparedClipFrame extends PreparedClipFrameMetadata {
    image: Blob;
}

export interface PreparedClipConsumer {
    beginClip(clip: PreparedRecordedClip): Promise<void>;
    frame(frame: PreparedClipFrame): Promise<void>;
}

export interface PreparedRecordedClipsSummary {
    frameCount: number;
    visionFrameCount: number;
    clipCount: number;
    labels: string[];
    clipLabels: (string | null)[];
}

type SavedClip = Omit<PreparedRecordedClip, 'session'> & { session: Omit<RecordedDrivingSession, 'rows'> };
type SavedFrame = Omit<PreparedClipFrameMetadata, 'vision'> & { vision?: ArrayBuffer };
type SavedImage = { type: string; bytes: ArrayBuffer };
type ClipIndex = {
    id: string;
    label: string | null;
    outcome?: RecordedClipOutcome;
    rowCount: number;
    rowBatches: number;
    frameCount: number;
    visionFrameCount: number;
    frameBatches: number;
    split: ClipSplit;
};
type ClipInfo = Omit<ClipIndex, 'split'> & RecordedSplitClip & { lastFrame?: number };
type Manifest = { format: typeof FORMAT; version: typeof VERSION; labels: string[]; clips: ClipIndex[] };

const FORMAT = 'recorded-driving-clips';
const VERSION = 1;
const BATCH_SIZE = 128;
const TARGET_BATCH_BYTES = 8 * 1024 * 1024;
// Allow room for the serialized array and entry metadata within Electron's 32 MiB limit.
const MAX_ENTRY_BYTES = 31 * 1024 * 1024;
const invalid = () => new Error('The prepared clips are incomplete or unsupported. Prepare the training samples again.');
const object = (value: unknown): Record<string, unknown> | undefined =>
    value !== null && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const count = (value: unknown): value is number => finite(value) && Number.isSafeInteger(value) && value >= 0;
const string = (value: unknown): value is string => typeof value === 'string' && value.length > 0;
const optionalString = (value: unknown) => value === undefined || typeof value === 'string';
const bytes = (value: unknown): value is ArrayBuffer => Object.prototype.toString.call(value) === '[object ArrayBuffer]';
const partitionName = (value: unknown): value is RecordedEpochPartition => value === 'train' || value === 'validation';
const clipLabel = (label?: string) => label?.trim() || null;

function bridge(): PreparedDrivingSamplesBridge {
    if (!window.preparedDrivingSamples) throw new Error('Saving or opening prepared clips requires the Kestrel desktop app.');
    return window.preparedDrivingSamples;
}

function blobBytes(blob: Blob): Promise<ArrayBuffer> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as ArrayBuffer);
        reader.onerror = () => reject(reader.error ?? invalid());
        reader.readAsArrayBuffer(blob);
    });
}

function validClip(value: unknown): value is SavedClip {
    const clip = object(value);
    const session = object(clip?.session);
    return !!(clip && session && string(clip.clipId) && string(clip.recordingId) && string(clip.recordingName)
        && string(clip.sourceId) && string(clip.telemetrySourceId) && optionalString(clip.clipLabel)
        && (clip.clipOutcome === undefined || isRecordedClipOutcome(clip.clipOutcome))
        && finite(clip.startSeconds) && finite(clip.endSeconds) && clip.startSeconds >= 0 && clip.endSeconds >= clip.startSeconds
        && string(session.id) && isDesktopGame(session.game) && finite(session.durationSeconds) && session.durationSeconds >= 0);
}

function readRow(value: unknown, clip: SavedClip, previous?: RecordedDrivingRow): RecordedDrivingRow {
    const row = object(value);
    const sample = object(row?.sample);
    if (!row || !sample || !count(row.index) || !count(row.segment) || !finite(row.timeSeconds)
        || row.timeSeconds < clip.startSeconds || row.timeSeconds > clip.endSeconds
        || sample.Graphics_analyst_session_time !== row.timeSeconds || !validateLiveTelemetryRow(sample).ok
        || (previous && (row.index !== previous.index + 1 || row.timeSeconds <= previous.timeSeconds || row.segment < previous.segment))) {
        throw invalid();
    }
    return { sample, index: row.index, timeSeconds: row.timeSeconds, segment: row.segment } as RecordedDrivingRow;
}

function summary({ clips, labels }: Manifest): PreparedRecordedClipsSummary {
    return { labels, clipCount: clips.length, frameCount: clips.reduce((sum, clip) => sum + clip.frameCount, 0),
        visionFrameCount: clips.reduce((sum, clip) => sum + clip.visionFrameCount, 0),
        clipLabels: Array.from(new Set(clips.map(({ label }) => label))) };
}

export const MAX_EXTRACTION_WORKERS = 8;
// A merge call copies compressed data in Electron. Yield between groups for progress and cancellation.
const MERGE_BATCHES = 8;

export interface PreparedRecording {
    clips: ClipInfo[];
    labels: string[];
}

export interface PreparedClipOutput {
    append(batch: unknown[]): Promise<void>;
    finishRecording(index: number, recording: PreparedRecording): void;
}

export type OpenPreparedClipWriter = () => Promise<PreparedClipOutput>;

interface PreparationProgress {
    onMerge(completed: number, total: number, workerCount: number): void;
    onPrepare(): void | Promise<void>;
}

/** Batch one recording in the extraction worker. Only bounded batches and the split index leave the worker. */
export function createPreparedClipWriter(append: PreparedClipOutput['append'], active: () => boolean):
    PreparedClipConsumer & { finish(): Promise<PreparedRecording> } {
    const clips: ClipInfo[] = [];
    const ids = new Set<string>();
    let current: ClipInfo | undefined;
    let bounds: SavedClip | undefined;
    let labels: string[] = [];
    let images: SavedImage[] = [];
    let frames: SavedFrame[] = [];
    let frameBytes = 0;
    const flushFrames = async () => {
        if (!frames.length || !active()) return;
        // Keep source pixels in a separate batch so training reads only timestamps, segmentation and depth.
        await append(frames);
        if (!active()) return;
        await append(images);
        current!.frameBatches++;
        frames = [];
        images = [];
        frameBytes = 0;
    };
    return {
        async beginClip(clip) {
            if (!active()) return;
            await flushFrames();
            if (!active()) return;
            const { session: { rows, id, game, durationSeconds }, ...info } = clip;
            bounds = { ...info, session: { id, game, durationSeconds } };
            if (!validClip(bounds) || ids.has(clip.clipId)) throw invalid();
            ids.add(clip.clipId);
            const entry: ClipInfo = { id: clip.clipId, label: clipLabel(clip.clipLabel), outcome: clip.clipOutcome, sourceId: clip.sourceId,
                telemetrySourceId: clip.telemetrySourceId, rowCount: rows.length, rowBatches: 0, frameCount: 0, visionFrameCount: 0,
                frameBatches: 0, startSeconds: clip.startSeconds, endSeconds: clip.endSeconds,
                rows: rows.map(({ index, timeSeconds, segment, sample }) => ({ index, timeSeconds, segment,
                    normalizedPosition: sample.Graphics_normalized_car_position ?? null,
                    live: sample.Graphics_status === ACC_STATUS.ACC_LIVE, vision: false })) };
            current = entry;
            clips.push(entry);
            await append([bounds]);
            let batch: RecordedDrivingRow[] = [];
            let batchBytes = 0;
            let previous: RecordedDrivingRow | undefined;
            for (const row of rows) {
                if (!active()) return;
                previous = readRow(row, bounds, previous);
                const rowBytes = JSON.stringify(previous).length * 3 + 128;
                if (rowBytes > MAX_ENTRY_BYTES) throw new Error('A telemetry row is too large to save.');
                if (batch.length && (batch.length === BATCH_SIZE || batchBytes + rowBytes > TARGET_BATCH_BYTES)) {
                    await append(batch);
                    entry.rowBatches++;
                    batch = [];
                    batchBytes = 0;
                }
                batch.push(previous);
                batchBytes += rowBytes;
            }
            if (batch.length && active()) {
                await append(batch);
                entry.rowBatches++;
            }
        },
        async frame({ videoSampleTime, image, vision, visionError }) {
            if (!active()) return;
            if (!current || !bounds || !finite(videoSampleTime) || videoSampleTime < bounds.startSeconds
                || videoSampleTime > bounds.endSeconds || (current.lastFrame !== undefined && current.lastFrame > videoSampleTime)
                || !optionalString(visionError) || !image.size) throw invalid();
            if (image.size > MAX_ENTRY_BYTES) throw new Error('A video frame is too large to save.');
            if (vision) {
                if (!validDrivingVisionLabels(vision.classNames) || !vision.classNames.length
                    || vision.features.size !== Float32Array.BYTES_PER_ELEMENT * drivingVisionInputs(vision.classNames.length)) throw invalid();
                if (!labels.length) labels = [...vision.classNames];
                if (!sameDrivingVisionLabels(labels, vision.classNames)) throw new Error('Segmentation labels changed during clip preparation.');
            }
            const entryBytes = image.size + (vision?.features.size ?? 0) + (visionError?.length ?? 0) * 3 + 128;
            if (frames.length && (frames.length === BATCH_SIZE || frameBytes + entryBytes > TARGET_BATCH_BYTES)) await flushFrames();
            if (!active()) return;
            const [imageBytes, visionBytes] = await Promise.all([blobBytes(image), vision && blobBytes(vision.features)]);
            if (!active()) return;
            current.lastFrame = videoSampleTime;
            current.frameCount++;
            if (vision) {
                const paired = findRecordedFrameTelemetry(current, videoSampleTime);
                if (paired?.live) paired.vision = true;
                current.visionFrameCount++;
            }
            frames.push({ videoSampleTime, vision: visionBytes, visionError });
            images.push({ type: image.type, bytes: imageBytes });
            frameBytes += entryBytes;
        },
        async finish() {
            await flushFrames();
            return { clips, labels };
        },
    };
}

const clipBatches = (clip: Pick<ClipIndex, 'rowBatches' | 'frameBatches'>) => 1 + clip.rowBatches + clip.frameBatches * 2;

export async function prepareRecordedClips(folder: string, extract: (openWriter: OpenPreparedClipWriter) => Promise<void>,
    random: () => number, active: () => boolean, config: DrivingModelConfig = DEFAULT_DRIVING_CONFIG,
    progress?: PreparationProgress): Promise<PreparedRecordedClipsSummary | null> {
    if (!active()) return null;
    const api = bridge();
    const pending = new Set<string>();
    const recordings: { index: number; token: string; start: number; batches: number; clips: ClipInfo[] }[] = [];
    const ids = new Set<string>();
    let labels: string[] = [];
    let total = 0;
    const begin = async () => {
        const token = await api.begin(folder);
        pending.add(token);
        return token;
    };
    try {
        await extract(async () => {
            const token = await begin();
            let start = 0;
            let written = 0;
            return {
                async append(batch) {
                    await api.append(token, batch);
                    written++;
                },
                finishRecording(index, recording) {
                    if (!active()) return;
                    const { clips } = recording;
                    if (!labels.length) labels = recording.labels;
                    if (recording.labels.length && !sameDrivingVisionLabels(labels, recording.labels)) {
                        throw new Error('Segmentation labels changed during clip preparation.');
                    }
                    for (const clip of clips) {
                        if (ids.has(clip.id)) throw invalid();
                        ids.add(clip.id);
                    }
                    const batches = clips.reduce((sum, clip) => sum + clipBatches(clip), 0);
                    if (written !== start + batches) throw invalid();
                    recordings.push({ index, token, start, batches, clips });
                    start = written;
                    total += batches;
                },
            };
        });
        if (!active()) return null;
        // Completion order can change between runs. Keep the same clip order for both the file and seeded split.
        recordings.sort((a, b) => a.index - b.index);
        if (recordings.some(({ index }, i) => index !== i)) throw invalid();
        const clips = recordings.flatMap(recording => recording.clips);
        if (!clips.some(({ rowCount, frameCount }) => rowCount || frameCount)) {
            throw new Error('The selected clips did not contain video frames or telemetry.');
        }
        const workerCount = pending.size;
        progress?.onMerge(0, total, workerCount);
        if (!active()) return null;
        let token: string;
        if (workerCount === 1) {
            // The only worker already wrote its file in selection order.
            token = recordings[0].token;
            progress?.onMerge(total, total, workerCount);
        } else {
            token = await begin();
            let completed = 0;
            const last = new Map(recordings.map(source => [source.token, source]));
            for (const source of recordings) {
                for (let offset = 0; offset < source.batches;) {
                    if (!active()) return null;
                    const batches = Math.min(MERGE_BATCHES, source.batches - offset);
                    await api.merge(token, source.token, source.start + offset, batches);
                    offset += batches;
                    completed += batches;
                    if (active()) progress?.onMerge(completed, total, workerCount);
                }
                // Free disk space as soon as the last range from each worker is copied.
                if (source === last.get(source.token)) {
                    await api.cancel(source.token);
                    pending.delete(source.token);
                }
            }
        }
        if (!active()) return null;
        await progress?.onPrepare();
        if (!active()) return null;
        const splits = splitRecordedClips(clips, random, config);
        const manifest: Manifest = { format: FORMAT, version: VERSION, labels,
            clips: clips.map(({ id, label, outcome, rowCount, rowBatches, frameCount, visionFrameCount, frameBatches }, index) =>
                ({ id, label, outcome, rowCount, rowBatches, frameCount, visionFrameCount, frameBatches, split: splits[index] })) };
        await api.commit(token, manifest);
        pending.delete(token);
        return summary(manifest);
    } finally {
        // Only commit publishes a file. Discard every other writer, including a partial merge.
        await Promise.all(Array.from(pending, token => api.cancel(token).catch(() => undefined)));
    }
}

function readManifest(value: unknown, batchCount: number): Manifest | null {
    const manifest = object(value);
    if (manifest?.format === undefined && count(manifest?.version)) return null;
    if (!manifest || manifest.format !== FORMAT || manifest.version !== VERSION || !validDrivingVisionLabels(manifest.labels)
        || !Array.isArray(manifest.clips) || !manifest.clips.length) throw invalid();
    const ids = new Set<string>();
    let expectedBatches = 0;
    let hasEntries = false;
    for (const value of manifest.clips) {
        const clip = object(value);
        const split = object(clip?.split);
        if (!clip || !string(clip.id) || ids.has(clip.id) || (clip.label !== null && !string(clip.label))
            || (clip.outcome !== undefined && !isRecordedClipOutcome(clip.outcome))
            || !count(clip.rowBatches) || !count(clip.frameBatches) || !count(clip.rowCount) || !count(clip.frameCount)
            || !count(clip.visionFrameCount) || clip.visionFrameCount > clip.frameCount
            || clip.rowBatches < Math.ceil(clip.rowCount / BATCH_SIZE) || clip.rowBatches > clip.rowCount
            || clip.frameBatches < Math.ceil(clip.frameCount / BATCH_SIZE) || clip.frameBatches > clip.frameCount
            || !split || !partitionName(split.prefix) || (split.cut !== undefined && (!finite(split.cut) || split.cut < 0))) throw invalid();
        ids.add(clip.id);
        hasEntries ||= clip.frameCount > 0 || clip.rowCount > 0;
        expectedBatches += 1 + clip.rowBatches + clip.frameBatches * 2;
    }
    if (!hasEntries || expectedBatches !== batchCount) throw invalid();
    return { format: FORMAT, version: VERSION, labels: manifest.labels, clips: manifest.clips };
}

export async function readPreparedRecordedClipsSummary(folder: string): Promise<PreparedRecordedClipsSummary | null> {
    const api = bridge();
    const file = await api.open(folder);
    if (!file) return null;
    try {
        const manifest = readManifest(file.metadata, file.batchCount);
        return manifest && summary(manifest);
    } finally {
        await api.close(file.token);
    }
}

function readFrame(value: unknown, clip: SavedClip, labels: readonly string[], previous: number): PreparedClipFrameMetadata {
    const frame = object(value);
    if (!frame || !finite(frame.videoSampleTime) || frame.videoSampleTime < clip.startSeconds || frame.videoSampleTime > clip.endSeconds
        || frame.videoSampleTime < previous || !optionalString(frame.visionError)) throw invalid();
    const { videoSampleTime, vision, visionError } = frame as SavedFrame;
    if (vision !== undefined && (!labels.length || !bytes(vision)
        || vision.byteLength !== Float32Array.BYTES_PER_ELEMENT * drivingVisionInputs(labels.length))) throw invalid();
    return { videoSampleTime, visionError, vision: vision && { classNames: labels, features: new Blob([vision]) } };
}

export async function forEachPreparedRecordedClip(folder: string,
    consume: (clip: PreparedRecordedClip, frames: AsyncIterable<PreparedClipFrameMetadata>,
        partition: (seconds: number) => RecordedEpochPartition) => Promise<void>,
    active: () => boolean, onProgress?: (completed: number, total: number) => void): Promise<PreparedRecordedClipsSummary | null> {
    if (!active()) return null;
    const api = bridge();
    const file = await api.open(folder);
    if (!file) return null;
    const read = async (index: number, maxLength = BATCH_SIZE) => {
        // The next batch offset includes skipped images and clips outside this partition.
        onProgress?.(index, file.batchCount);
        if (!active()) return;
        const batch = await api.read(file.token, index);
        if (!active()) return;
        if (!Array.isArray(batch) || !batch.length || batch.length > maxLength) throw invalid();
        return batch;
    };
    try {
        const manifest = readManifest(file.metadata, file.batchCount);
        if (!manifest) return null;
        let batchIndex = 0;
        for (const entry of manifest.clips) {
            if (!active()) return null;
            const header = await read(batchIndex++, 1);
            if (!header) return null;
            const [saved] = header;
            if (!validClip(saved) || saved.clipId !== entry.id || clipLabel(saved.clipLabel) !== entry.label
                || saved.clipOutcome !== entry.outcome) throw invalid();
            const rows: RecordedDrivingRow[] = [];
            for (let index = 0; index < entry.rowBatches && active(); index++) {
                const batch = await read(batchIndex++);
                if (!batch) return null;
                for (const row of batch) rows.push(readRow(row, saved, rows[rows.length - 1]));
            }
            if (!active()) return null;
            if (rows.length !== entry.rowCount) throw invalid();
            const startBatch = batchIndex;
            batchIndex += entry.frameBatches * 2;
            const frames = async function* () {
                let previous = -Infinity;
                let observed = 0;
                let visionFrames = 0;
                for (let index = 0; index < entry.frameBatches && active(); index++) {
                    const batch = await read(startBatch + index * 2);
                    if (!batch) return;
                    for (const value of batch) {
                        if (!active()) return;
                        const frame = readFrame(value, saved, manifest.labels, previous);
                        previous = frame.videoSampleTime;
                        observed++;
                        if (frame.vision) visionFrames++;
                        yield frame;
                    }
                }
                if (active() && (observed !== entry.frameCount || visionFrames !== entry.visionFrameCount)) throw invalid();
            }();
            const { cut, prefix } = entry.split;
            const suffix = prefix === 'train' ? 'validation' : 'train';
            await consume({ ...saved, session: { ...saved.session, rows } }, frames,
                (seconds) => cut === undefined || seconds < cut ? prefix : suffix);
        }
        if (active()) onProgress?.(file.batchCount, file.batchCount);
        return active() ? summary(manifest) : null;
    } finally {
        await api.close(file.token);
    }
}
