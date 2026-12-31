import { isDesktopGame } from 'contexts/DesktopGameContext';
import { ACC_STATUS } from 'data/live-analysis/live-map-data';
import { validateLiveTelemetryRow } from 'data/live-telemetry-dataset';
import type { PreparedDrivingSamplesBridge } from 'common/prepared-driving-samples';
import { DEFAULT_DRIVING_CONFIG, type DrivingModelConfig } from './driving-model-config';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import type { ArchivedDrivingVisionFrame } from './driving-recorded-input-archive';
import { drivingVisionInputs, sameDrivingVisionLabels, validDrivingVisionLabels } from './driving-vision-frame';
import { splitRecordedClips, type ClipSplit, type RecordedSplitClip } from './driving-recorded-split';
import { isRecordedClipLabels, RECORDED_LABEL_DIMENSIONS, recordedClipLabels, type RecordedClipLabels } from './recorded-clip-labels';
import { recordedSamplingCategories } from './recorded-driving-balance';
import { findRecordedFrameTelemetry, isRecordedClipOutcome, type RecordedClipOutcome, type RecordedDrivingRow,
    type RecordedDrivingSession } from './recorded-driving-session';
import type { TrainingRange } from './RecordedTrainingRanges';

export interface PreparedRecordedClip {
    recordingId: string;
    recordingName: string;
    sourceId: string;
    telemetrySourceId: string;
    clipId: string;
    clipLabel?: string;
    clipLabels?: RecordedClipLabels;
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
    clipLabels: string[];
}

type SavedClip = Omit<PreparedRecordedClip, 'session'> & { session: Omit<RecordedDrivingSession, 'rows'> };
type SavedFrame = Omit<PreparedClipFrameMetadata, 'vision'> & { vision?: ArrayBuffer };
type SavedImage = { type: string; bytes: ArrayBuffer };
type ClipIndex = {
    id: string;
    label: string | null;
    clipLabels?: RecordedClipLabels;
    outcome?: RecordedClipOutcome;
    rowCount: number;
    rowBatches: number;
    frameCount: number;
    visionFrameCount: number;
    frameBatches: number;
    split: ClipSplit;
};
type ClipInfo = Omit<ClipIndex, 'split'> & RecordedSplitClip & { lastFrame?: number };
type Manifest = { format: typeof FORMAT; version: typeof VERSION; splitVersion?: number; labels: string[]; clips: ClipIndex[] };

const FORMAT = 'recorded-driving-clips';
const VERSION = 1;
// Earlier splits used a single fallback for blank annotations. Session files can be reused.
const SPLIT_VERSION = 2;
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
const sameClipLabels = (a?: RecordedClipLabels, b?: RecordedClipLabels) =>
    a === b || (!!a && !!b && RECORDED_LABEL_DIMENSIONS.every(key => a[key] === b[key]));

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
        && (clip.clipLabels === undefined || isRecordedClipLabels(clip.clipLabels))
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
    const clipLabels = new Set<string>();
    for (const clip of clips) {
        for (const label of recordedSamplingCategories(clip.clipLabels, clip.label)) clipLabels.add(label);
    }
    return { labels, clipCount: clips.length, frameCount: clips.reduce((sum, clip) => sum + clip.frameCount, 0),
        visionFrameCount: clips.reduce((sum, clip) => sum + clip.visionFrameCount, 0),
        clipLabels: Array.from(clipLabels) };
}

export const MAX_EXTRACTION_WORKERS = 8;

export interface PreparedRecording {
    clips: ClipInfo[];
    labels: string[];
}

export interface PreparedClipOutput {
    append(batch: unknown[]): Promise<void>;
    finishRecording(recording: PreparedRecording): Promise<void>;
}

export type OpenPreparedClipWriter = (index: number) => Promise<PreparedClipOutput>;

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
            const entry: ClipInfo = { id: clip.clipId, label: clipLabel(clip.clipLabel), clipLabels: clip.clipLabels,
                outcome: clip.clipOutcome, sourceId: clip.sourceId,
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

const dataBatches = (clips: readonly Omit<ClipIndex, 'split'>[]) => clips.reduce((sum, clip) => sum + clipBatches(clip), 0);
// Store the timing/vision rows separately from the bounded manifest. A new split never needs the source pixels.
const SPLIT_BATCH_ROWS = 32768;
const SESSION_FORMAT = 'recorded-driving-session';
type SavedSession = { key: string; revision: string };
type SessionClip = Omit<ClipInfo, 'rows' | 'lastFrame'> & { requestedEnd?: number };
type SessionManifest = SavedSession & { format: typeof SESSION_FORMAT; version: typeof VERSION; labels: string[]; clips: SessionClip[] };
type SessionRef = SavedSession & { clipCount: number };
type ArchiveFile = NonNullable<Awaited<ReturnType<PreparedDrivingSamplesBridge['open']>>>;

function readSession(file: ArchiveFile, key: string): SessionManifest | null {
    const saved = object(file.metadata);
    if (!saved || saved.format !== SESSION_FORMAT || saved.version !== VERSION || saved.key !== key || !string(saved.revision)
        || !validDrivingVisionLabels(saved.labels) || !Array.isArray(saved.clips) || !saved.clips.length) return null;
    let batches = 0;
    for (const value of saved.clips) {
        const clip = object(value);
        if (!validClipIndex(clip) || !string(clip.sourceId) || !string(clip.telemetrySourceId)
            || !finite(clip.startSeconds) || !finite(clip.endSeconds) || clip.endSeconds < clip.startSeconds
            || (clip.requestedEnd !== undefined && (!finite(clip.requestedEnd) || clip.requestedEnd < clip.endSeconds))) return null;
        batches += clipBatches(clip) + Math.ceil(clip.rowCount / SPLIT_BATCH_ROWS);
    }
    return batches === file.batchCount ? saved as SessionManifest : null;
}

async function readSplitClips(folder: string, session: SessionManifest, active: () => boolean) {
    const api = bridge();
    const file = await api.open(folder, session.key);
    if (!file) throw invalid();
    try {
        if (readSession(file, session.key)?.revision !== session.revision) throw invalid();
        const clips: ClipInfo[] = [];
        let batch = dataBatches(session.clips);
        for (const clip of session.clips) {
            const rows: ClipInfo['rows'] = [];
            while (rows.length < clip.rowCount) {
                if (!active()) return [];
                const values = await api.read(file.token, batch++);
                if (values.length !== Math.min(SPLIT_BATCH_ROWS, clip.rowCount - rows.length)) throw invalid();
                for (const value of values) {
                    const row = object(value);
                    if (!row || !count(row.index) || !finite(row.timeSeconds) || !count(row.segment)
                        || typeof row.vision !== 'boolean' || !(row.normalizedPosition === null || finite(row.normalizedPosition))) throw invalid();
                    rows.push(row as ClipInfo['rows'][number]);
                }
            }
            clips.push({ ...clip, rows });
        }
        return clips;
    } finally {
        await api.close(file.token);
    }
}

async function readDataset(folder: string) {
    const api = bridge();
    const file = await api.open(folder, 'dataset');
    if (!file) return null;
    try {
        const manifest = readManifest(file.metadata);
        if (!manifest || file.batchCount !== 1) throw invalid();
        const sessions = await api.read(file.token, 0) as SessionRef[];
        const keys = new Set<string>();
        let clips = 0;
        for (const session of sessions) {
            if (!session || !string(session.key) || keys.has(session.key) || !string(session.revision)
                || !count(session.clipCount) || !session.clipCount) throw invalid();
            keys.add(session.key);
            clips += session.clipCount;
        }
        if (clips !== manifest.clips.length) throw invalid();
        return { manifest, sessions };
    } finally {
        await api.close(file.token);
    }
}

export interface PreparedClipSelection {
    sessions: string[];
    excluded: string[];
    annotations?: ReadonlyMap<string, readonly TrainingRange[]>;
}

// Reuse a legacy archive when the same label is now stored under its dimension.
function annotationsMatch(clips: SessionClip[], annotations: readonly TrainingRange[]): boolean {
    return clips.length === annotations.length && clips.every((clip, index) => {
        const annotation = annotations[index];
        return clip.startSeconds === annotation.start && (clip.requestedEnd ?? clip.endSeconds) === annotation.end
            && clip.outcome === annotation.outcome
            && sameClipLabels(recordedClipLabels(clip.clipLabels, clip.label), recordedClipLabels(annotation.labels, annotation.label));
    });
}

export async function prepareRecordedClips(folder: string, selection: PreparedClipSelection,
    extract: (openWriter: OpenPreparedClipWriter, missing: ReadonlySet<string>) => Promise<void>,
    random: () => number, active: () => boolean, config: DrivingModelConfig = DEFAULT_DRIVING_CONFIG,
    options?: { rebuildSplit?: boolean; onPrepare(extracted: number, reused: number, splitting: boolean): void | Promise<void> }
): Promise<PreparedRecordedClipsSummary | null> {
    if (!active()) return null;
    const api = bridge();
    const previous = await readDataset(folder);
    const selected = new Set(selection.sessions);
    const excluded = new Set(selection.excluded);
    const saved = new Map<string, SessionManifest>();
    for (const key of await api.listSessions(folder)) {
        if (!active()) return null;
        if (excluded.has(key)) continue;
        const file = await api.open(folder, key);
        if (!file) continue;
        try {
            const session = readSession(file, key);
            const annotations = selection.annotations?.get(key);
            if (session && (!annotations || annotationsMatch(session.clips, annotations))) saved.set(key, session);
        } finally {
            await api.close(file.token);
        }
    }
    const missing = Array.from(selected).filter(key => !saved.has(key));
    // Keep the established order when the folder is reopened or only the new sources are present.
    const keys = new Set(previous?.sessions.map(source => source.key));
    selected.forEach(key => keys.add(key));
    saved.forEach((_, key) => keys.add(key));
    const order = Array.from(keys).filter(key => selected.has(key) || saved.has(key));
    if (!order.length && (excluded.size || previous)) throw new Error('Select at least one training annotation with footage.');
    const reused = saved.size;
    const pending = new Set<string>();
    const begin = async (key: string) => {
        const token = await api.begin(folder, key);
        pending.add(token);
        return token;
    };
    const extracted = new Map<string, ClipInfo[]>();
    try {
        if (!active()) return null;
        if (missing.length) await extract(async index => {
            const key = missing[index];
            const token = await begin(key);
            let written = 0;
            return {
                async append(batch) {
                    await api.append(token, batch);
                    written++;
                },
                async finishRecording({ clips, labels }) {
                    if (!active()) return;
                    if (!clips.some(({ rowCount, frameCount }) => rowCount || frameCount)) {
                        throw new Error('The selected clips did not contain video frames or telemetry.');
                    }
                    if (written !== dataBatches(clips)) throw invalid();
                    const entries: SessionClip[] = [];
                    const ranges = selection.annotations?.get(key);
                    for (const { rows, lastFrame: _, ...clip } of clips) {
                        // Extraction clamps the end to available media. Keep the requested time for cache comparisons.
                        const requestedEnd = ranges?.[entries.length]?.end;
                        entries.push(requestedEnd !== undefined && requestedEnd > clip.endSeconds ? { ...clip, requestedEnd } : clip);
                        for (let start = 0; start < rows.length; start += SPLIT_BATCH_ROWS) {
                            if (!active()) return;
                            await api.append(token, rows.slice(start, start + SPLIT_BATCH_ROWS));
                        }
                    }
                    if (!active()) return;
                    // Bind the split to this exact revision of the saved session.
                    const session: SessionManifest = { key, revision: token, format: SESSION_FORMAT, version: VERSION, labels, clips: entries };
                    await api.commit(token, session);
                    pending.delete(token);
                    saved.set(key, session);
                    extracted.set(key, clips);
                },
            };
        }, new Set(missing));
        if (!active()) return null;
        if (extracted.size !== missing.length) throw invalid();
        const unchanged = previous?.manifest.splitVersion === SPLIT_VERSION && !options?.rebuildSplit
            && !missing.length && previous.sessions.length === order.length
            && previous.sessions.every(({ key, revision }, index) => key === order[index] && saved.get(key)?.revision === revision);
        await options?.onPrepare(missing.length, reused, !unchanged && order.length > 0);
        if (!active() || !order.length) return null; // No session files: the caller can still train from a legacy archive.
        if (unchanged) return summary(previous.manifest);

        const sessions: SessionRef[] = [];
        const clips: ClipInfo[] = [];
        let labels: string[] = [];
        for (const key of order) {
            const session = saved.get(key)!;
            if (!labels.length) labels = session.labels;
            if (session.labels.length && !sameDrivingVisionLabels(labels, session.labels)) {
                throw new Error('Segmentation labels changed during clip preparation.');
            }
            sessions.push({ key, revision: session.revision, clipCount: session.clips.length });
            clips.push(...(extracted.get(key) ?? await readSplitClips(folder, session, active)));
            if (!active()) return null;
        }
        if (new Set(clips.map(clip => clip.id)).size !== clips.length) throw invalid();
        const splits = splitRecordedClips(clips, random, config);
        const manifest: Manifest = { format: FORMAT, version: VERSION, splitVersion: SPLIT_VERSION, labels,
            clips: clips.map(({ id, label, clipLabels, outcome, rowCount, rowBatches, frameCount, visionFrameCount, frameBatches }, index) =>
                ({ id, label, clipLabels, outcome, rowCount, rowBatches, frameCount, visionFrameCount, frameBatches, split: splits[index] })) };
        const token = await begin('dataset');
        await api.append(token, sessions);
        if (!active()) return null;
        await api.commit(token, manifest);
        pending.delete(token);
        return summary(manifest);
    } finally {
        // Completed recordings survive a cancelled or failed run.
        await Promise.all(Array.from(pending, token => api.cancel(token).catch(() => undefined)));
    }
}

function validClipIndex(clip: Record<string, unknown> | undefined): clip is Record<string, unknown> & Omit<ClipIndex, 'split'> {
    return !!clip && string(clip.id) && (clip.label === null || string(clip.label))
        && (clip.clipLabels === undefined || isRecordedClipLabels(clip.clipLabels))
        && (clip.outcome === undefined || isRecordedClipOutcome(clip.outcome))
        && count(clip.rowBatches) && count(clip.frameBatches) && count(clip.rowCount) && count(clip.frameCount)
        && count(clip.visionFrameCount) && clip.visionFrameCount <= clip.frameCount
        && clip.rowBatches >= Math.ceil(clip.rowCount / BATCH_SIZE) && clip.rowBatches <= clip.rowCount
        && clip.frameBatches >= Math.ceil(clip.frameCount / BATCH_SIZE) && clip.frameBatches <= clip.frameCount;
}

function readManifest(value: unknown, batchCount?: number): Manifest | null {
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
        if (!validClipIndex(clip) || ids.has(clip.id)
            || !split || !partitionName(split.prefix) || (split.cut !== undefined && (!finite(split.cut) || split.cut < 0))) throw invalid();
        ids.add(clip.id);
        hasEntries ||= clip.frameCount > 0 || clip.rowCount > 0;
        expectedBatches += 1 + clip.rowBatches + clip.frameBatches * 2;
    }
    if (!hasEntries || (batchCount !== undefined && expectedBatches !== batchCount)) throw invalid();
    return { format: FORMAT, version: VERSION, splitVersion: count(manifest.splitVersion) ? manifest.splitVersion : undefined,
        labels: manifest.labels, clips: manifest.clips };
}

export async function inspectPreparedRecordedClips(folder: string) {
    const api = bridge();
    const index = await api.open(folder, 'dataset');
    const file = index ?? await api.open(folder);
    if (!file) return { available: (await api.listSessions(folder)).length > 0, summary: null };
    try {
        const manifest = readManifest(file.metadata, index ? undefined : file.batchCount);
        return { available: true, summary: manifest && summary(manifest) };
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
    const consumeFile = async (file: ArchiveFile, entries: ClipIndex[], labels: string[], offset: number, total: number) => {
        const read = async (index: number, maxLength = BATCH_SIZE) => {
            // The next batch offset includes skipped images and clips outside this partition.
            onProgress?.(offset + index, total);
            if (!active()) return;
            const batch = await api.read(file.token, index);
            if (!active()) return;
            if (!Array.isArray(batch) || !batch.length || batch.length > maxLength) throw invalid();
            return batch;
        };
        let batchIndex = 0;
        for (const entry of entries) {
            if (!active()) return;
            const header = await read(batchIndex++, 1);
            if (!header) return;
            const [saved] = header;
            if (!validClip(saved) || saved.clipId !== entry.id || clipLabel(saved.clipLabel) !== entry.label
                || !sameClipLabels(saved.clipLabels, entry.clipLabels)
                || saved.clipOutcome !== entry.outcome) throw invalid();
            const rows: RecordedDrivingRow[] = [];
            for (let index = 0; index < entry.rowBatches && active(); index++) {
                const batch = await read(batchIndex++);
                if (!batch) return;
                for (const row of batch) rows.push(readRow(row, saved, rows[rows.length - 1]));
            }
            if (!active()) return;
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
                        const frame = readFrame(value, saved, labels, previous);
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
    };
    const dataset = await readDataset(folder);
    if (!dataset) {
        // Existing single-file clip archives remain readable when there are no annotated sources.
        const file = await api.open(folder);
        if (!file) return null;
        try {
            const manifest = readManifest(file.metadata, file.batchCount);
            if (!manifest) return null;
            await consumeFile(file, manifest.clips, manifest.labels, 0, file.batchCount);
            if (active()) onProgress?.(file.batchCount, file.batchCount);
            return active() ? summary(manifest) : null;
        } finally {
            await api.close(file.token);
        }
    }
    const { manifest, sessions } = dataset;
    const total = dataBatches(manifest.clips);
    let offset = 0;
    let firstClip = 0;
    for (const { key, revision, clipCount } of sessions) {
        if (!active()) return null;
        const file = await api.open(folder, key);
        if (!file) throw invalid();
        try {
            const session = readSession(file, key);
            const entries = manifest.clips.slice(firstClip, firstClip + clipCount);
            if (!session || session.revision !== revision || session.clips.length !== clipCount
                || (session.labels.length && !sameDrivingVisionLabels(session.labels, manifest.labels))
                || session.clips.some((clip, index) => clip.id !== entries[index].id || clipBatches(clip) !== clipBatches(entries[index])
                    || clip.label !== entries[index].label || clip.outcome !== entries[index].outcome
                    || !sameClipLabels(clip.clipLabels, entries[index].clipLabels))) {
                throw invalid();
            }
            await consumeFile(file, entries, manifest.labels, offset, total);
            firstClip += clipCount;
            offset += dataBatches(entries);
        } finally {
            await api.close(file.token);
        }
    }
    if (active()) onProgress?.(total, total);
    return active() ? summary(manifest) : null;
}
