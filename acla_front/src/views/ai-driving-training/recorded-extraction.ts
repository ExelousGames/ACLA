import { ALL_FORMATS, Input, UrlSource, VideoSampleSink } from 'mediabunny';
import type { DesktopGame } from 'contexts/DesktopGameContext';
import type { TrainingAnnotation } from './RecordedTrainingRanges';
import { createPreparedClipWriter, type PreparedClipOutput, type PreparedRecording } from './driving-prepared-clips';
import { archiveRecordedVisionFrame } from './driving-recorded-input-archive';
import { RecordedDrivingVision, type RecordedVisionWeights } from './driving-vision';
import { parseRecordedDrivingSessionStream } from './recorded-driving-session';

// The project’s TypeScript 4.9 DOM declarations omit these Chromium canvas APIs.
declare global {
    interface OffscreenCanvas {
        getContext(contextId: '2d'): OffscreenCanvasRenderingContext2D | null;
        convertToBlob(options: { type: string }): Promise<Blob>;
    }
}

const INCLUSIVE_FRAME_END_SECONDS = 1e-7;

export type ExtractionJob = TrainingAnnotation & { game: DesktopGame };
export type ExtractionCommand = { type: 'extract'; job: ExtractionJob; weights?: RecordedVisionWeights }
    | { type: 'appended' } | { type: 'dispose' };
export type ExtractionProgress = { clips: number; frames: number };
export type ExtractionEvent =
    | { type: 'progress'; position: ExtractionProgress }
    | { type: 'batch'; batch: unknown[] }
    | { type: 'complete'; recording: PreparedRecording }
    | { type: 'disposed' }
    | { type: 'error'; message: string };

/** Read the native video clock and full telemetry in the worker, retaining just one recording at a time. */
export async function extractRecording(job: ExtractionJob, models: RecordedDrivingVision,
    append: PreparedClipOutput['append'], report: (position: ExtractionProgress) => void): Promise<PreparedRecording> {
    const { name, telemetryUrl, videoUrl, selection, game } = job;
    const id = job.sessionKey ?? job.id;
    report({ clips: 0, frames: 0 });
    const response = await fetch(telemetryUrl);
    if (!response.ok || !response.body) throw new Error('The annotation’s telemetry file could not be read.');
    const session = await parseRecordedDrivingSessionStream(response.body, game, undefined, { fullRows: true });
    const writer = createPreparedClipWriter(append, () => true);
    const input = new Input({ formats: ALL_FORMATS, source: new UrlSource(videoUrl, { getRetryDelay: () => null }) });
    let frames = 0;
    try {
        const track = await input.getPrimaryVideoTrack();
        if (!track) throw new Error('This recording has no video track.');
        const videoDuration = await track.computeDuration();
        const recordingEnd = Math.max(videoDuration, session.durationSeconds);
        const ranges = selection.ranges ?? [{ start: 0, end: recordingEnd,
            label: selection.fullRecordingLabel, labels: selection.fullRecordingLabels, outcome: selection.fullRecordingOutcome }];
        const sink = new VideoSampleSink(track);
        let canvas: OffscreenCanvas | undefined;
        for (let index = 0; index < ranges.length; index++) {
            if (index) report({ clips: index, frames });
            const range = ranges[index];
            const startSeconds = range.start;
            const endSeconds = Math.min(range.end, recordingEnd);
            if (endSeconds < startSeconds) continue;
            const rows = session.rows.filter(({ timeSeconds }) => timeSeconds >= startSeconds && timeSeconds <= endSeconds);
            // Media grants change on restart. Keep overlapping clips linked across extraction runs.
            await writer.beginClip({ recordingId: id, recordingName: name,
                sourceId: job.videoSourceId ?? videoUrl, telemetrySourceId: job.telemetrySourceId ?? telemetryUrl,
                clipId: JSON.stringify([id, index]), clipLabel: range.label, clipLabels: range.labels, clipOutcome: range.outcome,
                startSeconds, endSeconds,
                session: { ...session, id, rows } });
            if (startSeconds > videoDuration) continue;
            const duration = Math.min(endSeconds, videoDuration) - startSeconds;
            // The decoder's end bound is exclusive, but annotation endpoints are inclusive.
            for await (const sample of sink.samples(startSeconds, endSeconds + INCLUSIVE_FRAME_END_SECONDS)) {
                const videoSampleTime = sample.timestamp;
                try {
                    if (videoSampleTime < startSeconds || videoSampleTime > endSeconds) continue;
                    if (canvas?.width !== sample.displayWidth || canvas.height !== sample.displayHeight) {
                        canvas = new OffscreenCanvas(sample.displayWidth, sample.displayHeight);
                    }
                    const context = canvas.getContext('2d');
                    if (!context) throw new Error('Recorded frame pixels are unavailable.');
                    sample.draw(context, 0, 0);
                } finally {
                    sample.close();
                }
                const [image, visual] = await Promise.all([
                    canvas.convertToBlob({ type: 'image/png' }),
                    models.detect(canvas).then(vision => ({ vision: archiveRecordedVisionFrame(vision) }), reason => ({
                        visionError: reason instanceof Error ? reason.message : 'Could not compute segmentation and depth.',
                    })),
                ]);
                await writer.frame({ videoSampleTime, image, ...visual });
                const fraction = duration > 0 ? Math.min(1, (videoSampleTime - startSeconds) / duration) : 1;
                report({ clips: index + fraction, frames: ++frames });
            }
        }
        const recording = await writer.finish();
        report({ clips: ranges.length, frames });
        return recording;
    } finally {
        input.dispose();
    }
}

/** A worker owns one pair of models for its entire queue, including successive recordings. */
export function createExtractionHandler(send: (event: ExtractionEvent) => void) {
    let models: RecordedDrivingVision | undefined;
    let acknowledge: (() => void) | undefined;
    // Wait until the workspace has written each batch before sending the next one.
    const append = (batch: unknown[]) => new Promise<void>(resolve => {
        acknowledge = resolve;
        send({ type: 'batch', batch });
    });
    return async (command: ExtractionCommand) => {
        try {
            if (command.type === 'appended') {
                const done = acknowledge;
                acknowledge = undefined;
                done?.();
            } else if (command.type === 'dispose') {
                await models?.dispose();
                send({ type: 'disposed' });
            } else {
                if (command.weights) {
                    models = await RecordedDrivingVision.create(command.weights);
                    command.weights = undefined;
                }
                if (!models) throw new Error('The extraction worker has no segmentation or depth models.');
                const recording = await extractRecording(command.job, models, append,
                    position => send({ type: 'progress', position }));
                send({ type: 'complete', recording });
            }
        } catch (error) {
            send({ type: 'error', message: error instanceof Error ? error.message : String(error) });
        }
    };
}
