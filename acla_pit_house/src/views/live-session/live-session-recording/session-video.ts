import type { Output } from 'mediabunny';
import { liveTelemetryStore } from '../live-telemetry-store';
import type { StandardTelemetrySample } from '../live-session-types';

export interface SessionVideoClip {
    filePath: string;
    name: string;
    size: number;
    mimeType: string;
    startedAt: number;
}

declare global {
    interface Window {
        sessionVideo?: {
            create(telemetryPath: string): Promise<{ filePath: string; startedAt: number; captureClockUs: number }>;
            append(filePath: string, bytes: Uint8Array): Promise<void>;
            recordFrame?(filePath: string, timestamp: number, sample: StandardTelemetrySample): Promise<void>;
            finish(filePath: string, keep?: boolean): Promise<void>;
            list(telemetryPath: string): Promise<SessionVideoClip[]>;
            read(filePath: string, offset: number): Promise<{ data: string; bytesRead: number }>;
            delete(filePath: string): Promise<void>;
            reveal(filePath: string): Promise<void>;
        };
    }
}

const CHUNK_BYTES = 512 * 1024;
const MP4_VIDEO_TIMESCALE = 57_600;
const MAX_PENDING_PAIRS = 120;
const MATCH_WAIT_MS = 150;
const MAX_PAIR_SKEW_US = 50_000;
const TELEMETRY_HISTORY_US = 500_000;
const CAPTURE_START_TOLERANCE_US = 1_000_000;
const CLOCK_PRECISION_US = 2_000;
// AC's visible lap clock trailed shared memory by a median 90 ms in 30 fps
// Electron window captures. Compensate when selecting a sample, keeping MP4 time intact.
const AC_WINDOW_DELAY_US = 90_000;

function subscribeCaptureTelemetry(signal: AbortSignal) {
    const candidates: Array<{ capturedAtUs: number; sample: StandardTelemetrySample }> = [];
    let latestUs = -1;
    let lastPhysicsId: number | undefined;
    let notifyPending: (() => void) | undefined;
    const unsubscribe = liveTelemetryStore.subscribeEvents(event => {
        if (event.type !== 'frame') {
            candidates.length = 0;
            lastPhysicsId = undefined;
            return;
        }
        const { capturedAtUs } = event.update;
        if (capturedAtUs === undefined || !Number.isSafeInteger(capturedAtUs) || capturedAtUs <= latestUs) return;
        if (event.update.game === 'ac' || event.update.game === 'acc') {
            const packetId = event.sample.Physics_packed_id;
            if (typeof packetId === 'number' && packetId === lastPhysicsId) return;
            lastPhysicsId = typeof packetId === 'number' ? packetId : undefined;
        }
        latestUs = capturedAtUs;
        candidates.push({ capturedAtUs, sample: event.sample });
        while (candidates[0].capturedAtUs < latestUs - TELEMETRY_HISTORY_US) candidates.shift();
        notifyPending?.();
    }, { replayLatest: true });

    return {
        unsubscribe,
        async takeNearest(capturedAtUs: number) {
            if (!signal.aborted && latestUs < capturedAtUs) {
                // Wait for the source clock to pass the frame so both neighbors can be compared.
                await new Promise<void>(resolve => {
                    const finish = () => {
                        window.clearTimeout(timer);
                        signal.removeEventListener('abort', finish);
                        notifyPending = undefined;
                        resolve();
                    };
                    const timer = window.setTimeout(finish, MATCH_WAIT_MS);
                    signal.addEventListener('abort', finish, { once: true });
                    notifyPending = () => { if (latestUs >= capturedAtUs) finish(); };
                });
            }
            if (signal.aborted || latestUs < capturedAtUs) return;

            while (candidates.length && candidates[0].capturedAtUs < capturedAtUs - MAX_PAIR_SKEW_US) candidates.shift();
            const after = candidates.findIndex(candidate => candidate.capturedAtUs >= capturedAtUs);
            if (after < 0) return;
            const afterSkew = candidates[after].capturedAtUs - capturedAtUs;
            const before = after - 1;
            const nearest = before >= 0 && capturedAtUs - candidates[before].capturedAtUs <= afterSkew ? before : after;
            if (nearest === after && afterSkew > MAX_PAIR_SKEW_US) return;

            // Retire this reading and earlier readings to preserve one-to-one, chronological pairs.
            const { sample } = candidates[nearest];
            candidates.splice(0, nearest + 1);
            return sample;
        },
    };
}

export function recordSessionVideo(stream: MediaStream, telemetryPath: string, onError: (error: Error) => void) {
    const bridge = window.sessionVideo;
    const recordFrame = bridge?.recordFrame;
    const track = stream.getVideoTracks()[0];
    if (!bridge || !recordFrame || !track || typeof MediaStreamTrackProcessor === 'undefined' || typeof VideoEncoder === 'undefined') {
        throw new Error('Local video recording is unavailable.');
    }

    const stopSignal = new AbortController();
    const { signal } = stopSignal;
    let failure: Error | undefined;
    let reader: ReadableStreamDefaultReader<VideoFrame> | undefined;
    let cancellation: Promise<void> | undefined;
    const fail = (reason: unknown) => {
        if (!failure) {
            failure = reason instanceof Error ? reason : new Error(String(reason));
            onError(failure);
        }
    };
    const stopReading = () => {
        if (reader) cancellation ??= reader.cancel().catch(fail);
        return cancellation;
    };

    const done = (async () => {
        let filePath: string | undefined;
        let output: Output | undefined;
        let finalized = false;
        const telemetry = subscribeCaptureTelemetry(signal);
        try {
            const { AppendOnlyStreamTarget, Mp4OutputFormat, Output, VideoSample, VideoSampleSource } = await import('mediabunny');
            if (signal.aborted) return;
            const clockRequestedAt = performance.now();
            const { filePath: videoPath, captureClockUs } = await bridge.create(telemetryPath);
            filePath = videoPath;
            if (signal.aborted) return;
            if (!Number.isSafeInteger(captureClockUs) || captureClockUs < 0) {
                throw new Error('The desktop capture clock is unavailable.');
            }

            const target = new AppendOnlyStreamTarget(new WritableStream<Uint8Array>({
                async write(bytes) {
                    for (let position = 0; position < bytes.byteLength; position += CHUNK_BYTES) {
                        await bridge.append(videoPath, bytes.subarray(position, position + CHUNK_BYTES));
                    }
                },
            }));
            // An encoder can buffer frames and emit them in decode order. Only commit a
            // reading once its packet exists, keeping the JSONL in presentation order.
            const pendingPairs = new Map<number, { time: number; reading: StandardTelemetrySample; encoded: boolean }>();
            const saveEncodedPairs = async () => {
                while (pendingPairs.size) {
                    const ticks = pendingPairs.keys().next().value;
                    const pair = pendingPairs.get(ticks);
                    if (!pair?.encoded) break;
                    await recordFrame(videoPath, pair.time, pair.reading);
                    pendingPairs.delete(ticks);
                }
            };
            const source = new VideoSampleSource({
                codec: 'avc', bitrate: 2500000,
                sizeChangeBehavior: 'contain', latencyMode: 'quality',
                onEncodedPacket({ timestamp }) {
                    const pair = pendingPairs.get(Math.round(timestamp * MP4_VIDEO_TIMESCALE));
                    if (!pair || pair.encoded) throw new Error('Encoded video frame has no unique telemetry match.');
                    pair.encoded = true;
                },
            });
            output = new Output({ format: new Mp4OutputFormat({ fastStart: 'fragmented', minimumFragmentDuration: 1 }), target });
            output.addVideoTrack(source);
            reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 }).readable.getReader();

            let firstTimestamp: number | undefined;
            let previousTicks: number | undefined;
            let previousStep = 0;
            let nextKeyFrameTicks = 0;
            const settings = track.getSettings();
            const fallbackDuration = 1 / (settings.frameRate || 30);
            const windowAt30Fps = settings.frameRate === 30 && 'displaySurface' in settings && settings.displaySurface === 'window';
            while (!signal.aborted) {
                const next = await reader.read();
                if (next.done) break;

                const frame = next.value;
                let sample: InstanceType<typeof VideoSample> | undefined;
                try {
                    const timestamp = frame.timestamp;
                    if (signal.aborted || !Number.isSafeInteger(timestamp)) continue;
                    // In desktop Chromium the frame stamp and the telemetry readers share the host's monotonic clock.
                    // Check the source clock against Electron's clock reading from recorder startup.
                    const earliest = captureClockUs - CAPTURE_START_TOLERANCE_US;
                    const latest = captureClockUs + (performance.now() - clockRequestedAt) * 1000 + CLOCK_PRECISION_US;
                    if (timestamp < earliest || timestamp > latest) {
                        throw new Error('The video capture timestamps do not match the desktop telemetry clock.');
                    }
                    const elapsed = timestamp - (firstTimestamp ?? timestamp);
                    // Match MediaBunny's MP4 track clock. Round down to a whole microsecond so a
                    // decoder that truncates the MP4 timestamp can still select the paired row.
                    const ticks = Math.round(elapsed * MP4_VIDEO_TIMESCALE / 1e6);
                    if (previousTicks !== undefined && ticks <= previousTicks) continue;
                    const presentationTime = Math.floor(ticks * 1e6 / MP4_VIDEO_TIMESCALE) / 1e6;
                    const delayUs = windowAt30Fps && liveTelemetryStore.getSnapshot().game === 'ac' ? AC_WINDOW_DELAY_US : 0;
                    const reading = await telemetry.takeNearest(timestamp - delayUs);
                    if (!reading || signal.aborted) continue;
                    if (firstTimestamp === undefined) {
                        firstTimestamp = timestamp;
                        await output.start();
                    }
                    const duration = frame.duration && frame.duration > 0 ? frame.duration / 1e6 : fallbackDuration;
                    sample = new VideoSample(frame, { timestamp: presentationTime, duration });
                    pendingPairs.set(ticks, { time: presentationTime, reading, encoded: false });
                    // At a keyframe Mediabunny uses at least the previous decode step.
                    // Wait for a non-shrinking interval so a capture gap cannot shift
                    // the entire playback clock in Chromium. Keep every matched frame.
                    const step = ticks - (previousTicks ?? 0);
                    const keyFrame = ticks >= nextKeyFrameTicks && step >= previousStep;
                    await source.add(sample, { keyFrame });
                    if (keyFrame) nextKeyFrameTicks = ticks + MP4_VIDEO_TIMESCALE;
                    previousStep = step;
                    previousTicks = ticks;
                    await saveEncodedPairs();
                    // A missing packet must not retain the rest of a long session in memory.
                    if (pendingPairs.size >= MAX_PENDING_PAIRS) throw new Error('Video encoder fell behind paired telemetry.');
                } finally {
                    if (sample) sample.close();
                    else frame.close();
                }
            }

            if (previousTicks !== undefined) {
                await output.finalize();
                finalized = true;
                await saveEncodedPairs();
                if (pendingPairs.size) throw new Error('Video encoder did not return every paired frame.');
            }
        } catch (error) {
            fail(error);
        } finally {
            telemetry.unsubscribe();
            await stopReading();
            reader?.releaseLock();
            if (output && !finalized) await output.cancel().catch(fail);
            if (filePath) await bridge.finish(filePath, finalized && !failure).catch(fail);
        }
    })();

    return {
        async stop() {
            stopSignal.abort();
            await stopReading();
            await done;
            if (failure) throw failure;
        },
    };
}
