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
            create(telemetryPath: string, paired?: boolean): Promise<{ filePath: string; startedAt: number; captureClockUs?: number }>;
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
const MATCH_WAIT_MS = 150;
const MAX_PAIR_SKEW_US = 50_000;
const TELEMETRY_HISTORY_US = 500_000;
const CAPTURE_START_TOLERANCE_US = 1_000_000;
const CLOCK_PRECISION_US = 2_000;

function subscribeCaptureTelemetry(signal: AbortSignal) {
    const candidates: Array<{ capturedAtUs: number; sample: StandardTelemetrySample }> = [];
    let latestUs = -1;
    let lastAccPhysicsId: number | undefined;
    let notifyPending: (() => void) | undefined;
    const unsubscribe = liveTelemetryStore.subscribeEvents(event => {
        if (event.type !== 'frame') {
            candidates.length = 0;
            lastAccPhysicsId = undefined;
            return;
        }
        const { capturedAtUs } = event.update;
        if (capturedAtUs === undefined || capturedAtUs <= latestUs) return;
        if (event.update.game === 'acc') {
            const packetId = event.sample.Physics_packed_id;
            if (typeof packetId === 'number' && packetId === lastAccPhysicsId) return;
            lastAccPhysicsId = typeof packetId === 'number' ? packetId : undefined;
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
            const { filePath: videoPath, captureClockUs } = await bridge.create(telemetryPath, true);
            filePath = videoPath;
            if (signal.aborted) return;
            if (captureClockUs === undefined || !Number.isSafeInteger(captureClockUs) || captureClockUs < 0) {
                throw new Error('The desktop capture clock is unavailable.');
            }

            const target = new AppendOnlyStreamTarget(new WritableStream<Uint8Array>({
                async write(bytes) {
                    for (let position = 0; position < bytes.byteLength; position += CHUNK_BYTES) {
                        await bridge.append(videoPath, bytes.subarray(position, position + CHUNK_BYTES));
                    }
                },
            }));
            const source = new VideoSampleSource({ codec: 'avc', bitrate: 2500000, keyFrameInterval: 1,
                sizeChangeBehavior: 'contain', latencyMode: 'quality' });
            output = new Output({ format: new Mp4OutputFormat({ fastStart: 'fragmented', minimumFragmentDuration: 1 }), target });
            output.addVideoTrack(source);
            reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 }).readable.getReader();

            let firstTimestamp: number | undefined;
            let lastPresentationTime: number | undefined;
            const fallbackDuration = 1 / (track.getSettings().frameRate || 30);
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
                    const presentationTime = Math.floor(ticks * 1e6 / MP4_VIDEO_TIMESCALE) / 1e6;
                    if (lastPresentationTime !== undefined && presentationTime <= lastPresentationTime) continue;
                    const reading = await telemetry.takeNearest(timestamp);
                    if (!reading || signal.aborted) continue;
                    if (firstTimestamp === undefined) {
                        firstTimestamp = timestamp;
                        await output.start();
                    }
                    const duration = frame.duration && frame.duration > 0 ? frame.duration / 1e6 : fallbackDuration;
                    sample = new VideoSample(frame, { timestamp: presentationTime, duration });
                    await source.add(sample);
                    await recordFrame(videoPath, presentationTime, reading);
                    lastPresentationTime = presentationTime;
                } finally {
                    if (sample) sample.close();
                    else frame.close();
                }
            }

            if (lastPresentationTime !== undefined) {
                await output.finalize();
                finalized = true;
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
