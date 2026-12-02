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
            create(telemetryPath: string, paired?: boolean): Promise<{ filePath: string; startedAt: number }>;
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

export function recordSessionVideo(stream: MediaStream, telemetryPath: string, onError: (error: Error) => void) {
    const bridge = window.sessionVideo;
    const recordFrame = bridge?.recordFrame;
    const track = stream.getVideoTracks()[0];
    if (!bridge || !recordFrame || !track || typeof MediaStreamTrackProcessor === 'undefined' || typeof VideoEncoder === 'undefined') {
        throw new Error('Local video recording is unavailable.');
    }

    let stopped = false;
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
        try {
            const { AppendOnlyStreamTarget, Mp4OutputFormat, Output, VideoSample, VideoSampleSource } = await import('mediabunny');
            if (stopped) return;
            const { filePath: videoPath } = await bridge.create(telemetryPath, true);
            filePath = videoPath;
            if (stopped) return;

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
            // Keep a short queue while the encoder initializes or a fragment is written.
            reader = new MediaStreamTrackProcessor({ track, maxBufferSize: 8 }).readable.getReader();

            let firstTimestamp: number | undefined;
            let lastPresentationTime: number | undefined;
            const fallbackDuration = 1 / (track.getSettings().frameRate || 30);
            while (!stopped) {
                const next = await reader.read();
                if (next.done) break;

                const frame = next.value;
                let sample: InstanceType<typeof VideoSample> | undefined;
                try {
                    const timestamp = frame.timestamp;
                    if (stopped || !Number.isFinite(timestamp)) continue;
                    const elapsed = timestamp - (firstTimestamp ?? timestamp);
                    // Match MediaBunny's MP4 track clock. Round down to a whole microsecond so a
                    // decoder that truncates the MP4 timestamp can still select the paired row.
                    const ticks = Math.round(elapsed * MP4_VIDEO_TIMESCALE / 1e6);
                    const presentationTime = Math.floor(ticks * 1e6 / MP4_VIDEO_TIMESCALE) / 1e6;
                    if (lastPresentationTime !== undefined && presentationTime <= lastPresentationTime) continue;
                    const telemetry = liveTelemetryStore.getSnapshot();
                    if (telemetry.sampleIndex < 0) continue;
                    if (firstTimestamp === undefined) {
                        firstTimestamp = timestamp;
                        await output.start();
                    }
                    const duration = frame.duration && frame.duration > 0 ? frame.duration / 1e6 : fallbackDuration;
                    sample = new VideoSample(frame, { timestamp: presentationTime, duration });
                    await source.add(sample);
                    await recordFrame(videoPath, presentationTime, telemetry.currentTelemetry);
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
            await stopReading();
            reader?.releaseLock();
            if (output && !finalized) await output.cancel().catch(fail);
            if (filePath) await bridge.finish(filePath, finalized && !failure).catch(fail);
        }
    })();

    return {
        async stop() {
            stopped = true;
            await stopReading();
            await done;
            if (failure) throw failure;
        },
    };
}
