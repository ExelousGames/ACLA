import React, { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { VideoSample } from 'mediabunny';
import { isDesktopGame, type DesktopGame } from 'contexts/DesktopGameContext';
import { DRIVING_HISTORY_FRAMES, recordedReplayIntervalMs, type DrivingModelConfig } from './driving-model-config';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH, RecordedDrivingVision,
    type DrivingVisionFrame } from './driving-vision';
import { findRecordedFrameTelemetry, findRecordedGearShifts, findRecordedTelemetryAtTime, parseRecordedDrivingSessionStream,
    type RecordedDrivingRow, type RecordedDrivingSession } from './recorded-driving-session';
import RecordedTimeline from './RecordedTimeline';
import RecordedTrainingRanges, { timestamp, TrainingAnnotation, TrainingRange, TrainingRangeDraft, TrainingSelection } from './RecordedTrainingRanges';
import './RecordedFrameViewer.css';

const MIN_PLAYBACK_SPEED = 0.25;
const MAX_PLAYBACK_SPEED = 2;
const PLAYBACK_SPEED_STEP = 0.25;
const RECENT_REPLAY_FRAMES = 64;
const RECORDED_FRAME_SECONDS = 0.1;
const REPLAY_TIME_TOLERANCE_SECONDS = 1e-7;
const PAIRED_FRAME_SEEK_TOLERANCE_SECONDS = 1e-6;

export type RecordedReplayRole = 'history' | 'origin';
type ReplayFrameRequest = { time: number; replayRole: RecordedReplayRole; rowIndex: number; sampleSeconds?: number };
type ScheduledReplayFrame = {
    count: number;
    rowIndex: number;
    frame?: (RecordedDrivingFrame & { telemetry: RecordedDrivingRow }) | null;
};

export interface RecordedReplayFrame {
    session: RecordedDrivingSession;
    videoSeconds: number;
    telemetry: RecordedDrivingRow | null;
    recordingId?: string;
    recordingName?: string;
    /** Shared by annotations that use the same physical media. */
    sourceId?: string;
    videoSampleTime?: number;
    telemetrySourceId?: string;
    startsRange?: boolean;
    clipLabel?: string;
    /** Identifies the original video interval, including across replay gaps. */
    clipId?: string;
    /** Scheduled origin time before matching to the video and telemetry clocks. */
    sampleSeconds?: number;
    clipStartSeconds?: number;
    clipEndSeconds?: number;
    /** A current sample can also supply measured outcomes for earlier plans in the same clip. */
    replayRole?: RecordedReplayRole;
}
export interface RecordedDrivingFrame extends RecordedReplayFrame {
    vision?: DrivingVisionFrame;
    visionError?: string;
}
export interface RecordedReplayPosition {
    recordingNumber: number;
    recordingCount: number;
    processedFrames: number;
    totalFrames: number;
}
export interface RecordedFrameViewerHandle {
    countTrainingClips(): number;
    trainingClipLabels(): (string | null)[];
    replay(consume: (frame: RecordedDrivingFrame) => Promise<void>, signal: AbortSignal,
        onProgress?: (position: RecordedReplayPosition) => void): Promise<void>;
}
interface Props {
    configuration: DrivingModelConfig;
    disabled: boolean;
    trainingPickerContainer?: HTMLDivElement | null;
    onFrame: (frame: RecordedDrivingFrame | null) => void;
    onBusyChange?: (busy: boolean) => void;
    onReplayReadyChange?: (ready: boolean) => void;
    onReplaySelectionChange?: () => void;
    onWorkingFolderChange?: (folder: string | null) => void;
}
interface SelectionState {
    selection: TrainingSelection;
    dirty?: boolean;
    error?: string;
}
interface ListedAnnotation extends TrainingAnnotation { folderPath?: string; imported?: boolean }
const FULL_RECORDING: TrainingSelection = { version: 1, ranges: null };
const videoFile = (file: File) => file.type.startsWith('video/') || /\.(mp4|webm|mkv|mov|m4v|avi|ogv|mpg|mpeg|3gp)$/i.test(file.name);
const telemetryFile = (file: File) => /\.jsonl$/i.test(file.name);
const inferRecordedGame = (name?: string): DesktopGame => {
    // Flat telemetry from the desktop writer and the local IBT importer identifies its game by filename.
    const fileName = name?.toLowerCase() ?? '';
    const game = /^(acc|ac|iracing)_\d+_[a-f0-9]{12}\.jsonl$/.exec(fileName)?.[1];
    if (isDesktopGame(game)) return game;
    return /^iracing_local_[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}\.jsonl$/.test(fileName) ? 'iracing' : 'acc';
};
const fileLabel = (file: File) => file.webkitRelativePath || file.name;
const folderRelativePath = (file: File) => fileLabel(file).replace(/^[^/]+\//, '');
const annotationLabel = (item: ListedAnnotation) => item.folderPath ?? item.name;
const sameFile = (a: File, b: File) => fileLabel(a) === fileLabel(b) && a.size === b.size && a.lastModified === b.lastModified;
const appendFiles = (existing: File[], added: File[]) => [...existing, ...added.filter((file) => !existing.some((other) => sameFile(file, other)))];
const folderVideosWithoutAnnotations = (files: File[], annotations: ListedAnnotation[]) => {
    const sidecarSuffix = /\.training-ranges\.json$/i;
    const annotated = new Set(files.filter((file) => sidecarSuffix.test(file.name))
        .map((file) => folderRelativePath(file).replace(sidecarSuffix, '')));
    for (const { folderPath, selection } of annotations) {
        if (folderPath) annotated.add(folderPath.replace(/[^/]+$/, () => selection.videoFileName));
    }
    return files.filter((file) => videoFile(file) && !annotated.has(folderRelativePath(file)));
};
const matchingTelemetry = (video: File, files: File[]) => {
    const label = fileLabel(video).toLowerCase();
    // Desktop recordings use <source>.jsonl.video-<timestamp>-<uuid>.mp4.
    const telemetry = label.replace(/\.jsonl\.video-\d+-[a-f0-9-]+\.(mp4|webm)$|\.[^./]+$/i, '.jsonl');
    const matches = files.filter((file) => fileLabel(file).toLowerCase() === telemetry);
    return matches.length === 1 ? matches[0] : null;
};
const abortError = () => new DOMException('Recording operation cancelled.', 'AbortError');
const checkAbort = (signal: AbortSignal) => { if (signal.aborted) throw abortError(); };
const isAbortError = (error: unknown) => (error instanceof Error || error instanceof DOMException) && error.name === 'AbortError';
const message = (error: unknown) => error instanceof Error ? error.message : 'Could not read the recording.';
const readTelemetry = async (source: File | string, game: DesktopGame, signal: AbortSignal) => {
    checkAbort(signal);
    if (typeof source !== 'string') return parseRecordedDrivingSessionStream(source.stream(), game, signal);
    const response = await fetch(source, { signal });
    if (!response.ok || !response.body) throw new Error('The annotation’s telemetry file could not be read.');
    return parseRecordedDrivingSessionStream(response.body, game, signal);
};
const alignedRange = (duration: number, session: RecordedDrivingSession): TrainingRange | null => {
    const end = Math.min(duration - 0.001, session.durationSeconds);
    return Number.isFinite(duration) && end >= 0 ? { start: 0, end } : null;
};

function pairedFrameRequests(recording: RecordedDrivingSession, times: readonly number[]): ReplayFrameRequest[] {
    const { rows } = recording;
    const sampleTimes = new Map<number, number | null>();
    for (const time of times) {
        const row = findRecordedTelemetryAtTime(recording, time);
        if (!row) continue;
        if (typeof sampleTimes.get(row.index) !== 'number') sampleTimes.set(row.index, time);
        for (let back = 1; back <= DRIVING_HISTORY_FRAMES && row.index >= back; back++) {
            const previous = rows[row.index - back];
            if (previous.segment !== row.segment) break;
            if (!sampleTimes.has(previous.index)) sampleTimes.set(previous.index, null);
        }
    }
    return Array.from(sampleTimes).sort(([first], [second]) => first - second).map(([rowIndex, sampleSeconds]) => {
        const { timeSeconds } = rows[rowIndex];
        const nextTime = rows[rowIndex + 1]?.timeSeconds ?? Infinity;
        // The decoder seeks at or before the request. Account for telemetry rounding without reaching the next frame.
        const time = timeSeconds + Math.min(PAIRED_FRAME_SEEK_TOLERANCE_SECONDS, (nextTime - timeSeconds) / 2);
        return sampleSeconds === null ? { time, rowIndex, replayRole: 'history' }
            : { time, rowIndex, replayRole: 'origin', sampleSeconds };
    });
}

function watchPresentedVideoFrames(player: HTMLVideoElement, onFrame: () => void) {
    let frame: { position: number; mediaTime: number } | undefined;
    let callback: number | undefined;
    if (typeof player.requestVideoFrameCallback === 'function' && typeof player.cancelVideoFrameCallback === 'function') {
        const trackFrame: VideoFrameRequestCallback = (_, { mediaTime }) => {
            callback = player.requestVideoFrameCallback(trackFrame);
            if (!player.seeking) {
                frame = { position: player.currentTime, mediaTime };
                onFrame();
            }
        };
        callback = player.requestVideoFrameCallback(trackFrame);
    }
    return {
        player,
        clear: () => { frame = undefined; },
        read: () => {
            const position = player.currentTime;
            return frame && (!player.paused || Math.abs(frame.position - position) < 0.0001) ? frame.mediaTime : undefined;
        },
        stop: () => { if (callback !== undefined) player.cancelVideoFrameCallback(callback); },
    };
}

function originalFrame(video: HTMLVideoElement): HTMLCanvasElement {
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight || video.seeking || video.error) {
        throw new Error('Wait for the recorded video frame to finish loading.');
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Recorded frame pixels are unavailable.');
    context.drawImage(video, 0, 0);
    return canvas;
}

function decodedFrame(sample: VideoSample): HTMLCanvasElement {
    const canvas = document.createElement('canvas');
    canvas.width = sample.displayWidth;
    canvas.height = sample.displayHeight;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Recorded frame pixels are unavailable.');
    sample.draw(context, 0, 0);
    return canvas;
}

const RecordedFrameViewer = forwardRef<RecordedFrameViewerHandle, Props>(function RecordedFrameViewer(props, ref) {
    const { onReplayReadyChange, onReplaySelectionChange } = props;
    const current = useRef(props); current.current = props;
    const video = useRef<HTMLVideoElement>(null);
    const mounted = useRef(true);
    const heatmap = useRef<HTMLCanvasElement>(null);
    const models = useRef<Promise<RecordedDrivingVision> | undefined>(undefined);
    const visionQueue = useRef<Promise<unknown>>(Promise.resolve());
    const previewVision = useRef<{ player: HTMLVideoElement; videoSeconds: number; vision: DrivingVisionFrame } | undefined>(undefined);
    const previewRevision = useRef(0);
    const previewPending = useRef(false);
    const publishLatestFrame = useRef<() => void>(() => undefined);
    const operation = useRef<AbortController | null>(null);
    const busyRef = useRef('');
    const [busy, setBusy] = useState('');
    const [editor, setEditor] = useState<'add' | { annotationId: string } | null>(null);
    const [annotations, setAnnotations] = useState<ListedAnnotation[]>([]);
    const [included, setIncluded] = useState<string[]>([]);
    const [annotationErrors, setAnnotationErrors] = useState<string[]>([]);
    const [trainingAnnotationErrors, setTrainingAnnotationErrors] = useState<string[]>([]);
    const [savedName, setSavedName] = useState('');
    const [pickedVideos, setPickedVideos] = useState<File[]>([]);
    const [pickedTelemetry, setPickedTelemetry] = useState<File[]>([]);
    const [workingFolder, setWorkingFolder] = useState<File[] | null>(null);
    const [selectedVideo, setSelectedVideo] = useState<File | null>(null);
    const [telemetryOverrides, setTelemetryOverrides] = useState(new Map<File, File | null>());
    const [selections, setSelections] = useState(new Map<File | string, SelectionState>());
    const folderVideoCount = useMemo(() => workingFolder?.filter(videoFile).length ?? 0, [workingFolder]);
    const folderVideos = useMemo(() => folderVideosWithoutAnnotations(workingFolder ?? [], annotations), [annotations, workingFolder]);
    const videoFiles = useMemo(() => appendFiles(pickedVideos, folderVideos), [pickedVideos, folderVideos]);
    const telemetryFiles = useMemo(() => appendFiles(pickedTelemetry, workingFolder?.filter(telemetryFile) ?? []), [pickedTelemetry, workingFolder]);
    const videoSettings = selectedVideo ? selections.get(selectedVideo) : undefined;
    const adding = editor === 'add';
    const annotation = editor && editor !== 'add' ? annotations.find((item) => item.id === editor.annotationId) : undefined;
    const selectionKey = annotation?.id ?? (adding ? selectedVideo : null);
    const selectedSettings = selectionKey ? selections.get(selectionKey) : undefined;
    const draft = selectedSettings?.selection ?? annotation?.selection;
    const savedTelemetry = selectedVideo && (draft?.version === 2
        ? telemetryFiles.find((file) => fileLabel(file) === fileLabel(selectedVideo).replace(/[^/]+$/, () => draft.telemetryFileName))
        : matchingTelemetry(selectedVideo, telemetryFiles));
    const selectedTelemetry = (() => {
        if (!adding || !selectedVideo) return null;
        const override = telemetryOverrides.get(selectedVideo);
        if (override === null) return null;
        if (override && telemetryFiles.some((file) => sameFile(file, override))) return override;
        const allowSinglePair = draft?.version !== 2 && videoFiles.length === 1 && folderVideoCount === folderVideos.length;
        return savedTelemetry ?? (allowSinglePair && telemetryFiles.length === 1 ? telemetryFiles[0] : null);
    })();
    const previewVideo = annotation?.videoUrl ?? (adding ? selectedVideo : null);
    const previewTelemetry = annotation?.telemetryUrl ?? selectedTelemetry;
    const previewGame = draft?.game ?? inferRecordedGame(annotation?.selection.telemetryFileName ?? selectedTelemetry?.name);
    const [url, setUrl] = useState('');
    const [session, setSession] = useState<RecordedDrivingSession | null>(null);
    const [loadingTelemetry, setLoadingTelemetry] = useState(false);
    const { maxTransitionSeconds, telemetryMaxAgeMs } = props.configuration.runtime;
    const maxShiftSeconds = Math.min(0.5, maxTransitionSeconds, telemetryMaxAgeMs / 1000);
    const gearShifts = useMemo(() => session ? findRecordedGearShifts(session, maxShiftSeconds) : [], [session, maxShiftSeconds]);
    const sessionRef = useRef(session); sessionRef.current = session;
    const presentedFrames = useRef<ReturnType<typeof watchPresentedVideoFrames> | null>(null);
    const [time, setTime] = useState(0);
    const [duration, setDuration] = useState(0);
    const [playbackSpeed, setPlaybackSpeed] = useState(1);
    const [error, setError] = useState('');
    const [previewVisionError, setPreviewVisionError] = useState('');
    const [inspection, setInspection] = useState<{ vision: DrivingVisionFrame; image: string; time: number } | null>(null);
    const [selectedLabel, setSelectedLabel] = useState<string | null>('');
    const visionLabels = inspection?.vision.classNames ?? [];
    const channel = selectedLabel === null ? visionLabels.length : Math.max(0, visionLabels.indexOf(selectedLabel));
    const isDepthChannel = channel === visionLabels.length;
    const channelLabel = isDepthChannel ? 'Relative depth' : visionLabels[channel];
    const locked = props.disabled || Boolean(busy) || loadingTelemetry;
    const queued = useMemo(() => annotations.filter((item) => included.includes(item.id)), [annotations, included]);
    const replayReady = queued.length > 0;
    const folderPairCount = annotations.filter((item) => item.folderPath).length;
    const folderError = workingFolder && ((!pickedVideos.length && !folderVideoCount) || !telemetryFiles.length)
        ? 'Choose a folder containing a video and telemetry .jsonl file, or select the missing file individually.' : '';

    const changeBusy = (value: string) => {
        busyRef.current = value;
        if (mounted.current) { setBusy(value); current.current.onBusyChange?.(Boolean(value)); }
    };
    const detect = (source: HTMLCanvasElement, signal?: AbortSignal) => {
        if (!models.current) {
            const loading = RecordedDrivingVision.create();
            models.current = loading;
            void loading.catch(() => { if (models.current === loading) models.current = undefined; });
        }
        const loading = models.current;
        const next = visionQueue.current.then(async () => {
            const model = await loading;
            if (signal) checkAbort(signal);
            return model.detect(source);
        });
        visionQueue.current = next.catch(() => undefined);
        return next;
    };
    const clearPreviewFrame = () => {
        previewRevision.current++;
        current.current.onFrame(null);
    };
    const publishFrame = () => {
        if (busyRef.current) return;
        const player = video.current;
        const recording = sessionRef.current;
        if (player) setTime(player.currentTime);
        if (!recording || !player || player.readyState < 2 || player.seeking || player.error) {
            clearPreviewFrame(); return;
        }
        const frames = presentedFrames.current;
        const mediaTime = frames?.player === player ? frames.read() : undefined;
        const telemetry = mediaTime === undefined ? null : findRecordedFrameTelemetry(recording, mediaTime);
        if (!telemetry) { clearPreviewFrame(); return; }
        const videoSeconds = telemetry.timeSeconds;
        const frame = { session: recording, telemetry, videoSeconds };
        const revision = ++previewRevision.current;
        const cached = previewVision.current;
        if (cached?.player === player && cached.videoSeconds === videoSeconds) {
            current.current.onFrame({ ...frame, vision: cached.vision });
            return;
        }
        current.current.onFrame(frame);
        if (previewPending.current) return;
        previewPending.current = true;
        const isCurrent = () => mounted.current && !busyRef.current && previewRevision.current === revision;
        void (async () => {
            try {
                const vision = await detect(originalFrame(player));
                if (mounted.current && video.current === player) {
                    previewVision.current = { player, videoSeconds, vision };
                    if (previewVisionError) setPreviewVisionError('');
                }
                if (isCurrent()) current.current.onFrame({ ...frame, vision });
            } catch (reason) {
                if (isCurrent()) setPreviewVisionError(message(reason));
            } finally {
                previewPending.current = false;
                if (mounted.current && previewRevision.current !== revision) publishLatestFrame.current();
            }
        })();
    };
    publishLatestFrame.current = publishFrame;

    useEffect(() => {
        if (!adding || !selectedVideo || videoSettings) return;
        let active = true;
        const remember = (settings: SelectionState) => {
            if (active) setSelections((previous) => new Map(previous).set(selectedVideo, settings));
        };
        const bridge = window.recordedTrainingRanges;
        if (bridge) {
            void bridge.read(selectedVideo).then((selection) => remember({ selection: selection ?? FULL_RECORDING }))
                .catch((reason) => remember({ selection: FULL_RECORDING, error: `Could not load saved ranges. ${message(reason)}` }));
        } else remember({ selection: FULL_RECORDING });
        return () => { active = false; };
    }, [adding, selectedVideo, videoSettings]);
    useEffect(() => {
        setDuration(0); setTime(0); setError(''); setPreviewVisionError(''); setInspection(null);
        previewVision.current = undefined;
        clearPreviewFrame();
        if (!previewVideo || typeof previewVideo === 'string') { setUrl(previewVideo || ''); return; }
        const next = URL.createObjectURL(previewVideo);
        setUrl(next);
        return () => URL.revokeObjectURL(next);
        // File identity owns the video URL and the matching inspection results.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [previewVideo]);
    useEffect(() => {
        const player = video.current;
        if (!player) return;
        const frames = watchPresentedVideoFrames(player, () => publishLatestFrame.current());
        presentedFrames.current = frames;
        return () => {
            presentedFrames.current = null;
            frames.stop();
        };
    }, [url]);
    useEffect(() => {
        const player = video.current;
        if (!player) return;
        player.defaultPlaybackRate = playbackSpeed;
        player.playbackRate = playbackSpeed;
    }, [url, playbackSpeed]);
    useEffect(() => {
        setSession(null); sessionRef.current = null; clearPreviewFrame(); setError(''); setPreviewVisionError('');
        setInspection(null);
        if (!previewTelemetry) { setLoadingTelemetry(false); return; }
        const controller = new AbortController();
        const { signal } = controller;
        setLoadingTelemetry(true);
        void readTelemetry(previewTelemetry, previewGame, signal).then((recording) => {
            if (signal.aborted) return;
            setSession(recording);
        }).catch((reason) => { if (!signal.aborted) setError(message(reason)); })
            .finally(() => { if (!signal.aborted) setLoadingTelemetry(false); });
        return () => controller.abort();
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [previewTelemetry, previewGame]);
    useEffect(() => {
        publishFrame();
        // Refresh the playhead when telemetry loads.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session]);
    useEffect(() => {
        onReplayReadyChange?.(replayReady);
    }, [onReplayReadyChange, replayReady]);
    useEffect(() => { onReplaySelectionChange?.(); }, [onReplaySelectionChange, queued]);
    useEffect(() => {
        mounted.current = true;
        return () => {
            mounted.current = false; operation.current?.abort(); clearPreviewFrame();
            const loading = models.current;
            models.current = undefined;
            void loading?.then((model) => model.dispose()).catch(() => undefined);
            current.current.onBusyChange?.(false); current.current.onReplayReadyChange?.(false);
        };
        // The refs outlive individual recording selections.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const runOperation = async (label: string, work: (signal: AbortSignal) => Promise<void>, external?: AbortSignal) => {
        if (busyRef.current) throw new Error('Wait for the current recording operation to finish.');
        const controller = new AbortController();
        const abort = () => controller.abort();
        if (external?.aborted) throw abortError();
        external?.addEventListener('abort', abort, { once: true });
        operation.current = controller; changeBusy(label); setError('');
        previewRevision.current++;
        video.current?.pause();
        try { await work(controller.signal); }
        catch (reason) { if (controller.signal.aborted) throw abortError(); throw reason; }
        finally {
            external?.removeEventListener('abort', abort);
            if (operation.current === controller) { operation.current = null; changeBusy(''); if (mounted.current) publishLatestFrame.current(); }
        }
    };
    const replay: RecordedFrameViewerHandle['replay'] = async (consume, signal, onProgress) => {
        if (!replayReady) throw new Error('Select at least one training annotation with footage.');
        await runOperation('Replaying recordings', async (active) => {
            const { ALL_FORMATS, Input, UrlSource, VideoSampleSink } = await import('mediabunny');
            const recent = new Map<string, Pick<RecordedDrivingFrame, 'vision' | 'visionError'>>();
            let pairedFrames = 0;
            for (let recordingIndex = 0; recordingIndex < queued.length; recordingIndex++) {
                checkAbort(active);
                const item = queued[recordingIndex];
                const { telemetryUrl, videoUrl, selection } = item;
                const { ranges, fullRecordingLabel } = selection;
                const replayGame = selection.game ?? inferRecordedGame(selection.telemetryFileName);
                const name = annotationLabel(item);
                try {
                    const preview = item.id === annotation?.id && url === videoUrl && previewGame === replayGame;
                    const recording = (preview && sessionRef.current) || await readTelemetry(telemetryUrl, replayGame, active);
                    checkAbort(active);
                    const input = new Input({ formats: ALL_FORMATS, source: new UrlSource(videoUrl, { getRetryDelay: () => null }) });
                    const closeInput = () => input.dispose();
                    active.addEventListener('abort', closeInput, { once: true });
                    try {
                        const track = await input.getPrimaryVideoTrack();
                        checkAbort(active);
                        if (!track) throw new Error('This recording has no video track.');
                        const videoDuration = await track.computeDuration();
                        const overlap = alignedRange(videoDuration, recording);
                        checkAbort(active);
                        if (!overlap) throw new Error('The video and telemetry timelines do not overlap.');
                        const scheduled = new Map<number, ScheduledReplayFrame>();
                        const inclusiveEnd = Math.min(videoDuration, recording.durationSeconds);
                        const clips = (ranges ?? [{ start: overlap.start, end: inclusiveEnd, label: fullRecordingLabel }]).map((range) => {
                            const start = Math.max(range.start, overlap.start), end = Math.min(range.end, inclusiveEnd);
                            const duration = end - start;
                            const clipId = JSON.stringify([videoUrl, telemetryUrl,
                                ranges === null ? null : [range.start, range.end]]);
                            const bounds = { clipStartSeconds: start, clipEndSeconds: end };
                            if (duration < RECORDED_FRAME_SECONDS - REPLAY_TIME_TOLERANCE_SECONDS) {
                                return { requests: [], clipLabel: range.label, clipId, ...bounds };
                            }
                            const frameCount = Math.floor((duration + REPLAY_TIME_TOLERANCE_SECONDS) / RECORDED_FRAME_SECONDS) + 1;
                            const times = Array.from({ length: frameCount }, (_, index) => Math.min(start + index * RECORDED_FRAME_SECONDS, end));
                            const requests = pairedFrameRequests(recording, times);
                            for (const { time, rowIndex } of requests) {
                                const target = scheduled.get(time);
                                if (target) target.count++;
                                else scheduled.set(time, { count: 1, rowIndex });
                            }
                            return { requests, clipLabel: range.label, clipId, ...bounds };
                        });
                        const totalFrames = clips.reduce((total, clip) => total + clip.requests.length, 0);
                        let processedFrames = 0;
                        const reportProgress = () => onProgress?.({ recordingNumber: recordingIndex + 1,
                            recordingCount: queued.length, processedFrames, totalFrames });
                        reportProgress();
                        if (!totalFrames) continue;

                        // Decode shared targets in time order, and release each pair after its last clip uses it.
                        const times = Array.from(scheduled.keys()).sort((a, b) => a - b);
                        const clipOrder = (function* () {
                            for (const { requests, ...clip } of clips) {
                                for (let index = 0; index < requests.length; index++) {
                                    const { time, replayRole, sampleSeconds } = requests[index];
                                    yield { time, ...clip, startsClip: index === 0, replayRole, sampleSeconds };
                                }
                            }
                        })();
                        let pending = clipOrder.next();
                        let startsRange = true;
                        let previousSegment: number | undefined;
                        let next = 0;
                        for await (const sample of new VideoSampleSink(track).samplesAtTimestamps(times)) {
                            const target = scheduled.get(times[next++])!;
                            try {
                                checkAbort(active);
                                target.frame = null;
                                const telemetry = sample && findRecordedFrameTelemetry(recording, sample.timestamp);
                                if (sample && telemetry?.index === target.rowIndex) {
                                    const key = JSON.stringify([videoUrl, sample.timestamp]);
                                    let visual = recent.get(key);
                                    if (!visual) {
                                        try {
                                            visual = { vision: await detect(decodedFrame(sample), active) };
                                        } catch (reason) {
                                            checkAbort(active);
                                            if (isAbortError(reason)) throw reason;
                                            visual = { visionError: message(reason) };
                                        }
                                        if (recent.size === RECENT_REPLAY_FRAMES) recent.delete(recent.keys().next().value!);
                                        recent.set(key, visual);
                                    }
                                    target.frame = { session: recording, telemetry, videoSeconds: telemetry.timeSeconds,
                                        videoSampleTime: sample.timestamp, ...visual };
                                }
                            } finally {
                                sample?.close();
                            }
                            checkAbort(active);
                            processedFrames += target.count;
                            reportProgress();

                            while (!pending.done) {
                                checkAbort(active);
                                const { time, clipLabel, startsClip, replayRole, ...clip } = pending.value;
                                const pendingTarget = scheduled.get(time)!;
                                const frame = pendingTarget.frame;
                                if (frame === undefined) break;
                                pending = clipOrder.next();
                                if (--pendingTarget.count === 0) scheduled.delete(time);
                                startsRange ||= startsClip;
                                if (!frame) {
                                    if (replayRole !== 'history') startsRange = true;
                                    continue;
                                }
                                const { segment } = frame.telemetry;
                                startsRange ||= previousSegment !== undefined && segment !== previousSegment;
                                await consume({ ...frame, recordingId: item.id, recordingName: name, sourceId: videoUrl,
                                    telemetrySourceId: telemetryUrl, startsRange, replayRole, ...clip,
                                    ...(clipLabel ? { clipLabel } : {}) });
                                startsRange = false;
                                previousSegment = segment;
                                if (replayRole !== 'history') pairedFrames++;
                            }
                        }
                    } finally {
                        active.removeEventListener('abort', closeInput);
                        if (!active.aborted) closeInput();
                    }
                } catch (reason) {
                    checkAbort(active);
                    if (isAbortError(reason)) throw reason;
                    throw new Error(`${name}: ${message(reason)}`);
                }
            }
            checkAbort(active);
            if (!pairedFrames) throw new Error('No decoded video frames had matching recorded telemetry in the selected ranges.');
        }, signal);
    };
    useImperativeHandle(ref, () => ({
        countTrainingClips: () => queued.reduce((count, { selection }) => count + (selection.ranges?.length ?? 1), 0),
        trainingClipLabels: () => Array.from(new Set(queued.flatMap(({ selection }) =>
            (selection.ranges ?? [{ label: selection.fullRecordingLabel }]).map(({ label }) => label?.trim() || null)))),
        replay,
    }));

    const reportError = (reason: unknown) => { if (mounted.current && !(reason instanceof Error && reason.name === 'AbortError')) setError(message(reason)); };
    const inspect = async () => {
        const player = video.current;
        if (!player) return;
        try {
            await runOperation('Inspecting frame', async (signal) => {
                const frames = presentedFrames.current;
                const mediaTime = frames?.player === player ? frames.read() : undefined;
                const recording = sessionRef.current;
                const telemetry = mediaTime === undefined || !recording ? null : findRecordedFrameTelemetry(recording, mediaTime);
                const pairedTime = telemetry?.timeSeconds;
                const source = originalFrame(player);
                const cached = previewVision.current;
                const vision = cached?.player === player && cached.videoSeconds === pairedTime
                    ? cached.vision : await detect(source, signal);
                checkAbort(signal);
                if (pairedTime !== undefined) previewVision.current = { player, videoSeconds: pairedTime, vision };
                setPreviewVisionError('');
                setInspection({ vision, image: source.toDataURL('image/jpeg', 0.9), time: mediaTime ?? player.currentTime });
            });
        } catch (reason) { reportError(reason); }
    };
    useEffect(() => {
        const canvas = heatmap.current;
        if (!canvas || !inspection) return;
        const context = canvas.getContext('2d');
        if (!context) return;
        canvas.width = DRIVING_VISION_WIDTH; canvas.height = DRIVING_VISION_HEIGHT;
        const pixels = context.createImageData(canvas.width, canvas.height);
        const cells = canvas.width * canvas.height;
        for (let pixel = 0; pixel < cells; pixel++) {
            const value = Math.round(255 * inspection.vision.features[channel * cells + pixel]);
            pixels.data[pixel * 4] = value;
            pixels.data[pixel * 4 + 1] = value;
            pixels.data[pixel * 4 + 2] = value;
            pixels.data[pixel * 4 + 3] = 255;
        }
        context.putImageData(pixels, 0, 0);
    }, [inspection, channel]);

    const addVideos = (files: File[]) => {
        const added = appendFiles(videoFiles, files).slice(videoFiles.length);
        setPickedVideos([...pickedVideos, ...added]);
        setSavedName('');
        if (!selectedVideo) setSelectedVideo(videoFiles[0] ?? added[0] ?? null);
    };
    const chooseTelemetry = (files: FileList | null) => {
        const selected = Array.from(files ?? []).filter(telemetryFile);
        if (selectedVideo && selected.length === 1) {
            setTelemetryOverrides((previous) => new Map(previous).set(selectedVideo, selected[0]));
        }
        setPickedTelemetry(appendFiles(pickedTelemetry, selected));
    };
    const editSelection = (changes: Partial<Pick<TrainingRangeDraft, 'ranges' | 'fullRecordingLabel' | 'game'>>) => {
        if (!selectionKey || !draft || selectedSettings?.error) return;
        setSavedName('');
        setSelections((previous) => {
            const prior = previous.get(selectionKey);
            return new Map(previous).set(selectionKey, {
                ...prior, selection: { ...(prior?.selection ?? draft), ...changes }, dirty: true,
            });
        });
    };
    const openEditor = (next: typeof editor) => {
        setSavedName('');
        setEditor(next);
    };
    const rememberAnnotations = (loaded: ListedAnnotation[], mode: 'merge' | 'folder' | 'training' = 'merge') => {
        const replaceFolder = mode === 'folder';
        const existing = new Map(annotations.map((item) => [item.id, item]));
        const next = new Map(annotations.filter((item) => !replaceFolder || !item.folderPath || item.imported)
            .map((item) => [item.id, replaceFolder ? { ...item, folderPath: undefined } : item]));
        for (const item of loaded) {
            next.set(item.id, { ...next.get(item.id), ...item, imported: existing.get(item.id)?.imported || !item.folderPath });
        }
        const list = Array.from(next.values());
        const pickedIds = new Set(loaded.map(({ id }) => id));
        setAnnotations(list);
        setIncluded((previous) => list.filter(({ id, selection }) => selection.ranges?.length !== 0
            && (mode === 'training' ? pickedIds.has(id) : !existing.has(id) || previous.includes(id))).map(({ id }) => id));
        if (annotation && !next.has(annotation.id)) openEditor(null);
    };
    const chooseWorkingFolder = async (files: File[]) => {
        const applyFolder = (loaded: ListedAnnotation[], folder: string | null) => {
            setWorkingFolder(files);
            current.current.onWorkingFolderChange?.(folder);
            const videos = appendFiles(pickedVideos, folderVideosWithoutAnnotations(files, loaded));
            if (!selectedVideo || !videos.includes(selectedVideo)) {
                setSelectedVideo(videos.length === 1 ? videos[0] : null);
                if (adding) setSavedName('');
            }
        };
        const bridge = window.recordedTrainingRanges;
        const preparedSamples = window.preparedDrivingSamples;
        if (!bridge && !preparedSamples) { applyFolder([], null); return; }
        try {
            await runOperation('Searching working folder', async (signal) => {
                const jsonFiles = files.filter((file) => /\.json$/i.test(file.name));
                const [folder, results] = await Promise.all([
                    files[0] && preparedSamples ? preparedSamples.selectWorkingFolder(files[0], files[0].webkitRelativePath) : null,
                    bridge && jsonFiles.length ? bridge.scan(jsonFiles) : [],
                ]);
                checkAbort(signal);
                const loaded: ListedAnnotation[] = [], errors: string[] = [];
                results.forEach((result, index) => {
                    if (!result) return;
                    const folderPath = folderRelativePath(jsonFiles[index]);
                    if ('error' in result) errors.push(`${folderPath}: ${result.error}`);
                    else loaded.push({ ...result, folderPath });
                });
                applyFolder(loaded, folder);
                if (bridge) rememberAnnotations(loaded, 'folder');
                setAnnotationErrors(errors);
            });
        } catch (reason) { reportError(reason); }
    };
    const openTrainingAnnotations = async (files: File[]) => {
        const bridge = window.recordedTrainingRanges;
        if (!bridge || !files.length) return;
        try {
            await runOperation('Opening training annotations', async (signal) => {
                setTrainingAnnotationErrors([]);
                const result = await Promise.allSettled(files.map((file) => bridge.open(file)));
                checkAbort(signal);
                const loaded: TrainingAnnotation[] = [], errors: string[] = [];
                result.forEach((item, index) => {
                    if (item.status === 'fulfilled') loaded.push(item.value);
                    else errors.push(`${files[index].name}: ${message(item.reason)}`);
                });
                rememberAnnotations(loaded, 'training');
                setTrainingAnnotationErrors(errors);
            });
        } catch (reason) { reportError(reason); }
    };
    const dirty = Boolean(selectedSettings?.dirty
        || (draft?.version === 2 && selectedTelemetry && draft.telemetryFileName !== selectedTelemetry.name));
    const canSave = Boolean(window.recordedTrainingRanges && session && draft
        && (annotation ? dirty : selectedVideo && selectedTelemetry && (dirty || draft.version === 1)));
    const saveSelection = async () => {
        const bridge = window.recordedTrainingRanges;
        if (!canSave || !bridge || !selectionKey || !draft) return;
        const fullRecordingLabel = draft.ranges === null ? draft.fullRecordingLabel?.trim() : undefined;
        const changes: TrainingRangeDraft = { ranges: draft.ranges, ...(fullRecordingLabel ? { fullRecordingLabel } : {}),
            ...(draft.game !== undefined ? { game: draft.game } : {}) };
        const persist = annotation ? () => bridge.update(annotation.id, changes)
            : selectedVideo && selectedTelemetry ? () => bridge.write(selectedVideo, selectedTelemetry, changes) : null;
        if (!persist) return;
        try {
            await runOperation('Saving training annotation', async (signal) => {
                const saved = await persist();
                checkAbort(signal);
                setSelections((previous) => {
                    const next = new Map(previous);
                    if (annotation) next.delete(selectionKey);
                    else next.set(selectionKey, { selection: saved.selection });
                    return next;
                });
                setSavedName(saved.name);
                if (annotation) {
                    setAnnotations((previous) => previous.map((item) => item.id === saved.id ? { ...item, ...saved } : item));
                    if (saved.selection.ranges?.length === 0) setIncluded((previous) => previous.filter((id) => id !== saved.id));
                } else {
                    const folderPath = selectedVideo && workingFolder?.includes(selectedVideo)
                        ? folderRelativePath(selectedVideo).replace(/[^/]+$/, () => saved.name) : undefined;
                    rememberAnnotations([{ ...saved, folderPath }]);
                    if (folderPath) {
                        setSelectedVideo(null);
                        setEditor({ annotationId: saved.id });
                    }
                }
            });
        } catch (reason) { reportError(reason); }
    };
    const seek = (seconds: number) => {
        if (!video.current) return;
        video.current.pause();
        presentedFrames.current?.clear();
        video.current.currentTime = Math.min(seconds, Math.max(0, duration - 0.001));
        setTime(video.current.currentTime);
    };
    const trainingPicker = <div className="recorded-training-picker">
        <label className="recorded-setting">Select annotation files for training
            <input type="file" accept=".json" multiple disabled={props.disabled || Boolean(busy) || !window.recordedTrainingRanges}
                onChange={(event) => {
                    const files = Array.from(event.target.files ?? []);
                    event.target.value = '';
                    void openTrainingAnnotations(files);
                }} />
        </label>
        {trainingAnnotationErrors.length > 0 && <ul className="driving-error" role="alert">
            {trainingAnnotationErrors.map((item, index) => <li key={index}>{item}</li>)}
        </ul>}
        {annotations.length > 0 && <fieldset className="recorded-training-set" disabled={props.disabled || Boolean(busy)}>
            <legend>Annotations for training ({queued.length} selected)</legend>
            {annotations.map((item) => <label key={item.id}>
                <input type="checkbox" checked={included.includes(item.id)} disabled={item.selection.ranges?.length === 0}
                    onChange={(event) => setIncluded(event.target.checked ? [...included, item.id] : included.filter((id) => id !== item.id))} />
                <span>{annotationLabel(item)}<small>{item.selection.videoFileName} · {item.selection.telemetryFileName}</small>
                    <small>{item.selection.ranges === null ? 'Full aligned recording'
                        : item.selection.ranges.length ? `${item.selection.ranges.length} selected ranges` : 'No footage selected'}</small></span>
            </label>)}
        </fieldset>}
    </div>;
    return <section className="driving-card recorded-frame-viewer" aria-label="Training annotations">
        <div className="driving-card-title"><h2>Training annotations</h2></div>
        <label className="recorded-setting">Working folder
            <input type="file" multiple disabled={locked}
                {...{ webkitdirectory: '' } as React.InputHTMLAttributes<HTMLInputElement>}
                onChange={(event) => {
                    const files = Array.from(event.target.files ?? []);
                    event.target.value = '';
                    void chooseWorkingFolder(files);
                }} />
        </label>
        {workingFolder && window.recordedTrainingRanges && <p className="driving-note" role="status">
            {workingFolder[0]?.webkitRelativePath && `${workingFolder[0].webkitRelativePath.split('/')[0]} · `}
            {folderPairCount} annotated recording {folderPairCount === 1 ? 'pair' : 'pairs'} found
        </p>}
        <div className="driving-buttons">
            <button aria-pressed={adding} disabled={props.disabled || Boolean(busy)} onClick={() => openEditor('add')}>Add new training annotation</button>
        </div>
        <p className="driving-note">{window.recordedTrainingRanges
            ? 'Keep each annotation with its video and telemetry JSONL in the working folder.'
            : 'Open and save training annotations in the desktop app.'}</p>
        {annotationErrors.length > 0 && <ul className="driving-error" role="alert">
            {annotationErrors.map((item, index) => <li key={index}>{item}</li>)}
        </ul>}
        {annotations.length > 0 && <div className="driving-buttons recorded-edit-buttons" role="group" aria-label="Edit loaded annotations">
            {annotations.map((item) => <button key={item.id} disabled={props.disabled || Boolean(busy)}
                aria-pressed={annotation?.id === item.id} onClick={() => openEditor({ annotationId: item.id })}>
                Edit {annotationLabel(item)}
            </button>)}
        </div>}
        {props.trainingPickerContainer ? createPortal(trainingPicker, props.trainingPickerContainer) : trainingPicker}
        <div hidden={!adding}>
            {folderVideoCount > 0 && !folderVideos.length && <p className="driving-note">
                All videos in the working folder already have training annotations.
            </p>}
            <div className="recorded-file-inputs">
                <label>Recorded video<input type="file" accept="video/*,.mkv,.avi" multiple disabled={locked || !adding}
                    onChange={(event) => addVideos(Array.from(event.target.files ?? []).filter(videoFile))} /></label>
                <label>Telemetry JSONL<input type="file" accept=".jsonl" multiple disabled={locked || !adding}
                    onChange={(event) => chooseTelemetry(event.target.files)} /></label>
            </div>
            {(folderVideos.length > 0 || videoFiles.length > 1) && <label className="recorded-setting">Video in folder<select value={selectedVideo ? videoFiles.indexOf(selectedVideo) : ''} disabled={locked}
                onChange={(event) => setSelectedVideo(event.target.value === '' ? null : videoFiles[Number(event.target.value)])}>
                <option value="">Select a video to review</option>{videoFiles.map((file, index) => <option key={index} value={index}>{fileLabel(file)}</option>)}</select></label>}
            {telemetryFiles.length > 0 && (videoFiles.length > 1 || telemetryFiles.length > 1) && <label className="recorded-setting">
                Telemetry in folder<select value={selectedTelemetry ? telemetryFiles.findIndex((file) => sameFile(file, selectedTelemetry)) : ''}
                    disabled={locked || !selectedVideo}
                    onChange={(event) => {
                        if (selectedVideo) setTelemetryOverrides((previous) => new Map(previous).set(selectedVideo,
                            event.target.value === '' ? null : telemetryFiles[Number(event.target.value)]));
                    }}>
                    <option value="">Select telemetry</option>{telemetryFiles.map((file, index) => <option key={index} value={index}>{fileLabel(file)}</option>)}
                </select>
            </label>}
        </div>
        {annotation && <dl className="recorded-annotation-details">
            <div><dt>Video</dt><dd>{annotation.selection.videoFileName}</dd></div>
            <div><dt>Telemetry</dt><dd>{annotation.selection.telemetryFileName}</dd></div>
        </dl>}
        {(adding || annotation) && <>
            {savedName && <p role="status">Saved {savedName} beside the video.</p>}
            <label className="recorded-setting">Game for JSONL without game metadata
                <select value={draft?.game ?? ''} disabled={locked || !draft || Boolean(selectedSettings?.error)} onChange={(event) => {
                    const game = event.target.value;
                    editSelection({ game: isDesktopGame(game) ? game : null });
                }}>
                    <option value="">Automatic</option>
                    <option value="acc">Assetto Corsa Competizione</option><option value="ac">Assetto Corsa</option><option value="iracing">iRacing</option>
                </select>
            </label>
        </>}
        {loadingTelemetry && <p role="status">Reading telemetry…</p>}
        {session && <p>{session.game} · {session.rows.length.toLocaleString()} samples · {session.durationSeconds.toFixed(2)} seconds</p>}
        {(error || previewVisionError || (adding && (selectedSettings?.error || folderError))) && <p className="driving-error" role="alert">
            {error || previewVisionError || selectedSettings?.error || folderError}</p>}
        {busy && <p role="status">{busy}</p>}
        {url && <>
            <video key={`video:${url}`} ref={video} className="recorded-video" crossOrigin={annotation ? 'anonymous' : undefined}
                src={url} controls={!locked} preload="auto" aria-label="Original recorded video"
                onLoadedMetadata={({ currentTarget: player }) => setDuration(Number.isFinite(player.duration) ? player.duration : 0)}
                onRateChange={(event) => {
                    const rate = event.currentTarget.playbackRate;
                    if (rate >= MIN_PLAYBACK_SPEED && rate <= MAX_PLAYBACK_SPEED && rate % PLAYBACK_SPEED_STEP === 0) setPlaybackSpeed(rate);
                }}
                onLoadedData={publishFrame} onTimeUpdate={publishFrame} onSeeked={publishFrame}
                onSeeking={() => {
                    presentedFrames.current?.clear();
                    if (!busyRef.current) clearPreviewFrame();
                }}
                onError={() => {
                    setError('The recorded video could not be decoded. Try an MP4 or WebM recording.'); clearPreviewFrame();
                }} />
            <RecordedTimeline key={url} time={time} duration={duration} disabled={locked || duration <= 0.001} seek={seek}
                session={session} />
            <label className="recorded-playback-speed">
                <span>Playback speed <span aria-hidden="true">· {playbackSpeed}×</span></span>
                <input type="range" min={MIN_PLAYBACK_SPEED} max={MAX_PLAYBACK_SPEED} step={PLAYBACK_SPEED_STEP}
                    value={playbackSpeed} aria-valuetext={`${playbackSpeed} times normal speed`} disabled={locked}
                    onChange={(event) => setPlaybackSpeed(event.target.valueAsNumber)} /></label>
            {draft && !selectedSettings?.error && <RecordedTrainingRanges key={annotation?.id ?? JSON.stringify([url, selectedTelemetry && fileLabel(selectedTelemetry)])}
                selection={draft}
                duration={duration} time={time} step={recordedReplayIntervalMs(props.configuration.runtime.controlIntervalMs) / 1000}
                overlap={session ? alignedRange(duration, session) : null} gearShifts={gearShifts}
                disabled={locked || !duration} dirty={dirty} canSave={canSave}
                playhead={() => video.current?.currentTime ?? time} seek={seek}
                change={({ ranges, fullRecordingLabel }) => editSelection({ ranges, fullRecordingLabel })}
                save={() => { void saveSelection(); }} />}
            <h3>Driving vision inspection</h3>
            <div className="recorded-settings">
                <label>Vision channel<select value={inspection ? channel : ''} disabled={locked || !inspection}
                    onChange={(event) => setSelectedLabel(visionLabels[Number(event.target.value)] ?? null)}>
                    {inspection ? <>
                        {visionLabels.map((label, index) => <option key={label} value={index}>{label}</option>)}
                        <option value={visionLabels.length}>Relative depth</option>
                    </> : <option value="">Inspect a frame to load channels</option>}
                </select></label>
            </div>
            <div className="driving-buttons"><button disabled={locked || !duration} onClick={() => { void inspect(); }}>Inspect current frame</button>
                {busy === 'Inspecting frame' && <button className="driving-stop"
                    onClick={() => operation.current?.abort()}>Cancel inspection</button>}</div>
            {inspection && <>
                <div className="recorded-feature-images">
                    <figure><img src={inspection.image} alt={`Original recorded frame at ${timestamp(inspection.time)}`} /><figcaption>Original image · {timestamp(inspection.time)}</figcaption></figure>
                    <figure><canvas ref={heatmap} aria-label={`${channelLabel} observation grid`} />
                        <figcaption>{channelLabel} · {DRIVING_VISION_WIDTH} × {DRIVING_VISION_HEIGHT}</figcaption></figure>
                </div>
                <p className="driving-note">{isDepthChannel
                    ? 'Brighter cells have higher normalized relative depth.'
                    : 'Brighter cells have higher coverage for the selected segment.'}</p>
            </>}
        </>}
    </section>;
});
export default RecordedFrameViewer;
