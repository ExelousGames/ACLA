import React, { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { isDesktopGame, type DesktopGame } from 'contexts/DesktopGameContext';
import type { DrivingModelConfig } from './driving-model-config';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_LABELS, DRIVING_VISION_WIDTH, RecordedDrivingVision,
    type DrivingVisionFrame } from './driving-vision';
import { findRecordedGearShifts, parseRecordedDrivingSessionStream, type RecordedDrivingSession } from './recorded-driving-session';
import { createRecordedOcrMatcher, DEFAULT_RECORDED_OCR_TOLERANCE_MS, parseRecordedTimerPart, RECORDED_OCR_TELEMETRY_FIELDS,
    RECORDED_TIMER_PARTS, recordedOcrMilliseconds, type RecordedOcrTime, type RecordedTimerPart } from './recorded-ocr-timing';
import { createRecordedTimerOcr, type RecordedTimerOcr } from './recorded-timer-ocr';
import RecordedTimerAlignment, { type RecordedTimerAlignmentDraft, type RecordedTimerAlignmentStatus } from './RecordedTimerAlignment';
import RecordedTimeline from './RecordedTimeline';
import RecordedTrainingRanges, { timestamp, type RecordedTimerRegion, type RecordedTimerRegions, TrainingAnnotation,
    TrainingRange, TrainingRangeDraft, TrainingSelection } from './RecordedTrainingRanges';
import './RecordedFrameViewer.css';

const MIN_PLAYBACK_SPEED = 0.25;
const MAX_PLAYBACK_SPEED = 2;
const PLAYBACK_SPEED_STEP = 0.25;
const RECENT_REPLAY_FRAMES = 64;

type TimerPair = { rowIndex: number; differenceMs: number; telemetryValueMs: number; read: RecordedOcrTime } | { error: string };
type TimerRead = { timer: RecordedOcrTime; error?: never } | { timer?: never; error: string };

const hasAllTimerRegions = (regions: Partial<RecordedTimerRegions>): regions is RecordedTimerRegions =>
    RECORDED_TIMER_PARTS.every((part) => regions[part] !== undefined);

const needsTimerRegions = (alignment: TrainingRangeDraft['timerAlignment']) => Boolean(alignment && !('regions' in alignment));

export interface RecordedReplayFrame {
    session: RecordedDrivingSession;
    videoSeconds: number;
    telemetrySeconds: number;
    /** Present only when OCR is configured. A failed read must never use timestamp alignment. */
    timerPair?: TimerPair;
    recordingId?: string;
    recordingName?: string;
    /** Shared by annotations that use the same physical media. */
    sourceId?: string;
    telemetrySourceId?: string;
    startsRange?: boolean;
    clipLabel?: string;
    /** Identifies the original video interval, including across replay gaps. */
    clipId?: string;
}
export interface RecordedDrivingFrame extends RecordedReplayFrame {
    vision?: DrivingVisionFrame;
}
export interface RecordedReplayPosition {
    recordingNumber: number;
    recordingCount: number;
    processedFrames: number;
    totalFrames: number;
}
export interface RecordedFrameViewerHandle {
    countTrainingClips(): number;
    measure(consume: (frame: RecordedReplayFrame) => Promise<void>, signal: AbortSignal,
        onProgress?: (position: RecordedReplayPosition) => void, controlIntervalMs?: number): Promise<void>;
    replay(consume: (frame: RecordedDrivingFrame) => Promise<void>, signal: AbortSignal,
        onProgress?: (position: RecordedReplayPosition) => void, controlIntervalMs?: number,
        options?: { includeVision?: boolean }): Promise<void>;
}
interface Props {
    configuration: DrivingModelConfig;
    disabled: boolean;
    trainingPickerContainer?: HTMLDivElement | null;
    onFrame: (frame: RecordedDrivingFrame | null) => void;
    onBusyChange?: (busy: boolean) => void;
    onReplayReadyChange?: (ready: boolean) => void;
    onReplaySelectionChange?: () => void;
}
interface SelectionState {
    selection: TrainingSelection;
    timerDraft?: RecordedTimerAlignmentDraft;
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
const message = (error: unknown) => error instanceof Error ? error.message : 'Could not read the recording.';
const readTelemetry = async (source: File | string, game: DesktopGame, signal: AbortSignal) => {
    checkAbort(signal);
    if (typeof source !== 'string') return parseRecordedDrivingSessionStream(source.stream(), game, signal);
    const response = await fetch(source, { signal });
    if (!response.ok || !response.body) throw new Error('The annotation’s telemetry file could not be read.');
    return parseRecordedDrivingSessionStream(response.body, game, signal);
};
const telemetryAtVideoStart = (session: RecordedDrivingSession, offsetSeconds = 0) =>
    session.startTimeSeconds - offsetSeconds;
const alignedRange = (duration: number, session: RecordedDrivingSession, telemetryStart: number): TrainingRange | null => {
    const start = Math.max(0, session.startTimeSeconds - telemetryStart);
    const end = Math.min(duration - 0.001, session.startTimeSeconds + session.durationSeconds - telemetryStart);
    return Number.isFinite(duration) && start <= end ? { start, end } : null;
};

function watchPresentedVideoFrames(player: HTMLVideoElement) {
    let frame: { position: number; mediaTime: number } | undefined;
    let callback: number | undefined;
    if (typeof player.requestVideoFrameCallback === 'function' && typeof player.cancelVideoFrameCallback === 'function') {
        const trackFrame: VideoFrameRequestCallback = (_, { mediaTime }) => {
            if (!player.seeking) frame = { position: player.currentTime, mediaTime };
            callback = player.requestVideoFrameCallback(trackFrame);
        };
        callback = player.requestVideoFrameCallback(trackFrame);
    }
    return {
        player,
        clear: () => { frame = undefined; },
        read: () => {
            const position = player.currentTime;
            return frame && (!player.paused || Math.abs(frame.position - position) < 0.0001) ? frame.mediaTime : position;
        },
        stop: () => { if (callback !== undefined) player.cancelVideoFrameCallback(callback); },
    };
}

function loadReplayVideo(video: HTMLVideoElement, url: string, signal: AbortSignal): Promise<void> {
    checkAbort(signal);
    return new Promise((resolve, reject) => {
        const finish = (error?: Error) => {
            clearTimeout(timeout);
            video.removeEventListener('loadeddata', loaded);
            video.removeEventListener('error', failed);
            signal.removeEventListener('abort', aborted);
            error ? reject(error) : resolve();
        };
        const loaded = () => finish();
        const failed = () => finish(new Error('The video could not be decoded. Try an MP4 or WebM recording.'));
        const aborted = () => finish(abortError());
        const timeout = setTimeout(() => finish(new Error('Timed out loading the video.')), 15000);
        video.addEventListener('loadeddata', loaded, { once: true });
        video.addEventListener('error', failed, { once: true });
        signal.addEventListener('abort', aborted, { once: true });
        video.preload = 'auto';
        video.src = url;
    });
}

function seekVideo(video: HTMLVideoElement, seconds: number, signal: AbortSignal,
    frames?: ReturnType<typeof watchPresentedVideoFrames> | null): Promise<void> {
    checkAbort(signal);
    if (!video.seeking && Math.abs(video.currentTime - seconds) < 0.0001 && video.readyState >= 2) return Promise.resolve();
    frames?.clear();
    return new Promise((resolve, reject) => {
        const finish = (error?: Error) => {
            clearTimeout(timeout);
            video.removeEventListener('seeked', seeked);
            video.removeEventListener('error', failed);
            signal.removeEventListener('abort', aborted);
            error ? reject(error) : resolve();
        };
        const seeked = () => finish();
        const failed = () => finish(new Error('The recorded video could not be decoded. Try an MP4 or WebM recording.'));
        const aborted = () => finish(abortError());
        const timeout = setTimeout(() => finish(new Error('Timed out seeking the recorded video.')), 15000);
        video.addEventListener('seeked', seeked, { once: true });
        video.addEventListener('error', failed, { once: true });
        signal.addEventListener('abort', aborted, { once: true });
        try { video.currentTime = seconds; } catch (error) { finish(error instanceof Error ? error : new Error(String(error))); }
    });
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

function cropRecordedTimer(player: HTMLVideoElement, region: RecordedTimerRegion): HTMLCanvasElement {
    if (player.readyState < 2 || !player.videoWidth || !player.videoHeight || player.seeking || player.error) {
        throw new Error('Wait for the recorded video frame to finish loading.');
    }
    const left = Math.floor(region.x * player.videoWidth), top = Math.floor(region.y * player.videoHeight);
    const right = Math.min(player.videoWidth, Math.ceil((region.x + region.width) * player.videoWidth));
    const bottom = Math.min(player.videoHeight, Math.ceil((region.y + region.height) * player.videoHeight));
    const canvas = document.createElement('canvas');
    canvas.width = right - left; canvas.height = bottom - top;
    const context = canvas.getContext('2d');
    if (!context || !canvas.width || !canvas.height) throw new Error('Select a readable area inside the video.');
    context.drawImage(player, left, top, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
    return canvas;
}

const RecordedFrameViewer = forwardRef<RecordedFrameViewerHandle, Props>(function RecordedFrameViewer(props, ref) {
    const { onReplayReadyChange, onReplaySelectionChange } = props;
    const current = useRef(props); current.current = props;
    const video = useRef<HTMLVideoElement>(null);
    const mounted = useRef(true);
    const heatmap = useRef<HTMLCanvasElement>(null);
    const models = useRef<Promise<RecordedDrivingVision> | undefined>(undefined);
    const timerModel = useRef<Promise<RecordedTimerOcr> | undefined>(undefined);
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
    const savedPair = annotation || (selectedTelemetry && savedTelemetry && sameFile(selectedTelemetry, savedTelemetry));
    const previewOffset = savedPair ? draft?.offsetSeconds : undefined;
    const savedTimer = savedPair ? draft?.timerAlignment : undefined;
    const editedTimer = selectedSettings?.timerDraft;
    const timerDraft = useMemo<RecordedTimerAlignmentDraft>(() => {
        if (editedTimer !== undefined) return editedTimer;
        if (!savedTimer) return null;
        return 'regions' in savedTimer ? savedTimer : { field: savedTimer.field, regions: {} };
    }, [savedTimer, editedTimer]);
    const previewVideo = annotation?.videoUrl ?? (adding ? selectedVideo : null);
    const previewTelemetry = annotation?.telemetryUrl ?? selectedTelemetry;
    const previewGame = draft?.game ?? inferRecordedGame(annotation?.selection.telemetryFileName ?? selectedTelemetry?.name);
    const [url, setUrl] = useState('');
    const [session, setSession] = useState<RecordedDrivingSession | null>(null);
    const [loadingTelemetry, setLoadingTelemetry] = useState(false);
    const [timerStatus, setTimerStatus] = useState<RecordedTimerAlignmentStatus>();
    const timerFields = useMemo(() => session ? RECORDED_OCR_TELEMETRY_FIELDS.filter(({ field }) => session.rows.some(({ sample }) => {
        const value = sample[field];
        return typeof value === 'number' && Number.isFinite(value) && value >= 0;
    })) : [], [session]);
    const { maxTransitionSeconds, telemetryMaxAgeMs } = props.configuration.runtime;
    const maxShiftSeconds = Math.min(0.5, maxTransitionSeconds, telemetryMaxAgeMs / 1000);
    const gearShifts = useMemo(() => session ? findRecordedGearShifts(session, maxShiftSeconds) : [], [session, maxShiftSeconds]);
    const telemetryStart = session ? telemetryAtVideoStart(session, previewOffset) : 0;
    const shiftVideoOffset = session ? session.startTimeSeconds - telemetryStart : 0;
    const sessionRef = useRef(session); sessionRef.current = session;
    const presentedFrames = useRef<ReturnType<typeof watchPresentedVideoFrames> | null>(null);
    const [time, setTime] = useState(0);
    const [duration, setDuration] = useState(0);
    const [playbackSpeed, setPlaybackSpeed] = useState(1);
    const [error, setError] = useState('');
    const [previewVisionError, setPreviewVisionError] = useState('');
    const [inspection, setInspection] = useState<{ vision: DrivingVisionFrame; image: string; time: number } | null>(null);
    const [channel, setChannel] = useState(0);
    const locked = props.disabled || Boolean(busy) || loadingTelemetry;
    const queued = useMemo(() => annotations.filter((item) => included.includes(item.id)), [annotations, included]);
    const legacyTimerAnnotation = queued.find(({ selection }) => needsTimerRegions(selection.timerAlignment));
    const replayReady = queued.length > 0 && !legacyTimerAnnotation;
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
    const readTimer = async (player: HTMLVideoElement, regions: RecordedTimerRegions, signal: AbortSignal): Promise<TimerRead> => {
        checkAbort(signal);
        // Capture all three crops before inference so they come from the same decoded frame.
        const crops = RECORDED_TIMER_PARTS.map((part) => ({ part, image: cropRecordedTimer(player, regions[part]) }));
        if (!timerModel.current) {
            const loading = createRecordedTimerOcr();
            timerModel.current = loading;
            void loading.catch(() => { if (timerModel.current === loading) timerModel.current = undefined; });
        }
        const model = await timerModel.current;
        const timer: RecordedOcrTime = { minutes: 0, seconds: 0, milliseconds: 0 };
        const unreadable: RecordedTimerPart[] = [];
        for (const { part, image } of crops) {
            checkAbort(signal);
            const digits = await model.recognize(image, signal);
            checkAbort(signal);
            const value = parseRecordedTimerPart(part, digits);
            if (value === null) unreadable.push(part);
            else timer[part] = value;
        }
        if (unreadable.length) return { error: `Could not read the timer digits for ${unreadable.join(', ')}. Check the selected areas.` };
        return { timer };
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
        const videoSeconds = frames?.player === player ? frames.read() : player.currentTime;
        const frame = { session: recording, videoSeconds, telemetrySeconds: telemetryAtVideoStart(recording, previewOffset) + videoSeconds };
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
        const frames = watchPresentedVideoFrames(player);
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
    useEffect(() => { setTimerStatus(undefined); }, [previewVideo, previewTelemetry, previewGame, timerDraft]);
    useEffect(() => {
        publishFrame();
        // Refresh the playhead when telemetry or saved alignment changes.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [session, previewOffset]);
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
            const loadingOcr = timerModel.current;
            timerModel.current = undefined;
            void loadingOcr?.then((model) => model.dispose()).catch(() => undefined);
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
    const testTimer = async () => {
        const player = video.current;
        if (!player || !session || !timerDraft || !hasAllTimerRegions(timerDraft.regions) || busyRef.current) return;
        const { field, regions } = timerDraft;
        setTimerStatus({ kind: 'pending', message: 'Reading minutes, seconds, and milliseconds…' });
        try {
            await runOperation('Checking OCR alignment', async (signal) => {
                const frames = presentedFrames.current;
                const videoSeconds = frames?.player === player ? frames.read() : player.currentTime;
                const { timer, error: readError } = await readTimer(player, regions, signal);
                if (!timer) throw new Error(readError);
                const stamp = `${timer.minutes}:${String(timer.seconds).padStart(2, '0')}.${String(timer.milliseconds).padStart(3, '0')}`;
                const pair = createRecordedOcrMatcher(session, field).match(recordedOcrMilliseconds(timer), telemetryStart + videoSeconds,
                    { maxDifferenceMs: Math.min(DEFAULT_RECORDED_OCR_TOLERANCE_MS, telemetryMaxAgeMs) });
                if (!pair) throw new Error(`Read ${stamp}, but no unambiguous telemetry sample matches. Check the selected clock.`);
                setTimerStatus({ kind: 'success', message: `At video ${videoSeconds.toFixed(3)} s, read ${stamp} → telemetry row ${pair.row.index + 1} (${pair.telemetryValueMs.toFixed(1)} ms; ${pair.differenceMs.toFixed(1)} ms difference).` });
            });
        } catch (reason) {
            if (mounted.current && !(reason instanceof Error && reason.name === 'AbortError')) {
                setTimerStatus({ kind: 'error', message: message(reason) });
            }
        }
    };
    const walkReplay = async (label: string, consume: (frame: RecordedReplayFrame, player: HTMLVideoElement, signal: AbortSignal) => Promise<void>,
        signal: AbortSignal, onProgress?: (position: RecordedReplayPosition) => void,
        controlIntervalMs = current.current.configuration.runtime.controlIntervalMs) => {
            if (legacyTimerAnnotation) throw new Error(`Set and save the three timer areas in ${annotationLabel(legacyTimerAnnotation)} before training.`);
            if (!replayReady) throw new Error('Select at least one training annotation with footage.');
            await runOperation(label, async (active) => {
                const step = Math.max(0.1, controlIntervalMs / 1000);
                for (let recordingIndex = 0; recordingIndex < queued.length; recordingIndex++) {
                    checkAbort(active);
                    const item = queued[recordingIndex];
                    const { telemetryUrl, videoUrl, selection } = item;
                    const { ranges, fullRecordingLabel } = selection;
                    const savedAlignment = selection.timerAlignment;
                    const timerAlignment = savedAlignment && 'regions' in savedAlignment ? savedAlignment : undefined;
                    const replayGame = selection.game ?? inferRecordedGame(selection.telemetryFileName);
                    const name = annotationLabel(item);
                    const preview = item.id === annotation?.id && url === videoUrl && sessionRef.current && duration ? video.current : null;
                    const player = preview ?? document.createElement('video');
                    const frames = preview ? presentedFrames.current : watchPresentedVideoFrames(player);
                    const previousTime = player.currentTime;
                    try {
                        player.pause();
                        const recording = (preview && previewGame === replayGame && sessionRef.current)
                            || await readTelemetry(telemetryUrl, replayGame, active);
                        checkAbort(active);
                        if (!preview) {
                            player.crossOrigin = 'anonymous';
                            await loadReplayVideo(player, videoUrl, active);
                        }
                        const telemetryStart = telemetryAtVideoStart(recording, selection.offsetSeconds);
                        const matcher = timerAlignment ? createRecordedOcrMatcher(recording, timerAlignment.field) : undefined;
                        if (matcher?.size === 0) throw new Error('The telemetry clock selected for OCR alignment is unavailable. Edit the annotation to choose another clock.');
                        // OCR derives the clock from each image, so the estimated timeline must not trim the footage.
                        const overlap = timerAlignment
                            ? Number.isFinite(player.duration) && player.duration > 0.001 ? { start: 0, end: player.duration - 0.001 } : null
                            : alignedRange(player.duration, recording, telemetryStart);
                        if (!overlap) throw new Error('The video and telemetry timelines do not overlap.');
                        const clips = (ranges ?? [{ ...overlap, label: fullRecordingLabel }]).map((range, index) => {
                            const start = Math.max(range.start, overlap.start), end = Math.min(range.end, overlap.end);
                            if (end - start < step - 1e-7) {
                                throw new Error(`Range ${index + 1} needs at least ${step} s of aligned video and telemetry.`);
                            }
                            const frameCount = Math.floor((end - start + 1e-7) / step) + 1;
                            const clipId = JSON.stringify([videoUrl, telemetryUrl, telemetryStart,
                                ranges === null ? null : [range.start, range.end]]);
                            return { start, end, frameCount, clipLabel: range.label, clipId };
                        });
                        const totalFrames = clips.reduce((total, clip) => total + clip.frameCount, 0);
                        let processedFrames = 0;
                        const reportProgress = () => onProgress?.({ recordingNumber: recordingIndex + 1,
                            recordingCount: queued.length, processedFrames, totalFrames });
                        reportProgress();
                        for (const { start, end, frameCount, clipLabel, clipId } of clips) {
                            let previous: { videoSeconds: number; telemetrySeconds: number; rowIndex: number } | undefined;
                            for (let index = 0; index < frameCount; index++) {
                                checkAbort(active);
                                await seekVideo(player, Math.min(start + index * step, end), active, frames); checkAbort(active);
                                if (preview) setTime(player.currentTime);
                                const videoSeconds = frames?.read() ?? player.currentTime;
                                let telemetrySeconds = telemetryStart + videoSeconds;
                                let timerPair: TimerPair | undefined;
                                if (timerAlignment && matcher) {
                                    const { timer: read, error: readError } = await readTimer(player, timerAlignment.regions, active);
                                    const elapsed = previous ? Math.max(0, videoSeconds - previous.videoSeconds) : 0;
                                    const estimate = previous ? previous.telemetrySeconds + elapsed : telemetrySeconds;
                                    const pair = read && matcher.match(recordedOcrMilliseconds(read), estimate, {
                                        minimumRowIndex: previous?.rowIndex,
                                        maxDifferenceMs: Math.min(DEFAULT_RECORDED_OCR_TOLERANCE_MS, telemetryMaxAgeMs),
                                        maxTimeOffsetSeconds: previous && elapsed <= 2 ? 0.5 : undefined,
                                    });
                                    if (read && pair) {
                                        telemetrySeconds = pair.telemetrySeconds;
                                        timerPair = { read, rowIndex: pair.row.index, differenceMs: pair.differenceMs, telemetryValueMs: pair.telemetryValueMs };
                                        previous = { videoSeconds, telemetrySeconds, rowIndex: pair.row.index };
                                    } else timerPair = { error: readError ?? 'OCR timer has no unambiguous nearby telemetry sample.' };
                                }
                                await consume({ session: recording, videoSeconds, telemetrySeconds, ...(timerPair ? { timerPair } : {}),
                                    recordingId: item.id, recordingName: name, sourceId: videoUrl, telemetrySourceId: telemetryUrl,
                                    startsRange: index === 0, clipId,
                                    ...(clipLabel ? { clipLabel } : {}) }, player, active);
                                checkAbort(active);
                                processedFrames++;
                                reportProgress();
                            }
                        }
                        checkAbort(active);
                        if (preview) await seekVideo(preview, previousTime, active, frames);
                    } catch (reason) {
                        checkAbort(active);
                        throw new Error(`${name}: ${message(reason)}`);
                    } finally {
                        if (!preview) { frames?.stop(); player.removeAttribute('src'); player.load(); }
                    }
                }
            }, signal);
    };
    useImperativeHandle(ref, () => ({
        countTrainingClips: () => queued.reduce((count, { selection }) => count + (selection.ranges?.length ?? 1), 0),
        measure: (consume, signal, onProgress, controlIntervalMs) => walkReplay(
            queued.some(({ selection }) => selection.timerAlignment) ? 'Reading timers and counting aligned samples' : 'Counting aligned samples',
            (frame) => consume(frame), signal, onProgress, controlIntervalMs),
        replay: (consume, signal, onProgress, controlIntervalMs, { includeVision = true } = {}) => {
            const recent = new Map<string, DrivingVisionFrame>();
            return walkReplay('Replaying recordings', async (frame, player, active) => {
                if (!includeVision || (frame.timerPair && 'error' in frame.timerPair)) return consume(frame);
                const key = JSON.stringify([frame.sourceId, Math.round(frame.videoSeconds * 1e6)]);
                let vision = recent.get(key);
                if (!vision) {
                    vision = await detect(originalFrame(player), active);
                    if (recent.size === RECENT_REPLAY_FRAMES) recent.delete(recent.keys().next().value!);
                    recent.set(key, vision);
                }
                checkAbort(active);
                await consume({ ...frame, vision });
            }, signal, onProgress, controlIntervalMs);
        },
    }));

    const reportError = (reason: unknown) => { if (mounted.current && !(reason instanceof Error && reason.name === 'AbortError')) setError(message(reason)); };
    const inspect = async () => {
        const player = video.current;
        if (!player) return;
        try {
            await runOperation('Inspecting frame', async (signal) => {
                const frames = presentedFrames.current;
                const time = frames?.player === player ? frames.read() : player.currentTime;
                const source = originalFrame(player);
                const cached = previewVision.current;
                const vision = cached?.player === player && cached.videoSeconds === time
                    ? cached.vision : await detect(source, signal);
                checkAbort(signal);
                previewVision.current = { player, videoSeconds: time, vision };
                setPreviewVisionError('');
                setInspection({ vision, image: source.toDataURL('image/jpeg', 0.9), time });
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
    const editTimerAlignment = (value: RecordedTimerAlignmentDraft) => {
        if (!selectionKey || !draft || selectedSettings?.error) return;
        setSavedName('');
        setSelections((previous) => new Map(previous).set(selectionKey, {
            selection: draft, ...previous.get(selectionKey), timerDraft: value, dirty: true,
        }));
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
        const applyFolder = (loaded: ListedAnnotation[]) => {
            setWorkingFolder(files);
            const videos = appendFiles(pickedVideos, folderVideosWithoutAnnotations(files, loaded));
            if (!selectedVideo || !videos.includes(selectedVideo)) {
                setSelectedVideo(videos.length === 1 ? videos[0] : null);
                if (adding) setSavedName('');
            }
        };
        const bridge = window.recordedTrainingRanges;
        if (!bridge) { applyFolder([]); return; }
        try {
            await runOperation('Searching working folder', async (signal) => {
                const jsonFiles = files.filter((file) => /\.json$/i.test(file.name));
                const results = jsonFiles.length ? await bridge.scan(jsonFiles) : [];
                checkAbort(signal);
                const loaded: ListedAnnotation[] = [], errors: string[] = [];
                results.forEach((result, index) => {
                    if (!result) return;
                    const folderPath = folderRelativePath(jsonFiles[index]);
                    if ('error' in result) errors.push(`${folderPath}: ${result.error}`);
                    else loaded.push({ ...result, folderPath });
                });
                applyFolder(loaded);
                rememberAnnotations(loaded, 'folder');
                setAnnotationErrors(errors);
            });
        } catch (reason) { reportError(reason); }
    };
    const openAnnotations = async (files: File[], purpose: 'edit' | 'training') => {
        const bridge = window.recordedTrainingRanges;
        if (!bridge || !files.length) return;
        const setErrors = purpose === 'training' ? setTrainingAnnotationErrors : setAnnotationErrors;
        try {
            await runOperation('Opening training annotations', async (signal) => {
                setErrors([]);
                const result = await Promise.allSettled(files.map((file) => bridge.open(file)));
                checkAbort(signal);
                const loaded: TrainingAnnotation[] = [], errors: string[] = [];
                result.forEach((item, index) => {
                    if (item.status === 'fulfilled') loaded.push(item.value);
                    else errors.push(`${files[index].name}: ${message(item.reason)}`);
                });
                rememberAnnotations(loaded, purpose === 'training' ? 'training' : 'merge');
                setErrors(errors);
                if (purpose === 'edit' && loaded.length) openEditor({ annotationId: loaded[0].id });
            });
        } catch (reason) { reportError(reason); }
    };
    const dirty = Boolean(selectedSettings?.dirty
        || (draft?.version === 2 && selectedTelemetry && draft.telemetryFileName !== selectedTelemetry.name));
    const timerReadyToSave = !timerDraft || (hasAllTimerRegions(timerDraft.regions) && timerFields.some(({ field }) => field === timerDraft.field));
    const canSave = Boolean(window.recordedTrainingRanges && session && draft
        && timerReadyToSave && (annotation ? dirty : selectedVideo && selectedTelemetry && (dirty || draft.version === 1)));
    const saveSelection = async () => {
        const bridge = window.recordedTrainingRanges;
        if (!canSave || !bridge || !selectionKey || !draft) return;
        const timerAlignment = timerDraft && hasAllTimerRegions(timerDraft.regions)
            ? { field: timerDraft.field, regions: timerDraft.regions } : null;
        const fullRecordingLabel = draft.ranges === null ? draft.fullRecordingLabel?.trim() : undefined;
        const changes: TrainingRangeDraft = { ranges: draft.ranges, ...(fullRecordingLabel ? { fullRecordingLabel } : {}),
            ...(draft.game !== undefined ? { game: draft.game } : {}),
            ...(editedTimer === undefined ? {} : { timerAlignment }) };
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
                    void openAnnotations(files, 'training');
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
                        : item.selection.ranges.length ? `${item.selection.ranges.length} selected ranges` : 'No footage selected'}
                        {needsTimerRegions(item.selection.timerAlignment) ? ' · Set three timer areas'
                            : item.selection.timerAlignment ? ' · OCR timer alignment' : ''}</small></span>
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
        <label className="recorded-setting">Edit saved annotations
            <input type="file" accept=".json" multiple disabled={props.disabled || Boolean(busy) || !window.recordedTrainingRanges}
                onChange={(event) => {
                    const files = Array.from(event.target.files ?? []);
                    event.target.value = '';
                    void openAnnotations(files, 'edit');
                }} />
        </label>
        <p className="driving-note">{window.recordedTrainingRanges
            ? 'Choose annotation JSON files. Keep each annotation with its video and telemetry JSONL.'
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
            {timerDraft && needsTimerRegions(savedTimer) && <p className="driving-note">
                Set and save separate minutes, seconds, and milliseconds areas to use this annotation for training.
            </p>}
            <RecordedTimerAlignment videoRef={video} disabled={locked || !draft || Boolean(selectedSettings?.error)}
                ready={Boolean(duration && session)} value={timerDraft} fields={timerFields}
                onChange={editTimerAlignment} onPreview={() => { void testTimer(); }} status={timerStatus}>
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
            </RecordedTimerAlignment>
            <RecordedTimeline key={url} time={time} duration={duration} disabled={locked || duration <= 0.001} seek={seek}
                session={session} telemetryStart={telemetryStart} />
            <label className="recorded-playback-speed">
                <span>Playback speed <span aria-hidden="true">· {playbackSpeed}×</span></span>
                <input type="range" min={MIN_PLAYBACK_SPEED} max={MAX_PLAYBACK_SPEED} step={PLAYBACK_SPEED_STEP}
                    value={playbackSpeed} aria-valuetext={`${playbackSpeed} times normal speed`} disabled={locked}
                    onChange={(event) => setPlaybackSpeed(event.target.valueAsNumber)} /></label>
            {draft && !selectedSettings?.error && <RecordedTrainingRanges key={annotation?.id ?? JSON.stringify([url, selectedTelemetry && fileLabel(selectedTelemetry)])}
                selection={draft}
                duration={duration} time={time} step={Math.max(0.1, props.configuration.runtime.controlIntervalMs / 1000)}
                overlap={timerDraft && duration > 0.001 ? { start: 0, end: duration - 0.001 }
                    : session ? alignedRange(duration, session, telemetryStart) : null}
                gearShifts={gearShifts} shiftVideoOffset={shiftVideoOffset}
                disabled={locked || !duration} dirty={dirty} canSave={canSave}
                playhead={() => video.current?.currentTime ?? time} seek={seek}
                change={({ ranges, fullRecordingLabel }) => editSelection({ ranges, fullRecordingLabel })}
                save={() => { void saveSelection(); }} />}
            <h3>Driving vision inspection</h3>
            <div className="recorded-settings">
                <label>Vision channel<select value={channel} disabled={locked} onChange={(event) => setChannel(Number(event.target.value))}>
                    {DRIVING_VISION_LABELS.map((label, index) => <option key={label} value={index}>{label}</option>)}
                </select></label>
            </div>
            <div className="driving-buttons"><button disabled={locked || !duration} onClick={() => { void inspect(); }}>Inspect current frame</button>
                {busy === 'Inspecting frame' && <button className="driving-stop"
                    onClick={() => operation.current?.abort()}>Cancel inspection</button>}</div>
            {inspection && <>
                <div className="recorded-feature-images">
                    <figure><img src={inspection.image} alt={`Original recorded frame at ${timestamp(inspection.time)}`} /><figcaption>Original image · {timestamp(inspection.time)}</figcaption></figure>
                    <figure><canvas ref={heatmap} aria-label={`${DRIVING_VISION_LABELS[channel]} observation grid`} />
                        <figcaption>{DRIVING_VISION_LABELS[channel]} · {DRIVING_VISION_WIDTH} × {DRIVING_VISION_HEIGHT}</figcaption></figure>
                </div>
                <p className="driving-note">{channel === DRIVING_VISION_LABELS.length - 1
                    ? 'Brighter cells have higher normalized relative depth.'
                    : 'Brighter cells have higher coverage for the selected segment.'}</p>
            </>}
        </>}
    </section>;
});
export default RecordedFrameViewer;
