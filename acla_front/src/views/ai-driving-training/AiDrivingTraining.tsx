import React, { useCallback, useEffect, useRef, useState } from 'react';
import { isDesktopGame } from 'contexts/DesktopGameContext';
import { useOptionalOperationComponentRefDirectory } from 'contexts/OperationComponentRefContext';
import { getVisualizationComponentName } from 'views/session-shared/visualization/visualization-component-names';
import { liveTelemetryStore } from 'views/live-session/live-telemetry-store';
import type { LiveTrajectoryMapHandle } from 'views/live-session/LiveTrajectoryMap';
import type { TrackVisionHandle } from 'views/live-session/track-vision/LiveTrackVision';
import { LiveDrivingVisionReader } from './live-driving-vision';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH, sameDrivingVisionLabels } from './driving-vision-frame';
import { NEUTRAL, ObservationResult, readDrivingObservation, readDrivingTelemetry,
    encodeDrivingAction, type DrivingObservation, type DrivingObservationMetadata } from './driving-observation';
import { DRIVING_MPC_WARMUP_SAMPLES } from './driving-mpc';
import { DrivingPolicy, DrivingTrainingDocument, emptyTrainingDocument, type DrivingTrainingTarget } from './driving-policy';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES, drivingTargetGear, MAX_EXPLORATION_PLAN_INTERVAL_SECONDS,
    MIN_EXPLORATION_PLAN_INTERVAL_SECONDS, MIN_REVERSE_EXPLORATION_DURATION_SECONDS, MAX_REVERSE_EXPLORATION_DURATION_SECONDS,
    MAX_INFERENCE_PLAN_TOLERANCE, MAX_RECORDED_EPOCH_COUNT, MAX_RECORDED_BATCH_SIZE,
    RECORDED_SAMPLING_CATEGORIES, recordedReplayIntervalMs, validRecordedBatchSize,
    validRecordedEpochCount, validRecordedSamplingWeights,
    type DrivingExplorationMode, type DrivingModelConfig, type RecordedSamplingCategory } from './driving-model-config';
import { discardBrowserModels, drivingModelFiles, loadDrivingModel, saveDrivingModel, trackDrivingModelSave } from './driving-model-storage';
import { DrivingTrainingLoop, initialTrainingState } from './driving-training-loop';
import { DrivingControlOutput } from './driving-control-output';
import type { ControlSource } from './driving-control';
import { DrivingImpactMonitor } from './driving-impact-monitor';
import type { AccControlPreset, ControllerAction, VirtualController } from './virtual-controller';
import CenterlineObservation from './CenterlineObservation';
import ManualDrivingControls, { ManualDrivingControlsHandle } from './ManualDrivingControls';
import ObservationInputDelays, { type ObservationDelaySnapshot, type ObservationInputTiming } from './ObservationInputDelays';
import RecordedFrameViewer, { RecordedDrivingFrame, RecordedFrameViewerHandle, RecordedReplayPosition } from './RecordedFrameViewer';
import RecordedClipEvaluationPanel from './RecordedClipEvaluationPanel';
import { splitRecordedPlanEpochs, type MeasuredRecordedEpochFrame, type RecordedEpochPartition } from './driving-recorded-epochs';
import { loadRecordedTrainingSeed, MAX_RECORDED_TRAINING_SEED, recordedTrainingRandom, RECORDED_TRAINING_SEED_KEY,
    validRecordedTrainingSeed } from './driving-recorded-random';
import { archiveRecordedVisionFrame, type ArchivedDrivingVisionFrame } from './driving-recorded-input-archive';
import type { DrivingHistoryCapture } from './driving-memory';
import { loadPreparedRecordedSamples, preparedRecordedLabelsMatch, readPreparedRecordedInput, recordedPreparationKey,
    savePreparedRecordedSamples, type PreparedRecordedFrame, type PreparedRecordedInput, type PreparedRecordedSample,
    type PreparedRecordedSamples } from './driving-prepared-samples';
import { RecordedDrivingEvaluation, recordedTrajectoryVelocity, type RecordedClipEvaluation } from './driving-recorded-evaluation';
import { prepareRecordedSac } from './driving-prepare-recorded-sac';
import { RecordedSacTraining } from './driving-recorded-sac';
import { readRecordedDrivingHistory, readRecordedDrivingObservation, type RecordedHistoryResult, type RecordedObservationMetadataResult,
    type RecordedObservationResult } from './recorded-driving-session';
import { loadRecordedDrivingReferences, RecordedDrivingReferences, recordedTrackKey } from './recorded-driving-reference';
import { isConsecutiveRecordedObservation, recordedSampleWindows, trainRecordedEpochs,
    type RecordedEpochProgress } from './recorded-driving-replay';
import { recordedSamplingCategory } from './recorded-driving-balance';
import { selectLiveMapReference } from 'views/live-session/live-map-reference';
import './AiDrivingTraining.css';

const TEST_CONTROLS = [
    { key: 'throttle', label: 'throttle', value: 0.25 },
    { key: 'brake', label: 'brake', value: 0.25 },
    { key: 'steering', label: 'steering', value: 0.25 },
    { key: 'shiftDown', label: 'shift down', value: true },
    { key: 'shiftUp', label: 'shift up', value: true },
] as const;
const EXPLORATION_CONTROLS = [
    { key: 'pedalExplorationSigma', label: 'Throttle/brake', control: 'pedal' },
    { key: 'steeringExplorationSigma', label: 'Steering', control: 'steering' },
] as const;
const EXPLORATION_DURATIONS = [
    { key: 'pedalExplorationUpdateHz', label: 'Throttle/brake' },
    { key: 'steeringExplorationUpdateHz', label: 'Steering' },
    { key: 'gearExplorationUpdateHz', label: 'Direction' },
] as const;
function explorationSettings(learning: DrivingModelConfig['learning']) {
    const { explorationMode, randomExplorationEnabled, explorationPlanIntervalSeconds,
        pedalExplorationSigma, throttleExplorationSpeedLimitKmh, steeringExplorationSigma, shiftTemperature,
        pedalExplorationUpdateHz, steeringExplorationUpdateHz, gearExplorationUpdateHz,
        reverseExplorationEnabled, reverseExplorationDurationSeconds, reverseSteeringExploration } = learning;
    return { explorationMode, randomExplorationEnabled, explorationPlanIntervalSeconds,
        pedalExplorationSigma, throttleExplorationSpeedLimitKmh, steeringExplorationSigma, shiftTemperature,
        pedalExplorationUpdateHz, steeringExplorationUpdateHz, gearExplorationUpdateHz,
        reverseExplorationEnabled, reverseExplorationDurationSeconds, reverseSteeringExploration };
}

function DrivingNumberInput({ label, value, min, max, descriptionId, onChange }: {
    label: string; value: number; min: number; max: number; descriptionId: string; onChange: (value: number) => void;
}) {
    const [draft, setDraft] = useState<string>();
    const commit = () => {
        const next = draft?.trim() ? Number(draft) : NaN;
        setDraft(undefined);
        if (!Number.isFinite(next)) return;
        const bounded = Math.min(max, Math.max(min, next));
        if (bounded !== value) onChange(bounded);
    };

    return <label>{label}
        <input type="number" min={min} max={max} step="any" value={draft ?? value} aria-describedby={descriptionId}
            onChange={(event) => setDraft(event.target.value)} onBlur={commit}
            onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
    </label>;
}

const RECORDED_TRAINING_FIELDS = [
    { key: 'recordedBatchSize', label: 'Recorded batch size', button: 'Save batch size', max: MAX_RECORDED_BATCH_SIZE, valid: validRecordedBatchSize },
    { key: 'recordedEpochCount', label: 'Recorded epochs', button: 'Save epochs', max: MAX_RECORDED_EPOCH_COUNT, valid: validRecordedEpochCount },
] as const;
type RecordedTrainingField = typeof RECORDED_TRAINING_FIELDS[number];
type RecordedTrainingDrafts = Partial<Record<RecordedTrainingField['key'], number | ''>>;
type RecordedRewardSummary = Pick<RecordedSacTraining['progress'], 'samples' | 'skipped' | 'meanReward' | 'totalReward'>;
type CollectedRecordedFrameBase = MeasuredRecordedEpochFrame & Pick<PreparedRecordedFrame,
    'recordingId' | 'clipId' | 'clipLabel' | 'telemetryIndex' | 'sampleSeconds' | 'clipStartSeconds' | 'clipEndSeconds'> & {
    sampleIndex: number;
};
type CollectedRecordedTarget = CollectedRecordedFrameBase & {
    replayRole: 'origin';
    observation: DrivingObservationMetadata;
    consecutive: boolean;
    historyStart: number | null;
};
type CollectedRecordedFrame = CollectedRecordedTarget | (CollectedRecordedFrameBase & {
    replayRole: 'history'; observation: Omit<DrivingHistoryCapture, 'vision'>;
});
type CollectedRecordedSamples = Omit<PreparedRecordedSamples, 'partitions' | 'samples'>;
const errorMessage = (error: unknown) => error instanceof Error ? error.message : 'Self-driving training failed.';
const batchProgressText = (completed: number, total: number) => `${completed.toLocaleString()} / ${total.toLocaleString()} batches completed`;
const replayPositionText = ({ recordingNumber, recordingCount, processedFrames, totalFrames }: RecordedReplayPosition) =>
    `Recording ${recordingNumber} of ${recordingCount} · ${processedFrames.toLocaleString()} / ${totalFrames.toLocaleString()} frames processed`;
const epochProgressText = ({ epoch, totalEpochs, completedBatches, totalBatches }: RecordedEpochProgress) =>
    `Epoch ${epoch.toLocaleString()} of ${totalEpochs.toLocaleString()} · ${batchProgressText(completedBatches, totalBatches)}`;
type RecordingReferences = { sessionId: string; data?: RecordedDrivingReferences; error?: string };
const resolveRecordingReferences = async (session: RecordedDrivingFrame['session']): Promise<RecordingReferences> => {
    try { return { sessionId: session.id, data: await loadRecordedDrivingReferences(session) }; }
    catch (reason) { return { sessionId: session.id, error: `Could not load recorded training references. ${errorMessage(reason)}` }; }
};

export default function AiDrivingTraining({ onOpenLiveSession }: { onOpenLiveSession: () => void }) {
    const directory = useOptionalOperationComponentRefDirectory();
    const directoryRef = useRef(directory);
    directoryRef.current = directory;
    const policy = useRef<DrivingPolicy | null>(null);
    const configuration = useRef(cloneConfig());
    const documentReady = useRef(false);
    const loop = useRef<DrivingTrainingLoop | null>(null);
    const impactMonitor = useRef(new DrivingImpactMonitor());
    const controller = useRef<VirtualController | null>(null);
    const controlOutput = useRef<DrivingControlOutput | null>(null);
    const manualControls = useRef<ManualDrivingControlsHandle>(null);
    const mounted = useRef(false);
    const connectingGeneration = useRef(0);
    const startGeneration = useRef(0);
    const testTimer = useRef<ReturnType<typeof setInterval> | undefined>(undefined);
    const testMode = useRef<'hold' | 'timed' | null>(null);
    const [deviceId, setDeviceId] = useState(1);
    const [steeringTest, setSteeringTest] = useState(1);
    const [testStatus, setTestStatus] = useState('');
    const [connected, setConnected] = useState(false);
    const [connecting, setConnecting] = useState(false);
    const [disconnecting, setDisconnecting] = useState(false);
    const [installingPreset, setInstallingPreset] = useState(false);
    const [accPreset, setAccPreset] = useState<AccControlPreset | null>(null);
    const [state, setState] = useState(initialTrainingState);
    const [inputs, setInputs] = useState<ObservationResult>({ error: 'Waiting for Live Session inputs.' });
    const sampledInputs = useRef(inputs);
    const [profilingEnabled, setProfilingEnabled] = useState(false);
    const profilingEnabledRef = useRef(false);
    const sampledInputTiming = useRef<ObservationInputTiming | undefined>(undefined);
    const [inputDelays, setInputDelays] = useState<ObservationDelaySnapshot>();
    const [modelSteps, setModelSteps] = useState<number | null>(null);
    const [updateDiagnostics, setUpdateDiagnostics] = useState<Awaited<ReturnType<DrivingPolicy['trainingDiagnosticsAsync']>> | null>(null);
    const [measuringUpdate, setMeasuringUpdate] = useState(false);
    const [error, setError] = useState('');
    const [saved, setSaved] = useState(false);
    const modelPath = useRef<string | null>(null);
    const [filePath, setFilePath] = useState<string | null>(null);
    const [fileBusy, setFileBusy] = useState(true);
    const [saving, setSaving] = useState(false);
    const [initializingGpu, setInitializingGpu] = useState(false);
    const saveTask = useRef<Promise<boolean> | null>(null);
    const saveGeneration = useRef(0);
    const lastSaveStep = useRef(-1);
    const lastDynamicsSaveStep = useRef(0);
    const [aggression, setAggression] = useState(configuration.current.aggression);
    const aggressionRef = useRef(aggression);
    const [exploration, setExploration] = useState(() => explorationSettings(configuration.current.learning));
    const [samplingWeights, setSamplingWeights] = useState<Record<RecordedSamplingCategory, number | ''>>(
        () => ({ ...configuration.current.recordedSamplingWeights }));
    const [recordedTrainingDrafts, setRecordedTrainingDrafts] = useState<RecordedTrainingDrafts>({});
    const [recordedSeed, setRecordedSeed] = useState(loadRecordedTrainingSeed);
    const [recordedSeedDraft, setRecordedSeedDraft] = useState<number | ''>();
    const [testAction, setTestAction] = useState<ControllerAction>(NEUTRAL);
    const [inputSource, setInputSource] = useState<'live' | 'recorded'>('live');
    const inputSourceRef = useRef(inputSource);
    const [liveVision] = useState(() => new LiveDrivingVisionReader());
    const recordedViewer = useRef<RecordedFrameViewerHandle>(null);
    const [trainingPickerContainer, setTrainingPickerContainer] = useState<HTMLDivElement | null>(null);
    const recordedFrame = useRef<RecordedDrivingFrame | null>(null);
    const recordedReferences = useRef<RecordingReferences | null>(null);
    const [recordedSession, setRecordedSession] = useState<RecordedDrivingFrame['session'] | null>(null);
    const [referenceAttempt, setReferenceAttempt] = useState(0);
    const [viewerBusy, setViewerBusy] = useState(false);
    const [replayReady, setReplayReady] = useState(false);
    const [replaying, setReplaying] = useState(false);
    const [evaluatingClips, setEvaluatingClips] = useState(false);
    const [replayStatus, setReplayStatus] = useState('');
    const [workingFolder, setWorkingFolder] = useState<string | null>(null);
    const [prepareTrainingSamples, setPrepareTrainingSamples] = useState(true);
    const [preparationProgress, setPreparationProgress] = useState<RecordedReplayPosition | 'starting' | 'splitting' | 'saving' | 'loading' | null>(null);
    const [preparedSelection, setPreparedSelection] = useState<{
        folder: string; key: string; sampleCount: number; labels: readonly string[];
    } | null>(null);
    const chooseWorkingFolder = useCallback((folder: string | null) => {
        setWorkingFolder(folder);
        setPreparedSelection(null);
    }, []);
    const [trainingClipCount, setTrainingClipCount] = useState<number | null>(null);
    const [annotationProgress, setAnnotationProgress] = useState<RecordedEpochProgress | 'preparing' | null>(null);
    const [recordedReward, setRecordedReward] = useState<RecordedRewardSummary | null>(null);
    const [recordedEvaluation, setRecordedEvaluation] = useState<RecordedClipEvaluation | null>(null);
    const clearReplaySelectionResults = useCallback(() => {
        setTrainingClipCount(null);
        setRecordedReward(null);
        setRecordedEvaluation(null);
    }, []);
    const replayAbort = useRef<AbortController | null>(null);
    const recordedRun = useRef<Promise<void> | null>(null);
    const running = state.mode !== 'idle';
    const finishing = state.mode === 'finishing';
    const aiActive = state.mode === 'training' || state.mode === 'evaluation';
    const liveSettingsDisabled = !filePath || !documentReady.current || fileBusy || initializingGpu || running || replaying || viewerBusy;

    const save = (afterTraining?: Promise<void>, checkpoint?: Promise<DrivingTrainingDocument>): Promise<boolean> => {
        const destination = modelPath.current;
        if (!documentReady.current || !destination) return Promise.resolve(true);
        const current = policy.current;
        const generation = ++saveGeneration.current;
        const previous = saveTask.current;
        if (mounted.current) { setSaved(false); setSaving(true); }
        const task = (async () => {
            try {
                await previous;
                if (afterTraining) await afterTraining;
                if (policy.current !== current || generation !== saveGeneration.current) return true;
                const document = checkpoint ? await checkpoint
                    : current ? await current.checkpointAsync() : emptyTrainingDocument(configuration.current);
                if (policy.current !== current || generation !== saveGeneration.current) return true;
                await saveDrivingModel(destination, document);
                if (mounted.current && generation === saveGeneration.current) setSaved(current?.steps === document.model?.steps
                    && (current?.criticPretrainingSteps ?? 0) === (document.model?.criticPretrainingSteps ?? 0)
                    && (current?.dynamicsTrainingSteps ?? 0) === (document.model?.dynamics?.steps ?? 0));
                return true;
            } catch (reason) {
                if (mounted.current && policy.current === current && generation === saveGeneration.current) {
                    setSaved(false);
                    setError(`Could not save model to ${destination}. ${errorMessage(reason)}`);
                }
                return false;
            } finally { if (mounted.current && generation === saveGeneration.current) setSaving(false); }
        })();
        saveTask.current = task;
        trackDrivingModelSave(destination, task);
        return task;
    };
    function readRecorded(frame: RecordedDrivingFrame | null, references?: RecordingReferences | null): RecordedObservationResult;
    function readRecorded(frame: RecordedDrivingFrame | null, references: RecordingReferences | null, requireVision: false): RecordedObservationMetadataResult;
    function readRecorded(frame: RecordedDrivingFrame | null, references: RecordingReferences | null, mode: 'history'): RecordedHistoryResult;
    function readRecorded(frame: RecordedDrivingFrame | null, references = recordedReferences.current,
        mode: boolean | 'history' = true): RecordedObservationResult | RecordedObservationMetadataResult | RecordedHistoryResult {
        if (!frame) return { error: 'Waiting for a frame from replay or the annotation editor.' };
        if (!references || references.sessionId !== frame.session.id || !references.data) {
            return { error: references?.sessionId === frame.session.id && references.error
                ? references.error : 'Loading matching circuit maps and reference laps for this recording…' };
        }
        const row = frame.telemetry;
        const sample = row?.sample;
        const lap = selectLiveMapReference(references.data.laps, frame.session.game, sample?.Static_track,
            sample?.Static_car_model, sample?.Graphics_track_grip_status);
        const map = sample?.Static_track
            ? references.data.maps.get(recordedTrackKey(frame.session.game, sample.Static_track)) ?? null : null;
        if (row && !lap) return { error: 'No reference lap matches this recording’s game, car and circuit.' };
        if (row && !map) return { error: 'No saved circuit map matches this recording. Save a matching map in Circuit Maps.' };
        if (mode === 'history') return readRecordedDrivingHistory(frame.session, row, frame.vision, lap, configuration.current, map);
        if (!mode) return readRecordedDrivingObservation(frame.session, row, undefined, lap,
            aggressionRef.current, configuration.current, map, { requireVision: false });
        return readRecordedDrivingObservation(frame.session, row, frame.vision, lap,
            aggressionRef.current, configuration.current, map);
    }
    const readLive = (): ObservationResult => {
        const source = directoryRef.current?.findComponentRef<TrackVisionHandle>(getVisualizationComponentName('track-vision'))?.current ?? null;
        const map = directoryRef.current?.findComponentRef<LiveTrajectoryMapHandle>(getVisualizationComponentName('live-trajectory-map'))?.current;
        const started = profilingEnabledRef.current ? performance.now() : undefined;
        const frame = liveVision.read(source);
        const live = liveTelemetryStore.getSnapshot();
        const checkedAt = Date.now();
        const referenceLap = map?.getReferenceLap() ?? null;
        const circuitMap = map?.getCircuitMap?.() ?? null;
        const aggression = aggressionRef.current, config = configuration.current;
        const historicalObservations = frame?.vision && frame.telemetry
            ? liveVision.readHistory(referenceLap, aggression, config, circuitMap) : [];
        const result = readDrivingObservation(live, frame, referenceLap, aggression, checkedAt, config, circuitMap);
        if (started !== undefined) {
            const observationMs = performance.now() - started;
            sampledInputTiming.current = {
                telemetryReceivedAt: live.receivedAt,
                capturedAt: frame?.capturedAt,
                pairedTelemetryReceivedAt: frame?.telemetry?.receivedAt,
                captureMs: frame?.timing?.stages.capture,
                visionMs: frame?.timing?.totalMs,
                publishedAt: frame?.timing?.finishedAt,
                captureIntervalMs: frame?.timing?.captureIntervalMs,
                observationMs,
                observationReady: Boolean(result.observation),
            };
        }
        return { ...result, historicalObservations };
    };
    const read = (): ObservationResult => {
        // The consumer and the panel share the same sampled observation.
        const result = inputSourceRef.current === 'recorded' ? readRecorded(recordedFrame.current) : readLive();
        sampledInputs.current = result;
        return result;
    };
    const refreshInputs = () => {
        const mode = loop.current?.state.mode;
        const consuming = replayAbort.current || mode === 'training' || mode === 'evaluation' || mode === 'finishing';
        // Preview while idle; active runs own sampling, even while awaiting work.
        setInputs(consuming ? sampledInputs.current : read());
        if (profilingEnabledRef.current && inputSourceRef.current === 'live') {
            setInputDelays({ checkedAt: Date.now(), observation: sampledInputTiming.current,
                modelTiming: loop.current?.getModelTimingSnapshot() });
        }
    };
    const changeProfiling = (enabled: boolean) => {
        profilingEnabledRef.current = enabled;
        loop.current?.setProfilingEnabled(enabled);
        setProfilingEnabled(enabled);
        if (enabled) refreshInputs();
        else {
            sampledInputTiming.current = undefined;
            setInputDelays(undefined);
        }
    };
    const updateRecordedFrame = useCallback((frame: RecordedDrivingFrame | null) => {
        recordedFrame.current = frame;
        // Seeking temporarily has no decoded frame; keep the session's references.
        if (frame) setRecordedSession(frame.session);
    }, []);
    useEffect(() => {
        if (!recordedSession || inputSource !== 'recorded') return;
        let cancelled = false;
        recordedReferences.current = { sessionId: recordedSession.id };
        void resolveRecordingReferences(recordedSession).then((references) => {
            if (!cancelled) recordedReferences.current = references;
        });
        return () => { cancelled = true; };
    }, [recordedSession, inputSource, referenceAttempt]);
    const changeAggression = (value: number) => {
        configuration.current.aggression = value;
        aggressionRef.current = value;
        setAggression(value);
        refreshInputs();
        save();
    };
    const changeExploration = (next: typeof exploration) => {
        if (!documentReady.current || !modelPath.current || running || replaying || viewerBusy || initializingGpu || fileBusy) return;
        Object.assign(configuration.current.learning, next);
        setExploration(next);
        void save();
    };
    const changeInferencePlanTolerance = (value: number) => {
        if (liveSettingsDisabled) return;
        configuration.current.runtime.inferencePlanTolerance = value;
        void save();
    };
    const saveSamplingWeights = async () => {
        if (!validRecordedSamplingWeights(samplingWeights)) return;
        const config = configuration.current;
        const previous = config.recordedSamplingWeights;
        const next = { ...samplingWeights };
        config.recordedSamplingWeights = next;
        setError('');
        if (!await save() && config.recordedSamplingWeights === next) {
            config.recordedSamplingWeights = previous;
            if (mounted.current && configuration.current === config) setSamplingWeights({ ...next });
        }
    };
    const saveRecordedTrainingSetting = async ({ key, valid }: RecordedTrainingField) => {
        const value = recordedTrainingDrafts[key];
        if (!valid(value) || !documentReady.current || !modelPath.current) return;
        const config = configuration.current;
        const previous = config[key];
        config[key] = value;
        setError('');
        if (await save()) {
            if (mounted.current && configuration.current === config) {
                setRecordedTrainingDrafts((drafts) => ({ ...drafts, [key]: undefined }));
            }
        } else {
            config[key] = previous;
        }
    };

    const saveRecordedSeed = () => {
        if (!validRecordedTrainingSeed(recordedSeedDraft)) return;
        try {
            localStorage.setItem(RECORDED_TRAINING_SEED_KEY, String(recordedSeedDraft));
            setRecordedSeed(recordedSeedDraft);
            setRecordedSeedDraft(undefined);
            setError('');
        } catch { setError('Could not save the training seed in app settings.'); }
    };

    const activateDocument = (document: DrivingTrainingDocument, keepDrafts: { weights?: boolean; training?: boolean } = {},
        random?: () => number) => {
        const restored = document.model ? DrivingPolicy.restore(document, random) : null;
        saveGeneration.current++;
        policy.current?.dispose();
        policy.current = restored;
        lastSaveStep.current = restored?.steps ?? 0;
        lastDynamicsSaveStep.current = restored?.dynamicsTrainingSteps ?? 0;
        documentReady.current = true;
        configuration.current = restored?.configuration ?? cloneConfig(document.configuration);
        if (!keepDrafts.weights) setSamplingWeights({ ...configuration.current.recordedSamplingWeights });
        if (!keepDrafts.training) setRecordedTrainingDrafts({});
        aggressionRef.current = configuration.current.aggression;
        setAggression(aggressionRef.current);
        setExploration(explorationSettings(configuration.current.learning));
        setModelSteps(restored?.steps ?? null);
        setUpdateDiagnostics(null); setMeasuringUpdate(false);
        setInputs(read());
    };

    const preparePolicy = (observation: DrivingObservationMetadata, classNames?: readonly string[], random = Math.random) => {
        if (policy.current && !policy.current.matches(observation)) return null;
        const config = configuration.current;
        const current = policy.current ?? new DrivingPolicy(observation.context, observation.features.length, random,
            classNames && !config.segmentationLabels.length ? { ...config, segmentationLabels: [...classNames] } : config);
        if (classNames) current.bindSegmentationLabels(classNames);
        policy.current = current;
        configuration.current = current.configuration;
        return current;
    };

    const measureUpdate = async () => {
        const current = policy.current;
        if (!current || measuringUpdate) return;
        setMeasuringUpdate(true); setError('');
        try {
            const diagnostics = await current.trainingDiagnosticsAsync();
            if (mounted.current && policy.current === current) setUpdateDiagnostics(diagnostics);
        } catch (reason) {
            if (mounted.current && policy.current === current) setError(errorMessage(reason));
        } finally {
            if (mounted.current && policy.current === current) setMeasuringUpdate(false);
        }
    };

    useEffect(() => {
        mounted.current = true;
        let cancelled = false;
        const monitor = impactMonitor.current;
        const observeImpact = () => {
            const snapshot = liveTelemetryStore.getSnapshot();
            monitor.observe(snapshot);
            if (inputSourceRef.current === 'live') {
                const sample = readDrivingTelemetry(snapshot, Date.now(), configuration.current);
                if (sample) loop.current?.recordTelemetry(sample);
            }
        };
        const unsubscribeImpact = liveTelemetryStore.subscribeSnapshot(observeImpact);
        observeImpact();
        discardBrowserModels();
        void (async () => {
            try {
                const destination = await window.drivingModelFiles?.current();
                if (cancelled || !destination) return;
                const document = await loadDrivingModel(destination);
                if (cancelled) return;
                modelPath.current = destination; setFilePath(destination);
                activateDocument(document); setSaved(true);
            } catch (reason) {
                if (!cancelled) setError(`Could not open the model file. ${errorMessage(reason)}`);
            } finally { if (!cancelled) setFileBusy(false); }
        })();
        const api = window.virtualController;
        if (api) {
            controller.current = {
                connect: (options) => api.connect(options), disconnect: () => api.disconnect(),
                apply: async (action) => {
                    try { await api.apply(action); }
                    catch (reason) { if (mounted.current) setConnected(false); throw reason; }
                },
            };
            controlOutput.current = new DrivingControlOutput(controller.current);
            loop.current = new DrivingTrainingLoop(controlOutput.current, read, (next) => {
                if (!mounted.current) return;
                setState(next);
                setModelSteps(policy.current?.steps ?? null);
                if (next.mode === 'training') setSaved(false);
                const saveEvery = configuration.current.runtime.saveEverySteps;
                const dynamicsSteps = policy.current?.dynamicsTrainingSteps ?? 0;
                const sacSaveDue = Math.floor(next.steps / saveEvery) > Math.floor(Math.max(0, lastSaveStep.current) / saveEvery);
                const dynamicsSaveDue = Math.floor(dynamicsSteps / saveEvery) > Math.floor(lastDynamicsSaveStep.current / saveEvery);
                if (next.mode === 'idle' || (next.mode === 'training' && (sacSaveDue || dynamicsSaveDue))) {
                    lastSaveStep.current = next.steps;
                    lastDynamicsSaveStep.current = dynamicsSteps;
                    void save();
                }
            }, Date.now, (owner) => manualControls.current?.read(owner) ?? Promise.resolve(null),
            (previous, current) => monitor.between(previous, current));
            loop.current.setProfilingEnabled(profilingEnabledRef.current);
        }
        const timer = setInterval(refreshInputs, 250);
        const releaseTest = () => {
            clearInterval(testTimer.current);
            testTimer.current = undefined;
            testMode.current = null;
            if (mounted.current) { setTestAction(NEUTRAL); setTestStatus(''); }
        };
        const emergencyStop = () => {
            startGeneration.current++;
            replayAbort.current?.abort();
            releaseTest();
            if (inputSourceRef.current === 'live') void loop.current?.stop('Emergency stop. Controller released.');
        };
        const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') emergencyStop(); };
        const onBlur = () => {
            if (testMode.current !== 'hold') return;
            releaseTest();
            void controlOutput.current?.release().catch((reason) => { if (mounted.current) setError(errorMessage(reason)); });
        };
        const onUnload = () => { emergencyStop(); void api?.disconnect(); };
        window.addEventListener('keydown', onKey);
        window.addEventListener('blur', onBlur);
        window.addEventListener('beforeunload', onUnload);
        return () => {
            cancelled = true;
            replayAbort.current?.abort();
            unsubscribeImpact();
            liveVision.reset();
            mounted.current = false;
            // This ref is a cancellation counter, not a DOM node.
            // eslint-disable-next-line react-hooks/exhaustive-deps
            connectingGeneration.current++;
            // This ref is also a cancellation counter, not a DOM node.
            // eslint-disable-next-line react-hooks/exhaustive-deps
            startGeneration.current++;
            releaseTest();
            clearInterval(timer);
            window.removeEventListener('keydown', onKey);
            window.removeEventListener('blur', onBlur);
            window.removeEventListener('beforeunload', onUnload);
            const liveLoop = inputSourceRef.current === 'live' ? loop.current : null;
            const afterTraining = liveLoop?.state.mode === 'finishing' ? liveLoop.finishTraining() : undefined;
            if (!afterTraining) void liveLoop?.stop();
            void api?.disconnect().catch(() => undefined);
            const current = policy.current;
            if (inputSourceRef.current === 'recorded') {
                void (recordedRun.current ?? saveTask.current ?? Promise.resolve()).finally(() => current?.dispose());
            } else {
                void save(afterTraining).finally(() => current?.dispose());
            }
        };
        // The live component directory is read through a ref, without restarting a running episode.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const connect = async () => {
        const generation = ++connectingGeneration.current;
        setConnecting(true); setError('');
        try {
            if (!controller.current) throw new Error('Virtual control requires the Windows desktop app.');
            await controller.current.connect({ deviceId });
            if (mounted.current && generation === connectingGeneration.current) setConnected(true);
        } catch (reason) { if (mounted.current) setError(errorMessage(reason)); }
        finally { if (mounted.current && generation === connectingGeneration.current) setConnecting(false); }
    };
    const installAccPreset = async () => {
        setInstallingPreset(true); setAccPreset(null); setError('');
        try {
            if (!window.virtualController?.installAccPreset) throw new Error('ACC preset installation requires the updated Windows desktop app. Restart the app after updating.');
            const preset = await window.virtualController.installAccPreset(deviceId);
            if (mounted.current) setAccPreset(preset);
        } catch (reason) { if (mounted.current) setError(errorMessage(reason)); }
        finally { if (mounted.current) setInstallingPreset(false); }
    };
    const stopTest = () => {
        if (!testMode.current) return;
        clearInterval(testTimer.current); testTimer.current = undefined; setTestAction(NEUTRAL);
        testMode.current = null; setTestStatus('');
        void controlOutput.current?.release().catch((reason) => { if (mounted.current) setError(errorMessage(reason)); });
    };
    const disconnect = async () => {
        startGeneration.current++;
        setConnected(false); setDisconnecting(true);
        stopTest();
        try {
            await loop.current?.stop();
            await controller.current?.disconnect();
        } finally { if (mounted.current) setDisconnecting(false); }
    };
    const start = async (train: boolean, trainingMode?: DrivingTrainingTarget) => {
        setError('');
        try {
            if (inputSourceRef.current !== 'live' || !connected || testTimer.current || initializingGpu || fileBusy || !modelPath.current) return;
            const generation = ++startGeneration.current;
            setInitializingGpu(true);
            if (await saveTask.current === false) throw new Error('Save the model successfully before starting again.');
            if (!mounted.current || generation !== startGeneration.current) return;
            // Reconstruct from the selected file for every training/evaluation run.
            documentReady.current = false;
            const document = await loadDrivingModel(modelPath.current);
            if (!mounted.current || generation !== startGeneration.current) return;
            activateDocument(document, keepRecordedDrafts);
            let current = policy.current;
            if (!current?.configuration.segmentationLabels.length) {
                const input = read();
                if (!input.observation) throw new Error(input.error);
                current = preparePolicy(input.observation, input.observation.vision.classNames);
                if (!current) throw new Error('Live inputs do not match this model.');
            }
            await saveDrivingModel(modelPath.current, current.checkpoint());
            if (!mounted.current || generation !== startGeneration.current) return;
            setSaved(true);
            await loop.current?.start(current, train, trainingMode);
        } catch (reason) { if (mounted.current) setError(errorMessage(reason)); }
        finally { if (mounted.current) setInitializingGpu(false); }
    };
    const collectPreparedSamples = async (viewer: RecordedFrameViewerHandle, config: DrivingModelConfig,
        signal: AbortSignal, active: () => boolean): Promise<CollectedRecordedSamples | undefined> => {
        const referencesByRecording = new Map<string, RecordingReferences>();
        const archives = new WeakMap<DrivingObservation['vision'], ArchivedDrivingVisionFrame>();
        const frames: PreparedRecordedFrame[] = [];
        const clipLabels = viewer.trainingClipLabels();
        let labels = [...config.segmentationLabels];
        let lastError: string | undefined;
        let paired = 0;
        setReplayStatus('Collecting samples from recording…');
        await viewer.replay(async (frame) => {
            if (!active()) return;
            const historyOnly = frame.replayRole === 'history';
            const { session, telemetry, recordingName, clipId, clipLabel, videoSeconds, videoSampleTime, telemetrySourceId } = frame;
            const { sampleSeconds, clipStartSeconds, clipEndSeconds } = frame;
            const recordingId = frame.recordingId ?? session.id;
            let references = referencesByRecording.get(recordingId);
            if (!references) {
                const preview = recordedReferences.current;
                references = preview?.sessionId === session.id && preview.data ? preview : await resolveRecordingReferences(session);
            }
            if (!active()) return;
            if (references.sessionId !== session.id) references = { ...references, sessionId: session.id };
            referencesByRecording.set(recordingId, references);
            const visual = historyOnly ? undefined : readRecorded(frame, references);
            if (visual) { sampledInputs.current = visual; setInputs(visual); }
            const metadata = !historyOnly && !visual?.observation ? readRecorded(frame, references, false) : undefined;
            const historyResult = historyOnly ? readRecorded(frame, references, 'history') : undefined;
            const capture = visual?.observation ?? historyResult?.observation;
            let observation = metadata?.observation;
            if (visual?.observation) {
                const { vision: _, ...fields } = visual.observation;
                observation = fields;
            }
            let history: PreparedRecordedFrame['history'];
            let vision: ArchivedDrivingVisionFrame | undefined;
            let visionError = frame.visionError ?? visual?.error ?? historyResult?.error;
            if (capture && (!labels.length || sameDrivingVisionLabels(labels, capture.vision.classNames))) {
                if (!labels.length) labels = [...capture.vision.classNames];
                vision = archives.get(capture.vision);
                if (!vision) {
                    vision = archiveRecordedVisionFrame(capture.vision);
                    archives.set(capture.vision, vision);
                }
                if (historyResult?.observation) {
                    const { capturedAt, measuredAt, session, reference, context } = historyResult.observation;
                    history = { capturedAt, measuredAt, session, reference, context };
                }
            } else if (capture) visionError = 'Recorded segmentation labels or their order changed.';
            const error = observation ? undefined : metadata?.error ?? visual?.error;
            const trajectoryLocalVelocity = observation && telemetry ? recordedTrajectoryVelocity(session.game,
                session.rows[telemetry.index - 1], telemetry, config.runtime.maxTransitionSeconds) ?? undefined : undefined;
            frames.push({ recordingId, recordingName, sourceId: frame.sourceId ?? recordingId, telemetrySourceId, clipId, clipLabel,
                videoSeconds, videoSampleTime, sampleSeconds, clipStartSeconds, clipEndSeconds,
                telemetryIndex: telemetry?.index, startsRange: Boolean(frame.startsRange),
                historyOnly, observation, trajectoryLocalVelocity, history, vision, error, visionError });
            if (observation) paired++;
            else if (!historyOnly) lastError = error ?? visionError ?? lastError;
            const location = `${frame.recordingName ? ` · ${frame.recordingName}` : ''} · ${videoSeconds.toFixed(1)} s`;
            setReplayStatus(`Collecting samples from recording${location} · ${paired} paired frames · ${frames.length - paired} skipped`);
        }, signal, (position) => { if (active()) setPreparationProgress(position); });
        if (!active()) return;
        if (!paired) throw new Error(lastError || 'No aligned samples were available in the recording.');
        return { frames, labels, clipLabels };
    };

    const buildVisualReplay = (frames: readonly PreparedRecordedFrame[], config: DrivingModelConfig) => {
        const collected: CollectedRecordedFrame[] = [];
        const progress: { skipped: number; lastError?: string } = { skipped: 0 };
        let previousTarget: CollectedRecordedTarget | undefined;
        let rangeStart = 0;
        for (let sampleIndex = 0; sampleIndex < frames.length; sampleIndex++) {
            const frame = frames[sampleIndex];
            if (frame.startsRange) { previousTarget = undefined; rangeStart = collected.length; }
            const { observation, history, vision, recordingId, clipId, clipLabel, sourceId, telemetrySourceId,
                videoSeconds, videoSampleTime, telemetryIndex, sampleSeconds, clipStartSeconds, clipEndSeconds } = frame;
            const base = { sampleIndex, recordingId, clipId, clipLabel, sourceId, telemetrySourceId,
                videoSeconds, videoSampleTime, telemetryIndex, sampleSeconds, clipStartSeconds, clipEndSeconds };
            if (frame.historyOnly && history && vision) {
                collected.push({ ...base, replayRole: 'history', observation: history, telemetrySampleTime: history.measuredAt });
            } else if (!frame.historyOnly && observation && vision && policy.current?.matches(observation) !== false) {
                const consecutive = previousTarget?.recordingId === recordingId && previousTarget.clipId === clipId
                    && isConsecutiveRecordedObservation(previousTarget.observation, observation, config);
                const first = collected.length - DRIVING_HISTORY_FRAMES;
                let historyStart: number | null = null;
                if (first >= rangeStart && telemetryIndex !== undefined) {
                    const prior = collected.slice(first);
                    const sameSequence = prior.every((row, index) => {
                        const next = prior[index + 1]?.observation ?? observation;
                        return row.telemetryIndex === telemetryIndex - DRIVING_HISTORY_FRAMES + index
                            && row.recordingId === recordingId && row.clipId === clipId && row.observation.session === observation.session
                            && row.observation.reference === observation.reference && row.observation.capturedAt < next.capturedAt
                            && row.observation.measuredAt <= next.measuredAt && row.observation.context.game === observation.context.game
                            && row.observation.context.car === observation.context.car && row.observation.context.map === observation.context.map;
                    });
                    if (sameSequence) historyStart = first;
                }
                previousTarget = { ...base, historyStart, replayRole: 'origin', observation,
                    telemetrySampleTime: observation.measuredAt, consecutive };
                collected.push(previousTarget);
            } else {
                if (!frame.historyOnly) { previousTarget = undefined; rangeStart = collected.length; }
                progress.skipped++;
                progress.lastError = frame.visionError || frame.error || 'Recorded inputs do not match this model.';
            }
        }
        return { collected, progress };
    };

    const prepareRecordedSplit = (samples: CollectedRecordedSamples, config: DrivingModelConfig): PreparedRecordedSamples => {
        const { frames } = samples;
        const { collected, progress } = buildVisualReplay(frames, config);
        const windows = recordedSampleWindows(collected, config);
        if (!windows.length) throw new Error(progress.lastError || 'The clips need consecutive aligned controls and observation history to prepare a sample.');
        const inputs = new Map<number, PreparedRecordedInput>();
        const consecutive = new Set<number>();
        const scoredOrigins = new Set<number>();
        const scoredTargets = new Set<number>();
        let previousOrigin: number | undefined;
        const usableGear = ({ observation }: CollectedRecordedTarget) =>
            observation.gearAvailable !== false && drivingTargetGear(observation.gear) !== undefined;
        collected.forEach((frame, index) => {
            if (frame.replayRole === 'history') return;
            if (frame.historyStart !== null) inputs.set(frame.sampleIndex, {
                frame: frame.sampleIndex, history: collected.slice(frame.historyStart, index).map(({ sampleIndex }) => sampleIndex),
            });
            if (frame.consecutive && previousOrigin !== undefined) {
                if (usableGear(frame) && inputs.has(collected[previousOrigin].sampleIndex)) {
                    scoredOrigins.add(previousOrigin);
                    scoredTargets.add(index);
                }
                consecutive.add(frame.sampleIndex);
            }
            previousOrigin = index;
        });
        let longestTrainingPlan = 0;
        const examples = windows.map(({ index, historyStart, targets }) => {
            const { clipLabel } = collected[index];
            const scoredSteps = scoredOrigins.has(index) && config.recordedSamplingWeights[recordedSamplingCategory(clipLabel)] > 0
                ? targets.filter(target => scoredTargets.has(target.index)).length : 0;
            longestTrainingPlan = Math.max(longestTrainingPlan, scoredSteps);
            return { first: historyStart, last: targets[targets.length - 1].index, targetCount: targets.length,
                scoredSteps, clipLabel: clipLabel?.trim() || null };
        });
        const splitRandom = recordedTrainingRandom(recordedSeed, 'split');
        const split = splitRecordedPlanEpochs(collected, examples.map(example => ({
            ...example, trainable: example.scoredSteps > 0 && example.scoredSteps === longestTrainingPlan,
        })), splitRandom, true);
        const partitions = frames.map((): RecordedEpochPartition | null => null);
        collected.forEach(({ sampleIndex }, index) => { partitions[sampleIndex] = split[index] ?? null; });
        const windowsInSplit: PreparedRecordedSample[] = [];
        windows.forEach(({ index, startSeconds, endSeconds, targets }, windowIndex) => {
            const { first, last } = examples[windowIndex];
            const partition = split[index];
            if (!partition || !split.slice(first, last + 1).every(member => member === partition)) return;
            const input = inputs.get(collected[index].sampleIndex)!;
            windowsInSplit.push({ partition, input, startSeconds, endSeconds,
                targets: targets.map(({ step, index }) => ({ step, frame: collected[index].sampleIndex })) });
        });
        const prepared = { ...samples, partitions, samples: windowsInSplit };
        prepareRecordedSac(prepared, config, inputs, consecutive);
        if (!windowsInSplit.some(sample => sample.sac
            && config.recordedSamplingWeights[recordedSamplingCategory(frames[sample.input.frame].clipLabel)] > 0)) {
            throw new Error('No prepared training windows have measured controls and a positive sampling weight.');
        }
        return prepared;
    };

    const startRecorded = async (evaluate = false) => {
        const destination = modelPath.current;
        const folder = workingFolder;
        const viewer = recordedViewer.current;
        if (inputSourceRef.current !== 'recorded' || replayAbort.current || !destination || !folder || (evaluate ? evaluationDisabled : trainingDisabled)
            || (prepareTrainingSamples && !viewer)) return;
        const abort = new AbortController();
        replayAbort.current = abort;
        const active = () => mounted.current && !abort.signal.aborted;
        let completed = false;
        const runFailed = evaluate ? 'Clip evaluation failed.' : 'Recorded training failed.';
        let failureStatus = runFailed;
        setReplaying(true); setError('');
        setEvaluatingClips(evaluate);
        setRecordedEvaluation(null);
        setReplayStatus(prepareTrainingSamples ? 'Preparing recorded training samples…' : 'Opening prepared training samples…');
        setPreparationProgress(prepareTrainingSamples ? 'starting' : 'loading');
        try {
            if (await saveTask.current === false) throw new Error('Save the model successfully before starting again.');
            if (!active()) return;
            const document = await loadDrivingModel(destination);
            if (!active()) return;
            if (evaluate && !document.model) throw new Error('Choose a trained model before evaluating clips.');
            const weightRandom = recordedTrainingRandom(recordedSeed, 'weights');
            activateDocument(document, keepRecordedDrafts, weightRandom);
            setSaved(true);
            const config = configuration.current;
            const key = recordedPreparationKey(config);
            let samples: PreparedRecordedSamples;
            let sampleCount: number;
            if (prepareTrainingSamples && viewer) {
                failureStatus = 'Training sample preparation failed.';
                const collected = await collectPreparedSamples(viewer, config, abort.signal, active);
                if (!collected || !active()) return;
                setReplayStatus('Preparing model inputs and target plans…');
                setPreparationProgress('splitting');
                samples = prepareRecordedSplit(collected, config);
                setReplayStatus('Saving prepared training samples…');
                setPreparationProgress('saving');
                const savedSamples = await savePreparedRecordedSamples(folder, key, samples, active);
                if (!savedSamples || !active()) return;
                sampleCount = savedSamples.sampleCount;
            } else {
                failureStatus = 'Could not use existing training samples.';
                const loaded = await loadPreparedRecordedSamples(folder, key, active);
                if (!active()) return;
                if (!loaded) throw new Error('No prepared training samples were found in the working folder. Select Prepare training samples and click Start.');
                samples = loaded;
                sampleCount = loaded.sampleCount;
            }
            if (!preparedRecordedLabelsMatch(samples.labels, config.segmentationLabels)) {
                throw new Error('Prepared segmentation labels or their order differ from this model.');
            }
            setPreparedSelection({ folder, key, sampleCount, labels: samples.labels });
            setPreparationProgress(null);
            setReplayStatus(evaluate ? 'Starting clip evaluation…' : 'Starting recorded training…');
            failureStatus = runFailed;
            completed = (evaluate ? await evaluateRecordedClips(samples, active)
                : await trainRecordedSac(document, samples, weightRandom, active)) === true;
        } catch (reason) {
            if (reason instanceof Error && reason.name === 'AbortError') abort.abort();
            else if (active()) { setError((message) => message || errorMessage(reason)); setReplayStatus(failureStatus); }
        } finally {
            if (mounted.current) {
                setPreparationProgress(null);
                setReplaying(false);
                setEvaluatingClips(false);
                if (abort.signal.aborted && !completed) {
                    setReplayStatus((status) => status.startsWith('Stopped.') ? status : `Stopped. ${status}`);
                }
            }
            if (replayAbort.current === abort) replayAbort.current = null;
        }
    };

    const trainRecordedSac = async (document: DrivingTrainingDocument, samples: PreparedRecordedSamples,
        weightRandom: () => number, active: () => boolean) => {
        const config = configuration.current;
        if (!config.learning.actorRate || !config.learning.criticRate) {
            throw new Error('Set positive actor and critic learning rates before SAC training.');
        }
        const first = samples.samples.find(sample => sample.sac
            && config.recordedSamplingWeights[recordedSamplingCategory(samples.frames[sample.input.frame].clipLabel)] > 0);
        if (!first) throw new Error('The prepared samples have no scored training windows with a positive sampling weight.');
        const observation = samples.frames[first.input.frame].observation;
        const current = observation && samples.labels.length ? preparePolicy(observation, samples.labels, weightRandom) : null;
        if (!current) throw new Error('No prepared SAC samples match this model.');

        let persistedDocument = document;
        let latestEpoch: RecordedEpochProgress | undefined;
        let finished = false;
        setInitializingGpu(true);
        setAnnotationProgress('preparing');
        setRecordedReward(null);
        try {
            await current.initializeGpu(recordedTrainingRandom(recordedSeed, 'sac'));
            if (!active()) return;
            setInitializingGpu(false);
            const sac = new RecordedSacTraining(current, samples, recordedTrainingRandom(recordedSeed, 'batches'));
            if (sac.progress.samples) setRecordedReward(sac.progress);
            await trainRecordedEpochs(current, sac, active, {
                onProgress: (next) => {
                    latestEpoch = next;
                    setAnnotationProgress(next);
                    setReplayStatus(epochProgressText(next));
                    setModelSteps(current.steps);
                },
                onCheckpoint: async () => {
                    const checkpoint = current.checkpointAsync();
                    if (!await save(undefined, checkpoint)) {
                        saveTask.current = null;
                        throw new Error('Could not save the recorded checkpoint.');
                    }
                    persistedDocument = await checkpoint;
                },
            });
            if (!active()) return;
            finished = latestEpoch?.phase === 'complete' && latestEpoch.epoch === config.recordedEpochCount;
            if (!finished) throw new Error('Recorded training could not finish the requested epochs.');
            setReplayStatus('SAC reinforcement learning complete. Checkpoint saved.');
            return true;
        } finally {
            if (mounted.current) {
                if (!finished) {
                    activateDocument(persistedDocument, keepRecordedDrafts);
                    setSaved(true);
                }
                setAnnotationProgress(null);
                setInitializingGpu(false);
                setModelSteps(policy.current?.steps ?? null);
            }
        }
    };

    const evaluateRecordedClips = async (samples: PreparedRecordedSamples, active: () => boolean) => {
        const current = policy.current;
        if (!current || !samples.labels.length) throw new Error('Recorded evaluation inputs do not match this model.');
        const plans = samples.samples.filter(sample => sample.partition === 'validation');
        if (!plans.length) throw new Error('No separate held-out samples fit. Select more footage and prepare samples again to evaluate clips.');

        current.bindSegmentationLabels(samples.labels);
        const evaluator = new RecordedDrivingEvaluation(current);
        const clips = new Map<string, { title: string; times: Set<number> }>();
        let count = 0;
        let coversLaterStep = false;
        setInitializingGpu(true);
        try {
            await current.initializeGpu();
            for (const plan of plans) {
                if (!active()) return;
                const frame = samples.frames[plan.input.frame];
                const observation = frame.observation!;
                const { capturedAt, context: { game } } = observation;
                if (!current.matches(observation) || !isDesktopGame(game)) continue;
                const id = frame.clipId ?? frame.recordingId;
                let clip = clips.get(id);
                if (!clip) {
                    const label = frame.clipLabel?.trim() || 'Unlabeled';
                    const title = frame.recordingName ? `${frame.recordingName} · ${label} · Clip ${clips.size + 1}` : `Clip ${clips.size + 1} · ${label}`;
                    clips.set(id, clip = { title, times: new Set() });
                }
                if (clip.times.has(capturedAt)) continue;
                clip.times.add(capturedAt);

                const input = await readPreparedRecordedInput(samples.frames, plan.input);
                const recorded = plan.targets.map(({ frame: targetIndex, step }) => {
                    const target = samples.frames[targetIndex];
                    const { gear, controls, speed } = target.observation!;
                    const { pedal, steering } = encodeDrivingAction(controls, gear);
                    return { step, pedal, steering, speedKmh: speed, trajectoryLocalVelocity: target.trajectoryLocalVelocity };
                });
                await evaluator.consume(input, recorded, { id, title: clip.title, issuedAtSeconds: frame.videoSeconds, game }, active);
                coversLaterStep ||= recorded.some(({ step }) => step > 0);
                if (active() && ++count % 8 === 0) {
                    setReplayStatus(`Evaluating held-out clips… ${count.toLocaleString()} plans compared`);
                    await new Promise<void>((resolve) => setTimeout(resolve, 0));
                }
            }
            if (!active()) return;
            const evaluation = evaluator.result;
            if (!evaluation.clips.length) throw new Error('No aligned action plans could be compared.');
            setRecordedEvaluation(evaluation);
            const caveat = current.recordedForecastTimes.length > 1 && !coversLaterStep
                ? ' The clips only cover the first forecast step. Prepare longer footage to compare later steps.' : '';
            const planCount = evaluation.clips.reduce((total, clip) => total + clip.plans.length, 0);
            const clipCount = evaluation.clips.length;
            setReplayStatus(`Clip evaluation complete. ${planCount.toLocaleString()} ${planCount === 1 ? 'plan' : 'plans'} across ${clipCount.toLocaleString()} ${clipCount === 1 ? 'clip' : 'clips'}.${caveat}`);
            return true;
        } finally {
            if (mounted.current) setInitializingGpu(false);
        }
    };

    const runRecorded = (operation: () => Promise<void>) => {
        if (recordedRun.current) return;
        const task = operation();
        recordedRun.current = task;
        void task.finally(() => { if (recordedRun.current === task) recordedRun.current = null; });
    };
    const stopRecorded = () => { replayAbort.current?.abort(); };
    const changeInputSource = (source: 'live' | 'recorded') => {
        if (running || replayAbort.current || viewerBusy || initializingGpu || testTimer.current) return;
        inputSourceRef.current = source;
        if (source === 'recorded') {
            liveVision.reset();
            sampledInputTiming.current = undefined;
            setInputDelays(undefined);
        } else {
            chooseWorkingFolder(null);
        }
        clearReplaySelectionResults();
        setInputSource(source); setError(''); setReplayStatus(''); setInputs(read());
    };
    const changeSource = (source: ControlSource) => {
        setError('');
        if (inputSourceRef.current !== 'live' || !connected || testTimer.current) return;
        try {
            if (source === 'manual' && loop.current?.state.mode === 'idle') loop.current.startManual();
            else if (source === 'ai') loop.current?.setControlSource(source);
        } catch (reason) { setError(errorMessage(reason)); }
    };
    const chooseModel = async (mode: 'new' | 'open') => {
        if (running || replaying || viewerBusy || initializingGpu || fileBusy) return;
        setFileBusy(true); setError('');
        try {
            await saveTask.current;
            if (!mounted.current) return;
            const destination = await drivingModelFiles().choose(mode);
            if (!mounted.current || !destination) return;
            const document = mode === 'new' ? emptyTrainingDocument() : await loadDrivingModel(destination);
            if (!mounted.current) return;
            if (mode === 'new') await saveDrivingModel(destination, document);
            await drivingModelFiles().select(destination);
            if (!mounted.current) return;
            modelPath.current = destination; setFilePath(destination);
            activateDocument(document); setSaved(true);
            setRecordedEvaluation(null);
            setRecordedReward(null);
            saveTask.current = null;
        } catch (reason) { if (mounted.current) setError(errorMessage(reason)); }
        finally { if (mounted.current) setFileBusy(false); }
    };
    const test = (action: ControllerAction) => {
        if (loop.current?.state.mode !== 'idle' || !connected || testTimer.current) return;
        const lease = controlOutput.current!.acquire('test');
        testMode.current = 'hold';
        let busy = false;
        const apply = () => {
            if (busy) return;
            busy = true;
            void lease.apply(action).then((applied) => { if (applied && mounted.current) setTestAction(action); }).catch((reason) => {
                clearInterval(testTimer.current); testTimer.current = undefined;
                testMode.current = null;
                if (mounted.current) { setTestAction(NEUTRAL); setTestStatus(''); setError(errorMessage(reason)); }
            }).finally(() => { busy = false; });
        };
        apply(); testTimer.current = setInterval(apply, 100);
    };
    const timedTest = ({ key, label, value }: typeof TEST_CONTROLS[number]) => {
        if (loop.current?.state.mode !== 'idle' || !connected || testTimer.current) return;
        const lease = controlOutput.current!.acquire('test');
        testMode.current = 'timed';
        setError('');
        const startsAt = Date.now() + 5000;
        const action = { ...NEUTRAL, [key]: typeof value === 'boolean' ? true : key === 'steering' ? steeringTest : 1 };
        const duration = typeof value === 'boolean' ? 300 : 10000;
        let busy = false;
        const tick = () => {
            const elapsed = Date.now() - startsAt;
            if (elapsed >= duration) { stopTest(); return; }
            setTestStatus(elapsed < 0 ? `${label} test starts in ${Math.ceil(-elapsed / 1000)}s — switch to simulator controls.`
                : `${label} test releases in ${Math.ceil((duration - elapsed) / 1000)}s.`);
            if (busy) return;
            const next = elapsed < 0 ? NEUTRAL : action;
            busy = true;
            void lease.apply(next).then((applied) => { if (applied && mounted.current) setTestAction(next); }).catch((reason) => {
                clearInterval(testTimer.current); testTimer.current = undefined; testMode.current = null;
                if (mounted.current) { setTestAction(NEUTRAL); setTestStatus(''); setError(errorMessage(reason)); }
            }).finally(() => { busy = false; });
        };
        tick(); testTimer.current = setInterval(tick, 100);
    };
    const config = configuration.current;
    const planEnd = config.actions.planTimesSeconds[config.actions.planTimesSeconds.length - 1];
    const output: ControllerAction = running ? state.action : testAction;
    const observation = inputs.observation;
    const measuredControls = observation?.controls;
    const liveHistoryLength = inputSource === 'live' && observation ? loop.current?.getObservationHistoryLength(observation) : undefined;
    const visionHistory = inputSource === 'recorded' ? `${DRIVING_HISTORY_FRAMES} consecutive previous frames required for policy input`
        : liveHistoryLength === undefined ? `${DRIVING_HISTORY_FRAMES} consecutive previous frames required`
        : `${liveHistoryLength} of ${DRIVING_HISTORY_FRAMES} consecutive previous frames`;
    const dynamicsSamples = policy.current?.dynamicsTrainingSteps ?? 0;
    const centerlineSamples = config.observation.centerlineStepsPerSide;
    const lapPosition = observation?.normalizedPosition;
    const speedTargets = observation?.speedTargets;
    const speedComparison = state.reward?.speedComparison;
    const inputMismatches = observation ? policy.current?.inputMismatches(observation) ?? [] : [];
    const mismatched = inputMismatches.length > 0;
    const liveStartBlocker = fileBusy ? 'Wait for the model file to finish loading.'
        : !filePath ? 'Create or open a model file.'
        : initializingGpu ? 'Preparing the model and waiting for fresh live inputs.'
        : finishing ? 'Finishing the current training run.'
        : aiActive ? 'AI is already running. Stop it before starting another run.'
        : testTimer.current ? 'Stop the controller calibration test.'
        : !connected ? 'Connect the virtual wheel.'
        : !observation ? inputs.error
        : mismatched ? inputMismatches.join(' ')
        : null;
    const liveStartStatus = liveStartBlocker ? `Cannot start AI: ${liveStartBlocker}` : 'Ready to train or run the loaded model.';
    const samplingWeightsChanged = RECORDED_SAMPLING_CATEGORIES.some((key) => samplingWeights[key] !== config.recordedSamplingWeights[key]);
    const readySamples = preparedSelection?.folder === workingFolder && preparedSelection.key === recordedPreparationKey(config)
        && preparedRecordedLabelsMatch(preparedSelection.labels, config.segmentationLabels) ? preparedSelection : null;
    const recordedTrainingSettingsChanged = Object.values(recordedTrainingDrafts).some((value) => value !== undefined);
    const recordedRunUnavailable = !filePath || !documentReady.current || running || fileBusy || saving || replaying || viewerBusy || initializingGpu
        || !workingFolder || !window.preparedDrivingSamples || (prepareTrainingSamples && !replayReady);
    const trainingDisabled = recordedRunUnavailable || recordedSeedDraft !== undefined || recordedTrainingSettingsChanged || samplingWeightsChanged;
    const evaluationDisabled = recordedRunUnavailable || !policy.current || (prepareTrainingSamples && recordedSeedDraft !== undefined);
    const keepRecordedDrafts = { weights: samplingWeightsChanged, training: recordedTrainingSettingsChanged };
    const samplingTotal = RECORDED_SAMPLING_CATEGORIES.reduce((sum, key) => sum + Number(samplingWeights[key]), 0);
    let trainingProgress: number | undefined;
    let trainingProgressText = 'Preparing recorded training…';
    if (annotationProgress && annotationProgress !== 'preparing') {
        const { epoch, totalEpochs, completedBatches, totalBatches } = annotationProgress;
        trainingProgress = (epoch - 1 + completedBatches / totalBatches) / totalEpochs;
        trainingProgressText = epochProgressText(annotationProgress);
    }
    let preparationProgressValue: number | undefined;
    let preparationProgressText = 'Preparing recorded training samples…';
    if (typeof preparationProgress === 'object' && preparationProgress !== null) {
        const { recordingNumber, recordingCount, processedFrames, totalFrames } = preparationProgress;
        preparationProgressValue = (recordingNumber - 1 + (totalFrames ? processedFrames / totalFrames : 1)) / recordingCount;
        preparationProgressText = replayPositionText(preparationProgress);
    } else if (preparationProgress === 'splitting') preparationProgressText = 'Preparing model inputs and target plans…';
    else if (preparationProgress === 'saving') preparationProgressText = 'Saving prepared training samples…';
    else if (preparationProgress === 'loading') preparationProgressText = 'Opening prepared training samples…';
    return <section className="driving-training" aria-label="AI Self-Driving Training">
        <header className="driving-training-header">
            <div><span className="driving-eyebrow">SIMULATOR LAB</span><h1>AI Self-Driving Training</h1>
                <p>{inputSource === 'live' ? 'Two drivers. One virtual wheel. Choose who controls the car.'
                    : 'Train on recorded driving and compare action plans with held-out clips.'}</p></div>
            <button onClick={onOpenLiveSession}>Open Live Session</button>
        </header>
        <section className="driving-card driving-source-picker" aria-label="Observation input source">
            <label htmlFor="driving-input-source">AI observation input source</label>
            <select id="driving-input-source" value={inputSource}
                disabled={running || replaying || viewerBusy || initializingGpu || connecting || disconnecting || Boolean(testTimer.current)}
                onChange={(event) => changeInputSource(event.target.value as 'live' | 'recorded')}>
                <option value="live">Live Session</option>
                <option value="recorded">Recorded session</option>
            </select>
            <p>{inputSource === 'live' ? 'Use live telemetry and frames from the shared game screen.'
                : 'Choose a working folder to find annotated recordings, or create an annotation from a video and telemetry.'}</p>
        </section>
        <div className="driving-status" role="status"><span data-active={running || replaying} />{inputSource === 'live'
            ? state.status : replayStatus || 'Select recorded clips for training or evaluation.'}</div>
        {error && <p className="driving-error" role="alert">{error}</p>}
        {inputSource === 'live' && <section className="driving-routing" aria-label="Shared control system">
            <div className="driving-route-source" data-active={state.source === 'manual'}>
                <span className="driving-eyebrow">HUMAN INPUT</span><strong>Human takeover</strong>
                <span>Wheel, pedals or gamepad</span>
            </div>
            <span className="driving-route-arrow" aria-hidden="true">→</span>
            <div className="driving-route-owner">
                <span className="driving-eyebrow">CONTROL OWNER</span>
                <strong aria-label="Current control owner">{testMode.current ? 'Calibration test' : state.source === 'manual' ? 'Human' : state.source === 'ai' ? 'AI' : 'No driver'}</strong>
                <span>{connected ? `vJoy ${deviceId} → Simulator` : 'Connect vJoy to drive'}</span>
                <button className="driving-stop" disabled={finishing || (!running && !testTimer.current && !initializingGpu)}
                    onClick={() => { startGeneration.current++; stopTest(); void loop.current?.finishTraining(); }}>Stop</button>
            </div>
            <span className="driving-route-arrow" aria-hidden="true">←</span>
            <div className="driving-route-source" data-active={state.source === 'ai'}>
                <span className="driving-eyebrow">AI INPUT</span><strong>Driving policy</strong>
                <span>{finishing ? 'Finishing training' : aiActive ? state.mode === 'training'
                    ? state.source === 'manual' ? 'Training armed' : 'Training enabled' : 'Evaluation · learning off' : 'Not started'}</span>
            </div>
            <p>One driver owns steering, pedals and shifts at a time. Human takeover stays active until you explicitly return control to AI. Stop releases every input. During training, it also finishes pending AI learning and saves the model.</p>
        </section>}
        <div className="driving-grid">
            {inputSource === 'recorded' && <RecordedFrameViewer ref={recordedViewer} configuration={config}
                disabled={replaying || initializingGpu || fileBusy} trainingPickerContainer={trainingPickerContainer}
                onFrame={updateRecordedFrame} onBusyChange={setViewerBusy} onReplayReadyChange={setReplayReady}
                onReplaySelectionChange={clearReplaySelectionResults} onWorkingFolderChange={chooseWorkingFolder} />}
            {inputSource === 'live' && <ManualDrivingControls ref={manualControls} connected={connected} running={running} source={state.source}
                finishing={finishing} testing={Boolean(testMode.current)} aiActive={aiActive}
                aiReady={Boolean(observation && !mismatched && !state.finishingHandoff)} onSourceChange={changeSource} />}
            <section className="driving-card driving-ai-input" aria-labelledby="driving-ai-title">
                <div className="driving-card-title"><h2 id="driving-ai-title">{inputSource === 'recorded' ? 'Training' : 'AI driver'}</h2><span>{inputSource === 'recorded'
                    ? annotationProgress !== null ? 'SAC training' : preparationProgress === 'loading' ? 'Opening samples'
                        : preparationProgress !== null ? 'Preparing samples' : evaluatingClips ? 'Evaluating clips' : replaying ? 'Recorded training' : 'Offline'
                    : finishing || (aiActive && !state.source) ? 'Finishing learning' : aiActive ? state.source === 'ai' ? 'Driving' : 'Human has control' : 'Not started'}</span></div>
                {inputSource === 'live' && <fieldset className="driving-exploration">
                    <legend>Model predictive control (MPC)</legend>
                    <p aria-label="MPC readiness">
                        {dynamicsSamples >= DRIVING_MPC_WARMUP_SAMPLES ? `Ready · ${dynamicsSamples.toLocaleString()} samples`
                            : `Warmup · ${dynamicsSamples} of ${DRIVING_MPC_WARMUP_SAMPLES} samples`}
                    </p>
                    <p>MPC uses the SAC plan during warmup. Once ready, it scores steering and pedal changes using the SAC plan's drive direction. Live training scores through the end of the plan and executes its timed steps until a new plan takes over.</p>
                    <button disabled={Boolean(liveStartBlocker)} aria-describedby="driving-dynamics-training-description driving-start-status"
                        onClick={() => { void start(true, 'dynamics-only'); }}>Train dynamics only</button>
                    <p id="driving-dynamics-training-description" className="driving-note">Learn from live telemetry, including confirmed gear shifts, with the SAC actor and critics frozen.</p>
                </fieldset>}
                {inputSource === 'live' && <fieldset className="driving-exploration" disabled={liveSettingsDisabled}>
                    <legend>Training exploration</legend>
                    <div className="driving-exploration-fields">
                        <label>Exploration mode
                            <select value={exploration.explorationMode}
                                onChange={(event) => changeExploration({ ...exploration, explorationMode: event.target.value as DrivingExplorationMode })}>
                                <option value="random">Random</option>
                                <option value="mpc">MPC</option>
                            </select>
                        </label>
                        <DrivingNumberInput label="New plan interval (s)" value={Number(exploration.explorationPlanIntervalSeconds.toPrecision(6))}
                            min={MIN_EXPLORATION_PLAN_INTERVAL_SECONDS} max={MAX_EXPLORATION_PLAN_INTERVAL_SECONDS}
                            descriptionId="driving-exploration-plan-meaning"
                            onChange={(value) => changeExploration({ ...exploration, explorationPlanIntervalSeconds: value })} />
                    </div>
                    <p id="driving-exploration-plan-meaning">In both modes, this is the earliest a new plan can replace the current one, timed from its first acknowledged command.</p>
                    {exploration.explorationMode === 'random' && <fieldset className="driving-exploration-mode" disabled={!exploration.randomExplorationEnabled}
                        aria-labelledby="driving-random-exploration">
                        <legend><button id="driving-random-exploration" type="button" aria-pressed={exploration.randomExplorationEnabled}
                            onClick={() => changeExploration({ ...exploration, randomExplorationEnabled: !exploration.randomExplorationEnabled })}>
                            Random exploration <span aria-hidden="true">· {exploration.randomExplorationEnabled ? 'On' : 'Off'}</span>
                        </button></legend>
                        {EXPLORATION_CONTROLS.map(({ key, label, control }) => <div className="driving-aggression" key={key}>
                            <div><label htmlFor={`driving-${control}-exploration`}>{label} exploration</label>
                                <output htmlFor={`driving-${control}-exploration`}>{Number(exploration[key].toPrecision(3))}</output></div>
                            <input id={`driving-${control}-exploration`} type="range" min={Math.min(0.001, exploration[key])}
                                max={Math.max(1, exploration[key])} step="0.001" value={exploration[key]}
                                aria-describedby={`driving-${control}-exploration-meaning`}
                                onChange={(event) => changeExploration({ ...exploration, [key]: Number(event.target.value) })} />
                            <p id={`driving-${control}-exploration-meaning`}>Higher values add stronger state-dependent variation to {control} choices. Default: {DEFAULT_DRIVING_CONFIG.learning[key]}.</p>
                        </div>)}
                        <div className="driving-aggression">
                            <div><label htmlFor="driving-shift-temperature">Direction exploration</label>
                                <output htmlFor="driving-shift-temperature">{Number(exploration.shiftTemperature.toPrecision(3))}</output></div>
                            <input id="driving-shift-temperature" type="range" min="0.001" max="1" step="0.001" value={exploration.shiftTemperature}
                                aria-describedby="driving-shift-temperature-meaning"
                                onChange={(event) => changeExploration({ ...exploration, shiftTemperature: Number(event.target.value) })} />
                            <p id="driving-shift-temperature-meaning">Higher values give forward and reverse more similar chances. Lower values favor the model’s preferred direction. Default: {DEFAULT_DRIVING_CONFIG.learning.shiftTemperature}.</p>
                        </div>
                        <div className="driving-exploration-fields">
                            {EXPLORATION_DURATIONS.map(({ key, label }) => <DrivingNumberInput key={key}
                                label={`${label} exploration duration (s)`} value={Number((1 / exploration[key]).toPrecision(6))} min={0.1} max={10}
                                descriptionId="driving-random-duration-meaning"
                                onChange={(value) => changeExploration({ ...exploration, [key]: 1 / value })} />)}
                        </div>
                        <p id="driving-random-duration-meaning">Throttle/brake and steering vary smoothly over each interval. Direction exploration starts a fresh interval with each new plan.</p>
                    </fieldset>}
                    <fieldset className="driving-exploration-mode" disabled={!exploration.reverseExplorationEnabled}
                        aria-labelledby="driving-reverse-exploration">
                        <legend><button id="driving-reverse-exploration" type="button" aria-pressed={exploration.reverseExplorationEnabled}
                            onClick={() => changeExploration({ ...exploration, reverseExplorationEnabled: !exploration.reverseExplorationEnabled })}>
                            Reverse exploration <span aria-hidden="true">· {exploration.reverseExplorationEnabled ? 'On' : 'Off'}</span>
                        </button></legend>
                        <p id="driving-reverse-exploration-meaning">A speed reading that rounds to 0.0 km/h in the last 500 ms can trigger a reverse plan in forward gear while speed stays below 5 km/h and throttle stays above 5%. Brake must be at or below 5%. The duration starts when the plan begins.</p>
                        <div className="driving-exploration-fields">
                            <DrivingNumberInput label="Reverse duration (s)" value={exploration.reverseExplorationDurationSeconds}
                                min={MIN_REVERSE_EXPLORATION_DURATION_SECONDS} max={MAX_REVERSE_EXPLORATION_DURATION_SECONDS}
                                descriptionId="driving-reverse-exploration-meaning"
                                onChange={(value) => changeExploration({ ...exploration, reverseExplorationDurationSeconds: value })} />
                        </div>
                        <div className="driving-aggression">
                            <div><label htmlFor="driving-reverse-steering-exploration">Reverse steering exploration</label>
                                <output htmlFor="driving-reverse-steering-exploration">{exploration.reverseSteeringExploration}</output></div>
                            <input id="driving-reverse-steering-exploration" type="range" min="0" max="1" step="0.01"
                                value={exploration.reverseSteeringExploration} aria-describedby="driving-reverse-steering-exploration-meaning"
                                onChange={(event) => changeExploration({ ...exploration, reverseSteeringExploration: Number(event.target.value) })} />
                            <p id="driving-reverse-steering-exploration-meaning">Sets how far the steering can turn from center in either direction while reversing. Set to 0 to reverse straight.</p>
                        </div>
                    </fieldset>
                    <div className="driving-aggression">
                        <div><label htmlFor="driving-throttle-exploration-speed-limit">Throttle exploration speed limit</label>
                            <output htmlFor="driving-throttle-exploration-speed-limit">{exploration.throttleExplorationSpeedLimitKmh} km/h</output></div>
                        <input id="driving-throttle-exploration-speed-limit" type="range" min="0"
                            max={DEFAULT_DRIVING_CONFIG.learning.throttleExplorationSpeedLimitKmh} step="1"
                            value={exploration.throttleExplorationSpeedLimitKmh} aria-valuetext={`${exploration.throttleExplorationSpeedLimitKmh} km/h`}
                            aria-describedby="driving-throttle-exploration-speed-limit-meaning"
                            onChange={(event) => changeExploration({ ...exploration, throttleExplorationSpeedLimitKmh: Number(event.target.value) })} />
                        <p id="driving-throttle-exploration-speed-limit-meaning">At or above this speed, exploration adds no extra throttle during training.</p>
                    </div>
                    <button onClick={() => changeExploration(explorationSettings(DEFAULT_DRIVING_CONFIG.learning))}>Reset exploration</button>
                    <p className="driving-note">These settings are saved with the model and apply to live exploration. Stop the current run to edit them.</p>
                </fieldset>}
                {inputSource === 'live' && <table className="driving-pedals" aria-label="Planned driving actions" aria-describedby="driving-action-plan-gear">
                    <caption>Action plan · 0–{planEnd} seconds</caption>
                    <thead><tr><th scope="col">Time</th><th scope="col">Throttle/brake</th><th scope="col">Steering</th><th scope="col">Drive direction</th>
                        <th scope="col">Speed (km/h)</th><th scope="col">Local velocity XYZ (m/s)</th></tr></thead>
                    <tbody>{state.plan ? state.plan.map(({ timeSeconds, action, speedKmh, localVelocity }) => <tr key={timeSeconds}>
                        <th scope="row">{timeSeconds.toFixed(1)} s</th>
                        <td>{action.pedal.toFixed(3)}</td>
                        <td>{action.steering.toFixed(3)}</td>
                        <td>{action.gear === -1 ? 'Reverse (-1)' : 'Forward (1)'}</td>
                        <td>{speedKmh.toFixed(1)}</td>
                        <td>{localVelocity.map((value) => value.toFixed(2)).join(' / ')}</td>
                    </tr>) : <tr><td colSpan={6}>Waiting for AI control and fresh inputs.</td></tr>}</tbody>
                </table>}
                {inputSource === 'live' && <p id="driving-action-plan-gear" className="driving-note">
                    The plan selects reverse (-1) or forward (1). Enable automatic gears in the simulator and bind both shift buttons for direction changes.
                </p>}
                <div className="driving-metrics"><div><strong>{modelSteps ?? 0}</strong><span>Learning steps</span></div>
                    {inputSource === 'live' && <div><strong>{state.episodeReward}</strong><span>Episode reward</span></div>}</div>
                <button disabled={!policy.current || measuringUpdate || initializingGpu || fileBusy || replaying}
                    onClick={() => { void measureUpdate(); }}>{measuringUpdate ? 'Measuring update…' : 'Measure last update'}</button>
                {updateDiagnostics && <div aria-label="Last training update">
                    <dl className="driving-details">
                        <dt>Gradient norm before clipping</dt><dd>{updateDiagnostics.gradientNorm.toExponential(3)}</dd>
                        <dt>Clip scale</dt><dd>{updateDiagnostics.clipScale.toFixed(4)}</dd>
                        <dt>Proposed update norm</dt><dd>{updateDiagnostics.updateNorm.toExponential(3)}</dd>
                        <dt>Base learning rate</dt><dd>{updateDiagnostics.learningRate.toExponential(3)}</dd>
                        <dt>Accumulated replay samples</dt><dd>{updateDiagnostics.samples}</dd>
                    </dl>
                    <p className="driving-note">Snapshot of the latest completed update. Weight bounds can reduce the applied update. A recorded training tick can apply several separately clipped updates.</p>
                    {!updateDiagnostics.finite && <p className="driving-error" role="alert">The update was skipped because its gradient was not finite.</p>}
                </div>}
                {updateDiagnostics === undefined && <p className="driving-note" role="status">No completed training update in this model session yet.</p>}
                {mismatched && <div className="driving-error" role="alert">
                    <p>The saved model’s input configuration does not match the live inputs.</p>
                    <ul>{inputMismatches.map((difference) => <li key={difference}>{difference}</li>)}</ul>
                    <p>Use matching live inputs, open a matching model file, or create a new model.</p>
                </div>}
                {inputSource === 'live' ? <>
                    <fieldset className="driving-exploration" disabled={liveSettingsDisabled}>
                        <legend>Trained model settings</legend>
                        <div className="driving-exploration-fields">
                            <DrivingNumberInput key={filePath} label="Plan difference tolerance" value={config.runtime.inferencePlanTolerance}
                                min={0} max={MAX_INFERENCE_PLAN_TOLERANCE} descriptionId="driving-inference-plan-tolerance-meaning"
                                onChange={changeInferencePlanTolerance} />
                        </div>
                        <p id="driving-inference-plan-tolerance-meaning">Applies during MPC warmup. The default of 0 uses each new plan. A positive value keeps the current plan for up to four seconds if the average steering and throttle/brake differences are both below the tolerance and upcoming direction changes agree.</p>
                    </fieldset>
                    <div className="driving-buttons">
                        <button className="driving-primary" disabled={Boolean(liveStartBlocker)} aria-describedby="driving-start-status" onClick={() => { void start(true); }}>Start training</button>
                        <button disabled={Boolean(liveStartBlocker)} aria-describedby="driving-start-status" onClick={() => { void start(false); }}>Run trained model</button>
                    </div>
                    <p id="driving-start-status" className="driving-note" role="status" aria-label="AI start status">{liveStartStatus}</p>
                </> : <>
                    <div ref={setTrainingPickerContainer} />
                    <fieldset className="driving-exploration driving-sampling-weights"
                        aria-describedby="driving-batch-description driving-sampling-description"
                        disabled={!filePath || !documentReady.current || fileBusy || saving || initializingGpu || running || replaying || viewerBusy}>
                        <legend>Recorded training settings</legend>
                        <div className="driving-recorded-batch-settings">
                            {RECORDED_TRAINING_FIELDS.map((field) => <div key={field.key} className="driving-buttons driving-recorded-batch">
                                <label>{field.label}
                                    <input type="number" min="1" max={field.max} step="1"
                                        value={recordedTrainingDrafts[field.key] ?? config[field.key]} aria-describedby="driving-batch-description"
                                        onChange={({ target }) => {
                                            const value = target.value === '' ? '' : target.valueAsNumber;
                                            setRecordedTrainingDrafts((drafts) => ({ ...drafts, [field.key]: value === config[field.key] ? undefined : value }));
                                        }} />
                                </label>
                                <button type="button" disabled={!field.valid(recordedTrainingDrafts[field.key])}
                                    onClick={() => { void saveRecordedTrainingSetting(field); }}>{field.button}</button>
                            </div>)}
                            <div className="driving-buttons driving-recorded-batch">
                                <label>Training seed
                                    <input type="number" min="0" max={MAX_RECORDED_TRAINING_SEED} step="1"
                                        value={recordedSeedDraft ?? recordedSeed} aria-describedby="driving-seed-description"
                                        onChange={({ target }) => {
                                            const value = target.value === '' ? '' : target.valueAsNumber;
                                            setRecordedSeedDraft(value === recordedSeed ? undefined : value);
                                        }} />
                                </label>
                                <button type="button" disabled={!validRecordedTrainingSeed(recordedSeedDraft)}
                                    onClick={saveRecordedSeed}>Save seed</button>
                            </div>
                        </div>
                        <p id="driving-seed-description" className="driving-note">This seed controls batch shuffling and the holdout when you prepare a new sample set.</p>
                        <p id="driving-batch-description" className="driving-note">Batch size caps the examples per update.</p>
                        <p id="driving-sampling-description">Sampling weights guide how labels are mixed across SAC training batches. A weight of zero excludes that label from training.</p>
                        <div className="driving-sampling-fields">
                            {RECORDED_SAMPLING_CATEGORIES.map((category) => <label key={category}>
                                {category} (%)
                                <input type="number" min="0" max="100" step="any" value={samplingWeights[category]}
                                    onChange={({ target }) => setSamplingWeights({ ...samplingWeights,
                                        [category]: target.value === '' ? '' : target.valueAsNumber })} />
                            </label>)}
                        </div>
                        <div className="driving-buttons">
                            <button type="button" disabled={!samplingWeightsChanged || !validRecordedSamplingWeights(samplingWeights)}
                                onClick={() => { void saveSamplingWeights(); }}>Save sampling weights</button>
                            <p className="driving-note" aria-live="polite">Total {Math.abs(samplingTotal - 100) < 1e-9 ? 100 : samplingTotal}% · Must add up to 100%.</p>
                        </div>
                    </fieldset>
                    <div>
                        <label className="driving-option">
                            <input type="checkbox" checked={prepareTrainingSamples} aria-describedby="driving-preparation-description"
                                disabled={running || replaying || viewerBusy || initializingGpu}
                                onChange={(event) => setPrepareTrainingSamples(event.target.checked)} />
                            <span>Prepare training samples</span>
                        </label>
                        <p id="driving-preparation-description" className="driving-note">{!window.preparedDrivingSamples
                            ? 'Open the Kestrel desktop app to save or reuse prepared samples.'
                            : !workingFolder ? 'Choose a working folder above to save or reuse training samples.'
                            : prepareTrainingSamples ? 'Save model inputs and target plans from the selected clips in windows up to 5 seconds, starting every 500 ms where a full window fits.'
                            : 'Use the training and evaluation split saved in the working folder.'}</p>
                        {readySamples && <p className="driving-note">
                            {readySamples.sampleCount.toLocaleString()} prepared {readySamples.sampleCount === 1 ? 'sample' : 'samples'}.
                        </p>}
                        {preparationProgress !== null && <div className="driving-annotation-progress">
                            <progress aria-label="Training sample preparation progress" aria-valuetext={preparationProgressText}
                                max={1} value={preparationProgressValue} />
                            <span>{preparationProgressText}</span>
                        </div>}
                    </div>
                    <div className="driving-buttons" role="group" aria-label="Recorded training controls">
                        <button type="button" className="driving-primary" disabled={trainingDisabled}
                            onClick={() => runRecorded(() => startRecorded())}>Start</button>
                        <button type="button" disabled={evaluationDisabled} aria-describedby="driving-clip-evaluation-description"
                            onClick={() => runRecorded(() => startRecorded(true))}>Evaluate clips</button>
                        <button type="button" disabled={replaying || viewerBusy}
                            onClick={() => setTrainingClipCount(recordedViewer.current?.countTrainingClips() ?? 0)}>Count training clips</button>
                        <button className="driving-stop" disabled={!replaying} onClick={stopRecorded}>Stop replay</button>
                    </div>
                    <p id="driving-clip-evaluation-description" className="driving-note">
                        {policy.current ? 'Compare the saved model’s full action plans with held-out clips.' : 'Train or open a model to evaluate clips.'}
                    </p>
                    {recordedReward && <dl className="driving-details" aria-label="Recorded human reward">
                        <dt>Scored training samples</dt><dd>{recordedReward.samples.toLocaleString()}</dd>
                        <dt>Skipped samples</dt><dd>{recordedReward.skipped.toLocaleString()}</dd>
                        <dt>Total reward</dt><dd>{recordedReward.totalReward.toFixed(3)}</dd>
                        <dt>Mean reward per sample</dt><dd>{recordedReward.meanReward.toFixed(3)}</dd>
                    </dl>}
                    <div role="status" aria-label="Training clip count">
                        {trainingClipCount !== null && <p className="driving-note">
                            {trainingClipCount.toLocaleString()} training {trainingClipCount === 1 ? 'clip' : 'clips'} selected.
                        </p>}
                    </div>
                </>}
                {annotationProgress !== null && <div className="driving-annotation-progress">
                    <progress aria-label="SAC reinforcement learning progress" aria-valuetext={trainingProgressText}
                        max={1} value={trainingProgress} />
                    <span>{trainingProgressText}</span>
                </div>}
                <p className="driving-model-path"><strong>Model file</strong><br />{filePath || 'Choose New model to select a save location, or Open model to continue training a saved file.'}</p>
                <div className="driving-buttons">
                    <button disabled={running || replaying || viewerBusy || initializingGpu || fileBusy} onClick={() => { void chooseModel('new'); }}>New model</button>
                    <button disabled={running || replaying || viewerBusy || initializingGpu || fileBusy} onClick={() => { void chooseModel('open'); }}>Open model</button>
                    <button disabled={!filePath || fileBusy || replaying || viewerBusy || initializingGpu || saving || !documentReady.current} onClick={() => { setError(''); void save(); }}>Save model</button>
                </div>
                <p className="driving-note" role="status">{saving ? 'Saving model…' : saved ? 'Model saved to file.' : 'Model not saved.'}{' '}
                    {inputSource === 'live' ? `The complete model saves to the selected file every ${config.runtime.saveEverySteps} SAC steps or dynamics samples and when stopped.`
                        : 'Recorded SAC training saves the model after each completed epoch.'}</p>
                {inputSource === 'live' ? <p className="driving-note">Training explores controls; use a practice session and reposition the car between episodes. A new policy starts untrained.</p>
                    : <p className="driving-note">
                        Preparation aligns frames every 100 ms. The recorded forecast starts {recordedReplayIntervalMs(config.runtime.controlIntervalMs)} ms after the input frame.
                    </p>}
            </section>
            {inputSource === 'recorded' && recordedEvaluation && <RecordedClipEvaluationPanel evaluation={recordedEvaluation} />}
            {inputSource === 'live' && <section className="driving-card driving-shared-output" aria-label="Shared vJoy output">
                <div className="driving-card-title"><h2>Steering wheel (vJoy)</h2><span>{connected ? 'Connected' : 'Disconnected'}</span></div>
                <p>Shared output for human and AI driving. Steering, pedals and shifts use one set of simulator bindings.</p>
                <div className="driving-output-options">
                    <label htmlFor="driving-device">vJoy device</label>
                    <select id="driving-device" value={deviceId} disabled={connected || connecting || disconnecting || installingPreset}
                        onChange={(event) => { setDeviceId(Number(event.target.value)); setAccPreset(null); }}>
                        {Array.from({ length: 16 }, (_, index) => <option key={index + 1} value={index + 1}>{index + 1}</option>)}
                    </select>
                </div>
                <p>Works independently of your physical wheel brand. Bind vJoy X → steering, Y → throttle, Z → brake, button 1 → shift up, and button 2 → shift down in the simulator.</p>
                <p className="driving-note">vJoy is included with the Windows installer. Restart Windows if setup requests it, then enable X, Y, Z and at least 2 buttons on the selected device in Configure vJoy. In iRacing, use Configure Controls or Settings → Driving → Input Calibration.</p>
                <div className="driving-buttons"><button onClick={() => { void installAccPreset(); }}
                    disabled={installingPreset || connecting || disconnecting || running || Boolean(testTimer.current)}>
                    {installingPreset ? 'Installing ACC preset…' : 'Install ACC preset'}</button></div>
                <p className="driving-note">For ACC, save your current controls, install the training preset, then load it in Options → Controls → Wheel. This automatically maps steering, throttle, brake, shift up (button 1), and shift down (button 2) on the selected vJoy device. If the preset is missing, restart ACC. Keep this preset loaded for controller takeover during training.</p>
                {accPreset && <p role="status">Installed “{accPreset.name}”. In ACC, open Options → Controls → Wheel and load this preset, then check all three input meters and both shift buttons with the timed tests.</p>}
                <div className="driving-controls">
                    {(['throttle', 'brake', 'steering'] as const).map((key) => <div key={key}>
                        <div><label htmlFor={`driving-${key}`}>{key}</label><output>{output[key].toFixed(3)}</output></div>
                        <meter id={`driving-${key}`} min={key === 'steering' ? -1 : 0} max={1} value={output[key]} />
                    </div>)}
                    {(['shiftDown', 'shiftUp'] as const).map((key) => <div key={key}>
                        <div><span>{key === 'shiftUp' ? 'Shift up · button 1' : 'Shift down · button 2'}</span>
                            <output aria-label={key === 'shiftUp' ? 'Shift up output' : 'Shift down output'}>{output[key] ? 'Pressed' : 'Released'}</output></div>
                    </div>)}
                </div>
                <div className="driving-buttons"><button onClick={() => { void connect(); }} disabled={connected || connecting || disconnecting}>{connecting ? 'Connecting…' : 'Connect wheel'}</button>
                    <button onClick={() => { void disconnect().catch((reason) => setError(errorMessage(reason))); }} disabled={!connected}>{disconnecting ? 'Disconnecting…' : 'Disconnect'}</button></div>
                <p className="driving-note">Hold tests release when this app loses focus. To test shifting in ACC, use “Test shift up in 5 seconds” or “Test shift down in 5 seconds” below, then switch to ACC during the countdown. Check that both shift bindings use the same vJoy device as steering and pedals.</p>
                <div className="driving-buttons" aria-label="Test controller controls">
                    {TEST_CONTROLS.map(({ key, label, value }) => <button key={key} disabled={!connected || running || testMode.current === 'timed'}
                        aria-pressed={typeof value === 'boolean' ? Boolean(output[key]) : undefined}
                        onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); test({ ...NEUTRAL, [key]: value }); }}
                        onPointerUp={() => { if (testMode.current === 'hold') stopTest(); }}
                        onPointerCancel={() => { if (testMode.current === 'hold') stopTest(); }}
                        onLostPointerCapture={() => { if (testMode.current === 'hold') stopTest(); }}
                        onBlur={() => { if (testMode.current === 'hold') stopTest(); }}
                        onKeyDown={(event) => { if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); test({ ...NEUTRAL, [key]: value }); } }}
                        onKeyUp={(event) => { if (testMode.current === 'hold' && (event.key === ' ' || event.key === 'Enter')) stopTest(); }}>
                        Hold to test {label}</button>)}
                </div>
                <div className="driving-output-options">
                    <label htmlFor="driving-steering-test">Timed steering position</label>
                    <select id="driving-steering-test" value={steeringTest} disabled={running || Boolean(testTimer.current)}
                        onChange={(event) => setSteeringTest(Number(event.target.value))}>
                        <option value={-1}>Full left</option><option value={1}>Full right</option>
                        <option value={0}>Center</option><option value={-0.2}>20% left (90° for a 900° range)</option>
                        <option value={0.2}>20% right (90° for a 900° range)</option>
                    </select>
                </div>
                <div className="driving-buttons" aria-label="Timed controller tests">
                    {TEST_CONTROLS.map((control) => <button key={control.key}
                        disabled={!connected || running || Boolean(testTimer.current)} onClick={() => timedTest(control)}>Test {control.label} in 5 seconds</button>)}
                </div>
                <p className="driving-note">Use timed tests in the simulator’s controls setup: switch windows during the 5-second countdown. Axes stay active for 10 seconds; shift buttons press once for 0.3 seconds, then release. Pedal tests use the full range. For iRacing steering calibration, test full left, full right, then center; use 20% left for its 90° step with a 900° range.</p>
                {testStatus && <p role="status">{testStatus}</p>}
                <p className="driving-note">Verify the simulator’s input meters before driving. Stop or Escape in this app cancels tests. If inputs are delayed or invalid, AI driving neutralizes controls and resumes when inputs recover. Human driving stays available during input interruptions.</p>
            </section>}
            <section className="driving-card driving-live-inputs" aria-label="AI observation inputs">
                <h2>AI observation inputs</h2>
                <p>{inputSource === 'live' ? 'Start live telemetry, choose a matching reference lap in Live Map, then select Share game screen in the Live Session recording bar. Centerline data comes from the matching circuit map.'
                    : 'Video frames pair with the most recent telemetry sample at or before their timestamp. Training uses saved reference laps and circuit maps matching the recording.'}</p>
                {inputSource === 'recorded' && <button disabled={!recordedSession || replaying || viewerBusy || initializingGpu}
                    onClick={() => setReferenceAttempt((attempt) => attempt + 1)}>Reload recorded references</button>}
                <div className="driving-input-status" data-ready={Boolean(observation)}>{observation ? 'Current frame ready' : inputs.error}</div>
                <div className="driving-aggression">
                    <div><label htmlFor="driving-aggression">Driving aggression</label><output htmlFor="driving-aggression">{aggression}</output></div>
                    <input id="driving-aggression" type="range" min="0" max="100" step="1" value={aggression} disabled={fileBusy || initializingGpu || replaying || viewerBusy}
                        aria-describedby="driving-aggression-meaning" onChange={(event) => changeAggression(Number(event.target.value))} />
                    <div className="driving-aggression-scale"><span>0 · Cautious</span><span>50 · Reference</span><span>100 · Aggressive</span></div>
                    <p id="driving-aggression-meaning">{aggression < 50
                        ? `Uses the same speed targets as Live Phrases at ${100 - 2 * aggression}% braking adjustment. 0 matches Live Phrases 100%; 50 follows the recorded reference.`
                        : aggression > 50 ? `Raises reference speed by ${aggression - 50}%. 50 follows the recorded reference; 100 targets 50% higher speed.`
                            : 'Reference uses the recorded speed targets (Live Phrases 0% braking adjustment).'}</p>
                    <button disabled={fileBusy || initializingGpu || replaying || viewerBusy} onClick={() => changeAggression(50)}>Reset to reference</button>
                </div>
                <dl className="driving-details">
                    <dt>Game / car</dt><dd>{observation ? `${observation.context.game} / ${observation.context.car}` : 'Waiting'}</dd>
                    <dt>Map</dt><dd>{observation?.context.map ?? 'Waiting'}</dd>
                    <dt>Centerline</dt><dd>{!observation ? 'Waiting' : observation.centerlineAvailable
                        ? <>{centerlineSamples} samples behind · {centerlineSamples} samples ahead</>
                        : 'Unavailable'}</dd>
                    <dt>Speed</dt><dd>{observation ? `${observation.speed.toFixed(1)} km/h` : '—'}</dd>
                    <dt>Reference speed</dt><dd>{speedTargets ? `${speedTargets.reference.toFixed(1)} km/h` : '—'}</dd>
                    <dt>Aggression target speed</dt><dd>{speedTargets ? `${speedTargets.target.toFixed(1)} km/h` : '—'}</dd>
                    <dt>Local velocity</dt><dd>{observation ? `${observation.localVelocity.map((value, axis) => `${['X', 'Y', 'Z'][axis]} ${value.toFixed(2)}`).join(' · ')} m/s` : '—'}</dd>
                    <dt>G-force</dt><dd>{observation ? `${observation.gForce.map((value, axis) => `${['X', 'Y', 'Z'][axis]} ${value.toFixed(2)}`).join(' · ')} g` : '—'}</dd>
                    <dt>Yaw rate</dt><dd>{observation ? `${observation.yawRate.toFixed(3)} rad/s` : '—'}</dd>
                    <dt>Measured throttle</dt><dd>{measuredControls ? `${(measuredControls.throttle * 100).toFixed(1)}%` : '—'}</dd>
                    <dt>Measured brake</dt><dd>{measuredControls ? `${(measuredControls.brake * 100).toFixed(1)}%` : '—'}</dd>
                    <dt>Measured steering</dt><dd>{measuredControls ? `${(measuredControls.steering * 100).toFixed(1)}%` : '—'}</dd>
                    <dt>Measured gear / RPM</dt><dd>{observation
                        ? `${observation.gearAvailable === false ? '—' : observation.gear < 0 ? 'R' : observation.gear === 0 ? 'N' : observation.gear} / ${observation.rpm}`
                        : '—'}</dd>
                    <dt>Lap position</dt><dd>{lapPosition == null ? '—' : `${(lapPosition * 100).toFixed(1)}%`}</dd>
                    <dt>Driving vision</dt><dd>{DRIVING_VISION_WIDTH} × {DRIVING_VISION_HEIGHT} layered segmentation and relative depth{observation ? '' : ' · Waiting'}</dd>
                    <dt>Vision history</dt><dd>{visionHistory}</dd>
                    <dt>Model compute</dt><dd>{initializingGpu ? 'Preparing GPU…' : 'WebGPU · visual encoder, GRU and training'}</dd>
                </dl>
                <CenterlineObservation observation={observation} config={config} />
                <p className="driving-note">The current frame includes vision and telemetry. Previous frames supply layered segmentation and relative depth only.</p>
            </section>
            {inputSource === 'live' && <section className="driving-card" aria-label="Reward signal">
                <h2>Reward signal</h2>
                <dl className="driving-rewards">
                    <div><dt>Acceleration / deceleration</dt><dd>{speedComparison === null ? '—' : state.reward?.timing ?? 0}</dd>
                        <p>The penalty grows with the size of the speed gap and the time spent away from the target. Reaching the target sooner reduces the cost.</p>
                        {speedComparison && <p>Last scored at aggression {speedComparison.aggression}. Signed speed {speedComparison.measured.toFixed(1)} km/h, reference {speedComparison.reference.toFixed(1)} km/h, target {speedComparison.target.toFixed(1)} km/h. Scored speed gap {speedComparison.speedGapTime.toFixed(2)} (km/h)·s. Measured acceleration {speedComparison.measuredAcceleration.toFixed(2)} m/s².</p>}
                    </div>
                    <div><dt>Normalized position progress</dt><dd>{speedComparison === null ? '—' : state.reward?.progress ?? 0}</dd></div>
                    <div><dt>Steering-change penalty</dt><dd>{state.reward?.steeringChange ?? 0}</dd>
                        <p>Turning the wheel in one direction costs zero, even through center. A penalty applies when you reverse direction or resume turning after a pause.</p>
                    </div>
                    <div><dt>Throttle-change penalty</dt><dd>{state.reward?.throttleChange ?? 0}</dd>
                        <p>Continuously pressing or releasing the throttle costs zero. A penalty applies when you reverse direction or resume moving the pedal after a pause.</p>
                    </div>
                    <div><dt>Brake-change penalty</dt><dd>{state.reward?.brakeChange ?? 0}</dd>
                        <p>Faster changes in brake position cost more.</p>
                    </div>
                    <div><dt>On-track reward</dt><dd>{state.reward?.onTrack ?? 0}</dd>
                        <p>Earns 1 point per second while moving forward on a confirmed track surface.</p>
                    </div>
                    <div><dt>Off-track penalty</dt><dd>{state.reward?.offTrack ?? 0}</dd>
                        <p aria-label="Off-track detection">{!state.reward ? 'Waiting for a scored transition.'
                            : state.reward.offTrackDetected === null ? 'Off-track detection unavailable: missing telemetry or matching track boundaries.'
                            : state.reward.offTrackDetected ? 'Off track' : 'On track'}</p>
                    </div>
                    <div><dt>Impact penalty</dt><dd>{state.reward?.impact ?? 0}</dd>
                        <p aria-label="Impact estimate">{!state.reward ? 'Waiting for two fresh motion samples.'
                            : !state.reward.impactEstimate.available ? 'Impact estimate unavailable: no reliable 20–500 ms telemetry interval.'
                            : `${state.reward.impactEstimate.detected ? 'Possible impact' : 'No impact detected'} · Confidence ${(state.reward.impactEstimate.confidence * 100).toFixed(0)}% · Estimated severity ${(state.reward.impactEstimate.severity * 100).toFixed(0)}/100 · Excess Δv ${state.reward.impactEstimate.deltaV.toFixed(2)} m/s`}</p>
                    </div>
                    <div><dt>Forward/backward blocking penalty</dt>
                        <dd aria-label={state.reward ? undefined : 'Waiting for a scored transition'}>{state.reward?.blockedMotion.vertical ?? '—'}</dd>
                        <p>Blocking can start while speed stays below 5 km/h and throttle stays above 5% if a speed reading in the last
                            500 ms rounds to 0.0 km/h. The penalty clears after 500 ms of continuous movement in the measured gear’s
                            direction. Shifting between forward and reverse gives the car 500 ms of grace.</p>
                    </div>
                    <div><dt>Horizontal blocking penalty</dt><dd>{state.reward?.blockedMotion.horizontal ?? 0}</dd>
                        <p>Penalizes repeated rebounds in averaged velocity along the car’s side-to-side axis.</p>
                    </div>
                </dl>
            </section>}
            {inputSource === 'live' && <ObservationInputDelays enabled={profilingEnabled} onEnabledChange={changeProfiling}
                snapshot={inputDelays} telemetryMaxAgeMs={config.runtime.telemetryMaxAgeMs}
                visionMaxAgeMs={config.runtime.visionMaxAgeMs} />}
        </div>
    </section>;
}
