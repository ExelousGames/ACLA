import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronDownIcon } from '@radix-ui/react-icons';
import { isDesktopGame } from 'contexts/DesktopGameContext';
import { useOptionalOperationComponentRefDirectory } from 'contexts/OperationComponentRefContext';
import { getVisualizationComponentName } from 'views/session-shared/visualization/visualization-component-names';
import { liveTelemetryStore } from 'views/live-session/live-telemetry-store';
import type { LiveTrajectoryMapHandle } from 'views/live-session/LiveTrajectoryMap';
import type { TrackVisionHandle } from 'views/live-session/track-vision/LiveTrackVision';
import { LiveDrivingVisionReader } from './live-driving-vision';
import { DRIVING_VISION_HEIGHT, DRIVING_VISION_WIDTH } from './driving-vision-frame';
import { NEUTRAL, ObservationResult, readDrivingObservation, readDrivingTelemetry,
    encodeDrivingAction, type DrivingObservationMetadata } from './driving-observation';
import { DrivingPolicy, DrivingTrainingDocument, emptyTrainingDocument, RECORDED_PLAN_RETRAINING_REQUIRED } from './driving-policy';
import { cloneConfig, DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES,
    MIN_REVERSE_EXPLORATION_DURATION_SECONDS, MAX_REVERSE_EXPLORATION_DURATION_SECONDS,
    MAX_INFERENCE_PLAN_TOLERANCE, MAX_RECORDED_EPOCH_COUNT, MAX_RECORDED_BATCH_SIZE,
    RECORDED_SAMPLING_CATEGORIES, RECORDED_SAMPLING_GROUPS, recordedReplayIntervalMs, validRecordedBatchSize,
    validRecordedEpochCount, validRecordedSamplingWeights,
    validRecordedRankWeights, type DrivingModelConfig, type RecordedSamplingCategory } from './driving-model-config';
import { discardBrowserModels, drivingModelFiles, loadDrivingModel, saveDrivingModel, trackDrivingModelSave } from './driving-model-storage';
import { DrivingTrainingLoop, initialTrainingState } from './driving-training-loop';
import { DrivingControlOutput } from './driving-control-output';
import type { ControlSource } from './driving-control';
import { DrivingImpactMonitor } from './driving-impact-monitor';
import { DRIVING_REWARD } from './driving-reward-settings';
import type { AccControlPreset, ControllerAction, VirtualController } from './virtual-controller';
import CenterlineObservation from './CenterlineObservation';
import { DrivingPlanScorePanel, PlanScoringGuide } from './DrivingPlanScorePanel';
import ManualDrivingControls, { ManualDrivingControlsHandle } from './ManualDrivingControls';
import ObservationInputDelays, { type ObservationDelaySnapshot, type ObservationInputTiming } from './ObservationInputDelays';
import AcSessionTraining from './AcSessionTraining';
import type { TrainingAnnotation } from './RecordedTrainingRanges';
import RecordedFrameViewer, { RecordedDrivingFrame, RecordedFrameViewerHandle, type RecordedExtractionPosition } from './RecordedFrameViewer';
import RecordedClipEvaluationPanel from './RecordedClipEvaluationPanel';
import RecordedLabelBalancePanel from './RecordedLabelBalancePanel';
import RecordedTrainingProgress, { useRecordedTrainingProgress, type RecordedRunMode } from './RecordedTrainingProgress';
import { eligibleRecordedSamples, recordedLabelBalance, type RecordedLabelBalance } from './recorded-driving-balance';
import { recordedClipLabelText } from './recorded-clip-labels';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import { loadRecordedTrainingSeed, MAX_RECORDED_TRAINING_SEED, recordedTrainingRandom, RECORDED_TRAINING_SEED_KEY,
    validRecordedTrainingSeed } from './driving-recorded-random';
import { restoreRecordedVisionFrame } from './driving-recorded-input-archive';
import type { DrivingHistoryCapture } from './driving-memory';
import { loadPreparedRecordedSamples, preparedRecordedLabelsMatch, readPreparedRecordedInput, recordedPreparationKey,
    type PreparedRecordedFrame, type PreparedRecordedSample, type PreparedRecordedSamples } from './driving-prepared-samples';
import { forEachPreparedRecordedClip, MAX_EXTRACTION_WORKERS, prepareRecordedClips, inspectPreparedRecordedClips,
    type PreparedRecordedClipsSummary } from './driving-prepared-clips';
import { replayPreparedClip } from './driving-replay-prepared-clips';
import { RecordedDrivingEvaluation, recordedEvaluationSummary, recordedTrajectoryVelocity } from './driving-recorded-evaluation';
import { beginDrivingValidation, type SavedRecordedEvaluation } from './driving-validation-file';
import { prepareRecordedTraining, RecordedPlanTraining,
    type PreparedRecordedManeuver, type RecordedTrainingMethod } from './driving-recorded-training';
import { previousRecordedDrivingRow, readRecordedDrivingObservation,
    type RecordedObservationMetadataResult, type RecordedObservationResult } from './recorded-driving-session';
import { loadRecordedDrivingMaps, type RecordedDrivingMaps, recordedTrackKey } from './recorded-driving-maps';
import { interpolateRecordedTrainingTargets, isConsecutiveRecordedObservation, recordedSampleWindows, trainRecordedEpochs,
    type RecordedEpochProgress } from './recorded-driving-replay';
import './AiDrivingTraining.css';

const TRAINING_PANELS = {
    human: { title: 'Human control', description: 'Map your wheel, pedals or gamepad and take over from the AI.' },
    ai: { title: 'AI control', description: 'Run a trained model or explore with the AI driver.' },
    live: { title: 'Live Session', description: 'Monitor live telemetry, camera inputs, rewards and processing delays.' },
    ac: { title: 'AC training', description: 'Repeat timed exploration and training in solo practice, or record a single drive.' },
    recorded: { title: 'Recorded session', description: 'Review annotations, train from recorded clips and compare full plans against held-out driving.' },
};
type TrainingPanel = keyof typeof TRAINING_PANELS;
function panelSource(panels: TrainingPanel[]) {
    if (panels.includes('recorded')) return 'recorded';
    return panels.length ? 'live' : null;
}

const VJOY_DEVICE_KEY = 'acla.self-driving.vjoy-device';
const vJoyDevices = Array.from({ length: 16 }, (_, index) => index + 1);
function loadVJoyDevice() {
    try {
        const saved = Number(localStorage.getItem(VJOY_DEVICE_KEY));
        if (vJoyDevices.includes(saved)) return saved;
    } catch { /* App preferences may be unavailable. */ }
    return 1;
}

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

function explorationSettings(learning: DrivingModelConfig['learning']) {
    const { pedalExplorationSigma, throttleExplorationSpeedLimitKmh, steeringExplorationSigma, shiftTemperature,
        gearExplorationUpdateHz, reverseExplorationEnabled, reverseExplorationDurationSeconds, reverseSteeringExploration } = learning;
    return { pedalExplorationSigma, throttleExplorationSpeedLimitKmh, steeringExplorationSigma, shiftTemperature,
        gearExplorationUpdateHz, reverseExplorationEnabled, reverseExplorationDurationSeconds, reverseSteeringExploration };
}

function DrivingNumberInput({ label, value, min, max, descriptionId, disabled, onChange }: {
    label: string; value: number; min: number; max: number; descriptionId: string; disabled?: boolean; onChange: (value: number) => void;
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
        <input type="number" min={min} max={max} step="any" disabled={disabled} value={draft ?? value} aria-describedby={descriptionId}
            onChange={(event) => setDraft(event.target.value)} onBlur={commit}
            onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }} />
    </label>;
}

function RandomExplorationSettings({ exploration, disabled, changeExploration }: {
    exploration: ReturnType<typeof explorationSettings>;
    disabled: boolean;
    changeExploration: (next: ReturnType<typeof explorationSettings>) => void;
}) {
    return <details className="driving-exploration">
        <summary>Random exploration settings</summary>
        <fieldset className="driving-settings" aria-label="Random exploration" disabled={disabled}>
            <p className="driving-note">QR-SAC learns how much to vary the pedal and steering from each car’s observations.
                These two sliders scale the variation during recorded QR-SAC training and when exploring with a trained model.</p>
            {EXPLORATION_CONTROLS.map(({ key, label, control }) => <div className="driving-aggression" key={key}>
                <div><label htmlFor={`driving-${control}-exploration`}>{label} exploration</label>
                    <output htmlFor={`driving-${control}-exploration`}>{Number(exploration[key].toPrecision(3))}</output></div>
                <input id={`driving-${control}-exploration`} type="range" min={Math.min(0.001, exploration[key])}
                    max={Math.max(1, exploration[key])} step="0.001" value={exploration[key]}
                    aria-describedby={`driving-${control}-exploration-meaning`}
                    onChange={(event) => changeExploration({ ...exploration, [key]: Number(event.target.value) })} />
                <p id={`driving-${control}-exploration-meaning`}>Higher values allow larger changes around the model’s {control} choice. The default is {DEFAULT_DRIVING_CONFIG.learning[key]}.</p>
            </div>)}
            <div className="driving-aggression">
                <div><label htmlFor="driving-shift-temperature">Direction exploration</label>
                    <output htmlFor="driving-shift-temperature">{Number(exploration.shiftTemperature.toPrecision(3))}</output></div>
                <input id="driving-shift-temperature" type="range" min="0.001" max="1" step="0.001" value={exploration.shiftTemperature}
                    aria-describedby="driving-shift-temperature-meaning"
                    onChange={(event) => changeExploration({ ...exploration, shiftTemperature: Number(event.target.value) })} />
                <p id="driving-shift-temperature-meaning">Higher values give forward and reverse more similar chances. Lower values favor the model’s preferred direction. The default is {DEFAULT_DRIVING_CONFIG.learning.shiftTemperature}.</p>
            </div>
            <div className="driving-settings-fields">
                <DrivingNumberInput label="Direction exploration duration (s)"
                    value={Number((1 / exploration.gearExplorationUpdateHz).toPrecision(6))} min={0.1} max={10}
                    descriptionId="driving-random-duration-meaning"
                    onChange={(value) => changeExploration({ ...exploration, gearExplorationUpdateHz: 1 / value })} />
            </div>
            <p id="driving-random-duration-meaning">Each new plan starts a fresh interval. The model samples one direction per interval.</p>
            <fieldset className="driving-exploration-mode" disabled={!exploration.reverseExplorationEnabled}
                aria-labelledby="driving-reverse-exploration">
                <legend><button id="driving-reverse-exploration" type="button" aria-pressed={exploration.reverseExplorationEnabled}
                    onClick={() => changeExploration({ ...exploration, reverseExplorationEnabled: !exploration.reverseExplorationEnabled })}>
                    Reverse exploration <span aria-hidden="true">· {exploration.reverseExplorationEnabled ? 'On' : 'Off'}</span>
                </button></legend>
                <p id="driving-reverse-exploration-meaning">When stuck in forward gear, interrupt the plan and reverse for the selected duration. This requires a stop in the last 500 ms, speed below 5 km/h, throttle above 5% and brake at or below 5%.</p>
                <div className="driving-settings-fields">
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
                <p id="driving-throttle-exploration-speed-limit-meaning">At or above this speed, exploration adds no extra throttle.</p>
            </div>
            <button onClick={() => changeExploration(explorationSettings(DEFAULT_DRIVING_CONFIG.learning))}>Reset exploration</button>
            <p className="driving-note">Settings save with this model. Direction exploration also sets the forward and reverse probabilities used in QR-SAC and IQL training.</p>
        </fieldset>
    </details>;
}

const RECORDED_METHODS: Record<RecordedTrainingMethod, { label: string; name: string; description: string }> = {
    'direct-imitation': {
        label: 'Imitation learning', name: 'imitation learning',
        description: 'Imitation learning copies the full recorded plan. Use rank weights to choose which demonstrations to imitate.',
    },
    'qr-sac': {
        label: 'QR-SAC', name: 'QR-SAC',
        description: 'QR-SAC uses separate pairs of critics to estimate driving outcomes for the full plan and each step using the controls up to that step.',
    },
    iql: {
        label: 'Combined plan and per-step IQL', name: 'IQL',
        description: 'Implicit Q-learning (IQL) uses recorded actions and rewards to train the critics. The actor learns from the critics’ scores for its own full plan and each step.',
    },
};
const RECORDED_TRAINING_FIELDS = [
    { key: 'recordedBatchSize', label: 'Recorded batch size', button: 'Save batch size', max: MAX_RECORDED_BATCH_SIZE, valid: validRecordedBatchSize },
    { key: 'recordedGpuBatchSize', label: 'GPU batch size', button: 'Save GPU batch size', max: MAX_RECORDED_BATCH_SIZE, valid: validRecordedBatchSize },
    { key: 'recordedEpochCount', label: 'Recorded epochs', button: 'Save epochs', max: MAX_RECORDED_EPOCH_COUNT, valid: validRecordedEpochCount },
] as const;
const EXTRACTION_WORKERS_KEY = 'acla-ai-driving-extraction-workers';
const extractionWorkerOptions = Array.from({ length: MAX_EXTRACTION_WORKERS }, (_, index) => index + 1);
function loadExtractionWorkers() {
    try {
        const saved = Number(localStorage.getItem(EXTRACTION_WORKERS_KEY));
        if (extractionWorkerOptions.includes(saved)) return saved;
    } catch { /* App preferences may be unavailable. */ }
    return 2;
}

type RecordedTrainingField = typeof RECORDED_TRAINING_FIELDS[number];
type RecordedTrainingDrafts = Partial<Record<RecordedTrainingField['key'], number | ''>>;
type RecordedManeuverSummary = { samples: number; fullPlans: number; skipped: number };
type CollectedRecordedFrameBase = Pick<PreparedRecordedFrame,
    'recordingId' | 'clipId' | 'telemetryIndex' | 'videoSeconds' | 'sampleSeconds' | 'clipStartSeconds' | 'clipEndSeconds'> & {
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
const errorMessage = (error: unknown) => error instanceof Error ? error.message : 'Self-driving training failed.';
const progressCount = (count: number, unit: string) => `${count.toLocaleString()} ${unit}${count === 1 ? '' : 's'}`;
const batchProgressText = (completed: number, total: number) => `${completed.toLocaleString()} / ${total.toLocaleString()} batches completed`;
const extractionPositionText = ({ completedRecordings, recordingCount, processedFrames, workerCount }: RecordedExtractionPosition) =>
    `${progressCount(workerCount, 'worker')} · ${completedRecordings} / ${progressCount(recordingCount, 'recording')} complete · ${progressCount(processedFrames, 'frame')} extracted`;
const recordedCheckpointStatus = 'Recorded plan training complete. Checkpoint saved.';
const noHeldOutPlans = 'No separate held-out samples fit. Select more footage and prepare samples again to evaluate clips.';
const preparingRecordedPlansStatus = 'Aligning and ranking training plans by category…';
const checkingRecordedLabelsStatus = 'Checking label balance…';
type RecordingMaps = { sessionId: string; data?: RecordedDrivingMaps; error?: string };
const resolveRecordingMaps = async (session: RecordedDrivingFrame['session']): Promise<RecordingMaps> => {
    try { return { sessionId: session.id, data: await loadRecordedDrivingMaps(session) }; }
    catch (reason) { return { sessionId: session.id, error: `Could not load recorded circuit maps. ${errorMessage(reason)}` }; }
};

export default function AiDrivingTraining({ onOpenLiveSession }: { onOpenLiveSession: () => void }) {
    const directory = useOptionalOperationComponentRefDirectory();
    const directoryRef = useRef(directory);
    directoryRef.current = directory;
    const policy = useRef<DrivingPolicy | null>(null);
    // An empty file can be used to collect recordings before the first training run.
    // Keep temporary weights out of the model and its save queue.
    const temporaryDriver = useRef<DrivingPolicy | null>(null);
    const configuration = useRef(cloneConfig());
    const [exploration, setExploration] = useState(() => explorationSettings(configuration.current.learning));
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
    const [deviceId, setDeviceId] = useState(loadVJoyDevice);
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
    const [aggression, setAggression] = useState(configuration.current.aggression);
    const aggressionRef = useRef(aggression);
    const [samplingWeights, setSamplingWeights] = useState<Record<RecordedSamplingCategory, number | ''>>(
        () => ({ ...configuration.current.recordedSamplingWeights }));
    const [rankWeights, setRankWeights] = useState<(number | '')[]>(() => configuration.current.recordedRankWeights);
    const [recordedTrainingDrafts, setRecordedTrainingDrafts] = useState<RecordedTrainingDrafts>({});
    const [trainingMethod, setTrainingMethod] = useState<RecordedTrainingMethod>('qr-sac');
    const usesRewards = trainingMethod !== 'direct-imitation';
    const method = RECORDED_METHODS[trainingMethod];
    const trainingStatus = `Training recorded plans with ${method.name}`;
    const epochProgressText = ({ epoch, totalEpochs, completedBatches, totalBatches }: RecordedEpochProgress) =>
        `${trainingStatus} · Epoch ${epoch.toLocaleString()} of ${totalEpochs.toLocaleString()} · ${batchProgressText(completedBatches, totalBatches)}`;
    const [recordedSeed, setRecordedSeed] = useState(loadRecordedTrainingSeed);
    const [recordedSeedDraft, setRecordedSeedDraft] = useState<number | ''>();
    const [testAction, setTestAction] = useState<ControllerAction>(NEUTRAL);
    const [panels, setPanels] = useState<TrainingPanel[]>(['recorded']);
    const inputSource = panelSource(panels);
    const inputSourceRef = useRef(inputSource);
    const [acRecording, setAcRecording] = useState(false);
    const [acCycle, setAcCycle] = useState(0);
    const acBusy = acRecording || acCycle > 0;
    const acRun = useRef<AbortController | null>(null);
    const acPlanReady = useRef<(() => void) | null>(null);
    const [liveVision] = useState(() => new LiveDrivingVisionReader());
    const recordedViewer = useRef<RecordedFrameViewerHandle>(null);
    const [trainingPickerContainer, setTrainingPickerContainer] = useState<HTMLDivElement | null>(null);
    const recordedFrame = useRef<RecordedDrivingFrame | null>(null);
    const recordedMaps = useRef<RecordingMaps | null>(null);
    const [recordedSession, setRecordedSession] = useState<RecordedDrivingFrame['session'] | null>(null);
    const [mapAttempt, setMapAttempt] = useState(0);
    const [viewerBusy, setViewerBusy] = useState(false);
    const [replayReady, setReplayReady] = useState(false);
    const [replaying, setReplaying] = useState(false);
    const stages = useRecordedTrainingProgress();
    const resetProgress = stages.reset;
    const [replayStatus, setReplayStatus] = useState('');
    const [workingFolder, setWorkingFolder] = useState<string | null>(null);
    const [extractionWorkers, setExtractionWorkers] = useState(loadExtractionWorkers);
    const [preparedSelection, setPreparedSelection] = useState<{ folder: string; summary: PreparedRecordedClipsSummary | null } | null>(null);
    const [labelBalance, setLabelBalance] = useState<RecordedLabelBalance | null>(null);
    const replayAbort = useRef<AbortController | null>(null);
    useEffect(() => {
        resetProgress();
        setReplayStatus('');
        setPreparedSelection(null);
        setLabelBalance(null);
        if (!workingFolder || !window.preparedDrivingSamples) return;
        let current = true;
        void inspectPreparedRecordedClips(workingFolder).then(({ available, summary }) => {
            if (!current || !available || replayAbort.current) return;
            setPreparedSelection({ summary, folder: workingFolder });
        }).catch(() => undefined);
        return () => { current = false; };
    }, [workingFolder, resetProgress]);
    const [trainingClipCount, setTrainingClipCount] = useState<number | null>(null);
    const [recordedManeuvers, setRecordedManeuvers] = useState<RecordedManeuverSummary | null>(null);
    const [recordedEvaluation, setRecordedEvaluation] = useState<SavedRecordedEvaluation | null>(null);
    const clearReplaySelectionResults = useCallback(() => {
        resetProgress();
        setReplayStatus('');
        setTrainingClipCount(null);
        setLabelBalance(null);
        setRecordedManeuvers(null);
        setRecordedEvaluation(null);
    }, [resetProgress]);
    const recordedRun = useRef<Promise<boolean | void> | null>(null);
    const cancelRuns = useCallback(() => {
        startGeneration.current++;
        acRun.current?.abort();
        acPlanReady.current?.();
        replayAbort.current?.abort();
    }, []);
    const running = state.mode !== 'idle';
    const aiActive = state.mode === 'evaluation' || state.mode === 'exploration';
    const modelLocked = fileBusy || initializingGpu || replaying || viewerBusy || acCycle > 0;
    const liveSettingsDisabled = !filePath || !documentReady.current || modelLocked || running;

    const save = (checkpoint?: Promise<DrivingTrainingDocument>): Promise<boolean> => {
        const destination = modelPath.current;
        if (!documentReady.current || !destination) return Promise.resolve(true);
        const current = policy.current;
        const generation = ++saveGeneration.current;
        const previous = saveTask.current;
        if (mounted.current) { setSaved(false); setSaving(true); }
        const task = (async () => {
            try {
                await previous;
                if (policy.current !== current || generation !== saveGeneration.current) return true;
                const document = checkpoint ? await checkpoint
                    : current ? await current.checkpointAsync() : emptyTrainingDocument(configuration.current, trainingMethod);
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
    function readRecorded(frame: RecordedDrivingFrame | null, maps?: RecordingMaps | null): RecordedObservationResult;
    function readRecorded(frame: RecordedDrivingFrame | null, maps: RecordingMaps | null, requireVision: false): RecordedObservationMetadataResult;
    function readRecorded(frame: RecordedDrivingFrame | null, maps = recordedMaps.current,
        requireVision = true): RecordedObservationResult | RecordedObservationMetadataResult {
        if (!frame) return { error: 'Waiting for a frame from replay or the annotation editor.' };
        if (!maps || maps.sessionId !== frame.session.id || !maps.data) {
            return { error: maps?.sessionId === frame.session.id && maps.error
                ? maps.error : 'Loading circuit maps for this recording…' };
        }
        const row = frame.telemetry;
        const track = row?.sample.Static_track;
        const map = track ? maps.data.get(recordedTrackKey(frame.session.game, track)) ?? null : null;
        if (!requireVision) return readRecordedDrivingObservation(frame.session, row, undefined, map,
            aggressionRef.current, configuration.current, { requireVision: false });
        return readRecordedDrivingObservation(frame.session, row, frame.vision, map,
            aggressionRef.current, configuration.current);
    }
    const readLive = (): ObservationResult => {
        const source = directoryRef.current?.findComponentRef<TrackVisionHandle>(getVisualizationComponentName('track-vision'))?.current ?? null;
        const map = directoryRef.current?.findComponentRef<LiveTrajectoryMapHandle>(getVisualizationComponentName('live-trajectory-map'))?.current;
        const started = profilingEnabledRef.current ? performance.now() : undefined;
        const frame = liveVision.read(source);
        const live = liveTelemetryStore.getSnapshot();
        const checkedAt = Date.now();
        const circuitMap = map?.getCircuitMap?.() ?? null;
        const aggression = aggressionRef.current, config = configuration.current;
        const historicalObservations = frame?.vision && frame.telemetry
            ? liveVision.readHistory(circuitMap, aggression, config) : [];
        const result = readDrivingObservation(live, frame, circuitMap, aggression, checkedAt, config);
        if (acRun.current && result.observation && result.observation.context.game !== 'ac') {
            return { error: 'Automatic training requires live Assetto Corsa inputs.' };
        }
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
        const result = inputSourceRef.current === 'live' ? readLive() : readRecorded(recordedFrame.current);
        sampledInputs.current = result;
        return result;
    };
    const refreshInputs = () => {
        if (!inputSourceRef.current) return;
        const mode = loop.current?.state.mode;
        // Keep Track Vision supplying fresh depth and history while an AC drive trains offline.
        const consuming = (replayAbort.current && inputSourceRef.current === 'recorded') || mode === 'evaluation' || mode === 'exploration';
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
        // Seeking temporarily has no decoded frame; keep the session's maps.
        if (frame) setRecordedSession(frame.session);
    }, []);
    useEffect(() => {
        if (!recordedSession || inputSource !== 'recorded') return;
        let cancelled = false;
        recordedMaps.current = { sessionId: recordedSession.id };
        void resolveRecordingMaps(recordedSession).then((maps) => {
            if (!cancelled) recordedMaps.current = maps;
        });
        return () => { cancelled = true; };
    }, [recordedSession, inputSource, mapAttempt]);
    const changeAggression = (value: number) => {
        configuration.current.aggression = value;
        setLabelBalance(null);
        if (temporaryDriver.current) temporaryDriver.current.configuration.aggression = value;
        aggressionRef.current = value;
        setAggression(value);
        refreshInputs();
        save();
    };
    const changeExploration = (next: typeof exploration) => {
        if (liveSettingsDisabled) return;
        Object.assign(configuration.current.learning, next);
        setExploration(next);
        void save();
    };
    const changePlanSetting = (key: 'inferencePlanSwapIntervalSeconds' | 'inferencePlanTolerance', value: number) => {
        if (liveSettingsDisabled) return;
        configuration.current.runtime[key] = value;
        void save();
    };
    const saveSamplingWeights = async () => {
        if (!validRecordedSamplingWeights(samplingWeights) || !validRecordedRankWeights(rankWeights)) return;
        const config = configuration.current;
        const previous = config.recordedSamplingWeights;
        const previousRanks = config.recordedRankWeights;
        const next = { ...samplingWeights };
        config.recordedSamplingWeights = next;
        config.recordedRankWeights = rankWeights;
        setError('');
        if (!await save() && config.recordedSamplingWeights === next) {
            config.recordedSamplingWeights = previous;
            config.recordedRankWeights = previousRanks;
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

    const activateDocument = (document: DrivingTrainingDocument, keepDrafts: { weights?: boolean; training?: boolean; method?: boolean } = {},
        random?: () => number) => {
        const restored = document.model ? DrivingPolicy.restore(document, random) : null;
        saveGeneration.current++;
        policy.current?.dispose();
        policy.current = restored;
        documentReady.current = true;
        configuration.current = restored?.configuration ?? cloneConfig(document.configuration);
        if (!keepDrafts.weights) {
            setSamplingWeights({ ...configuration.current.recordedSamplingWeights });
            setRankWeights(configuration.current.recordedRankWeights);
        }
        if (!keepDrafts.training) setRecordedTrainingDrafts({});
        if (!keepDrafts.method) setTrainingMethod(document.algorithm === 'soft-actor-critic' ? 'qr-sac' : document.algorithm);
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
                const sample = readDrivingTelemetry(snapshot);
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
                    catch (reason) {
                        if (mounted.current) {
                            setConnected(false);
                            if (acRun.current) {
                                acRun.current.abort();
                                setError(errorMessage(reason));
                            }
                        }
                        throw reason;
                    }
                },
            };
            controlOutput.current = new DrivingControlOutput(controller.current);
            loop.current = new DrivingTrainingLoop(controlOutput.current, read, (next) => {
                if (next.mode === 'idle') {
                    temporaryDriver.current?.dispose();
                    temporaryDriver.current = null;
                }
                if (!mounted.current) return;
                if (acRun.current && next.source === 'manual' && !acRun.current.signal.aborted) {
                    acRun.current.abort();
                    setError('Human takeover stopped automatic training.');
                }
                if (next.source !== 'ai' || loop.current?.drivingAC) acPlanReady.current?.();
                setState(next);
                setModelSteps(policy.current?.steps ?? null);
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
            cancelRuns();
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
            cancelRuns();
            unsubscribeImpact();
            liveVision.reset();
            mounted.current = false;
            // This ref is a cancellation counter, not a DOM node.
            // eslint-disable-next-line react-hooks/exhaustive-deps
            connectingGeneration.current++;
            releaseTest();
            clearInterval(timer);
            window.removeEventListener('keydown', onKey);
            window.removeEventListener('blur', onBlur);
            window.removeEventListener('beforeunload', onUnload);
            const liveLoop = inputSourceRef.current === 'live' ? loop.current : null;
            void liveLoop?.stop();
            void api?.disconnect().catch(() => undefined);
            const current = policy.current;
            void (recordedRun.current ?? saveTask.current ?? Promise.resolve()).finally(() => current?.dispose());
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
            if (mounted.current && generation === connectingGeneration.current) {
                setConnected(true);
                try { localStorage.setItem(VJOY_DEVICE_KEY, String(deviceId)); }
                catch { /* Keep the wheel connected if preferences cannot be saved. */ }
            }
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
        cancelRuns();
        setConnected(false); setDisconnecting(true);
        stopTest();
        try {
            await loop.current?.stop();
            await controller.current?.disconnect();
        } finally { if (mounted.current) setDisconnecting(false); }
    };
    const startLive = async (mode: false | 'random' = false) => {
        let temporary: DrivingPolicy | undefined;
        setError('');
        try {
            if (inputSourceRef.current !== 'live' || !connected || testTimer.current || initializingGpu || fileBusy || !modelPath.current) return;
            const generation = ++startGeneration.current;
            setInitializingGpu(true);
            if (await saveTask.current === false) throw new Error('Save the model successfully before starting again.');
            if (!mounted.current || generation !== startGeneration.current) return;
            // Refresh the saved configuration and any trained weights before each run.
            documentReady.current = false;
            const document = await loadDrivingModel(modelPath.current);
            if (!mounted.current || generation !== startGeneration.current) return;
            activateDocument(document, keepRecordedDrafts);
            let current = policy.current;
            if (!current && mode === 'random') {
                const { observation, error } = read();
                if (!observation) throw new Error(error);
                temporary = new DrivingPolicy(observation.context, observation.features.length, Math.random, configuration.current);
                current = temporary;
            }
            if (!current) throw new Error('Train a model on recorded clips before running it.');
            if (current.requiresRecordedPlanRetraining) throw new Error(RECORDED_PLAN_RETRAINING_REQUIRED);
            if (!current.configuration.segmentationLabels.length) {
                const input = read();
                if (!input.observation) throw new Error(input.error);
                current.bindSegmentationLabels(input.observation.vision.classNames);
            }
            setSaved(true);
            if (mode === 'random') await loop.current?.start(current, mode);
            else await loop.current?.start(current);
            if (temporary && loop.current?.state.mode === 'exploration') {
                temporaryDriver.current = temporary;
                temporary = undefined;
            }
            return true;
        } catch (reason) { if (mounted.current) setError(errorMessage(reason)); }
        finally {
            temporary?.dispose();
            if (mounted.current) setInitializingGpu(false);
        }
    };
    const collectRecordedPlans = async (folder: string, config: DrivingModelConfig, partition: RecordedEpochPartition,
        mapsByTrackSet: Map<string, RecordedDrivingMaps>, active: () => boolean,
        onProgress: (completed: number, total: number) => void) => {
        const recorded: PreparedRecordedFrame[] = [];
        const summary = await forEachPreparedRecordedClip(folder, async (clip, archived, partitionAt) => {
            let maps: RecordingMaps | undefined;
            setReplayStatus(`${partition === 'train' ? 'Preparing training samples' : 'Building held-out evaluation plans'} · ${clip.recordingName}`);
            await replayPreparedClip(clip, archived, partitionAt, partition, async ({ vision, ...frame }) => {
                const { session, telemetry, videoSeconds, videoSampleTime, sampleSeconds, clipStartSeconds, clipEndSeconds } = frame;
                if (!maps) {
                    const tracks = Array.from(new Set(session.rows.map(({ sample }) => recordedTrackKey(session.game, sample.Static_track || '')))).sort();
                    const key = JSON.stringify([session.game, tracks]);
                    const data = mapsByTrackSet.get(key);
                    maps = data ? { sessionId: session.id, data } : await resolveRecordingMaps(session);
                    if (maps.data) mapsByTrackSet.set(key, maps.data);
                }
                if (!active()) return;
                const { recordingId, recordingName, sourceId, telemetrySourceId, clipId, clipLabel } = clip;
                const decoded = vision && await restoreRecordedVisionFrame(vision);
                if (!active()) return;
                const pair = { ...frame, vision: decoded };
                const historyOnly = frame.replayRole === 'history';
                const visual = readRecorded(pair, maps);
                if (!historyOnly && inputSourceRef.current === 'recorded') { sampledInputs.current = visual; setInputs(visual); }
                const metadata = !historyOnly && !visual.observation ? readRecorded(pair, maps, false) : undefined;
                let observation = metadata?.observation;
                let history: PreparedRecordedFrame['history'];
                if (historyOnly && visual.observation) {
                    const { capturedAt, measuredAt, session, centerlineKey, context, features } = visual.observation;
                    history = { capturedAt, measuredAt, session, centerlineKey, context, features };
                } else if (visual.observation) {
                    const { vision: _, ...fields } = visual.observation;
                    observation = fields;
                }
                const error = observation ? undefined : metadata?.error ?? visual.error;
                const visionError = frame.visionError ?? visual.error;
                const trajectoryLocalVelocity = partition === 'validation' && observation && telemetry
                    ? recordedTrajectoryVelocity(session.game, previousRecordedDrivingRow(session, telemetry), telemetry,
                        config.runtime.maxTransitionSeconds) ?? undefined : undefined;
                recorded.push({ recordingId, recordingName, sourceId, telemetrySourceId, clipId, clipLabel,
                    clipLabels: clip.clipLabels,
                    videoSeconds, videoSampleTime, sampleSeconds, clipStartSeconds, clipEndSeconds,
                    telemetryIndex: telemetry?.index, startsRange: Boolean(frame.startsRange), historyOnly, observation,
                    trajectoryLocalVelocity, history, vision: visual.observation ? vision : undefined, error, visionError });
            }, active);
        }, active, onProgress);
        if (!summary || !active()) return null;
        const { labels, clipLabels } = summary;
        if (!preparedRecordedLabelsMatch(labels, config.segmentationLabels)) {
            throw new Error('Prepared segmentation labels or their order differ from this model.');
        }
        const { frames, captures, timeline, lastError } = buildVisualReplay(recorded, config, partition === 'train');
        const samples: PreparedRecordedSample[] = recordedSampleWindows(timeline, config).map(({ index, historyStart, startSeconds, endSeconds, targets }) => ({
            partition, input: { frame: timeline[index].sampleIndex,
                history: captures.slice(historyStart, historyStart + DRIVING_HISTORY_FRAMES).map(({ sampleIndex }) => sampleIndex) },
            startSeconds, endSeconds, targets: targets.map(({ step, index }) => ({ step, frame: timeline[index].sampleIndex })),
        }));
        if (!samples.length && (partition === 'train' || lastError)) {
            throw new Error(lastError || 'The training clips need consecutive aligned controls and observation history to build a plan.');
        }
        const prepared: PreparedRecordedSamples = { frames, labels, clipLabels, partitions: frames.map(() => partition), samples };
        const consecutive = partition === 'train' ? consecutiveRecordedFrames(timeline) : undefined;
        setPreparedSelection({ summary, folder });
        return { prepared, consecutive };
    };

    const buildVisualReplay = (recorded: readonly PreparedRecordedFrame[], config: DrivingModelConfig, fillTrainingGaps = false) => {
        const frames: PreparedRecordedFrame[] = [];
        // Only real captures can supply an input or its three predecessors.
        const captures: CollectedRecordedFrame[] = [];
        const timeline: CollectedRecordedTarget[] = [];
        let lastError: string | undefined;
        let previousTarget: CollectedRecordedTarget | undefined;
        let rangeStart = 0;
        for (const frame of recorded) {
            if (frame.startsRange) { previousTarget = undefined; rangeStart = captures.length; }
            const { observation, history, vision, recordingId, clipId, videoSeconds, telemetryIndex,
                sampleSeconds, clipStartSeconds, clipEndSeconds } = frame;
            const base = { recordingId, clipId, videoSeconds, telemetryIndex,
                sampleSeconds, clipStartSeconds, clipEndSeconds };
            if (frame.historyOnly && history && vision) {
                captures.push({ ...base, sampleIndex: frames.length, replayRole: 'history', observation: history });
            } else if (!frame.historyOnly && observation && vision && policy.current?.matches(observation) !== false) {
                if (previousTarget?.recordingId !== recordingId || previousTarget.clipId !== clipId) previousTarget = undefined;
                if (fillTrainingGaps && previousTarget) {
                    const missing = interpolateRecordedTrainingTargets(previousTarget, { sampleSeconds, observation }, config);
                    for (const target of missing ?? []) {
                        const gap = { recordingId, clipId, clipStartSeconds, clipEndSeconds, ...target,
                            videoSeconds: target.observation.capturedAt / 1000 };
                        previousTarget = { ...gap, sampleIndex: frames.length, replayRole: 'origin', historyStart: null,
                            consecutive: isConsecutiveRecordedObservation(previousTarget.observation, gap.observation, config) };
                        timeline.push(previousTarget);
                        frames.push({ ...gap, sourceId: frame.sourceId, startsRange: false, historyOnly: false });
                    }
                    // A late measurement must not take the place of a missing action.
                    if (missing === null) previousTarget = undefined;
                }
                const consecutive = previousTarget !== undefined && isConsecutiveRecordedObservation(previousTarget.observation, observation, config);
                const first = captures.length - DRIVING_HISTORY_FRAMES;
                let historyStart: number | null = null;
                if (first >= rangeStart && telemetryIndex !== undefined) {
                    const prior = captures.slice(first);
                    const sameSequence = prior.every((row, index) => {
                        const next = prior[index + 1]?.observation ?? observation;
                        return row.telemetryIndex === telemetryIndex - DRIVING_HISTORY_FRAMES + index
                            && row.recordingId === recordingId && row.clipId === clipId && row.observation.session === observation.session
                            && row.observation.centerlineKey === observation.centerlineKey && row.observation.capturedAt < next.capturedAt
                            && row.observation.measuredAt <= next.measuredAt && row.observation.context.game === observation.context.game
                            && row.observation.context.car === observation.context.car && row.observation.context.map === observation.context.map;
                    });
                    if (sameSequence) historyStart = first;
                }
                previousTarget = { ...base, sampleIndex: frames.length, historyStart, replayRole: 'origin', observation, consecutive };
                captures.push(previousTarget);
                timeline.push(previousTarget);
            } else {
                if (!frame.historyOnly) { previousTarget = undefined; rangeStart = captures.length; }
                lastError = frame.visionError || frame.error || 'Recorded inputs do not match this model.';
            }
            frames.push(frame);
        }
        return { frames, captures, timeline, lastError };
    };

    const consecutiveRecordedFrames = (timeline: readonly CollectedRecordedTarget[]) =>
        new Set(timeline.flatMap(frame => frame.consecutive ? [frame.sampleIndex] : []));

    const withRecordedRun = async (mode: RecordedRunMode, status: string, failureStatus: () => string,
        run: (signal: AbortSignal, active: () => boolean) => Promise<boolean | void>) => {
        const abort = new AbortController();
        replayAbort.current = abort;
        const active = () => mounted.current && !abort.signal.aborted;
        setReplaying(true);
        stages.begin(mode, status);
        setError('');
        setReplayStatus(status);
        try {
            return await run(abort.signal, active);
        } catch (reason) {
            if (reason instanceof Error && reason.name === 'AbortError') abort.abort();
            else if (active()) {
                stages.interrupt('failed');
                setError((message) => message || errorMessage(reason));
                setReplayStatus(failureStatus());
            }
        } finally {
            if (mounted.current) {
                setReplaying(false);
                if (abort.signal.aborted) {
                    stages.interrupt('stopped');
                    setReplayStatus((current) => `Stopped. ${current}`);
                }
            }
            if (replayAbort.current === abort) replayAbort.current = null;
        }
    };

    const prepareRecordedSamples = async (viewer: RecordedFrameViewerHandle, folder: string, signal: AbortSignal,
        active: () => boolean, rebuildSplit = false, exported?: TrainingAnnotation) => {
        setLabelBalance(null);
        const checking = 'Checking for saved sessions…';
        setReplayStatus(checking);
        stages.update('extract', checking);
        const summary = await prepareRecordedClips(folder, viewer.extractionSelection(exported), (openWriter, missing) => {
            setReplayStatus('Extracting frames, telemetry, segmentation and depth from recordings…');
            return viewer.extract(openWriter, signal, (position) => {
                if (active()) stages.update('extract', extractionPositionText(position), position.fraction, position.workers);
            }, extractionWorkers, missing, exported);
        }, recordedTrainingRandom(recordedSeed, 'split'), active, configuration.current, {
            rebuildSplit,
            onPrepare(extracted, reused, splitting) {
                if (!active()) return;
                const action = extracted ? `${progressCount(extracted, 'session')} extracted` : 'Using saved clips';
                stages.finish('extract', extracted || reused ? `${action} · ${progressCount(reused, 'session')} reused` : action,
                    extracted ? 'complete' : 'skipped');
                if (!splitting) return;
                const detail = 'Splitting recorded clips into training and evaluation data…';
                stages.update('prepare', detail);
                setReplayStatus(detail);
                // Give the desktop renderer a turn to paint the new stage before computing the split.
                return (window as Window & { scheduler?: { yield?(): Promise<void> } }).scheduler?.yield?.();
            },
        });
        if (summary && active()) setPreparedSelection({ summary, folder });
    };

    const prepareRecorded = async () => {
        const viewer = recordedViewer.current;
        const folder = workingFolder;
        if (inputSourceRef.current !== 'recorded' || replayAbort.current || preparationDisabled || !folder || !viewer) return;
        await withRecordedRun('prepare', 'Preparing training samples…', () => 'Training sample preparation failed.',
            async (signal, active) => {
                await prepareRecordedSamples(viewer, folder, signal, active, true);
                if (!active()) return;
                setRecordedManeuvers(null);
                setRecordedEvaluation(null);
                stages.finish('prepare', 'Clips and evaluation split saved');
                setReplayStatus('Recorded clips prepared.');
            });
    };

    const loadRecordedPlans = async (folder: string, config: DrivingModelConfig, partition: RecordedEpochPartition,
        mapsByTrackSet: Map<string, RecordedDrivingMaps>, active: () => boolean) => {
        // Preparation reads the archive, aligns controls, then checks labels. Evaluation reads and compares plans.
        const onProgress = (completed: number, total: number) => {
            const batches = `${completed.toLocaleString()} / ${total.toLocaleString()} archive batches`;
            if (partition === 'train') stages.update('prepare', `Loading training data · ${batches}`, completed / total / 3);
            else stages.update('evaluate', `Building held-out plans · ${batches}`, completed / total / 2);
        };
        const collected = await collectRecordedPlans(folder, config, partition, mapsByTrackSet, active, onProgress);
        const samples = collected?.prepared
            ?? (active() ? await loadPreparedRecordedSamples(folder, recordedPreparationKey(config), active, onProgress) : null);
        if (!active()) return null;
        if (!samples) throw new Error('No prepared training samples were found in the working folder. Select an annotation and choose Start.');
        if (!preparedRecordedLabelsMatch(samples.labels, config.segmentationLabels)) {
            throw new Error('Prepared segmentation labels or their order differ from this model.');
        }
        const consecutive = collected?.consecutive ?? (partition === 'train'
            ? consecutiveRecordedFrames(buildVisualReplay(samples.frames, config).timeline) : undefined);
        return { samples, consecutive };
    };

    const startRecorded = async (evaluate = false, drive?: { folder: string; annotation: TrainingAnnotation }) => {
        const destination = modelPath.current;
        const folder = drive?.folder ?? workingFolder;
        const viewer = recordedViewer.current;
        if (replayAbort.current || !destination || !folder || !viewer) return;
        if (!drive && (inputSourceRef.current !== 'recorded' || (evaluate ? evaluationDisabled : trainingDisabled))) return;
        let failureStatus = evaluate ? 'Clip evaluation failed.' : 'Recorded training failed.';
        return withRecordedRun(evaluate ? 'evaluate' : 'train', 'Opening model…', () => failureStatus,
            async (signal, active) => {
                setRecordedEvaluation(null);
                if (!evaluate) {
                    setLabelBalance(null);
                    setRecordedManeuvers(null);
                }
                if (await saveTask.current === false) throw new Error('Save the model successfully before starting again.');
                if (!active()) return;
                const document = await loadDrivingModel(destination);
                if (!active()) return;
                if (evaluate && !document.model) throw new Error('Choose a trained model before evaluating clips.');
                const weightRandom = recordedTrainingRandom(recordedSeed, 'weights');
                activateDocument(document, keepRecordedDrafts, weightRandom);
                setSaved(true);
                if (evaluate && policy.current?.requiresRecordedPlanRetraining) {
                    throw new Error(RECORDED_PLAN_RETRAINING_REQUIRED);
                }
                const config = configuration.current;
                const mapsByTrackSet = new Map<string, RecordedDrivingMaps>();
                if (!evaluate) {
                    failureStatus = 'Training sample preparation failed.';
                    await prepareRecordedSamples(viewer, folder, signal, active, false, drive?.annotation);
                    if (!active()) return;
                    stages.update('prepare', 'Opening prepared training samples…');
                    setReplayStatus('Opening prepared training samples…');
                    const training = await loadRecordedPlans(folder, config, 'train', mapsByTrackSet, active);
                    if (!training?.consecutive || !active()) return;
                    failureStatus = 'Recorded maneuver preparation failed.';
                    stages.update('prepare', preparingRecordedPlansStatus, 1 / 3);
                    setReplayStatus(preparingRecordedPlansStatus);
                    await new Promise<void>((resolve) => setTimeout(resolve, 0));
                    if (!active()) return;
                    const maneuvers = prepareRecordedTraining(training.samples, config, training.consecutive, trainingMethod);
                    stages.update('prepare', checkingRecordedLabelsStatus, 2 / 3);
                    setReplayStatus(checkingRecordedLabelsStatus);
                    await new Promise<void>((resolve) => setTimeout(resolve, 0));
                    if (!active()) return;
                    failureStatus = 'Recorded training failed.';
                    if (!await trainRecordedManeuvers(document, training.samples, maneuvers, weightRandom, active) || !active()) return;
                    stages.finish('train', `${method.name} · ${progressCount(config.recordedEpochCount, 'epoch')} · Checkpoint saved`);
                    failureStatus = `${recordedCheckpointStatus} Clip evaluation failed.`;
                }
                stages.update('evaluate', 'Opening held-out evaluation samples…');
                setReplayStatus('Opening held-out evaluation samples…');
                const validation = await loadRecordedPlans(folder, config, 'validation', mapsByTrackSet, active);
                if (!validation || !active()) return;
                if (!evaluate && !validation.samples.samples.some(sample => sample.partition === 'validation')) {
                    stages.finish('evaluate', 'No held-out plans available', 'skipped');
                    setReplayStatus(`${recordedCheckpointStatus} ${noHeldOutPlans}`);
                    return true;
                }
                setReplayStatus('Evaluating held-out clips…');
                const result = await evaluateRecordedClips(validation.samples, destination, evaluate ? document.algorithm : trainingMethod, active);
                if (result && active()) {
                    setReplayStatus(evaluate ? result : `${recordedCheckpointStatus} ${result}`);
                    return true;
                }
            });
    };

    const trainRecordedManeuvers = async (document: DrivingTrainingDocument, samples: PreparedRecordedSamples,
        maneuvers: readonly PreparedRecordedManeuver[],
        weightRandom: () => number, active: () => boolean) => {
        const config = configuration.current;
        if (!usesRewards && !config.learning.demonstrationRate) {
            throw new Error('Imitation learning needs a positive demonstration learning rate.');
        }
        if (usesRewards && (!config.learning.actorRate || !config.learning.criticRate)) {
            throw new Error(`${method.name} needs positive actor and critic learning rates.`);
        }
        if (!maneuvers.length) {
            throw new Error('Recorded training needs a full plan with consecutive, aligned driving inputs.');
        }
        const selected = eligibleRecordedSamples(maneuvers, config);
        setLabelBalance(recordedLabelBalance(maneuvers, selected, config));
        const [first] = selected;
        if (!first) throw new Error('The prepared samples have no training plans with a positive sampling weight.');
        stages.finish('prepare', `${progressCount(maneuvers.length, 'plan')} ranked · Labels checked`);
        stages.update('train', `Initializing GPU for ${method.name}…`);
        const observation = samples.frames[first.input.frame].observation;
        const current = observation && samples.labels.length ? preparePolicy(observation, samples.labels, weightRandom) : null;
        if (!current) throw new Error('No prepared training plans match this model.');

        let persistedDocument = document;
        let finished = false;
        setInitializingGpu(true);
        setReplayStatus(`${trainingStatus}…`);
        try {
            await current.initializeGpu(recordedTrainingRandom(recordedSeed, 'gpu'));
            if (!active()) return;
            setInitializingGpu(false);
            const trainer = new RecordedPlanTraining(current, samples.frames, maneuvers,
                recordedTrainingRandom(recordedSeed, 'batches'), trainingMethod);
            setRecordedManeuvers({ samples: trainer.trainingSamples, fullPlans: trainer.fullPlans,
                skipped: samples.samples.filter(({ partition }) => partition === 'train').length - trainer.trainingSamples });
            finished = Boolean(await trainRecordedEpochs(current, trainer, active, {
                onProgress: (next) => {
                    const { epoch, totalEpochs, completedBatches, totalBatches } = next;
                    const detail = epochProgressText(next);
                    stages.update('train', detail, (epoch - 1 + completedBatches / totalBatches) / totalEpochs);
                    setReplayStatus(detail);
                    setModelSteps(current.steps);
                },
                onCheckpoint: async ({ epoch, totalEpochs }) => {
                    stages.update('train', `Saving checkpoint · Epoch ${epoch} of ${totalEpochs}`, epoch / totalEpochs);
                    const checkpoint = current.checkpointAsync();
                    if (!await save(checkpoint)) {
                        saveTask.current = null;
                        throw new Error('Could not save the recorded checkpoint.');
                    }
                    persistedDocument = await checkpoint;
                },
            }));
            if (!active()) return;
            if (!finished) throw new Error('Recorded training could not finish the requested epochs.');
            return true;
        } finally {
            if (mounted.current) {
                if (!finished) {
                    activateDocument(persistedDocument, keepRecordedDrafts);
                    setSaved(true);
                }
                setInitializingGpu(false);
                setModelSteps(policy.current?.steps ?? null);
            }
        }
    };

    const evaluateRecordedClips = async (samples: PreparedRecordedSamples, destination: string,
        algorithm: DrivingTrainingDocument['algorithm'], active: () => boolean) => {
        const current = policy.current;
        if (!current || !samples.labels.length) throw new Error('Recorded evaluation inputs do not match this model.');
        const plans = samples.samples.filter(sample => sample.partition === 'validation');
        if (!plans.length) throw new Error(noHeldOutPlans);

        current.bindSegmentationLabels(samples.labels);
        const report = await beginDrivingValidation(destination);
        const evaluator = new RecordedDrivingEvaluation(current, report.append);
        const clips = new Map<string, { title: string; times: Set<number> }>();
        try {
            if (!active()) return;
            stages.update('evaluate', 'Initializing GPU for evaluation…', 1 / 2);
            setInitializingGpu(true);
            await current.initializeGpu();
            for (let index = 0; index < plans.length; index++) {
                if (!active()) return;
                // Some candidates are incompatible or repeated. Count them as reviewed, never as comparisons.
                if (index < 8 || index % 8 === 0) {
                    const reviewed = `${index.toLocaleString()} / ${progressCount(plans.length, 'plan')} reviewed`;
                    stages.update('evaluate', `${reviewed} · ${evaluator.planCount.toLocaleString()} compared`, (1 + index / plans.length) / 2);
                }
                const plan = plans[index];
                const frame = samples.frames[plan.input.frame];
                const observation = frame.observation!;
                const { capturedAt, context: { game } } = observation;
                if (!current.matches(observation) || !isDesktopGame(game)) continue;
                const id = frame.clipId ?? frame.recordingId;
                let clip = clips.get(id);
                if (!clip) {
                    const label = recordedClipLabelText(frame.clipLabels, frame.clipLabel);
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
                await evaluator.consume(input, recorded, { id, title: clip.title, label: frame.clipLabel, clipLabels: frame.clipLabels,
                    issuedAtSeconds: frame.videoSeconds, game }, active);
                if (active() && evaluator.planCount % 8 === 0) {
                    setReplayStatus(`Evaluating held-out clips… ${evaluator.planCount.toLocaleString()} plans compared`);
                    await new Promise<void>((resolve) => setTimeout(resolve, 0));
                }
            }
            if (!active()) return;
            const evaluation = evaluator.result;
            if (!evaluation.clips.length) throw new Error('No aligned action plans could be compared.');
            const summary = recordedEvaluationSummary(evaluation, samples.clipLabels);
            const savedEvaluation = await report.finish(evaluation, {
                algorithm, modelSteps: current.steps, forecastTimes: current.recordedForecastTimes, summary,
            });
            if (!active()) return;
            setRecordedEvaluation(savedEvaluation);
            stages.finish('evaluate', `${progressCount(evaluator.planCount, 'plan')} compared · ${progressCount(evaluation.clips.length, 'clip')}`);
            return summary;
        } finally {
            if (mounted.current) setInitializingGpu(false);
            await report.close();
        }
    };

    const runRecorded = (operation: () => Promise<boolean | void>) => {
        if (recordedRun.current) return;
        const task = operation();
        recordedRun.current = task;
        void task.finally(() => { if (recordedRun.current === task) recordedRun.current = null; });
        return task;
    };
    const stopRecorded = () => { replayAbort.current?.abort(); };
    const stopLive = () => {
        cancelRuns();
        stopTest();
        void loop.current?.stop();
    };
    const startAutomatic = async (folder: string, capture: (signal: AbortSignal) => Promise<TrainingAnnotation | undefined>) => {
        const driver = loop.current;
        if (!driver || acRun.current || automaticBlocker || inputSourceRef.current !== 'live') return;
        const controller = new AbortController();
        acRun.current = controller;
        const { signal } = controller;
        try {
            for (let cycle = 1; !signal.aborted; cycle++) {
                setAcCycle(cycle);
                // startLive reopens the saved checkpoint, including after each recorded run.
                if (!await startLive('random') || signal.aborted) break;
                if (driver.state.source === 'ai' && !driver.drivingAC) {
                    await new Promise<void>(resolve => { acPlanReady.current = resolve; });
                    acPlanReady.current = null;
                }
                if (signal.aborted) break;
                if (!driver.drivingAC) {
                    setError(driver.state.status);
                    break;
                }
                const annotation = await capture(signal);
                if (signal.aborted || !annotation) break;
                // Only a completed checkpoint and evaluation (or no holdout) may restart driving.
                const completed = await runRecorded(() => startRecorded(false, { folder, annotation }));
                if (!completed) break;
            }
        } finally {
            if (driver.state.source === 'ai') await driver.stop();
            acRun.current = null;
            if (mounted.current) setAcCycle(0);
        }
    };
    const sessionLocked = running || replaying || viewerBusy || initializingGpu || connecting || disconnecting
        || Boolean(testTimer.current) || acBusy;
    const selectPanels = (next: TrainingPanel[]) => {
        const source = panelSource(next);
        if (inputSource === source) {
            setPanels(next);
            return;
        }
        if (replayAbort.current || testTimer.current) return;
        inputSourceRef.current = source;
        if (inputSource === 'live') {
            liveVision.reset();
            sampledInputTiming.current = undefined;
            setInputDelays(undefined);
        }
        clearReplaySelectionResults();
        setPanels(next); setError('');
        if (source === 'live' || source === 'recorded') setInputs(read());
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
        if (running || modelLocked) return;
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
            resetProgress();
            setReplayStatus('');
            setRecordedEvaluation(null);
            setLabelBalance(null);
            setRecordedManeuvers(null);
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
    const swapInterval = config.runtime.inferencePlanSwapIntervalSeconds;
    const output: ControllerAction = running ? state.action : testAction;
    const observation = inputs.observation;
    const measuredControls = observation?.controls;
    const liveHistoryLength = inputSource === 'live' && observation ? loop.current?.getObservationHistoryLength(observation) : undefined;
    const observationHistory = inputSource === 'recorded' ? `${DRIVING_HISTORY_FRAMES} consecutive previous frames required for policy input`
        : liveHistoryLength === undefined ? `${DRIVING_HISTORY_FRAMES} consecutive previous frames required`
        : `${liveHistoryLength} of ${DRIVING_HISTORY_FRAMES} consecutive previous frames`;
    const centerlineSamples = config.observation.centerlineStepsPerSide;
    const lapPosition = observation?.normalizedPosition;
    const inputMismatches = observation ? policy.current?.inputMismatches(observation) ?? [] : [];
    const mismatched = inputMismatches.length > 0;
    const liveStartBlocker = fileBusy ? 'Wait for the model file to finish loading.'
        : !filePath ? 'Create or open a model file.'
        : initializingGpu ? 'Preparing the model and checking live inputs.'
        : policy.current?.requiresRecordedPlanRetraining ? RECORDED_PLAN_RETRAINING_REQUIRED
        : acBusy ? 'Finish the AC training session first.'
        : aiActive ? 'AI is already running. Stop it before starting another run.'
        : testTimer.current ? 'Stop the controller calibration test.'
        : !connected ? 'Connect the virtual wheel.'
        : !observation ? inputs.error
        : mismatched ? inputMismatches.join(' ')
        : null;
    const liveStartStatus = liveStartBlocker ? `Cannot start AI: ${liveStartBlocker}`
        : policy.current ? 'Ready to run the loaded model.'
        : 'Random exploration will use a temporary, untrained model. Train on recorded clips to enable Run trained model.';
    const samplingWeightsChanged = RECORDED_SAMPLING_CATEGORIES.some((key) => samplingWeights[key] !== config.recordedSamplingWeights[key])
        || rankWeights.some((weight, index) => weight !== config.recordedRankWeights[index]);
    const hasSavedSamples = preparedSelection?.folder === workingFolder;
    const readySamples = hasSavedSamples ? preparedSelection.summary : null;
    const missingVisionFrames = readySamples ? readySamples.frameCount - readySamples.visionFrameCount : 0;
    const recordedTrainingSettingsChanged = RECORDED_TRAINING_FIELDS.some(({ key }) => recordedTrainingDrafts[key] !== undefined);
    const recordedWorkspaceBusy = running || fileBusy || replaying || viewerBusy || initializingGpu
        || !workingFolder || !window.preparedDrivingSamples;
    const preparationDisabled = recordedWorkspaceBusy || !replayReady || recordedSeedDraft !== undefined;
    const recordedRunUnavailable = recordedWorkspaceBusy || !filePath || !documentReady.current || saving;
    const unsavedTrainingSettings = recordedSeedDraft !== undefined || recordedTrainingSettingsChanged || samplingWeightsChanged;
    const trainingDisabled = recordedRunUnavailable || (!replayReady && !hasSavedSamples) || unsavedTrainingSettings;
    const automaticBlocker = liveStartBlocker
        || (running ? 'Stop human driving before starting automatic training.'
            : !window.preparedDrivingSamples ? 'Recorded training requires the Windows desktop app.'
            : unsavedTrainingSettings ? 'Save your changes in Recorded session before starting automatic training.'
            : saving || viewerBusy || replaying || disconnecting || installingPreset ? 'Wait for the current operation to finish.'
            : observation?.context.game !== 'ac' ? 'Start live telemetry in Assetto Corsa.'
            : null);
    const requiresRecordedPlanRetraining = policy.current?.requiresRecordedPlanRetraining;
    const evaluationDisabled = recordedRunUnavailable || !policy.current || requiresRecordedPlanRetraining;
    const keepRecordedDrafts = { weights: samplingWeightsChanged, training: recordedTrainingSettingsChanged, method: true };
    const validWeights = validRecordedSamplingWeights(samplingWeights) && validRecordedRankWeights(rankWeights);
    const weightInput = (name: string, weight: number | '', change: (value: number | '') => void) =>
        <label key={name}>
            <span>{name}</span>
            <input type="number" min="0" max="100" step="any" value={weight} aria-label={`${name} (×)`}
                aria-invalid={weight === '' || weight < 0 || weight > 100}
                onChange={({ target }) => {
                    setLabelBalance(null);
                    change(target.value === '' ? '' : target.valueAsNumber);
                }} />
            <span aria-hidden="true">×</span>
        </label>;
    const humanOpen = panels.includes('human');
    const aiOpen = panels.includes('ai');
    const controlsOpen = humanOpen || aiOpen;
    const aiReady = Boolean(observation && !mismatched && !state.backgroundError);
    const sessionStatus = <>
        <div className="driving-status" role="status"><span data-active={running || replaying} />{inputSource === 'live' && !replaying
            ? state.status : replayStatus || 'Select recorded clips for training or evaluation.'}</div>
        {error && <p className="driving-error" role="alert">{error}</p>}
        {controlsOpen && <section className="driving-routing" aria-label="Shared control system">
            <div className="driving-route-source" data-active={state.source === 'manual'}>
                <span className="driving-eyebrow">HUMAN INPUT</span><strong>Human takeover</strong>
                <span>Wheel, pedals or gamepad</span>
            </div>
            <span className="driving-route-arrow" aria-hidden="true">→</span>
            <div className="driving-route-owner">
                <span className="driving-eyebrow">CONTROL OWNER</span>
                <strong aria-label="Current control owner">{testMode.current ? 'Calibration test' : state.source === 'manual' ? 'Human' : state.source === 'ai' ? 'AI' : 'No driver'}</strong>
                <span>{connected ? `vJoy ${deviceId} → Simulator` : 'Connect vJoy to drive'}</span>
                {!humanOpen && state.source === 'manual' && aiActive && <button className="driving-primary"
                    disabled={!connected || !aiReady} onClick={() => changeSource('ai')}>Return to AI</button>}
                <button className="driving-stop" disabled={!running && !testTimer.current && !initializingGpu && !acCycle}
                    onClick={stopLive}>Stop</button>
            </div>
            <span className="driving-route-arrow" aria-hidden="true">←</span>
            <div className="driving-route-source" data-active={state.source === 'ai'}>
                <span className="driving-eyebrow">AI INPUT</span><strong>Driving policy</strong>
                <span>{state.mode === 'exploration' ? 'Random exploration · learning off'
                    : aiActive ? 'Evaluation · learning off' : 'Not started'}</span>
            </div>
            <p>During takeover, only you control steering, pedals and shifts. The AI keeps planning in the background. Choose Return to AI to resume at the current plan step. Stop releases every input.</p>
        </section>}
    </>;
    const modelCards = <>
            <section className="driving-card driving-ai-input" aria-labelledby="driving-ai-title">
                <div className="driving-card-title"><h2 id="driving-ai-title">{inputSource === 'recorded' ? 'Training' : 'AI driver'}</h2><span>{inputSource === 'recorded'
                    ? stages.activeTitle ?? 'Offline'
                    : !aiActive ? 'Not started' : state.source === 'ai' ? 'Driving'
                    : state.plan ? 'Planning while you drive' : 'Human has control'}</span></div>
                {inputSource === 'live' && <div className="driving-action-plan" role="region" tabIndex={0} aria-label="Scrollable action plan">
                    <table className="driving-pedals" aria-label="Planned driving actions" aria-describedby="driving-action-plan-gear">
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
                        </tr>) : <tr><td colSpan={6}>{aiActive ? 'Waiting for a plan from live inputs.' : 'Start an AI run to see its plan.'}</td></tr>}</tbody>
                    </table>
                </div>}
                {inputSource === 'live' && <p id="driving-action-plan-gear" className="driving-note">
                    The plan selects reverse (-1) or forward (1). Enable automatic gears in the simulator and bind both shift buttons for direction changes.
                    A reverse request can trigger downshifts from any forward gear.
                </p>}
                {inputSource === 'live' && state.planScore && <DrivingPlanScorePanel score={state.planScore} />}
                <div className="driving-metrics"><div><strong>{modelSteps ?? 0}</strong><span>Learning steps</span></div>
                    {inputSource === 'live' && <div><strong>{state.episodeReward}</strong><span>Episode reward</span></div>}</div>
                <button disabled={!policy.current || measuringUpdate || initializingGpu || fileBusy || replaying || !!acCycle}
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
                    <fieldset className="driving-settings" disabled={liveSettingsDisabled}>
                        <legend>Live plan settings</legend>
                        <div className="driving-settings-fields" key={filePath}>
                            <DrivingNumberInput label="Plan swap interval (s)" value={swapInterval}
                                min={0} max={planEnd} descriptionId="driving-plan-swap-meaning"
                                onChange={(value) => changePlanSetting('inferencePlanSwapIntervalSeconds', value)} />
                            <DrivingNumberInput label="Plan difference tolerance" value={config.runtime.inferencePlanTolerance}
                                disabled={swapInterval > 0}
                                min={0} max={MAX_INFERENCE_PLAN_TOLERANCE} descriptionId="driving-inference-plan-tolerance-meaning"
                                onChange={(value) => changePlanSetting('inferencePlanTolerance', value)} />
                        </div>
                        <p id="driving-plan-swap-meaning">Both live modes switch to the latest plan generated in the background at the end of each interval (up to {planEnd} seconds). If no new plan is ready, the AI continues the current plan until one is ready.</p>
                        <p id="driving-inference-plan-tolerance-meaning">{swapInterval > 0
                            ? 'Set the interval to 0 to use plan difference tolerance with Run trained model.'
                            : 'At 0 seconds, random exploration can switch to the latest plan after each step. Run trained model uses each new plan at zero tolerance. A positive tolerance keeps the plan for up to four seconds if average steering and throttle/brake differences are below the tolerance and upcoming direction changes agree.'}</p>
                    </fieldset>
                    <div className="driving-buttons">
                        <button className="driving-primary" disabled={!policy.current || Boolean(liveStartBlocker)} aria-describedby="driving-start-status"
                            onClick={() => { void startLive(); }}>Run trained model</button>
                        <button disabled={Boolean(liveStartBlocker)} aria-describedby="driving-start-status driving-random-usage"
                            onClick={() => { void startLive('random'); }}>Run with random exploration</button>
                    </div>
                    <p id="driving-start-status" className="driving-note" role="status" aria-label="AI start status">{liveStartStatus}</p>
                    <p id="driving-random-usage" className="driving-note">
                        {modelSteps ? 'Each step samples pedal and steering independently around the trained model’s predictions.'
                            : 'Before training, each step samples pedal and steering independently and uniformly across the full range, from full brake to full throttle and from full left to full right.'}
                        {' '}Exploration holds each command for one plan step (100 ms by default). Start recording separately in Live Session or AC training to collect clips.
                    </p>
                    <RandomExplorationSettings key={filePath} exploration={exploration} disabled={liveSettingsDisabled} changeExploration={changeExploration} />
                </> : <>
                    <div ref={setTrainingPickerContainer} />
                    <fieldset className="driving-settings driving-sampling-weights"
                        aria-describedby="driving-batch-description driving-sampling-description"
                        disabled={!filePath || !documentReady.current || fileBusy || saving || initializingGpu || running || replaying || viewerBusy}>
                        <legend>Recorded training settings</legend>
                        <label className="driving-training-method">Recorded training method
                            <select value={trainingMethod} aria-describedby="driving-method-description"
                                onChange={({ target }) => { setTrainingMethod(target.value as RecordedTrainingMethod); setLabelBalance(null); }}>
                                {Object.entries(RECORDED_METHODS).map(([value, { label }]) =>
                                    <option key={value} value={value}>{label}</option>)}
                            </select>
                        </label>
                        <p id="driving-method-description" className="driving-note">{method.description}</p>
                        {usesRewards && <PlanScoringGuide steps={config.actions.planTimesSeconds.length} />}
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
                        <p id="driving-seed-description" className="driving-note">This seed controls batch shuffling and the evaluation split when you prepare clips.</p>
                        <p id="driving-batch-description" className="driving-note">Recorded batch size sets how many samples contribute to each weight update. GPU batch size limits how many of those samples the GPU processes at once.</p>
                        <h3>Sampling weights</h3>
                        <p id="driving-sampling-description">When training starts, each plan gets a rank from 1 (lowest) to 10 (highest)
                            within each of its labels. The score combines total rewards minus penalties with the net points per second,
                            giving later intervals more weight. Rising rewards and falling penalties improve the score.</p>
                        <p className="driving-note">Plans with several labels use their rounded average rank. Unlabeled plans
                            are ranked together. Ties share a rank. A plan with no peers gets rank 5.</p>
                        <p className="driving-note">The rank weight multiplies the three label weights. A 2× rank and a 3× hairpin
                            give a plan 6× the weight when the other fields are 1×. Blank fields use Unspecified.
                            Set any weight to 0 to exclude matching plans.</p>
                        <fieldset className="driving-sampling-group">
                            <legend>Rank weights</legend>
                            <div className="driving-sampling-fields">
                                {rankWeights.map((weight, index) => weightInput(`Rank ${index + 1}`, weight, value => {
                                    const next = rankWeights.slice();
                                    next[index] = value;
                                    setRankWeights(next);
                                }))}
                            </div>
                        </fieldset>
                        {RECORDED_SAMPLING_GROUPS.map(({ title, labels }) => <fieldset key={title} className="driving-sampling-group">
                            <legend>{title}</legend>
                            {labels.every(label => samplingWeights[label] === 0) && <p className="driving-note" role="status">
                                All {title.toLowerCase()} weights are zero. Give at least one label a positive weight to allow training.
                            </p>}
                            <div className="driving-sampling-fields">
                                {labels.map(category => weightInput(category, samplingWeights[category], value =>
                                    setSamplingWeights({ ...samplingWeights, [category]: value })))}
                            </div>
                        </fieldset>)}
                        <div className="driving-buttons">
                            <button type="button" disabled={!samplingWeightsChanged || !validWeights}
                                onClick={() => { void saveSamplingWeights(); }}>Save sampling weights</button>
                            <button type="button" onClick={() => {
                                setLabelBalance(null);
                                setSamplingWeights({ ...DEFAULT_DRIVING_CONFIG.recordedSamplingWeights });
                                setRankWeights(DEFAULT_DRIVING_CONFIG.recordedRankWeights);
                            }}>Reset all to 1×</button>
                            {!validWeights && <p className="driving-note" role="status">Use weights from 0 to 100. Enable at least one rank and one label.</p>}
                        </div>
                    </fieldset>
                    <div>
                        <p className="driving-note">{!window.preparedDrivingSamples
                            ? 'Open the Kestrel desktop app to save or reuse prepared samples.'
                            : !workingFolder ? 'Choose a working folder above to save or reuse training samples.'
                            : 'Start extracts new sessions and sessions with changed ranges or labels. It reuses other saved sessions and skips unchecked annotations.'}</p>
                        <div className="driving-output-options">
                            <label htmlFor="driving-extraction-workers">Extraction workers</label>
                            <select id="driving-extraction-workers" value={extractionWorkers} aria-describedby="driving-workers-description"
                                disabled={running || replaying || viewerBusy || initializingGpu || fileBusy}
                                onChange={({ target }) => {
                                    setExtractionWorkers(Number(target.value));
                                    try { localStorage.setItem(EXTRACTION_WORKERS_KEY, target.value); }
                                    catch { setError('Could not save the worker count for the next session.'); }
                                }}>
                                {extractionWorkerOptions.map(count => <option key={count} value={count}>{count}</option>)}
                            </select>
                        </div>
                        <p id="driving-workers-description" className="driving-note">Limits how many recordings are processed at once. Each worker loads its own segmentation and depth models. Choose fewer workers to reduce GPU memory use.</p>
                        {readySamples && <p className="driving-note">
                            {readySamples.frameCount.toLocaleString()} {readySamples.frameCount === 1 ? 'frame' : 'frames'} across{' '}
                            {readySamples.clipCount.toLocaleString()} prepared {readySamples.clipCount === 1 ? 'clip' : 'clips'}.
                        </p>}
                        {missingVisionFrames > 0 && <p className="driving-note" role="status">
                            Segmentation or depth is unavailable for {missingVisionFrames.toLocaleString()} {missingVisionFrames === 1 ? 'frame' : 'frames'}.
                        </p>}
                    </div>
                    <div className="driving-buttons" role="group" aria-label="Recorded training controls">
                        <button type="button" className="driving-primary" disabled={trainingDisabled}
                            onClick={() => runRecorded(() => startRecorded())}>Start</button>
                        <button type="button" disabled={preparationDisabled}
                            onClick={() => runRecorded(prepareRecorded)}>Prepare samples</button>
                        <button type="button" disabled={evaluationDisabled} aria-describedby="driving-clip-evaluation-description"
                            onClick={() => runRecorded(() => startRecorded(true))}>Evaluate clips</button>
                        <button type="button" disabled={replaying || viewerBusy}
                            onClick={() => setTrainingClipCount(recordedViewer.current?.countTrainingClips() ?? 0)}>Count training clips</button>
                        <button className="driving-stop" disabled={!replaying} onClick={stopRecorded}>Stop replay</button>
                    </div>
                    <p id="driving-clip-evaluation-description" className="driving-note">
                        {requiresRecordedPlanRetraining ? 'This checkpoint uses the old recorded plan head. Select Start to train its replacement before evaluation.'
                            : policy.current ? 'Start evaluates held-out clips after training. Evaluate clips runs the comparison using the saved model.'
                                : 'Start evaluates held-out clips after training.'}
                        {' '}Each completed evaluation saves a new JSON report beside the model.
                    </p>
                    <RecordedTrainingProgress progress={stages.progress} />
                    {recordedManeuvers && <dl className="driving-details" aria-label="Recorded maneuvers">
                        <dt>Training samples</dt><dd>{recordedManeuvers.samples.toLocaleString()}</dd>
                        <dt>Samples with full forecast coverage</dt><dd>{recordedManeuvers.fullPlans.toLocaleString()}</dd>
                        <dt>Skipped samples</dt><dd>{recordedManeuvers.skipped.toLocaleString()}</dd>
                    </dl>}
                    <div role="status" aria-label="Training clip count">
                        {trainingClipCount !== null && <p className="driving-note">
                            {trainingClipCount.toLocaleString()} training {trainingClipCount === 1 ? 'clip' : 'clips'} selected.
                        </p>}
                    </div>
                </>}
                {inputSource === 'recorded' && labelBalance && <RecordedLabelBalancePanel balance={labelBalance} />}
                <p className="driving-model-path"><strong>Model file</strong><br />{filePath || 'Choose New model to select a save location, or Open model to continue training a saved file.'}</p>
                <div className="driving-buttons">
                    <button disabled={running || modelLocked} onClick={() => { void chooseModel('new'); }}>New model</button>
                    <button disabled={running || modelLocked} onClick={() => { void chooseModel('open'); }}>Open model</button>
                    <button disabled={!filePath || modelLocked || saving || !documentReady.current} onClick={() => { setError(''); void save(); }}>Save model</button>
                </div>
                <p className="driving-note" role="status">{saving ? 'Saving model…' : saved ? 'Model saved to file.' : 'Model not saved.'}{' '}
                    {inputSource === 'live' ? 'Live driving leaves model weights unchanged.'
                        : 'Training saves the model after each completed epoch.'}</p>
                {inputSource === 'recorded' && <p className="driving-note">
                        Training uses the observed steps in each clip, aligned every 100 ms. The model always predicts one full {config.actions.planTimesSeconds.length}-step plan
                        starting {recordedReplayIntervalMs(config.runtime.controlIntervalMs)} ms after the input frame.
                    </p>}
            </section>
            {inputSource === 'recorded' && recordedEvaluation && <RecordedClipEvaluationPanel evaluation={recordedEvaluation} />}
    </>;
    const sharedOutput = <section className="driving-card driving-shared-output" aria-label="Shared vJoy output">
                <div className="driving-card-title"><h2>Steering wheel (vJoy)</h2><span>{connected ? 'Connected' : 'Disconnected'}</span></div>
                <p>Shared output for human and AI driving. Steering, pedals and shifts use one set of simulator bindings.</p>
                <div className="driving-output-options">
                    <label htmlFor="driving-device">vJoy device</label>
                    <select id="driving-device" value={deviceId} disabled={connected || connecting || disconnecting || installingPreset}
                        onChange={(event) => { setDeviceId(Number(event.target.value)); setAccPreset(null); }}>
                        {vJoyDevices.map((id) => <option key={id} value={id}>{id}</option>)}
                    </select>
                </div>
                <p>Bind vJoy X → steering, Y → throttle, Z → brake, button 1 → shift up, and button 2 → shift down in the simulator.</p>
                <p className="driving-note">In Assetto Corsa, select Wheel. If several devices say “vJoy Device”, use the timed tests below to bind all five controls to vJoy {deviceId}. AC’s controller numbers can differ from vJoy IDs. Save the setup and restart the session.</p>
                <p className="driving-note">vJoy is included with the Windows installer. Restart Windows if setup requests it, then enable X, Y, Z and at least 2 buttons on the selected device in Configure vJoy. In iRacing, use Configure Controls or Settings → Driving → Input Calibration.</p>
                <div className="driving-buttons"><button onClick={() => { void installAccPreset(); }}
                    disabled={installingPreset || connecting || disconnecting || running || !!acCycle || Boolean(testTimer.current)}>
                    {installingPreset ? 'Installing ACC preset…' : 'Install ACC preset'}</button></div>
                <p className="driving-note">For ACC, save your current controls, install the training preset, then load it in Options → Controls → Wheel. This automatically maps steering, throttle, brake, shift up (button 1), and shift down (button 2) on the selected vJoy device. If the preset is missing, restart ACC. Keep this preset loaded for controller takeover during live driving.</p>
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
                    {TEST_CONTROLS.map(({ key, label, value }) => <button key={key} disabled={!connected || running || !!acCycle || testMode.current === 'timed'}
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
                        disabled={!connected || running || !!acCycle || Boolean(testTimer.current)} onClick={() => timedTest(control)}>Test {control.label} in 5 seconds</button>)}
                </div>
                <p className="driving-note">Use timed tests in the simulator’s controls setup: switch windows during the 5-second countdown. Axes stay active for 10 seconds; shift buttons press once for 0.3 seconds, then release. Pedal tests use the full range. For iRacing steering calibration, test full left, full right, then center; use 20% left for its 90° step with a 900° range.</p>
                {testStatus && <p role="status">{testStatus}</p>}
                <p className="driving-note">Verify the simulator’s input meters before driving. Stop or Escape in this app cancels tests. When driving, the AI follows the current plan while Track Vision processes the next frame. Missing or invalid inputs return AI controls to neutral until inputs recover. Human driving stays available during input interruptions.</p>
            </section>;
    const observationCards = <>
            <section className="driving-card driving-live-inputs" aria-label="AI observation inputs">
                <h2>AI observation inputs</h2>
                <p>{inputSource === 'live' ? 'Start live telemetry and check that Live Map shows the circuit centerline. Then select Share game screen in the Live Session recording bar.'
                    : 'Video frames pair with the most recent telemetry sample at or before their timestamp. Training uses the centerline from the circuit map that matches the recording.'}</p>
                {inputSource === 'recorded' && <button disabled={!recordedSession || replaying || viewerBusy || initializingGpu}
                    onClick={() => setMapAttempt((attempt) => attempt + 1)}>Reload recorded maps</button>}
                <div className="driving-input-status" data-ready={Boolean(observation)}>{observation ? 'Current frame ready' : inputs.error}</div>
                <div className="driving-aggression">
                    <div><label htmlFor="driving-aggression">Driving caution</label><output htmlFor="driving-aggression">{aggression}%</output></div>
                    <input id="driving-aggression" type="range" min="0" max="100" step="1" value={aggression} disabled={modelLocked}
                        aria-describedby="driving-aggression-meaning" onChange={(event) => changeAggression(Number(event.target.value))} />
                    <div className="driving-aggression-scale"><span>0% · Aggressive</span><span>50% · Balanced</span><span>100% · Cautious</span></div>
                    <p id="driving-aggression-meaning">{aggression === 0
                        ? 'No penalty for braking or applying throttle while steering.'
                        : `Braking or applying throttle while steering incurs ${aggression}% of the maximum penalty.`}
                        {inputSource === 'recorded' && ' This penalty affects sample ranks for every training method.'}
                        {inputSource === 'recorded' && !usesRewards && ' Imitation learning copies recorded controls without this penalty in its loss.'}</p>
                    <button disabled={modelLocked} onClick={() => changeAggression(50)}>Reset to 50%</button>
                </div>
                <dl className="driving-details">
                    <dt>Game / car</dt><dd>{observation ? `${observation.context.game} / ${observation.context.car}` : 'Waiting'}</dd>
                    <dt>Map</dt><dd>{observation?.context.map ?? 'Waiting'}</dd>
                    <dt>Centerline</dt><dd>{observation
                        ? <>{centerlineSamples} samples behind · {centerlineSamples} samples ahead</> : 'Waiting'}</dd>
                    <dt>Speed</dt><dd>{observation ? `${observation.speed.toFixed(1)} km/h` : '—'}</dd>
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
                    <dt>Vision and telemetry history</dt><dd>{observationHistory}</dd>
                    <dt>Model compute</dt><dd>{initializingGpu ? 'Preparing GPU…' : 'WebGPU · visual encoder, GRU and training'}</dd>
                </dl>
                <CenterlineObservation observation={observation} config={config} />
                <p className="driving-note">Each frame pairs layered segmentation and relative depth with the telemetry captured at the same time.</p>
            </section>
            {inputSource === 'live' && <section className="driving-card" aria-label="Reward signal">
                <h2>Reward signal</h2>
                <p className="driving-note">Episode reward includes penalties for steering and pedal overlap, control changes and reverse requests.
                    These penalties stay out of the critic’s training targets.</p>
                <dl className="driving-rewards">
                    <div><dt>Steering and pedal overlap penalty</dt><dd>{state.reward?.steeringPedal ?? 0}</dd>
                        <p>The penalty increases with steering angle, brake or throttle input, and the time they overlap.</p>
                    </div>
                    <div><dt>Normalized position progress</dt><dd>{lapPosition == null ? '—' : state.reward?.progress ?? 0}</dd></div>
                    <div><dt>Steering-change penalty</dt><dd>{state.reward?.steeringChange ?? 0}</dd>
                        <p>This penalty applies only when you reverse steering direction or resume turning after a pause.</p>
                    </div>
                    <div><dt>Pedal-change penalty</dt><dd>{state.reward?.pedalChange ?? 0}</dd>
                        <p>One pedal value runs from full brake through neutral to full throttle. A reversal costs reward only if it follows another reversal by less than {DRIVING_REWARD.pedalReversalWindowMs} ms. Faster movements cost more.</p>
                    </div>
                    <div><dt>Reverse request penalty</dt><dd>{state.reward?.highGearReverse ?? 0}</dd>
                        <p>Costs {DRIVING_REWARD.highGearReversePerSecond} point per second while the AI requests reverse and telemetry shows second gear or higher.</p>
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
                snapshot={inputDelays} />}
    </>;
    const panel = (id: TrainingPanel, content: React.ReactNode) => {
        const { title, description } = TRAINING_PANELS[id];
        const expanded = panels.includes(id);
        const live = inputSource === 'live' && id !== 'recorded';
        const lastControl = expanded && (id === 'ai' || id === 'human') && !(humanOpen && aiOpen);
        const locked = sessionLocked && (!live || lastControl || (id === 'ac' && acBusy));
        const region = `driving-session-${id}`;
        return <div className="driving-session">
            <h2><button type="button" className="driving-session-toggle" disabled={locked}
                aria-expanded={expanded} aria-controls={region} aria-labelledby={region + '-title'} aria-describedby={region + '-description'}
                onClick={() => selectPanels(expanded ? panels.filter(item => item !== id) : live ? [...panels, id] : [id])}>
                <span id={region + '-title'}>{title}</span>
                <span id={region + '-description'}>{description}</span>
                <ChevronDownIcon aria-hidden="true" />
            </button></h2>
            <div id={region} role="region" aria-labelledby={region + '-title'} hidden={!expanded}>{content}</div>
        </div>;
    };
    return <section className="driving-training" aria-label="AI Self-Driving Training">
        <header className="driving-training-header">
            <div><span className="driving-eyebrow">SIMULATOR LAB</span><h1>AI Self-Driving Training</h1></div>
        </header>
        {controlsOpen && sessionStatus}
        {/* Keep the physical controller reader mounted for takeover while the AI drives. */}
        {panel('human', (controlsOpen || !!acCycle || running) && <ManualDrivingControls ref={manualControls} connected={connected} running={running}
            source={state.source} testing={Boolean(testMode.current) || (!!acCycle && !running)}
            aiActive={aiActive} aiReady={aiReady} onSourceChange={changeSource} />)}
        {panel('ai', aiOpen && modelCards)}
        {controlsOpen && sharedOutput}
        {panel('live', panels.includes('live') && <>
            {!controlsOpen && sessionStatus}
            <button className="driving-open-live" onClick={onOpenLiveSession}>Open Live Session</button>
            <div className="driving-grid">{observationCards}</div>
        </>)}
        {panel('ac', <>
            {panels.length === 1 && panels.includes('ac') && error && <p className="driving-error" role="alert">{error}</p>}
            <AcSessionTraining workingFolder={workingFolder} driver={loop.current} liveVision={liveVision} onBusyChange={setAcRecording}
                automatic={{ blocker: automaticBlocker, cycle: acCycle, start: startAutomatic, stop: stopLive,
                    stopping: Boolean(acRun.current?.signal.aborted),
                    status: replaying ? replayStatus : initializingGpu ? 'Loading model…' : state.status }}
                onExport={(folder, annotation) => {
                    recordedViewer.current?.openExport(folder, annotation);
                    selectPanels(['recorded']);
                }} />
            {!!acCycle && replaying && <RecordedTrainingProgress progress={stages.progress} />}
        </>)}
        {panel('recorded', <>
            {inputSource === 'recorded' && sessionStatus}
            <div className="driving-grid">
                <RecordedFrameViewer ref={recordedViewer} configuration={config}
                    active={inputSource === 'recorded'} workingFolderPath={workingFolder}
                    disabled={replaying || initializingGpu || fileBusy} trainingPickerContainer={trainingPickerContainer}
                    onFrame={updateRecordedFrame} onBusyChange={setViewerBusy} onReplayReadyChange={setReplayReady}
                    onAnnotationSaved={clearReplaySelectionResults}
                    onReplaySelectionChange={clearReplaySelectionResults} onWorkingFolderChange={setWorkingFolder} />
                {inputSource === 'recorded' && modelCards}
                {inputSource === 'recorded' && observationCards}
            </div>
        </>)}
    </section>;
}
