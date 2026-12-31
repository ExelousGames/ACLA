import React, { useContext } from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { DesktopGame } from 'contexts/DesktopGameContext';
import { RecordingState } from 'views/live-session/recording-state';
import {
    getPersistedLiveSessionDraft,
    LIVE_SESSION_DRAFT_STORAGE_KEY,
    savePersistedLiveSessionDraft,
} from '../live-session-draft-storage';
import { PERSISTED_LIVE_SESSION_DRAFT_VERSION, RecordingStartResult } from '../live-session-types';
import { LiveSessionContext, LiveSessionProvider } from '../LiveSessionContext';
import { getPersistedLiveSessionAnalysis, savePersistedLiveSessionAnalysis } from '../live-session-analysis-storage';
import { createLiveSessionAnalysisResultPage } from '../live-session-analysis-results';
import {
    liveTelemetryStore,
    useCommittedSampleCount,
    useTelemetrySampleIndex,
} from '../live-telemetry-store';

const telemetryPath = 'C:\\Users\\driver\\AppData\\Roaming\\Kestrel\\acla-temp\\telemetry_live_1.jsonl';
let recordedFileHandler: ((event: any) => void) | null = null;
let recordingViewHandler: ((event: any) => void) | null = null;

const saveDraft = (ownerEmail: string, lastRuntimeState: RecordingState, sampleCount = 42) => {
    savePersistedLiveSessionDraft({
        version: PERSISTED_LIVE_SESSION_DRAFT_VERSION,
        ownerEmail,
        sessionGame: 'acc',
        recordingMetadata: {
            sessionName: 'Friday Practice',
            mapName: 'Monza',
            carName: 'GT3',
            gameRecordedFrom: 'acc',
        },
        telemetryFilePath: telemetryPath,
        recordedSampleCount: sampleCount,
        lastRuntimeState,
        updatedAt: '2026-08-07T12:00:00.000Z',
    });
};

const RuntimeProbe = () => {
    const runtime = useContext(LiveSessionContext);
    const recordedSampleCount = useCommittedSampleCount();
    return (
        <>
            <output data-testid="game">{runtime.sessionGame || 'none'}</output>
            <output data-testid="state">{runtime.recordingState}</output>
            <output data-testid="name">{runtime.recordingMetadata?.sessionName || 'none'}</output>
            <output data-testid="track">{runtime.staticData.Static_track}</output>
            <output data-testid="car">{runtime.staticData.Static_car_model}</output>
            <output data-testid="samples">{recordedSampleCount}</output>
            <output data-testid="file">{runtime.recordingFileKey || 'none'}</output>
            <output data-testid="restoration">{runtime.restorationStatus}</output>
            <output data-testid="analysis-count">{runtime.analysisResultPages.length}</output>
        </>
    );
};

const RecordingHarness = ({ game = 'acc', stopVideo }: { game?: DesktopGame; stopVideo?: () => Promise<void> }) => {
    const runtime = useContext(LiveSessionContext);
    const sampleIndex = useTelemetrySampleIndex();
    return (
        <>
            <output data-testid="harness-game">{runtime.sessionGame || 'none'}</output>
            <output data-testid="harness-active">{String(runtime.recordingActive)}</output>
            <output data-testid="harness-sample-index">{sampleIndex}</output>
            <button type="button" onClick={() => runtime.startLiveSession(game)}>Start</button>
            <button type="button" onClick={runtime.endLiveSession}>End</button>
            <button type="button" onClick={() => runtime.setRecordingMetadata({
                sessionName: 'New Run',
                mapName: '',
                carName: '',
                gameRecordedFrom: game,
            })}>Metadata</button>
            <button type="button" onClick={() => { void runtime.startRecordingSession(game, stopVideo); }}>Record</button>
            <button type="button" onClick={() => { void runtime.stopRecordingSession(); }}>Stop</button>
        </>
    );
};

const ClearDraftHarness = () => {
    const runtime = useContext(LiveSessionContext);
    return (
        <>
            <output data-testid="clear-restoration">{runtime.restorationStatus}</output>
            <output data-testid="clear-page-count">{runtime.analysisResultPages.length}</output>
            <button type="button" onClick={() => runtime.appendAnalysisResultPage({
                baseline: {
                    id: 'baseline-before-discard',
                    lap_id: 1,
                    lap_time_ms: null,
                    captured_at: 1,
                    track: 'Monza',
                    car: 'GT3',
                    sample_count: 1,
                },
                elements: [{ id: 'result-before-discard', labels: [{ label_name: 'MSP', start_index: 0, end_index: 1 }] }],
            })}>Add page</button>
            <button type="button" onClick={runtime.clearPersistedDraft}>Clear draft</button>
        </>
    );
};

describe('live session draft persistence', () => {
    beforeEach(() => {
        liveTelemetryStore.resetSession();
        window.localStorage.clear();
        recordedFileHandler = null;
        recordingViewHandler = null;
        Object.defineProperty(window, 'electronAPI', {
            configurable: true,
            value: {
                onRecordingViewUpdate: jest.fn((handler) => {
                    recordingViewHandler = handler;
                    return jest.fn();
                }),
                onRecordingSessionEnded: jest.fn().mockReturnValue(jest.fn()),
                startRecordingSession: jest.fn().mockResolvedValue({
                    ok: true,
                    game: 'acc',
                    filePath: telemetryPath,
                    startedAt: 1,
                }),
                stopRecordingSession: jest.fn().mockResolvedValue({
                    game: 'acc',
                    filePath: telemetryPath,
                    writtenSamples: 1,
                }),
                onRecordedFileReadEvent: jest.fn((handler) => {
                    recordedFileHandler = handler;
                    return jest.fn();
                }),
                startRecordedFileRead: jest.fn().mockImplementation(async () => {
                    recordedFileHandler?.({
                        type: 'complete',
                        readId: 'read-1',
                        format: 'standard-flat',
                        game: 'acc',
                        rowCount: 42,
                        totalBytes: 1024,
                    });
                    return { readId: 'read-1' };
                }),
            },
        });
    });

    it.each([
        RecordingState.RECORDING,
        RecordingState.HOLDING,
        RecordingState.RESUME_READY,
        RecordingState.UPLOAD_READY,
    ])('restores a %s draft immediately without reading telemetry or restarting live processes', (lastRuntimeState) => {
        saveDraft('Driver@Example.com', lastRuntimeState);
        const page = createLiveSessionAnalysisResultPage({
            baseline: {
                id: 'saved-baseline', lap_id: 1, lap_time_ms: null,
                captured_at: 1, track: 'Monza', car: 'GT3', sample_count: 42,
            },
            elements: [{ id: 'saved-result', labels: [{ label_name: 'MSP', start_index: 0, end_index: 1 }] }],
        });
        savePersistedLiveSessionAnalysis('Driver@Example.com', { pages: [page], activePageId: page.id });
        (window.electronAPI.startRecordedFileRead as jest.Mock).mockReturnValue(new Promise(() => {}));

        render(<LiveSessionProvider ownerEmail=" driver@example.com "><RuntimeProbe /></LiveSessionProvider>);

        expect(screen.getByTestId('restoration')).toHaveTextContent('restored');
        expect(screen.getByTestId('game')).toHaveTextContent('acc');
        expect(screen.getByTestId('state')).toHaveTextContent('UPLOAD_READY');
        expect(screen.getByTestId('name')).toHaveTextContent('Friday Practice');
        expect(screen.getByTestId('samples')).toHaveTextContent('42');
        expect(screen.getByTestId('file')).toHaveTextContent(telemetryPath);
        expect(screen.getByTestId('analysis-count')).toHaveTextContent('1');
        expect(window.electronAPI.startRecordingSession).not.toHaveBeenCalled();
        expect(window.electronAPI.startRecordedFileRead).not.toHaveBeenCalled();
        expect(window.electronAPI.onRecordedFileReadEvent).not.toHaveBeenCalled();
    });

    it('ignores another account draft without deleting it', async () => {
        saveDraft('first@example.com', RecordingState.RECORDING);

        render(<LiveSessionProvider ownerEmail="second@example.com"><RuntimeProbe /></LiveSessionProvider>);

        await waitFor(() => expect(screen.getByTestId('restoration')).toHaveTextContent('not-found'));
        expect(screen.getByTestId('game')).toHaveTextContent('none');
        expect(getPersistedLiveSessionDraft('first@example.com')).not.toBeNull();
        expect(JSON.parse(window.localStorage.getItem(LIVE_SESSION_DRAFT_STORAGE_KEY) || '{}').drafts['first@example.com'])
            .toBeDefined();
    });

    it('restores a draft without checking whether its recording file is readable', () => {
        saveDraft('driver@example.com', RecordingState.HOLDING);
        (window.electronAPI.startRecordedFileRead as jest.Mock).mockRejectedValue(new Error('ENOENT'));

        render(<LiveSessionProvider ownerEmail="driver@example.com"><RuntimeProbe /></LiveSessionProvider>);

        expect(screen.getByTestId('restoration')).toHaveTextContent('restored');
        expect(screen.getByTestId('game')).toHaveTextContent('acc');
        expect(screen.getByTestId('state')).toHaveTextContent('UPLOAD_READY');
        expect(window.electronAPI.startRecordedFileRead).not.toHaveBeenCalled();
        expect(getPersistedLiveSessionDraft('driver@example.com')).not.toBeNull();
    });

    it('restores a draft with a zero saved sample count without inspecting its telemetry', () => {
        saveDraft('driver@example.com', RecordingState.RECORDING, 0);

        render(<LiveSessionProvider ownerEmail="driver@example.com"><RuntimeProbe /></LiveSessionProvider>);

        expect(screen.getByTestId('restoration')).toHaveTextContent('restored');
        expect(screen.getByTestId('state')).toHaveTextContent('UPLOAD_READY');
        expect(screen.getByTestId('samples')).toHaveTextContent('0');
        expect(window.electronAPI.startRecordedFileRead).not.toHaveBeenCalled();
    });

    it('keeps analysis history while terminally clearing the recording draft', async () => {
        saveDraft('driver@example.com', RecordingState.UPLOAD_READY);
        const view = render(
            <LiveSessionProvider ownerEmail="driver@example.com">
                <ClearDraftHarness />
            </LiveSessionProvider>,
        );
        await waitFor(() => expect(screen.getByTestId('clear-restoration')).toHaveTextContent('restored'));

        fireEvent.click(screen.getByRole('button', { name: 'Add page' }));
        expect(screen.getByTestId('clear-page-count')).toHaveTextContent('1');
        fireEvent.click(screen.getByRole('button', { name: 'Clear draft' }));
        expect(screen.getByTestId('clear-page-count')).toHaveTextContent('1');
        view.unmount();

        expect(getPersistedLiveSessionDraft('driver@example.com')).toBeNull();
        expect(getPersistedLiveSessionAnalysis('driver@example.com').pages).toHaveLength(1);
    });

    it.each(['ac', 'acc'] as const)('restores %s track and car after recording stops without opening the upload dialog', async (game) => {
        (window.electronAPI.startRecordingSession as jest.Mock).mockResolvedValue({
            ok: true, game, filePath: telemetryPath, startedAt: 1,
        });
        (window.electronAPI.stopRecordingSession as jest.Mock).mockResolvedValue({
            game, filePath: telemetryPath, writtenSamples: 1,
        });
        const view = render(
            <LiveSessionProvider ownerEmail="Driver@Example.com">
                <RecordingHarness game={game} />
            </LiveSessionProvider>,
        );
        await waitFor(() => expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled());
        fireEvent.click(screen.getByRole('button', { name: 'Start' }));
        await waitFor(() => expect(screen.getByTestId('harness-game').textContent).toBe(game));
        fireEvent.click(screen.getByRole('button', { name: 'Record' }));
        await waitFor(() => expect(window.electronAPI.startRecordingSession).toHaveBeenCalledWith({ game }));
        fireEvent.click(screen.getByRole('button', { name: 'Metadata' }));
        act(() => {
            recordingViewHandler?.({
                type: 'frame',
                game,
                sample: { Graphics_status: 2, Physics_speed_kmh: 120, Static_track: 'spa', Static_car_model: 'ferrari' },
                sequence: 1,
                committedSequence: 1,
                committedCount: 1,
            });
        });

        expect(getPersistedLiveSessionDraft('driver@example.com')).toMatchObject({
            recordedSampleCount: 1,
            recordingMetadata: { mapName: 'spa', carName: 'ferrari' },
        });
        expect(liveTelemetryStore.getSnapshot().currentTelemetry).toMatchObject({ Physics_speed_kmh: 120, Static_track: 'spa' });
        fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
        await waitFor(() => expect(screen.getByTestId('harness-active')).toHaveTextContent('false'));
        expect(getPersistedLiveSessionDraft('driver@example.com')).toMatchObject({
            sessionGame: game,
            recordingMetadata: { gameRecordedFrom: game },
            telemetryFilePath: telemetryPath,
            lastRuntimeState: RecordingState.UPLOAD_READY,
        });
        view.unmount();
        render(<LiveSessionProvider ownerEmail="driver@example.com"><RuntimeProbe /></LiveSessionProvider>);
        expect(screen.getByTestId('track')).toHaveTextContent('spa');
        expect(screen.getByTestId('car')).toHaveTextContent('ferrari');
    });

    it('keeps AC recording through pause and replay, then finalizes video once before stopping on OFF', async () => {
        let finishVideo!: () => void;
        const stopVideo = jest.fn(() => new Promise<void>((resolve) => { finishVideo = resolve; }));
        (window.electronAPI.startRecordingSession as jest.Mock).mockResolvedValue({
            ok: true, game: 'ac', filePath: telemetryPath, startedAt: 1,
        });
        (window.electronAPI.stopRecordingSession as jest.Mock).mockResolvedValue({
            game: 'ac', filePath: telemetryPath, writtenSamples: 2,
        });
        render(<LiveSessionProvider ownerEmail="driver@example.com">
            <RecordingHarness game="ac" stopVideo={stopVideo} />
            <RuntimeProbe />
        </LiveSessionProvider>);
        fireEvent.click(screen.getByRole('button', { name: 'Start' }));
        fireEvent.click(screen.getByRole('button', { name: 'Record' }));
        await waitFor(() => expect(screen.getByTestId('state')).toHaveTextContent('RECORDING'));
        expect(window.electronAPI.startRecordingSession).toHaveBeenCalledWith({ game: 'ac', video: true });
        let sequence = 0;
        const emit = (status: number) => recordingViewHandler?.({
            type: 'frame', game: 'ac', sample: { Graphics_status: status },
            sequence: ++sequence, committedSequence: 0, committedCount: 0,
        });
        await act(async () => { [2, 3, 1, 2].forEach(emit); });
        expect(stopVideo).not.toHaveBeenCalled();
        expect(window.electronAPI.stopRecordingSession).not.toHaveBeenCalled();
        await act(async () => { emit(0); emit(0); });
        expect(stopVideo).toHaveBeenCalledTimes(1);
        expect(window.electronAPI.stopRecordingSession).not.toHaveBeenCalled();
        await act(async () => { finishVideo(); });
        expect(window.electronAPI.stopRecordingSession).toHaveBeenCalledTimes(1);
        expect(screen.getByTestId('state')).toHaveTextContent('UPLOAD_READY');
        expect(screen.getByTestId('samples')).toHaveTextContent('2');
    });

    it('aligns recording view updates to writer row indexes', async () => {
        render(
            <LiveSessionProvider ownerEmail="driver@example.com">
                <RecordingHarness />
            </LiveSessionProvider>,
        );
        fireEvent.click(screen.getByRole('button', { name: 'Start' }));
        await waitFor(() => expect(screen.getByTestId('harness-game')).toHaveTextContent('acc'));

        fireEvent.click(screen.getByRole('button', { name: 'Record' }));
        await waitFor(() => expect(screen.getByTestId('harness-sample-index')).toHaveTextContent('-1'));
        act(() => {
            recordingViewHandler?.({
                type: 'frame',
                game: 'acc',
                sample: { Physics_speed_kmh: 120 },
                sequence: 1,
                committedSequence: 0,
                committedCount: 0,
            });
        });

        expect(screen.getByTestId('harness-sample-index')).toHaveTextContent('0');
    });

    it('waits for in-flight recording startup before stopping and resetting the session', async () => {
        let resolveStart!: (result: RecordingStartResult) => void;
        const startPromise = new Promise<RecordingStartResult>((resolve) => {
            resolveStart = resolve;
        });
        (window.electronAPI.startRecordingSession as jest.Mock).mockReturnValue(startPromise);

        render(
            <LiveSessionProvider ownerEmail="driver@example.com">
                <RecordingHarness />
            </LiveSessionProvider>,
        );
        fireEvent.click(screen.getByRole('button', { name: 'Start' }));
        await waitFor(() => expect(screen.getByTestId('harness-game')).toHaveTextContent('acc'));

        fireEvent.click(screen.getByRole('button', { name: 'Record' }));
        await waitFor(() => expect(window.electronAPI.startRecordingSession).toHaveBeenCalledWith({ game: 'acc' }));
        expect(screen.getByTestId('harness-active')).toHaveTextContent('true');

        fireEvent.click(screen.getByRole('button', { name: 'End' }));
        expect(window.electronAPI.stopRecordingSession).not.toHaveBeenCalled();

        resolveStart({
            ok: true,
            game: 'acc',
            filePath: telemetryPath,
            startedAt: 1,
        });

        await waitFor(() => expect(window.electronAPI.stopRecordingSession).toHaveBeenCalledTimes(1));
        await waitFor(() => expect(screen.getByTestId('harness-game')).toHaveTextContent('none'));
        expect(screen.getByTestId('harness-active')).toHaveTextContent('false');
    });
});
