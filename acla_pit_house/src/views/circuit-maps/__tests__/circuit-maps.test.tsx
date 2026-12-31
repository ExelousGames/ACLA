import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import CircuitMaps from '../circuit-maps';
import apiService from 'services/api.service';
import type { LiveSessionRuntime, RecordedFileReadEvent } from 'views/live-session/live-session-types';
import {
    OPERATION_COMPONENT_NAMES,
    OperationComponentRefProvider,
    useRegisterOperationComponentRef,
} from 'contexts/OperationComponentRefContext';
import { ACC_STATUS } from 'data/live-analysis/live-map-data';
import { RecordingState } from 'views/live-session/recording-state';
import { liveTelemetryStore } from 'views/live-session/live-telemetry-store';

const mockRefreshCircuitMaps = jest.fn();
const mockUpsertCachedCircuitMap = jest.fn();
const mockRemoveCachedCircuitMap = jest.fn();

jest.mock('radix-ui/internal', () => jest.requireActual('radix-ui/dist/internal.js'), { virtual: true });

jest.mock('@radix-ui/themes', () => ({
    AlertDialog: jest.requireActual('@radix-ui/themes').AlertDialog,
    CheckboxGroup: jest.requireActual('@radix-ui/themes').CheckboxGroup,
    Tabs: jest.requireActual('radix-ui').Tabs,
    Badge: ({ children, ...props }: any) => <span {...props}>{children}</span>,
    Box: require('react').forwardRef(({ children, ...props }: any, ref: any) => <div ref={ref} {...props}>{children}</div>),
    Button: ({ children, ...props }: any) => <button {...props}>{children}</button>,
    Flex: ({ children, ...props }: any) => <div {...props}>{children}</div>,
    Heading: ({ children, ...props }: any) => <h2 {...props}>{children}</h2>,
    Spinner: () => <span>Loading</span>,
    Text: ({ children, ...props }: any) => <span {...props}>{children}</span>,
    TextField: {
        Root: ({ value, onChange, placeholder, ...props }: any) => (
            <input aria-label={placeholder} placeholder={placeholder} value={value} onChange={onChange} {...props} />
        ),
    },
    Select: {
        Root: ({ value, onValueChange, children, disabled }: any) => (
            <select value={value} disabled={disabled} onChange={(event) => onValueChange(event.target.value)}
                aria-label={require('react').Children.toArray(children).find((child: any) => child.props['aria-label'])?.props['aria-label']}>
                {children}
            </select>
        ),
        Trigger: ({ placeholder }: any) => placeholder ? <option value="" disabled>{placeholder}</option> : null,
        Content: ({ children }: any) => <>{children}</>,
        Item: ({ value, children }: any) => <option value={value}>{children}</option>,
    },
}));

jest.mock('@radix-ui/react-icons', () => ({
    CheckIcon: () => <span>Check</span>,
    Cross2Icon: () => <span>Close</span>,
    PauseIcon: () => <span>Pause</span>,
    PlayIcon: () => <span>Play</span>,
    PlusIcon: () => <span>Plus</span>,
    ReloadIcon: () => <span>Reload</span>,
    TrashIcon: () => <span>Trash</span>,
}));

jest.mock('services/api.service', () => ({
    __esModule: true,
    default: {
        get: jest.fn(),
        post: jest.fn(),
        put: jest.fn(),
        delete: jest.fn(),
    },
}));

jest.mock('contexts/CircuitMapsContext', () => ({
    useCircuitMaps: () => ({
        refreshCircuitMaps: mockRefreshCircuitMaps,
        upsertCachedCircuitMap: mockUpsertCachedCircuitMap,
        removeCachedCircuitMap: mockRemoveCachedCircuitMap,
    }),
}));

const mockedApi = apiService as jest.Mocked<typeof apiService>;
const imported = { filePath: 'C:\\temp\\circuit.jsonl', fileName: 'spa.ibt', rowCount: 2, track: 'spa - grandprix', car: 'GT3' };
let readListener: (event: RecordedFileReadEvent) => void;
const importedRow = {
    Static_track: imported.track,
    Graphics_status: 2, Graphics_normalized_car_position: 0.25,
    Graphics_player_car_id: 63, Graphics_car_id: [63, -1],
    Graphics_car_coordinates: [{ x: 10, y: 2, z: 30 }, { x: 0, y: 0, z: 0 }],
};
const finishImportRead = (rows = [importedRow, importedRow]) => {
    readListener({ type: 'chunk', readId: 'map-read', rows });
    readListener({ type: 'complete', readId: 'map-read', game: 'iracing', format: 'standard-flat', rowCount: rows.length, totalBytes: 200 });
};

const openIRacingImport = async () => {
    await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'iracing');
    await userEvent.click(screen.getByRole('button', { name: /open .ibt file/i }));
    await waitFor(() => expect(window.electronAPI.startRecordedFileRead).toHaveBeenCalledWith({
        filePath: imported.filePath, game: 'iracing', purpose: 'consume',
    }));
};

const selectCaptureMode = async (mode: string) => {
    await userEvent.click(screen.getByRole('tab', { name: mode === 'middle_line' ? 'Centerline Map' : 'Bounded Map' }));
    await userEvent.selectOptions(screen.getAllByRole('combobox')[1], mode);
};

const baseContext: LiveSessionRuntime = {
    sessionGame: null,
    staticData: {},
    recordingState: RecordingState.CHECKING,
    recordingMetadata: null,
    recordingFileKey: null,
    recordingActive: false,
    recordingGame: null,
    restorationStatus: 'idle',
    recorderControl: null,
    analysisResultPages: [],
    activeAnalysisResultPageId: null,
    getNextCorner: jest.fn(() => null),
    getLiveSessionSnapshot: jest.fn(() => ({
        status: 'empty',
        track: '',
        car: '',
        current_lap: 0,
        completed_laps: 0,
        normalized_position: 0,
        sample_count: 0,
        live_session_type: 'unknown',
        completed_lap_count: 0,
    })),
    startLiveSession: jest.fn(),
    endLiveSession: jest.fn(),
    setRecordingMetadata: jest.fn(),
    transitionRecordingState: jest.fn(),
    startRecordingSession: jest.fn(),
    stopRecordingSession: jest.fn(),
    streamRecordedTelemetry: jest.fn(),
    clearRecordingSession: jest.fn(),
    clearPersistedDraft: jest.fn(),
    registerRecorderControl: jest.fn(),
    appendAnalysisResultPage: jest.fn(),
    selectAnalysisResultPage: jest.fn(),
    updateActiveAnalysisResultPage: jest.fn(),
};

const LiveSessionReference = ({ snapshot }: { snapshot: LiveSessionRuntime }) => {
    const snapshotRef = React.useRef(snapshot);
    snapshotRef.current = snapshot;
    const componentRef = React.useRef<any>(null);
    if (componentRef.current === null) {
        componentRef.current = {
            getComponentName: () => OPERATION_COMPONENT_NAMES.LIVE_SESSION,
            getAssistantSnapshot: () => snapshotRef.current,
            subscribeAssistantSnapshot: () => () => undefined,
        };
    }
    useRegisterOperationComponentRef(componentRef);
    return null;
};

const renderCircuitMaps = (context: Partial<LiveSessionRuntime> = {}) => (
    render(
        <OperationComponentRefProvider>
            <LiveSessionReference snapshot={{ ...baseContext, ...context }} />
            <CircuitMaps />
        </OperationComponentRefProvider>
    )
);

const canvasPointer = (canvas: HTMLElement, type: string, clientX: number, clientY: number, pointerId = 1, button = 0) => {
    const event = new MouseEvent(type, { bubbles: true, clientX, clientY, button });
    Object.defineProperty(event, 'pointerId', { value: pointerId });
    fireEvent(canvas, event);
};

const clickCanvas = (canvas: HTMLElement, clientX: number, clientY: number) => {
    canvasPointer(canvas, 'pointerdown', clientX, clientY);
    canvasPointer(canvas, 'pointerup', clientX, clientY);
};

const dragCanvas = (canvas: HTMLElement, startX: number, startY: number, endX: number, endY: number) => {
    canvasPointer(canvas, 'pointerdown', startX, startY);
    canvasPointer(canvas, 'pointermove', endX, endY);
    canvasPointer(canvas, 'pointerup', endX, endY);
};

describe('CircuitMaps', () => {
    beforeEach(() => {
        liveTelemetryStore.resetSession();
        jest.clearAllMocks();
        mockedApi.get.mockResolvedValue({ data: { list: [] }, status: 200 } as any);
        mockedApi.post.mockResolvedValue({ data: { id: 'map-1' }, status: 201 } as any);
        mockedApi.put.mockResolvedValue({ data: {}, status: 200 } as any);
        mockedApi.delete.mockReset().mockResolvedValue({ data: undefined, status: 204 } as any);
        mockRefreshCircuitMaps.mockResolvedValue([]);
        window.electronAPI = {
            importLocalIRacingTelemetry: jest.fn().mockResolvedValue(imported),
            onRecordedFileReadEvent: jest.fn((callback) => { readListener = callback; return jest.fn(); }),
            startRecordedFileRead: jest.fn().mockResolvedValue({ readId: 'map-read' }),
            cancelRecordedFileRead: jest.fn().mockResolvedValue(undefined),
            deleteTempFile: jest.fn().mockResolvedValue({ success: true }),
        } as any;

        (global as any).ResizeObserver = class {
            observe = jest.fn();
            unobserve = jest.fn();
            disconnect = jest.fn();
        };

        HTMLCanvasElement.prototype.setPointerCapture = jest.fn();
        HTMLCanvasElement.prototype.hasPointerCapture = jest.fn(() => true);
        HTMLCanvasElement.prototype.releasePointerCapture = jest.fn();

        HTMLCanvasElement.prototype.getContext = jest.fn(() => ({
            setTransform: jest.fn(),
            clearRect: jest.fn(),
            fillRect: jest.fn(),
            save: jest.fn(),
            restore: jest.fn(),
            beginPath: jest.fn(),
            moveTo: jest.fn(),
            lineTo: jest.fn(),
            stroke: jest.fn(),
            arc: jest.fn(),
            fill: jest.fn(),
            fillText: jest.fn(),
        })) as any;
    });

    it.each(['left_boundary', 'middle_line', 'right_boundary', 'pit_lane'])('imports converted iRacing driver coordinates into %s and saves the game and track', async (mode) => {
        renderCircuitMaps();
        await selectCaptureMode(mode);
        await openIRacingImport();
        expect(screen.getByRole('button', { name: /save/i })).toBeDisabled();
        expect(screen.getByRole('tab', { name: 'Bounded Map' })).toBeDisabled();
        expect(screen.getByRole('tab', { name: 'Centerline Map' })).toBeDisabled();
        await act(async () => finishImportRead());
        expect(screen.getByLabelText('Circuit name')).toHaveValue(imported.track);
        expect(screen.getByRole('status')).toHaveTextContent('imported 2 driver samples');
        expect(window.electronAPI.deleteTempFile).toHaveBeenCalledWith(imported.filePath);
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.post).toHaveBeenCalledWith('/circuit-map', expect.objectContaining({
            game: 'iracing', circuit_name: imported.track, source_track_key: imported.track,
            samples: expect.objectContaining({ [mode]: [expect.objectContaining({ bin: 250, normalized_position: 0.25, x: 10, y: 2, z: 30, sample_count: 2 })] }),
        })));
        expect(mockUpsertCachedCircuitMap).toHaveBeenCalledWith(expect.objectContaining({ game: 'iracing' }));
        expect(mockRefreshCircuitMaps).toHaveBeenCalledWith('iracing');
        expect(mockedApi.get).toHaveBeenCalledWith('/circuit-map/list', { game: 'iracing' });
    });

    it('leaves a draft unchanged when file selection is cancelled', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => finishImportRead());
        (window.electronAPI.importLocalIRacingTelemetry as jest.Mock).mockResolvedValue(null);
        await userEvent.clear(screen.getByLabelText('Circuit name'));
        await userEvent.type(screen.getByLabelText('Circuit name'), 'My draft');
        await userEvent.click(screen.getByRole('button', { name: /open .ibt file/i }));
        await waitFor(() => expect(screen.getByRole('button', { name: /open .ibt file/i })).toBeEnabled());
        expect(screen.getByLabelText('Circuit name')).toHaveValue('My draft');
        expect(screen.getByText(/1 samples/)).toBeInTheDocument();
        expect(window.electronAPI.startRecordedFileRead).toHaveBeenCalledTimes(1);
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('reports unusable coordinates and retains the existing draft', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => finishImportRead([{ ...importedRow, Graphics_player_car_id: -1 }]));
        expect(screen.getByRole('alert')).toHaveTextContent('no usable driver coordinates');
        expect(screen.getByText(/0 samples/)).toBeInTheDocument();
        expect(window.electronAPI.deleteTempFile).toHaveBeenCalledWith(imported.filePath);
        expect(screen.getByRole('button', { name: /open .ibt file/i })).toBeEnabled();
    });

    it('reports converter failures and allows retrying', async () => {
        (window.electronAPI.importLocalIRacingTelemetry as jest.Mock).mockRejectedValue(new Error('Invalid iRacing .ibt header.'));
        renderCircuitMaps();
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'iracing');
        await userEvent.click(screen.getByRole('button', { name: /open .ibt file/i }));
        expect(await screen.findByRole('alert')).toHaveTextContent('Invalid iRacing .ibt header.');
        expect(screen.getByRole('button', { name: /open .ibt file/i })).toBeEnabled();
    });

    it('discards partial samples if the telemetry reader fails', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => {
            readListener({ type: 'chunk', readId: 'map-read', rows: [importedRow] });
            readListener({ type: 'error', readId: 'map-read', message: 'Read failed' });
        });
        expect(screen.getByRole('alert')).toHaveTextContent('Read failed');
        expect(screen.getByText(/0 samples/)).toBeInTheDocument();
        expect(window.electronAPI.deleteTempFile).toHaveBeenCalledWith(imported.filePath);
    });

    it('rejects a recording from a different track without changing the map', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => finishImportRead());
        await userEvent.click(screen.getByRole('button', { name: /open .ibt file/i }));
        await waitFor(() => expect(window.electronAPI.startRecordedFileRead).toHaveBeenCalledTimes(2));
        await act(async () => finishImportRead([{ ...importedRow, Static_track: 'monza' }]));
        expect(await screen.findByRole('alert')).toHaveTextContent('different circuit');
        expect(screen.getByLabelText('Circuit name')).toHaveValue(imported.track);
        expect(screen.getByText(`1 samples / ${imported.track}`)).toBeInTheDocument();
        expect(window.electronAPI.cancelRecordedFileRead).toHaveBeenCalledWith('map-read');
    });

    it('uses converted telemetry track fields even when import metadata disagrees', async () => {
        (window.electronAPI.importLocalIRacingTelemetry as jest.Mock).mockResolvedValue({ ...imported, track: 'Metadata Track' });
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => finishImportRead());
        expect(screen.getByLabelText('Circuit name')).toHaveValue(importedRow.Static_track);
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.post).toHaveBeenCalledWith('/circuit-map', expect.objectContaining({
            circuit_name: importedRow.Static_track, source_track_key: importedRow.Static_track,
        })));
    });

    it('retains the track from the first chunk when later rows omit static fields', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => {
            readListener({ type: 'chunk', readId: 'map-read', rows: [importedRow] });
            finishImportRead([{ ...importedRow, Static_track: '' }]);
        });
        expect(screen.getByLabelText('Circuit name')).toHaveValue(importedRow.Static_track);
        expect(screen.getByRole('status')).toHaveTextContent('imported 2 driver samples');
    });

    it('rejects telemetry without a track name instead of falling back to import metadata', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => finishImportRead([{ ...importedRow, Static_track: '' }]));
        expect(screen.getByRole('alert')).toHaveTextContent('no track name in its telemetry');
        expect(screen.getByText('0 samples')).toBeInTheDocument();
        expect(window.electronAPI.deleteTempFile).toHaveBeenCalledWith(imported.filePath);
    });

    it('discards the whole import when the track changes between chunks', async () => {
        renderCircuitMaps();
        await openIRacingImport();
        await act(async () => {
            readListener({ type: 'chunk', readId: 'map-read', rows: [importedRow] });
            finishImportRead([{ ...importedRow, Static_track: 'monza' }]);
        });
        expect(screen.getByRole('alert')).toHaveTextContent('different circuit');
        expect(screen.getByText('0 samples')).toBeInTheDocument();
        expect(screen.getByLabelText('Circuit name')).toHaveValue('');
    });

    it.each(['game', 'new map', 'unmount'])('cancels an active import on %s', async (action) => {
        const view = renderCircuitMaps();
        await openIRacingImport();
        if (action === 'game') await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'acc');
        else if (action === 'new map') await userEvent.click(screen.getByRole('button', { name: /new map/i }));
        else view.unmount();
        await act(async () => finishImportRead());
        expect(window.electronAPI.cancelRecordedFileRead).toHaveBeenCalledWith('map-read');
        expect(window.electronAPI.deleteTempFile).toHaveBeenCalledWith(imported.filePath);
        if (action !== 'unmount') expect(screen.getByText(/0 samples/)).toBeInTheDocument();
    });

    it('cleans up conversion that finishes after resetting the map', async () => {
        let finishConversion!: (value: typeof imported) => void;
        (window.electronAPI.importLocalIRacingTelemetry as jest.Mock).mockImplementation(() => new Promise((resolve) => { finishConversion = resolve; }));
        renderCircuitMaps();
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'iracing');
        await userEvent.click(screen.getByRole('button', { name: /open .ibt file/i }));
        await userEvent.click(screen.getByRole('button', { name: /new map/i }));
        await act(async () => finishConversion(imported));
        expect(window.electronAPI.startRecordedFileRead).not.toHaveBeenCalled();
        expect(window.electronAPI.deleteTempFile).toHaveBeenCalledWith(imported.filePath);
        expect(screen.getByLabelText('Circuit name')).toHaveValue('');
    });

    it('explains local import availability in a browser', async () => {
        window.electronAPI = undefined as any;
        renderCircuitMaps();
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'iracing');
        expect(screen.getByText('Open the desktop app to import local iRacing .ibt files.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /open .ibt file/i })).toBeDisabled();
    });

    it('loads global maps without a user id and disables ACC capture when telemetry is offline', async () => {
        renderCircuitMaps();

        await waitFor(() => expect(mockedApi.get).toHaveBeenCalledWith('/circuit-map/list', { game: 'acc' }));
        expect(JSON.stringify(mockedApi.get.mock.calls)).not.toContain('user_id');
        expect(screen.getByRole('button', { name: /start capture/i })).toBeDisabled();
    });

    it('uses Static_track from the current telemetry row for the circuit name', async () => {
        await act(async () => {
            renderCircuitMaps();
            liveTelemetryStore.publishFrame({
                type: 'frame', game: 'acc', sequence: 1, committedSequence: 1, committedCount: 1,
                sample: { Static_track: 'Canonical Circuit' },
            });
        });

        expect(screen.getByLabelText('Circuit name')).toHaveValue('Canonical Circuit');
    });

    it.each([
        { selected: 'acc', live: 'ac' },
        { selected: 'ac', live: 'acc' },
    ] as const)('ignores $live telemetry when $selected is selected', async ({ selected, live }) => {
        renderCircuitMaps({ sessionGame: live, staticData: { Static_track: imported.track } });
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], selected);
        act(() => liveTelemetryStore.publishFrame({
            type: 'frame', game: live, sequence: 1, committedSequence: 1, committedCount: 1,
            sample: {
                ...importedRow,
                Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot === 0 ? 63 : -1),
                Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                    ? { x: 10, y: 2, z: 30 } : { x: 0, y: 0, z: 0 }),
            },
        }));
        await screen.findByText('No global maps found.');
        expect(screen.getByLabelText('Circuit name')).toHaveValue('');
        expect(screen.getByRole('button', { name: /start capture/i })).toBeDisabled();
        expect(screen.getByText('0 samples')).toBeInTheDocument();
    });

    it('does not label or capture an ACC map using iRacing live telemetry', async () => {
        renderCircuitMaps({ sessionGame: 'iracing', staticData: { Static_track: imported.track } });
        act(() => liveTelemetryStore.publishFrame({
            type: 'frame', game: 'iracing', sequence: 1, committedSequence: 1, committedCount: 1,
            sample: {
                ...importedRow,
                Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot === 0 ? 63 : -1),
                Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                    ? { x: 10, y: 2, z: 30 } : { x: 0, y: 0, z: 0 }),
            },
        }));
        await screen.findByText('No global maps found.');
        expect(screen.getByLabelText('Circuit name')).toHaveValue('');
        expect(screen.getByRole('button', { name: /start capture/i })).toBeDisabled();
        expect(screen.getByText('0 samples')).toBeInTheDocument();
    });

    it.each([
        [{ Static_track: 'Canonical Circuit' }, 'Canonical Circuit'],
        [{ track: 'Legacy Circuit' }, ''],
        [{ Static: { track: 'Legacy Circuit' } }, ''],
        [{ Statics: { track: 'Legacy Circuit' } }, ''],
    ])('uses only canonical static fields from the session: %o', async (staticData, expectedName) => {
        renderCircuitMaps({ staticData, sessionGame: 'acc' });

        await waitFor(() => expect(mockedApi.get).toHaveBeenCalled());
        expect(screen.getByLabelText('Circuit name')).toHaveValue(expectedName);
    });

    it('saves a new global map payload without user ownership', async () => {
        renderCircuitMaps();
        act(() => {
            liveTelemetryStore.publishFrame({
                type: 'frame',
                game: 'acc',
                sequence: 1,
                committedSequence: 1,
                committedCount: 1,
                sample: {
                Graphics_status: ACC_STATUS.ACC_LIVE,
                Graphics_normalized_car_position: 0.1,
                Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                    ? { x: 1, y: 0, z: 2 } : { x: 0, y: 0, z: 0 }),
                },
            });
        });

        await userEvent.type(screen.getByLabelText('Circuit name'), 'Global Test Circuit');
        await userEvent.click(screen.getByRole('button', { name: /save/i }));

        await waitFor(() => expect(mockedApi.post).toHaveBeenCalled());
        const [, payload] = mockedApi.post.mock.calls[0];
        expect(mockedApi.post.mock.calls[0][0]).toBe('/circuit-map');
        expect(payload).toMatchObject({
            game: 'acc',
            circuit_name: 'Global Test Circuit',
            resolution: 1000,
        });
        expect(JSON.stringify(payload)).not.toContain('user_id');
        expect(mockUpsertCachedCircuitMap).toHaveBeenCalledWith(expect.objectContaining({
            id: 'map-1',
            game: 'acc',
            circuit_name: 'Global Test Circuit',
            resolution: 1000,
        }));
        expect(mockRefreshCircuitMaps).toHaveBeenCalledWith('acc');
    });

    it.each(['left_boundary', 'middle_line'])('processes all 120 live capture frames in %s mode in one React batch', async (mode) => {
        renderCircuitMaps();
        await waitFor(() => expect(mockedApi.get).toHaveBeenCalledWith('/circuit-map/list', { game: 'acc' }));
        await userEvent.type(screen.getByLabelText('Circuit name'), 'Live Test Circuit');
        await selectCaptureMode(mode);
        act(() => {
            liveTelemetryStore.publishFrame({
                type: 'frame',
                game: 'acc',
                sample: {
                    Graphics_status: ACC_STATUS.ACC_LIVE,
                    Graphics_normalized_car_position: 0,
                    Graphics_player_car_id: 42,
                    Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot === 0 ? 42 : -1),
                    Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                        ? { x: 1, y: 1, z: 2 } : { x: 0, y: 0, z: 0 }),
                },
                sequence: 1,
                committedSequence: 1,
                committedCount: 1,
            });
        });
        await userEvent.click(screen.getByRole('button', { name: /start capture/i }));
        act(() => liveTelemetryStore.beginStream());

        act(() => {
            for (let sequence = 1; sequence <= 120; sequence += 1) {
                liveTelemetryStore.publishFrame({
                    type: 'frame',
                    game: 'acc',
                    sample: {
                        Graphics_status: ACC_STATUS.ACC_LIVE,
                        Graphics_normalized_car_position: (sequence - 1) / 1000,
                        Graphics_player_car_id: 42,
                        Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot === 0 ? 42 : -1),
                        Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                            ? { x: sequence + 1, y: 1, z: sequence + 2 }
                            : { x: 0, y: 0, z: 0 }),
                    },
                    sequence,
                    committedSequence: sequence,
                    committedCount: sequence,
                });
            }
        });

        expect(screen.getByText('120 samples')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /pause capture/i }));
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.post).toHaveBeenCalled());
        const [, payload] = mockedApi.post.mock.calls[0];
        expect((payload as any).samples[mode]).toHaveLength(120);
        expect((payload as any).samples[mode][0]).toMatchObject({ x: 1.5, y: 1, z: 2.5, sample_count: 2 });
        expect((payload as any).samples[mode][119]).toMatchObject({ x: 121, y: 1, z: 122, sample_count: 1 });
        expect((payload as any).samples[mode === 'middle_line' ? 'left_boundary' : 'middle_line']).toEqual([]);
        await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
    });

    it('loads, edits, and saves a middle line without losing other captured paths', async () => {
        const sample = {
            bin: 420, normalized_position: 0.42, x: 12, y: 0, z: 34,
            sample_count: 3, updated_at: '2026-01-01T00:00:00.000Z',
        };
        const savedMap = {
            id: 'middle-map', game: 'acc', circuit_name: 'Middle Test Circuit', resolution: 1000,
            samples: { middle_line: [sample], left_boundary: [{ ...sample, x: 2 }] },
        };
        mockedApi.get.mockImplementation(async (url: string) => ({
            data: url === '/circuit-map/list' ? { list: [savedMap] } : savedMap,
            status: 200,
        } as any));
        renderCircuitMaps();
        await userEvent.click(await screen.findByRole('button', { name: 'Middle Test Circuit ACC' }));
        expect(await screen.findByText('1 samples')).toBeInTheDocument();
        await selectCaptureMode('middle_line');
        clickCanvas(screen.getByLabelText('Centerline map'), 450, 310);
        expect(screen.getByText('Normalized position 0.42')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /^check lock$/i }));
        await userEvent.click(screen.getByRole('button', { name: /^close unlock$/i }));
        await userEvent.click(screen.getByRole('button', { name: /save/i }));

        await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/middle-map', expect.objectContaining({
            samples: {
                middle_line: [expect.objectContaining({ ...sample, locked: false, updated_at: expect.any(String) })],
                left_boundary: savedMap.samples.left_boundary,
                right_boundary: [],
                pit_lane: [],
            },
        })));
        expect(mockUpsertCachedCircuitMap).toHaveBeenLastCalledWith(expect.objectContaining({
            sample_count: 2,
            samples: expect.objectContaining({ middle_line: [expect.objectContaining({ bin: 420, locked: false })] }),
        }));
        await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        await userEvent.click(screen.getByRole('button', { name: /^trash delete$/i }));
        expect(screen.getByText('0 samples')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /new map/i }));
        expect(screen.getByText('0 samples')).toBeInTheDocument();
    });

    it.each([
        { game: 'acc', startY: 42, endY: 578, altitude: 0 },
        { game: 'acc', startY: 42, endY: 578, altitude: 10000 },
        { game: 'ac', startY: 42, endY: 578, altitude: 10000 },
        { game: 'iracing', startY: 578, endY: 42, altitude: 10000 },
    ])('renders $game track axes with altitude variation $altitude and keeps stored points fixed in each map tab', async ({ game, startY, endY, altitude }) => {
        const sample = { bin: 0, normalized_position: 0, x: 0, y: 0, z: 0, sample_count: 1 };
        const position = (x: number, vertical: number, height: number) => (
            game === 'iracing' ? { x, y: height, z: vertical } : { x, y: vertical, z: height }
        );
        const savedMap = {
            id: 'two-maps', game, circuit_name: 'Two Maps', resolution: 1000,
            samples: {
                left_boundary: [{ ...sample, ...position(0, 0, 3 - altitude) }],
                right_boundary: [{ ...sample, ...position(100, 100, 3 + altitude) }],
                pit_lane: [{ ...sample, ...position(50, 50, 3) }],
                middle_line: [
                    { ...sample, ...position(10000, 10000, 3 - altitude) },
                    { ...sample, bin: 500, normalized_position: 0.5, ...position(10020, 10020, 3 + altitude) },
                ],
            },
        };
        const storedSamples = JSON.parse(JSON.stringify(savedMap.samples));
        mockedApi.get.mockImplementation(async (url: string) => ({
            data: url === '/circuit-map/list' ? { list: [savedMap] } : savedMap,
            status: 200,
        } as any));
        renderCircuitMaps();
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], game);
        await userEvent.click(await screen.findByRole('button', { name: `Two Maps ${game.toUpperCase()}` }));
        expect(await screen.findByText('3 samples')).toBeInTheDocument();
        expect(screen.getByRole('tab', { name: 'Bounded Map' })).toHaveAttribute('aria-selected', 'true');
        expect(screen.getByRole('tabpanel', { name: 'Bounded Map' })).toBeInTheDocument();
        expect(within(screen.getAllByRole('combobox')[1]).getAllByRole('option').map((option) => option.textContent))
            .toEqual(['Left Boundary', 'Right Boundary', 'Pit Lane']);
        const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
        const boundedContext = contexts[contexts.length - 1].value;
        expect(boundedContext.arc).toHaveBeenCalledTimes(3);
        expect(boundedContext.arc).toHaveBeenNthCalledWith(1, 182, startY, 4, 0, Math.PI * 2);
        expect(boundedContext.arc).toHaveBeenNthCalledWith(2, 718, endY, 4, 0, Math.PI * 2);

        await userEvent.click(screen.getByRole('tab', { name: 'Centerline Map' }));
        expect(screen.getByRole('tabpanel', { name: 'Centerline Map' })).toBeInTheDocument();
        expect(screen.getByText('2 samples')).toBeInTheDocument();
        expect(screen.getAllByRole('combobox')[1]).toHaveValue('middle_line');
        expect(within(screen.getAllByRole('combobox')[1]).getAllByRole('option').map((option) => option.textContent))
            .toEqual(['Middle Line']);
        const centerlineContext = contexts[contexts.length - 1].value;
        expect(centerlineContext.arc).toHaveBeenCalledTimes(3);
        expect(centerlineContext.arc).toHaveBeenNthCalledWith(1, 182, startY, 4, 0, Math.PI * 2);
        expect(centerlineContext.arc).toHaveBeenNthCalledWith(2, 718, endY, 4, 0, Math.PI * 2);
        expect(centerlineContext.arc).toHaveBeenNthCalledWith(3, 182, startY, 10, 0, Math.PI * 2);
        expect(centerlineContext.fillText).toHaveBeenCalledWith('START', 182, startY - 18);

        const centerlineCanvas = screen.getByLabelText('Centerline map');
        clickCanvas(centerlineCanvas, 182, startY);
        expect(screen.getByText('Normalized position 0')).toBeInTheDocument();
        canvasPointer(centerlineCanvas, 'pointerdown', 182, startY);
        canvasPointer(centerlineCanvas, 'pointermove', 450, 310);
        canvasPointer(centerlineCanvas, 'pointerup', 450, 310);

        await userEvent.click(screen.getByRole('tab', { name: 'Bounded Map' }));
        expect(screen.getByText('3 samples')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/two-maps', expect.objectContaining({ game, samples: storedSamples })));
        await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());

        const canvas = screen.getByLabelText('Bounded map');
        clickCanvas(canvas, 450, 310);
        expect(screen.getByText('Bin 0')).toBeInTheDocument();
        canvasPointer(canvas, 'pointerdown', 450, 310);
        canvasPointer(canvas, 'pointermove', 450, 444);
        canvasPointer(canvas, 'pointerup', 450, 444);
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.put).toHaveBeenLastCalledWith('/circuit-map/two-maps', expect.objectContaining({
            samples: storedSamples,
        })));
        expect(savedMap.samples).toEqual(storedSamples);
        await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
    });

    it.each([
        { tab: 'Bounded Map', canvas: 'Bounded map' },
        { tab: 'Centerline Map', canvas: 'Centerline map' },
    ])('projects live ACC positions and bounds in X/Y in $tab without changing saved XYZ', async ({ tab, canvas }) => {
        const samples = [
            { bin: 0, normalized_position: 0, x: 100, y: 1000, z: 700, sample_count: 1 },
            { bin: 500, normalized_position: 0.5, x: 200, y: 1400, z: -500, sample_count: 1 },
        ];
        const savedMap = {
            id: 'live-preview', game: 'acc', circuit_name: 'Live Preview', resolution: 1000,
            samples: { left_boundary: samples, middle_line: samples, right_boundary: [], pit_lane: [] },
        };
        const storedSamples = JSON.parse(JSON.stringify(savedMap.samples));
        mockedApi.get.mockImplementation(async (url: string) => ({
            data: url === '/circuit-map/list' ? { list: [savedMap] } : savedMap, status: 200,
        } as any));
        renderCircuitMaps();
        await userEvent.click(await screen.findByRole('button', { name: 'Live Preview ACC' }));
        await screen.findByText('2 samples');
        await userEvent.click(screen.getByRole('tab', { name: tab }));
        const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
        const originalPoints = contexts[contexts.length - 1].value.arc.mock.calls;
        expect(originalPoints[0]).toEqual([383, 42, 4, 0, Math.PI * 2]);
        expect(originalPoints[1]).toEqual([517, 578, 4, 0, Math.PI * 2]);
        const publishPosition = (sequence: number, altitude: number, trackY: number) => act(() => liveTelemetryStore.publishFrame({
            type: 'frame', game: 'acc', sequence, committedSequence: sequence, committedCount: sequence,
            sample: {
                ...importedRow, Static_track: 'Live Preview',
                Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot === 0 ? 63 : -1),
                Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                    ? { x: 200, y: trackY, z: altitude } : { x: 0, y: 0, z: 0 }),
            },
        }));
        [3, 10000].forEach((altitude, index) => {
            publishPosition(index + 1, altitude, 1400);
            const context = contexts[contexts.length - 1].value;
            expect(context.arc.mock.calls.slice(0, originalPoints.length)).toEqual(originalPoints);
            expect(context.arc).toHaveBeenLastCalledWith(517, 578, 7, 0, Math.PI * 2);
        });
        // A live point outside the stored Y bounds must expand the fit vertically.
        publishPosition(3, 10000, 1800);
        const context = contexts[contexts.length - 1].value;
        expect(context.arc).toHaveBeenNthCalledWith(1, 416.5, 42, 4, 0, Math.PI * 2);
        expect(context.arc).toHaveBeenNthCalledWith(2, 483.5, 310, 4, 0, Math.PI * 2);
        expect(context.arc).toHaveBeenLastCalledWith(483.5, 578, 7, 0, Math.PI * 2);
        clickCanvas(screen.getByLabelText(canvas), 483.5, 310);
        expect(screen.getByText('Bin 500')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/live-preview', expect.objectContaining({ samples: storedSamples })));
        expect(savedMap.samples).toEqual(storedSamples);
    });

    it('keeps edits in both maps and clears the selection when switching tabs', async () => {
        const sample = { bin: 0, normalized_position: 0, x: 0, y: 0, z: 0, sample_count: 1 };
        const savedMap = {
            id: 'both-maps', game: 'acc', circuit_name: 'Both Maps', resolution: 1000,
            samples: { left_boundary: [sample], middle_line: [sample] },
        };
        mockedApi.get.mockImplementation(async (url: string) => ({
            data: url === '/circuit-map/list' ? { list: [savedMap] } : savedMap,
            status: 200,
        } as any));
        renderCircuitMaps();
        await userEvent.click(await screen.findByRole('button', { name: 'Both Maps ACC' }));
        expect(await screen.findByText('1 samples')).toBeInTheDocument();
        clickCanvas(screen.getByLabelText('Bounded map'), 450, 310);
        await userEvent.click(screen.getByRole('button', { name: /^check lock$/i }));
        expect(screen.getByRole('button', { name: /^trash delete$/i })).toBeInTheDocument();
        await userEvent.click(screen.getByRole('tab', { name: 'Centerline Map' }));
        expect(screen.queryByRole('button', { name: /^trash delete$/i })).not.toBeInTheDocument();
        expect(screen.getByText('1 samples')).toBeInTheDocument();
        clickCanvas(screen.getByLabelText('Centerline map'), 450, 310);
        await userEvent.click(screen.getByRole('button', { name: /^check lock$/i }));
        await userEvent.click(screen.getByRole('tab', { name: 'Bounded Map' }));
        expect(screen.queryByRole('button', { name: /^trash delete$/i })).not.toBeInTheDocument();
        expect(screen.getByText('1 samples')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/both-maps', expect.objectContaining({
            samples: {
                left_boundary: [expect.objectContaining({ bin: 0, locked: true })],
                middle_line: [expect.objectContaining({ bin: 0, normalized_position: 0, locked: true })],
                right_boundary: [], pit_lane: [],
            },
        })));
        await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
    });

    it.each([
        { game: 'acc', player: 42, track: 'Live Circuit' },
        { game: 'ac', player: 0, track: 'ks_nurburgring - layout_gp' },
    ] as const)('pauses $game capture on a tab change and saves the same position into the centerline', async ({ game, player, track }) => {
        renderCircuitMaps();
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], game);
        await screen.findByText('No global maps found.');
        expect(mockedApi.get).toHaveBeenCalledWith('/circuit-map/list', { game });
        expect(screen.getByText(`${game.toUpperCase()} Offline`)).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /open .ibt file/i })).not.toBeInTheDocument();
        act(() => liveTelemetryStore.publishFrame({
            type: 'frame', game, sequence: 1, committedSequence: 1, committedCount: 1,
            sample: {
                Graphics_status: ACC_STATUS.ACC_LIVE,
                Graphics_normalized_car_position: 0.25,
                Graphics_player_car_id: player,
                Graphics_car_id: Array.from({ length: 60 }, (_, slot) => slot === 0 ? player : -1),
                Graphics_car_coordinates: Array.from({ length: 60 }, (_, slot) => slot === 0
                    ? { x: 10, y: 2, z: 30 } : { x: 0, y: 0, z: 0 }),
                Static_track: track,
            },
        }));
        expect(screen.getByText(`${game.toUpperCase()} Live`)).toBeInTheDocument();
        expect(screen.getByLabelText('Circuit name')).toHaveValue(track);
        await userEvent.click(screen.getByRole('button', { name: /start capture/i }));
        expect(screen.getByText(`1 samples / ${track}`)).toBeInTheDocument();
        await userEvent.click(screen.getByRole('tab', { name: 'Centerline Map' }));
        expect(screen.queryByRole('button', { name: /pause capture/i })).not.toBeInTheDocument();
        expect(screen.getByText(`0 samples / ${track}`)).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /start capture/i }));
        expect(screen.getByText(`1 samples / ${track}`)).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: /pause capture/i }));
        await userEvent.click(screen.getByRole('button', { name: /save/i }));
        await waitFor(() => expect(mockedApi.post).toHaveBeenCalledWith('/circuit-map', expect.objectContaining({
            game, circuit_name: track, source_track_key: track,
            samples: {
                left_boundary: [expect.objectContaining({ normalized_position: 0.25, x: 10, y: 2, z: 30 })],
                middle_line: [expect.objectContaining({ normalized_position: 0.25, x: 10, y: 2, z: 30 })],
                right_boundary: [], pit_lane: [],
            },
        })));
        await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        expect(mockRefreshCircuitMaps).toHaveBeenCalledWith(game);
        expect(mockUpsertCachedCircuitMap).toHaveBeenCalledWith(expect.objectContaining({ game, source_track_key: track }));
    });

    it('keeps a named AC draft tied to its layout when a new session starts', async () => {
        const publish = (track: string, position: number) => liveTelemetryStore.publishFrame({
            type: 'frame', game: 'ac', sequence: 1, committedSequence: 1, committedCount: 1,
            sample: {
                Static_track: track, Graphics_status: ACC_STATUS.ACC_LIVE,
                Graphics_normalized_car_position: position, Graphics_player_car_id: 0,
                Graphics_car_id: [0, ...Array(59).fill(-1)],
                Graphics_car_coordinates: [{ x: 150, y: -75, z: 12 }, ...Array(59).fill({ x: 0, y: 0, z: 0 })],
            },
        });
        renderCircuitMaps();
        await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'ac');
        await screen.findByText('No global maps found.');
        fireEvent.change(screen.getByLabelText('Circuit name'), { target: { value: 'My GP map' } });
        act(() => { publish('ks_nurburgring - layout_gp', 0.25); });
        await userEvent.click(screen.getByRole('button', { name: /start capture/i }));
        act(() => {
            liveTelemetryStore.resetSession();
            publish('ks_nurburgring - layout_sprint', 0.5);
        });
        expect(screen.getByLabelText('Circuit name')).toHaveValue('My GP map');
        expect(screen.getByText('1 samples / ks_nurburgring - layout_gp')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: /start capture/i })).toBeDisabled();
        await userEvent.click(screen.getByRole('button', { name: /new map/i }));
        expect(screen.getByLabelText('Circuit name')).toHaveValue('ks_nurburgring - layout_sprint');
        await userEvent.click(screen.getByRole('button', { name: /start capture/i }));
        expect(screen.getByText('1 samples / ks_nurburgring - layout_sprint')).toBeInTheDocument();
    });

    it('offers Assetto Corsa separately from ACC and iRacing', async () => {
        renderCircuitMaps();
        await screen.findByText('No global maps found.');

        expect(within(screen.getAllByRole('combobox')[0]).getAllByRole('option').map((option) => option.textContent))
            .toEqual(['ACC', 'Assetto Corsa', 'iRacing']);
    });

    describe('map navigation', () => {
        const openZoomMap = async (game = 'acc') => {
            const samples = game === 'acc' ? [
                { bin: 0, normalized_position: 0, x: 0, y: 0, z: -10000, sample_count: 1 },
                { bin: 500, normalized_position: 0.5, x: 100, y: 100, z: 10000, sample_count: 1 },
            ] : [
                { bin: 0, normalized_position: 0, x: 0, y: -10000, z: 0, sample_count: 1 },
                { bin: 500, normalized_position: 0.5, x: 100, y: 10000, z: 100, sample_count: 1 },
            ];
            const map = {
                id: 'zoom-map', game, circuit_name: 'Zoom Circuit', resolution: 1000,
                samples: { left_boundary: samples, middle_line: samples, right_boundary: [], pit_lane: [] },
            };
            mockedApi.get.mockImplementation(async (url: string) => ({
                data: url === '/circuit-map/list' ? { list: [map] } : map, status: 200,
            } as any));
            renderCircuitMaps();
            await userEvent.selectOptions(screen.getAllByRole('combobox')[0], game);
            await userEvent.click(await screen.findByRole('button', { name: `Zoom Circuit ${game.toUpperCase()}` }));
            expect(await screen.findByText('2 samples')).toBeInTheDocument();
            return map;
        };
        const expectFirstPointAt = (x: number, y: number) => {
            const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            const [screenX, screenY] = contexts[contexts.length - 1].value.arc.mock.calls[0];
            expect(screenX).toBeCloseTo(x);
            expect(screenY).toBeCloseTo(y);
        };

        it.each([
            { game: 'acc', tab: 'Bounded Map', canvas: 'Bounded map', direction: 1 },
            { game: 'acc', tab: 'Centerline Map', canvas: 'Centerline map', direction: 1 },
            { game: 'iracing', tab: 'Bounded Map', canvas: 'Bounded map', direction: -1 },
            { game: 'iracing', tab: 'Centerline Map', canvas: 'Centerline map', direction: -1 },
        ])('zooms $game $tab and selects projected points without changing saved coordinates', async ({ game, tab, canvas, direction }) => {
            const map = await openZoomMap(game);
            await userEvent.click(screen.getByRole('tab', { name: tab }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('100%');
            await userEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('125%');
            expectFirstPointAt(115, 310 - 335 * direction);

            await userEvent.click(screen.getByRole('button', { name: 'Zoom out' }));
            await userEvent.click(screen.getByRole('button', { name: 'Zoom out' }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('80%');
            expectFirstPointAt(235.6, 310 - 214.4 * direction);
            clickCanvas(screen.getByLabelText(canvas), 235.6, 310 - 214.4 * direction);
            expect(screen.getByText('Bin 0')).toBeInTheDocument();

            await userEvent.click(screen.getByRole('button', { name: 'Fit map' }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('100%');
            expectFirstPointAt(182, 310 - 268 * direction);
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/zoom-map', expect.objectContaining({ samples: map.samples })));
        });

        it.each([
            { game: 'acc', tab: 'Bounded Map', canvas: 'Bounded map', direction: 1 },
            { game: 'acc', tab: 'Centerline Map', canvas: 'Centerline map', direction: 1 },
            { game: 'iracing', tab: 'Bounded Map', canvas: 'Bounded map', direction: -1 },
            { game: 'iracing', tab: 'Centerline Map', canvas: 'Centerline map', direction: -1 },
        ])('pans the zoomed $game $tab and selects points without changing saved coordinates', async ({ game, tab, canvas: canvasLabel, direction }) => {
            const map = await openZoomMap(game);
            await userEvent.click(screen.getByRole('tab', { name: tab }));
            await userEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
            const canvas = screen.getByLabelText(canvasLabel);
            dragCanvas(canvas, 450, 310, 500, 310 + 80 * direction);
            expectFirstPointAt(165, 310 - 255 * direction);
            expect(screen.queryByText('Bin 0')).not.toBeInTheDocument();
            expect(canvas.setPointerCapture).toHaveBeenCalledWith(1);
            expect(canvas.releasePointerCapture).toHaveBeenCalledWith(1);
            expect(canvas).not.toHaveClass('circuit-maps__canvas--panning');
            clickCanvas(canvas, 165, 310 - 255 * direction);
            expect(screen.getByText('Bin 0')).toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/zoom-map', expect.objectContaining({ samples: map.samples })));

            await userEvent.click(screen.getByRole('button', { name: 'Zoom out' }));
            expectFirstPointAt(232, 310 - 188 * direction);
            await userEvent.click(screen.getByRole('button', { name: 'Fit map' }));
            expectFirstPointAt(182, 310 - 268 * direction);
        });

        it('tolerates click jitter and preserves the selection when dragging a different point', async () => {
            await openZoomMap();
            const canvas = screen.getByLabelText('Bounded map');
            dragCanvas(canvas, 182, 42, 184, 43);
            expectFirstPointAt(182, 42);
            expect(screen.getByText('Bin 0')).toBeInTheDocument();

            canvasPointer(canvas, 'pointerdown', 718, 578);
            expect(canvas).toHaveClass('circuit-maps__canvas--panning');
            canvasPointer(canvas, 'pointerdown', 400, 300, 2);
            canvasPointer(canvas, 'pointermove', 900, 700, 2);
            canvasPointer(canvas, 'pointerup', 900, 700, 2);
            expectFirstPointAt(182, 42);
            canvasPointer(canvas, 'pointermove', 1000, 700);
            expectFirstPointAt(464, 164);
            canvasPointer(canvas, 'pointerup', 1000, 700);
            expect(screen.getByText('Bin 0')).toBeInTheDocument();
            expect(screen.queryByText('Bin 500')).not.toBeInTheDocument();
        });

        it.each(['pointercancel', 'lostpointercapture'])('stops panning after %s without selecting a point', async (eventType) => {
            await openZoomMap();
            const canvas = screen.getByLabelText('Bounded map');
            canvasPointer(canvas, 'pointerdown', 182, 42);
            canvasPointer(canvas, 'pointermove', 232, 62);
            canvasPointer(canvas, eventType, 232, 62);
            canvasPointer(canvas, 'pointermove', 450, 310);
            canvasPointer(canvas, 'pointerup', 450, 310);
            expectFirstPointAt(232, 62);
            expect(canvas).not.toHaveClass('circuit-maps__canvas--panning');
            expect(screen.queryByText('Bin 0')).not.toBeInTheDocument();
            dragCanvas(canvas, 450, 310, 500, 330);
            expectFirstPointAt(282, 82);
        });

        it('bounds the zoom and restores fit when switching tabs, maps, drafts, or games', async () => {
            await openZoomMap();
            for (let index = 0; index < 12; index += 1) fireEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('600%');
            expect(screen.getByRole('button', { name: 'Zoom in' })).toBeDisabled();
            for (let index = 0; index < 20; index += 1) fireEvent.click(screen.getByRole('button', { name: 'Zoom out' }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('35%');
            expect(screen.getByRole('button', { name: 'Zoom out' })).toBeDisabled();

            dragCanvas(screen.getByLabelText('Bounded map'), 450, 310, 500, 330);
            await userEvent.click(screen.getByRole('tab', { name: 'Centerline Map' }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('100%');
            expectFirstPointAt(182, 42);
            await userEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
            dragCanvas(screen.getByLabelText('Centerline map'), 450, 310, 500, 330);
            await userEvent.click(screen.getByRole('button', { name: /new map/i }));
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('100%');
            await userEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
            dragCanvas(screen.getByLabelText('Centerline map'), 450, 310, 500, 330);
            await userEvent.click(screen.getByRole('button', { name: 'Zoom Circuit ACC' }));
            expect(await screen.findByText('2 samples')).toBeInTheDocument();
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('100%');
            expectFirstPointAt(182, 42);
            await userEvent.click(screen.getByRole('button', { name: 'Zoom in' }));
            await userEvent.selectOptions(screen.getAllByRole('combobox')[0], 'iracing');
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('100%');
        });
    });

    describe('centerline segments', () => {
        const tagOptions = ['corner', 'slow', 'fast', 'long straight', 'consecutive corners'];
        const samples = [
            { bin: 0, normalized_position: 0, x: 0, y: 0, z: 1000 },
            { bin: 250, normalized_position: 0.25, x: 100, y: 0, z: -2000 },
            { bin: 500, normalized_position: 0.5, x: 100, y: 100, z: 3000 },
            { bin: 750, normalized_position: 0.75, x: 0, y: 100, z: -4000 },
        ].map((sample) => ({ ...sample, sample_count: 1, updated_at: '2026-10-06' }));
        const tag = { id: 'saved-tag', tags: ['Final corner'], start_position: 0.5, end_position: 0.75 };
        const openTaggedMap = async (
            tags: typeof tag[] = [],
            loadTagOptions = async (): Promise<any> => ({ data: { tags: tagOptions }, status: 200 }),
        ) => {
            let savedMap = {
                id: 'tagged-map', game: 'acc', circuit_name: 'Tagged Circuit', resolution: 1000,
                samples: { middle_line: samples, left_boundary: [samples[0]], right_boundary: [], pit_lane: [] },
                centerline_segments: tags,
            };
            mockedApi.get.mockImplementation(async (url: string) => url === '/circuit-map/centerline-tags'
                ? loadTagOptions()
                : { data: url === '/circuit-map/list' ? { list: [savedMap] } : savedMap, status: 200 } as any);
            mockedApi.put.mockImplementation(async (_url, payload: any) => {
                savedMap = { ...savedMap, ...payload };
                return { data: savedMap, status: 200 } as any;
            });
            renderCircuitMaps();
            await userEvent.click(await screen.findByRole('button', { name: 'Tagged Circuit ACC' }));
            expect(await screen.findByText('1 samples')).toBeInTheDocument();
            await userEvent.click(screen.getByRole('tab', { name: 'Centerline Map' }));
        };
        const clickMap = (clientX: number, clientY: number) => {
            clickCanvas(screen.getByLabelText('Centerline map'), clientX, clientY);
        };

        it('creates and reloads a precise range using only text fields, including entering the end first', async () => {
            await openTaggedMap();
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            const start = screen.getByRole('spinbutton', { name: 'Range start (%)' });
            const end = screen.getByRole('spinbutton', { name: 'Range end (%)' });
            expect(start).toHaveValue(null);
            expect(end).toHaveValue(null);
            await userEvent.type(end, '87.654');
            await userEvent.click(screen.getByRole('checkbox', { name: 'corner' }));
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
            await userEvent.type(start, '12.345');
            await userEvent.click(screen.getByRole('button', { name: 'Add segment' }));
            expect(screen.getByRole('button', { name: 'corner 12.3% → 87.7%' })).toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                samples: { middle_line: samples, left_boundary: [samples[0]], right_boundary: [], pit_lane: [] },
                centerline_segments: [expect.objectContaining({
                    tags: ['corner'], start_position: 12.345 / 100, end_position: 87.654 / 100,
                })],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: /new map/i }));
            await userEvent.click(screen.getByRole('button', { name: 'Tagged Circuit ACC' }));
            await userEvent.click(await screen.findByRole('button', { name: 'corner 12.3% → 87.7%' }));
            expect(Number((screen.getByRole('spinbutton', { name: 'Range start (%)' }) as HTMLInputElement).value)).toBeCloseTo(12.345, 10);
            expect(Number((screen.getByRole('spinbutton', { name: 'Range end (%)' }) as HTMLInputElement).value)).toBeCloseTo(87.654, 10);
        });

        it('synchronizes range fields with map picks and swaps, and preserves segment identity when editing a wrapping range', async () => {
            const namedTag = { ...tag, name: 'Final turn' };
            await openTaggedMap([namedTag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final turn Final corner 50.0% → 75.0%' }));
            const start = screen.getByRole('spinbutton', { name: 'Range start (%)' });
            const end = screen.getByRole('spinbutton', { name: 'Range end (%)' });
            expect(start).toHaveValue(50);
            expect(end).toHaveValue(75);
            clickMap(182, 42);
            expect(start).toHaveValue(0);
            expect(end).toHaveValue(null);
            clickMap(718, 578);
            expect(end).toHaveValue(50);
            await userEvent.click(screen.getByRole('button', { name: 'Swap start/end' }));
            expect(start).toHaveValue(50);
            expect(end).toHaveValue(0);
            await userEvent.clear(start);
            await userEvent.type(start, '85.25');
            await userEvent.clear(end);
            await userEvent.type(end, '5.75');
            expect(screen.getByRole('status')).toHaveTextContent('across start/finish');
            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [{ ...namedTag, start_position: 0.8525, end_position: 0.0575 }],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });

        it('drags both selected segment endpoints, previews wrapping, and saves the updated range without changing samples', async () => {
            const namedTag = { ...tag, name: 'Final turn', tags: ['corner', 'slow'] };
            await openTaggedMap([namedTag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final turn corner, slow 50.0% → 75.0%' }));
            const canvas = screen.getByLabelText('Centerline map');
            const start = screen.getByRole('spinbutton', { name: 'Range start (%)' });
            const end = screen.getByRole('spinbutton', { name: 'Range end (%)' });

            canvasPointer(canvas, 'pointerdown', 718, 578);
            canvasPointer(canvas, 'pointermove', 718, 42);
            expect(start).toHaveValue(25);
            expect(end).toHaveValue(75);
            expect(screen.getByRole('status')).toHaveTextContent('25.0% → 75.0%');
            canvasPointer(canvas, 'pointerup', 718, 42);
            dragCanvas(canvas, 182, 578, 182, 42);
            expect(start).toHaveValue(25);
            expect(end).toHaveValue(0);
            expect(screen.getByRole('status')).toHaveTextContent('25.0% → 0.0% (across start/finish)');
            expect(canvas).not.toHaveClass('circuit-maps__canvas--panning');
            const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            expect(contexts[contexts.length - 1].value.arc.mock.calls[0].slice(0, 2)).toEqual([182, 42]);
            expect(screen.queryByText('Bin 0')).not.toBeInTheDocument();
            expect(mockedApi.put).not.toHaveBeenCalled();

            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                samples: { middle_line: samples, left_boundary: [samples[0]], right_boundary: [], pit_lane: [] },
                centerline_segments: [{ ...namedTag, start_position: 0.25, end_position: 0 }],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: /new map/i }));
            await userEvent.click(screen.getByRole('button', { name: 'Tagged Circuit ACC' }));
            await userEvent.click(await screen.findByRole('button', { name: 'Final turn corner, slow 25.0% → 0.0% (across start/finish)' }));
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(25);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(0);
        });

        it('keeps a valid range when clicking a handle or dragging onto the opposite endpoint, and allows dragging again after Update', async () => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 50.0% → 75.0%' }));
            const canvas = screen.getByLabelText('Centerline map');
            clickCanvas(canvas, 718, 578);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(50);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(75);
            dragCanvas(canvas, 718, 578, 182, 578);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(50);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(75);
            expect(screen.getByRole('button', { name: 'Update segment' })).toBeEnabled();

            dragCanvas(canvas, 718, 578, 718, 42);
            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            expect(screen.getByRole('button', { name: 'Final corner 25.0% → 75.0%' })).toHaveAttribute('aria-pressed', 'true');
            dragCanvas(canvas, 182, 578, 182, 42);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(25);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(0);
            expect(screen.getByRole('checkbox', { name: 'Final corner' })).toBeChecked();
            expect(screen.getByRole('button', { name: 'Update segment' })).toBeEnabled();
        });

        it('keeps the untouched endpoint exact when dragging the other endpoint', async () => {
            const preciseTag = { ...tag, start_position: 0.25, end_position: 0.623456789012345 };
            await openTaggedMap([preciseTag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 25.0% → 62.3%' }));
            dragCanvas(screen.getByLabelText('Centerline map'), 718, 42, 182, 42);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(0);
            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [{ ...preciseTag, start_position: 0 }],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });

        it('drags endpoint handles at their zoomed and panned positions without moving the map', async () => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 50.0% → 75.0%' }));
            await userEvent.click(screen.getByRole('button', { name: 'Zoom out' }));
            const canvas = screen.getByLabelText('Centerline map');
            dragCanvas(canvas, 450, 310, 500, 330);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(50);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(75);
            dragCanvas(canvas, 714.4, 544.4, 714.4, 115.6);
            dragCanvas(canvas, 285.6, 544.4, 285.6, 115.6);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(25);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(0);
            expect(screen.getByLabelText('Zoom level')).toHaveTextContent('80%');
            const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            const [screenX, screenY] = contexts[contexts.length - 1].value.arc.mock.calls[0];
            expect(screenX).toBeCloseTo(285.6);
            expect(screenY).toBeCloseTo(115.6);
        });

        it('keeps both close endpoint handles reachable when their sample positions run right to left', async () => {
            (global as any).ResizeObserver = class {
                constructor(private callback: ResizeObserverCallback) {}
                observe = () => this.callback([{ contentRect: { width: 100, height: 100 } }] as ResizeObserverEntry[], this as any);
                unobserve = jest.fn();
                disconnect = jest.fn();
            };
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 50.0% → 75.0%' }));
            // Samples are only 16px apart, so the start/end handles spread to x=34/66.
            dragCanvas(screen.getByLabelText('Centerline map'), 66, 58, 42, 42);
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(50);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(0);
        });

        it.each(['pointercancel', 'lostpointercapture'])('stops endpoint dragging after %s and ignores other pointers', async (eventType) => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 50.0% → 75.0%' }));
            const canvas = screen.getByLabelText('Centerline map');
            const start = screen.getByRole('spinbutton', { name: 'Range start (%)' });
            const end = screen.getByRole('spinbutton', { name: 'Range end (%)' });
            canvasPointer(canvas, 'pointerdown', 718, 578);
            canvasPointer(canvas, 'pointerdown', 182, 578, 2);
            canvasPointer(canvas, 'pointermove', 182, 42, 2);
            canvasPointer(canvas, 'pointerup', 182, 42, 2);
            expect(start).toHaveValue(50);
            expect(end).toHaveValue(75);
            canvasPointer(canvas, 'pointermove', 718, 42);
            expect(start).toHaveValue(25);
            canvasPointer(canvas, eventType, 718, 42);
            canvasPointer(canvas, 'pointermove', 182, 42);
            canvasPointer(canvas, 'pointerup', 182, 42);
            expect(start).toHaveValue(25);
            expect(end).toHaveValue(75);
            expect(canvas.releasePointerCapture).toHaveBeenCalledWith(1);
            dragCanvas(canvas, 182, 578, 182, 42);
            expect(start).toHaveValue(25);
            expect(end).toHaveValue(0);
        });

        it('rejects invalid range text, accepts boundary values, and clears cancelled drafts', async () => {
            await openTaggedMap();
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            const start = screen.getByRole('spinbutton', { name: 'Range start (%)' });
            const end = screen.getByRole('spinbutton', { name: 'Range end (%)' });
            const add = screen.getByRole('button', { name: 'Add segment' });
            await userEvent.click(screen.getByRole('checkbox', { name: 'corner' }));
            for (const [startValue, endValue] of [['', '50'], ['25', ''], ['-1', '50'], ['25', '101'], ['25', '25'], ['abc', '50']]) {
                fireEvent.change(start, { target: { value: startValue } });
                fireEvent.change(end, { target: { value: endValue } });
                expect(add).toBeDisabled();
                fireEvent.submit(add.closest('form')!);
                expect(screen.getByText('No segments yet.')).toBeInTheDocument();
            }
            fireEvent.change(start, { target: { value: '0' } });
            fireEvent.change(end, { target: { value: '100' } });
            expect(add).toBeEnabled();
            await userEvent.click(screen.getByRole('button', { name: 'Cancel selection' }));
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            expect(screen.getByRole('spinbutton', { name: 'Range start (%)' })).toHaveValue(null);
            expect(screen.getByRole('spinbutton', { name: 'Range end (%)' })).toHaveValue(null);
            expect(screen.getByRole('checkbox', { name: 'corner' })).not.toBeChecked();
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
        });

        it('preserves exact loaded endpoints when editing only a segment name', async () => {
            const preciseTag = { ...tag, start_position: 0.123456789012789, end_position: 0.623456789012345 };
            await openTaggedMap([preciseTag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 12.3% → 62.3%' }));
            await userEvent.type(screen.getByRole('textbox', { name: 'Segment name' }), 'Turn 4');
            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [{ ...preciseTag, name: 'Turn 4' }],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });

        it('pans while selecting a range and highlights it at zoomed and panned coordinates', async () => {
            await openTaggedMap();
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Zoom out' }));
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            dragCanvas(screen.getByLabelText('Centerline map'), 235.6, 95.6, 285.6, 115.6);
            expect(screen.getByRole('status')).toHaveTextContent('Click the range start');
            clickMap(285.6, 115.6);
            clickMap(714.4, 544.4);
            expect(screen.getByRole('status')).toHaveTextContent('0.0% → 50.0%');
            await userEvent.click(screen.getByRole('checkbox', { name: 'corner' }));
            await userEvent.click(screen.getByRole('button', { name: 'Add segment' }));
            expect(screen.getByRole('button', { name: 'corner 0.0% → 50.0%' })).toBeInTheDocument();
            const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            const labelCall = contexts[contexts.length - 1].value.fillText.mock.calls.find(([label]: [string]) => label === 'corner');
            expect(labelCall[1]).toBeCloseTo(714.4);
            expect(labelCall[2]).toBeCloseTo(97.6);
        });

        it.each(tagOptions)('selects a range, highlights it, and saves/reloads %s without changing samples', async (label) => {
            await openTaggedMap();
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(450, 310);
            expect(screen.getByRole('status')).toHaveTextContent('Click the range start');
            clickMap(182, 42);
            expect(screen.getByRole('status')).toHaveTextContent('Click a different point');
            clickMap(182, 42);
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
            clickMap(718, 578);
            expect(screen.getByRole('status')).toHaveTextContent('0.0% → 50.0%');
            expect(screen.queryByText('Bin 0')).not.toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
            const tagSelect = screen.getByRole('group', { name: 'Segment tags' });
            expect(within(tagSelect).getAllByRole('checkbox').map((option) => option.getAttribute('value'))).toEqual(tagOptions);
            expect(mockedApi.get).toHaveBeenCalledWith('/circuit-map/centerline-tags');
            await userEvent.click(within(tagSelect).getByRole('checkbox', { name: label }));
            await userEvent.click(screen.getByRole('button', { name: 'Add segment' }));
            expect(screen.getByRole('button', { name: `${label} 0.0% → 50.0%` })).toHaveAttribute('aria-pressed', 'true');
            const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            expect(contexts[contexts.length - 1].value.fillText).toHaveBeenCalledWith(label, 718, 24, 240);
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            const expectedTag = expect.objectContaining({ id: expect.any(String), tags: [label], start_position: 0, end_position: 0.5 });
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                samples: { middle_line: samples, left_boundary: [samples[0]], right_boundary: [], pit_lane: [] },
                centerline_segments: [expectedTag],
            })));
            expect(mockUpsertCachedCircuitMap).toHaveBeenLastCalledWith(expect.objectContaining({ centerline_segments: [expectedTag] }));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: /new map/i }));
            expect(screen.queryByText(label)).not.toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: 'Tagged Circuit ACC' }));
            expect(await screen.findByText(label)).toBeInTheDocument();
        });

        it('adds, reloads, renames, and clears a segment name while retaining its tags and range', async () => {
            await openTaggedMap();
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            const nameInput = screen.getByRole('textbox', { name: 'Segment name' });
            expect(nameInput).toHaveValue('');
            expect(nameInput).toHaveAttribute('maxlength', '120');
            await userEvent.type(nameInput, '  La Source  ');
            await userEvent.click(screen.getByRole('checkbox', { name: 'corner' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'slow' }));
            await userEvent.click(screen.getByRole('button', { name: 'Add segment' }));
            expect(screen.getByRole('button', { name: 'La Source corner, slow 0.0% → 50.0%' })).toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Remove segment La Source' })).toBeInTheDocument();
            const contexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            expect(contexts[contexts.length - 1].value.fillText).toHaveBeenCalledWith('La Source', 718, 24, 240);

            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            const savedSegment = (mockedApi.put.mock.calls[0][1] as any).centerline_segments[0];
            expect(savedSegment).toEqual({ id: expect.any(String), name: 'La Source', tags: ['corner', 'slow'], start_position: 0, end_position: 0.5 });
            expect(mockUpsertCachedCircuitMap).toHaveBeenLastCalledWith(expect.objectContaining({ centerline_segments: [savedSegment] }));

            for (const [previousName, enteredName, expectedName] of [['La Source', '  Turn 1  ', 'Turn 1'], ['Turn 1', '   ', '']]) {
                await userEvent.click(screen.getByRole('button', { name: /new map/i }));
                await userEvent.click(screen.getByRole('button', { name: 'Tagged Circuit ACC' }));
                await userEvent.click(await screen.findByRole('button', { name: `${previousName} corner, slow 0.0% → 50.0%` }));
                const editName = screen.getByRole('textbox', { name: 'Segment name' });
                expect(editName).toHaveValue(previousName);
                await userEvent.clear(editName);
                await userEvent.type(editName, enteredName);
                await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
                await userEvent.click(screen.getByRole('button', { name: /save/i }));
                const { name, ...unnamedSegment } = savedSegment;
                await waitFor(() => expect(mockedApi.put).toHaveBeenLastCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                    centerline_segments: [{ ...unnamedSegment, ...(expectedName ? { name: expectedName } : {}) }],
                })));
                await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            }
            await userEvent.click(screen.getByRole('button', { name: /new map/i }));
            await userEvent.click(screen.getByRole('button', { name: 'Tagged Circuit ACC' }));
            await userEvent.click(await screen.findByRole('button', { name: 'corner, slow 0.0% → 50.0%' }));
            expect(screen.getByRole('textbox', { name: 'Segment name' })).toHaveValue('');
            const latestContexts = (HTMLCanvasElement.prototype.getContext as jest.Mock).mock.results;
            expect(latestContexts[latestContexts.length - 1].value.fillText).toHaveBeenCalledWith('corner, slow', 718, 24, 240);
        });

        it('names an existing unnamed segment and resets cancelled names before selecting a new range', async () => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Final corner 50.0% → 75.0%' }));
            expect(screen.getByRole('textbox', { name: 'Segment name' })).toHaveValue('');
            await userEvent.type(screen.getByRole('textbox', { name: 'Segment name' }), 'Bus Stop');
            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            await userEvent.click(screen.getByRole('button', { name: 'Bus Stop Final corner 50.0% → 75.0%' }));
            await userEvent.type(screen.getByRole('textbox', { name: 'Segment name' }), ' discarded');
            await userEvent.click(screen.getByRole('button', { name: 'Cancel selection' }));
            expect(screen.getByRole('button', { name: 'Bus Stop Final corner 50.0% → 75.0%' })).toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            expect(screen.getByRole('textbox', { name: 'Segment name' })).toHaveValue('');
            await userEvent.click(screen.getByRole('button', { name: 'Cancel selection' }));
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenLastCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [{ ...tag, name: 'Bus Stop' }],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });

        it('saves multiple tags as one segment and edits them without changing its identity', async () => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            await userEvent.click(screen.getByRole('checkbox', { name: 'corner' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'slow' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'fast' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'fast' }));
            expect(screen.getByRole('checkbox', { name: 'corner' })).toBeChecked();
            expect(screen.getByRole('checkbox', { name: 'slow' })).toBeChecked();
            expect(screen.getByRole('checkbox', { name: 'fast' })).not.toBeChecked();
            await userEvent.click(screen.getByRole('button', { name: 'Add segment' }));
            expect(screen.getByRole('button', { name: 'corner, slow 0.0% → 50.0%' })).toBeInTheDocument();
            expect(screen.queryByRole('button', { name: 'slow 0.0% → 50.0%' })).not.toBeInTheDocument();

            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            screen.getAllByRole('checkbox').forEach((checkbox) => expect(checkbox).not.toBeChecked());
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
            await userEvent.click(screen.getByRole('checkbox', { name: 'fast' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'fast' }));
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
            await userEvent.click(screen.getByRole('button', { name: 'Cancel selection' }));

            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            const expectedTags = [tag, expect.objectContaining({
                id: expect.any(String), tags: ['corner', 'slow'], start_position: 0, end_position: 0.5,
            })];
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                samples: { middle_line: samples, left_boundary: [samples[0]], right_boundary: [], pit_lane: [] },
                centerline_segments: expectedTags,
            })));
            const savedTags = (mockedApi.put.mock.calls[0][1] as any).centerline_segments;
            expect(savedTags).toHaveLength(2);
            expect(new Set(savedTags.map((savedTag: typeof tag) => savedTag.id)).size).toBe(2);
            expect(mockedApi.put.mock.calls[0][1]).not.toHaveProperty('centerline_tags');
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: /new map/i }));
            await userEvent.click(screen.getByRole('button', { name: 'Tagged Circuit ACC' }));
            await userEvent.click(await screen.findByRole('button', { name: 'corner, slow 0.0% → 50.0%' }));
            expect(screen.getByRole('checkbox', { name: 'corner' })).toBeChecked();
            expect(screen.getByRole('checkbox', { name: 'slow' })).toBeChecked();
            await userEvent.click(screen.getByRole('checkbox', { name: 'slow' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'fast' }));
            await userEvent.click(screen.getByRole('button', { name: 'Swap start/end' }));
            await userEvent.click(screen.getByRole('button', { name: 'Update segment' }));
            expect(screen.getByRole('button', { name: 'corner, fast 50.0% → 0.0% (across start/finish)' })).toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenLastCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [tag, { id: savedTags[1].id, tags: ['corner', 'fast'], start_position: 0.5, end_position: 0 }],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Remove segment corner, fast' }));
            expect(screen.queryByRole('button', { name: /corner, fast 50.0%/ })).not.toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenLastCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [tag],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });

        it('waits for the backend list and displays the options it returns', async () => {
            let resolveOptions!: (value: any) => void;
            await openTaggedMap([], () => new Promise((resolve) => { resolveOptions = resolve; }));
            expect(screen.getByText('Loading tags...')).toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Select range' })).toBeDisabled();
            await act(async () => resolveOptions({ data: { tags: ['backend tag'] }, status: 200 }));
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            const tagSelect = screen.getByRole('group', { name: 'Segment tags' });
            expect(within(tagSelect).getAllByRole('checkbox')).toHaveLength(1);
            expect(within(tagSelect).getByRole('checkbox', { name: 'backend tag' })).toBeInTheDocument();
        });

        it('allows retrying a failed tag list request while preserving existing tags', async () => {
            const loadOptions = jest.fn().mockRejectedValueOnce(new Error('Offline'))
                .mockResolvedValue({ data: { tags: tagOptions }, status: 200 });
            await openTaggedMap([tag], loadOptions);
            expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load centerline tags.');
            expect(screen.getByRole('button', { name: 'Select range' })).toBeDisabled();
            expect(screen.getByText('Final corner')).toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: 'Retry loading tags' }));
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            expect(screen.queryByRole('alert')).not.toBeInTheDocument();
            expect(loadOptions).toHaveBeenCalledTimes(2);
        });

        it('disables new range tags when the backend list is empty', async () => {
            await openTaggedMap([], async () => ({ data: { tags: [] }, status: 200 }));
            expect(await screen.findByText('No centerline tags available.')).toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Select range' })).toBeDisabled();
        });

        it('selects ranges across start/finish, swaps their direction, and keeps tags when saving the bounded map', async () => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 578);
            clickMap(718, 42);
            expect(screen.getByRole('status')).toHaveTextContent('75.0% → 25.0% (across start/finish)');
            await userEvent.click(screen.getByRole('button', { name: 'Swap start/end' }));
            expect(screen.getByRole('status')).toHaveTextContent('25.0% → 75.0%');
            await userEvent.click(screen.getByRole('button', { name: 'Swap start/end' }));
            await userEvent.click(screen.getByRole('checkbox', { name: 'long straight' }));
            await userEvent.click(screen.getByRole('button', { name: 'Add segment' }));
            await userEvent.click(screen.getByRole('tab', { name: 'Bounded Map' }));
            expect(screen.queryByRole('button', { name: 'Select range' })).not.toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({
                centerline_segments: [tag, expect.objectContaining({ tags: ['long straight'], start_position: 0.75, end_position: 0.25 })],
            })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });

        it('cancels unfinished selections on tab changes and saves tag removal', async () => {
            await openTaggedMap([tag]);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: /Final corner 50.0%/ }));
            expect(screen.getByRole('button', { name: /Final corner 50.0%/ })).toHaveAttribute('aria-pressed', 'true');
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            await userEvent.click(screen.getByRole('checkbox', { name: 'corner' }));
            await userEvent.click(screen.getByRole('tab', { name: 'Bounded Map' }));
            await userEvent.click(screen.getByRole('tab', { name: 'Centerline Map' }));
            expect(screen.queryByRole('button', { name: 'Cancel selection' })).not.toBeInTheDocument();
            await waitFor(() => expect(screen.getByRole('button', { name: 'Select range' })).toBeEnabled());
            await userEvent.click(screen.getByRole('button', { name: 'Select range' }));
            clickMap(182, 42);
            clickMap(718, 578);
            screen.getAllByRole('checkbox').forEach((checkbox) => expect(checkbox).not.toBeChecked());
            expect(screen.getByRole('button', { name: 'Add segment' })).toBeDisabled();
            await userEvent.click(screen.getByRole('button', { name: 'Cancel selection' }));
            await userEvent.click(screen.getByRole('button', { name: 'Remove segment Final corner' }));
            expect(screen.getByText('No segments yet.')).toBeInTheDocument();
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.put).toHaveBeenCalledWith('/circuit-map/tagged-map', expect.objectContaining({ centerline_segments: [] })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
        });
    });

    describe('removing a saved map', () => {
        const savedMap = {
            id: 'map/1', game: 'acc', circuit_name: 'Test Circuit', resolution: 1000,
            samples: {
                left_boundary: [{ bin: 1, normalized_position: 0.001, x: 1, y: 0, z: 2, sample_count: 1 }],
            },
        };

        const selectSavedMap = async () => {
            mockedApi.get.mockImplementation(async (url: string) => ({
                data: url === '/circuit-map/list' ? { list: [savedMap] } : savedMap,
                status: 200,
            } as any));
            renderCircuitMaps();
            await userEvent.click(await screen.findByRole('button', { name: 'Test Circuit ACC' }));
            await waitFor(() => expect(screen.getByRole('button', { name: /remove map/i })).toBeEnabled());
        };

        const openDeleteDialog = async () => {
            await userEvent.click(screen.getByRole('button', { name: /remove map/i }));
            return screen.getByRole('alertdialog');
        };

        it('disables removal for an unsaved map', async () => {
            renderCircuitMaps();
            await screen.findByText('No global maps found.');
            expect(screen.getByRole('button', { name: /remove map/i })).toBeDisabled();
        });

        it('requires confirmation and preserves the map and edits on cancel', async () => {
            await selectSavedMap();
            await userEvent.type(screen.getByLabelText('Circuit name'), ' edited');
            const dialog = await openDeleteDialog();
            expect(within(dialog).getByText(/Permanently remove “Test Circuit”/)).toHaveTextContent('removed for everyone');
            expect(mockedApi.delete).not.toHaveBeenCalled();
            await userEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
            expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
            expect(screen.getByLabelText('Circuit name')).toHaveValue('Test Circuit edited');
            expect(screen.getByText('1 samples')).toBeInTheDocument();
            expect(mockRemoveCachedCircuitMap).not.toHaveBeenCalled();
        });

        it('removes the selected map after success, clears the editor, and prevents duplicate requests', async () => {
            let resolveDelete!: (value: any) => void;
            mockedApi.delete.mockReturnValue(new Promise((resolve) => { resolveDelete = resolve; }));
            await selectSavedMap();
            const dialog = await openDeleteDialog();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Remove map' }));
            expect(mockedApi.delete).toHaveBeenCalledWith('/circuit-map/map%2F1');
            expect(within(dialog).getByRole('button', { name: 'Removing...' })).toBeDisabled();
            expect(within(dialog).getByRole('button', { name: 'Cancel' })).toBeDisabled();
            fireEvent.keyDown(dialog, { key: 'Escape' });
            expect(screen.getByRole('alertdialog')).toBeInTheDocument();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Removing...' }));
            expect(mockedApi.delete).toHaveBeenCalledTimes(1);
            expect(mockRemoveCachedCircuitMap).not.toHaveBeenCalled();

            await act(async () => { resolveDelete({ status: 204 }); });

            expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
            expect(screen.getByText('No global maps found.')).toBeInTheDocument();
            expect(screen.getByLabelText('Circuit name')).toHaveValue('');
            expect(screen.getByText('0 samples')).toBeInTheDocument();
            expect(screen.getByRole('button', { name: /remove map/i })).toBeDisabled();
            expect(mockRemoveCachedCircuitMap).toHaveBeenCalledWith('map/1');

            await userEvent.type(screen.getByLabelText('Circuit name'), 'New Circuit');
            await userEvent.click(screen.getByRole('button', { name: /save/i }));
            await waitFor(() => expect(mockedApi.post).toHaveBeenCalledWith('/circuit-map', expect.objectContaining({ circuit_name: 'New Circuit' })));
            await waitFor(() => expect(screen.getByRole('button', { name: /save/i })).toBeEnabled());
            expect(mockedApi.put).not.toHaveBeenCalled();
        });

        it('ignores an older map load that finishes after the selected map is removed', async () => {
            let resolveFirstMap!: (value: any) => void;
            const firstMap = { ...savedMap, id: 'first-map', circuit_name: 'First Circuit' };
            mockedApi.get.mockImplementation((url: string) => {
                if (url === '/circuit-map/list') return Promise.resolve({ data: { list: [firstMap, savedMap] }, status: 200 } as any);
                if (url === '/circuit-map/first-map') return new Promise((resolve) => { resolveFirstMap = resolve; });
                return Promise.resolve({ data: savedMap, status: 200 } as any);
            });
            renderCircuitMaps();
            await userEvent.click(await screen.findByRole('button', { name: 'First Circuit ACC' }));
            expect(screen.getByRole('button', { name: /remove map/i })).toBeDisabled();
            await userEvent.click(screen.getByRole('button', { name: 'Test Circuit ACC' }));
            await waitFor(() => expect(screen.getByRole('button', { name: /remove map/i })).toBeEnabled());
            const dialog = await openDeleteDialog();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Remove map' }));
            await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
            await act(async () => { resolveFirstMap({ data: firstMap, status: 200 }); });
            expect(screen.getByLabelText('Circuit name')).toHaveValue('');
            expect(screen.getByText('0 samples')).toBeInTheDocument();
            expect(screen.queryByRole('button', { name: 'Test Circuit ACC' })).not.toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'First Circuit ACC' })).toBeInTheDocument();
        });

        it('waits for an active list refresh before allowing removal', async () => {
            await selectSavedMap();
            let resolveList!: (value: any) => void;
            mockedApi.get.mockReturnValueOnce(new Promise((resolve) => { resolveList = resolve; }));
            await userEvent.click(screen.getByRole('button', { name: /refresh/i }));
            expect(screen.getByRole('button', { name: /remove map/i })).toBeDisabled();
            await act(async () => { resolveList({ data: { list: [savedMap] }, status: 200 }); });
            expect(screen.getByRole('button', { name: /remove map/i })).toBeEnabled();
        });

        it('preserves the map on failure and allows retry', async () => {
            mockedApi.delete.mockRejectedValueOnce(new Error('Network unavailable'));
            await selectSavedMap();
            const dialog = await openDeleteDialog();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Remove map' }));
            expect(await within(dialog).findByRole('alert')).toHaveTextContent('Could not remove this map. Please try again.');
            expect(screen.getByLabelText('Circuit name')).toHaveValue('Test Circuit');
            expect(screen.getByText('1 samples')).toBeInTheDocument();
            expect(mockRemoveCachedCircuitMap).not.toHaveBeenCalled();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Remove map' }));
            await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
            expect(mockedApi.delete).toHaveBeenCalledTimes(2);
            expect(screen.getByText('No global maps found.')).toBeInTheDocument();
        });

        it('clears a stale entry when the API confirms the map was already removed', async () => {
            mockedApi.delete.mockRejectedValue({ status: 404, data: { message: 'Circuit map not found' } });
            await selectSavedMap();
            const dialog = await openDeleteDialog();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Remove map' }));
            await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
            expect(mockRemoveCachedCircuitMap).toHaveBeenCalledWith('map/1');
            expect(screen.getByText('No global maps found.')).toBeInTheDocument();
        });

        it('does not treat an unknown endpoint as a successful removal', async () => {
            mockedApi.delete.mockRejectedValue({ status: 404, data: { message: 'Cannot DELETE /circuit-map/map%2F1' } });
            await selectSavedMap();
            const dialog = await openDeleteDialog();
            fireEvent.click(within(dialog).getByRole('button', { name: 'Remove map' }));
            expect(await within(dialog).findByRole('alert')).toBeInTheDocument();
            expect(mockRemoveCachedCircuitMap).not.toHaveBeenCalled();
        });
    });
});
