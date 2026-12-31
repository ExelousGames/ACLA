import React, { useContext } from 'react';
import { act, renderHook } from '@testing-library/react';
import { LiveSessionContext, LiveSessionProvider } from './LiveSessionContext';
import LiveSessionDetectionManager from './LiveSessionDetectionManager';
import { getPersistedLiveSessionDraft } from './live-session-draft-storage';
import type { RecordingViewUpdate } from './live-session-types';
import { RecordingState } from './recording-state';

const owner = 'driver@example.com';
const filePath = 'C:\\recordings\\ac_123_0123456789ab.jsonl';
const wrapper = ({ children }: React.PropsWithChildren) => (
    <LiveSessionProvider ownerEmail={owner}>
        <LiveSessionDetectionManager />
        {children}
    </LiveSessionProvider>
);

it('keeps AC active through pause and replay, finishes video before telemetry, and restores the recording', async () => {
    let onFrame!: (update: RecordingViewUpdate) => void;
    let finishVideo!: () => void;
    const stopVideo = jest.fn(() => new Promise<void>(resolve => { finishVideo = resolve; }));
    const start = jest.fn().mockResolvedValue({ ok: true, game: 'ac', filePath, startedAt: 1 });
    const stop = jest.fn().mockResolvedValue({ game: 'ac', filePath, writtenSamples: 2 });
    Object.defineProperty(window, 'electronAPI', {
        configurable: true,
        value: {
            startRecordingSession: start,
            stopRecordingSession: stop,
            onRecordingViewUpdate: (callback: typeof onFrame) => { onFrame = callback; },
        },
    });
    const { result, unmount } = renderHook(() => useContext(LiveSessionContext), { wrapper });
    await act(async () => { result.current.startLiveSession('ac'); });
    expect(result.current.recordingState).toBe(RecordingState.READY);
    await act(async () => {
        await result.current.startRecordingSession('ac', stopVideo);
        result.current.setRecordingMetadata({ sessionName: 'Practice', mapName: '', carName: '', gameRecordedFrom: 'ac' });
    });
    expect(start).toHaveBeenCalledWith({ game: 'ac', video: true });

    let sequence = 0;
    const emit = (sample: RecordingViewUpdate['sample']) => onFrame({
        type: 'frame', game: 'ac', sample, sequence: ++sequence, committedSequence: 0, committedCount: 0,
    });
    act(() => {
        emit({ Graphics_status: 2, Static_track: 'ks_nurburgring - layout_gp', Static_car_model: 'ks_mazda_mx5_cup' });
        emit({ Graphics_status: 3 });
        emit({ Graphics_status: 1 });
        emit({ Graphics_status: 2 });
    });
    expect(stopVideo).not.toHaveBeenCalled();
    expect(result.current.recordingState).toBe(RecordingState.RECORDING);
    await act(async () => { emit({ Graphics_status: 0 }); emit({ Graphics_status: 0 }); });
    expect(stopVideo).toHaveBeenCalledTimes(1);
    expect(stop).not.toHaveBeenCalled();
    await act(async () => { finishVideo(); });
    expect(stop).toHaveBeenCalledTimes(1);
    expect(getPersistedLiveSessionDraft(owner)).toMatchObject({
        sessionGame: 'ac', telemetryFilePath: filePath, recordedSampleCount: 2,
        lastRuntimeState: RecordingState.UPLOAD_READY, recordingMetadata: { gameRecordedFrom: 'ac' },
    });

    unmount();
    const { result: restored } = renderHook(() => useContext(LiveSessionContext), { wrapper });
    expect(restored.current.staticData).toMatchObject({
        Static_track: 'ks_nurburgring - layout_gp', Static_car_model: 'ks_mazda_mx5_cup',
    });
});
