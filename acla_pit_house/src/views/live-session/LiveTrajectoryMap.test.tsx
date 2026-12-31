import React from 'react';
import { act, render, screen, waitFor } from '@testing-library/react';
import CircuitMapsProvider, { useCircuitMaps } from 'contexts/CircuitMapsContext';
import apiService from 'services/api.service';
import { loadTopLapReferenceModel } from 'services/topLapReferenceService';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { liveTelemetryStore } from './live-telemetry-store';
import LiveTrajectoryMap from './LiveTrajectoryMap';

jest.mock('radix-ui/internal', () => jest.requireActual('radix-ui/dist/internal.js'), { virtual: true });
jest.mock('services/api.service', () => ({ get: jest.fn() }));
jest.mock('services/topLapReferenceService', () => ({ loadTopLapReferenceModel: jest.fn() }));

const track = 'ks_nurburgring - layout_gp';
const map: CircuitMapDto = {
    id: 'ac-gp', game: 'ac', source_track_key: track, circuit_name: 'GP', resolution: 1000,
    samples: {
        middle_line: [[0, 0, 0], [500, 100, 0], [625, 100, 100], [750, 0, 100]].map(([bin, x, y]) => ({
            bin, normalized_position: bin / 1000, x, y, z: 10, sample_count: 1, updated_at: '',
        })),
    },
};
const context = {
    setTransform: jest.fn(), clearRect: jest.fn(), fillRect: jest.fn(),
    createRadialGradient: () => ({ addColorStop: jest.fn() }),
    beginPath: jest.fn(), moveTo: jest.fn(), lineTo: jest.fn(), stroke: jest.fn(), arc: jest.fn(), fill: jest.fn(),
};
const originalObserver = window.ResizeObserver;

beforeEach(() => {
    jest.clearAllMocks();
    liveTelemetryStore.resetSession();
    window.ResizeObserver = jest.fn(() => ({ observe: jest.fn(), disconnect: jest.fn() })) as any;
    jest.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as any);
});

afterEach(() => {
    window.ResizeObserver = originalObserver;
    jest.restoreAllMocks();
});

const frame = (sequence: number, position?: number) => liveTelemetryStore.publishFrame({
    type: 'frame', game: 'ac', sequence, committedSequence: 0, committedCount: 0,
    sample: {
        Graphics_status: 2, Static_track: track, Static_car_model: 'ks_mazda_mx5_cup', Graphics_player_car_id: 0,
        ...(position === undefined ? {} : { Graphics_normalized_car_position: position }),
    },
});

it('loads the exact AC layout and moves the player along the X/Y middle line using normalized lap progress', async () => {
    const otherLayout = { ...map, id: 'other', source_track_key: 'ks_nurburgring' };
    (apiService.get as jest.Mock).mockImplementation(async (url, params) => {
        if (url === '/circuit-map/list') return { data: params.game === 'ac' ? [otherLayout, map] : [] };
        return { data: map };
    });
    frame(1, 0.25);
    render(<LiveTrajectoryMap name="live-map" />, { wrapper: CircuitMapsProvider });
    await waitFor(() => expect(context.arc).toHaveBeenCalledTimes(1));
    expect(apiService.get).toHaveBeenCalledWith('/circuit-map/ac-gp');
    expect(loadTopLapReferenceModel).not.toHaveBeenCalled();
    expect(screen.queryByRole('group', { name: 'Reference lap pedals' })).not.toBeInTheDocument();
    expect(screen.queryByText(/Reference lap|opponents/i)).not.toBeInTheDocument();

    const [left, top] = context.moveTo.mock.calls[0];
    const [right, bottom] = context.lineTo.mock.calls[1];
    expect(right).toBeGreaterThan(left);
    expect(bottom).toBeGreaterThan(top);
    expect(context.arc).toHaveBeenLastCalledWith((left + right) / 2, top, 6, 0, Math.PI * 2);

    act(() => { frame(2, 0.875); });
    expect(context.arc).toHaveBeenLastCalledWith(left, (top + bottom) / 2, 6, 0, Math.PI * 2);
    act(() => { frame(3, 1); });
    expect(context.arc).toHaveBeenLastCalledWith(left, top, 6, 0, Math.PI * 2);
});

it('picks up a newly saved AC middle line while open and waits for player progress', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [] });
    let maps: ReturnType<typeof useCircuitMaps>;
    function Viewer() {
        maps = useCircuitMaps();
        return <LiveTrajectoryMap name="live-map" />;
    }
    frame(1);
    render(<Viewer />, { wrapper: CircuitMapsProvider });
    expect(await screen.findByText('Circuit middle line unavailable')).toBeInTheDocument();
    act(() => maps.upsertCachedCircuitMap(map));
    expect(await screen.findByText('Waiting for live positions')).toBeInTheDocument();
    expect(context.stroke).toHaveBeenCalled();
    expect(context.arc).not.toHaveBeenCalled();
    act(() => { frame(2, 0); });
    expect(context.arc).toHaveBeenCalledTimes(1);
});
