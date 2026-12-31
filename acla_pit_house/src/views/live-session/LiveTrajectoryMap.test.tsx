import React from 'react';
import { render, screen } from '@testing-library/react';
import { useCircuitMaps } from 'contexts/CircuitMapsContext';
import { loadTopLapReferenceModel } from 'services/topLapReferenceService';
import { liveTelemetryStore } from './live-telemetry-store';
import LiveTrajectoryMap from './LiveTrajectoryMap';

jest.mock('radix-ui/internal', () => jest.requireActual('radix-ui/dist/internal.js'), { virtual: true });
jest.mock('contexts/CircuitMapsContext', () => ({ useCircuitMaps: jest.fn() }));
jest.mock('services/topLapReferenceService', () => ({ loadTopLapReferenceModel: jest.fn() }));

it('explains the AC live map limitation without requesting another simulator’s data', () => {
    const originalObserver = window.ResizeObserver;
    window.ResizeObserver = jest.fn(() => ({ observe: jest.fn(), disconnect: jest.fn() })) as any;
    const lookup = jest.fn();
    (useCircuitMaps as jest.Mock).mockReturnValue({ getCircuitMapByTrack: lookup });
    liveTelemetryStore.publishFrame({
        type: 'frame', game: 'ac', sequence: 1, committedSequence: 0, committedCount: 0,
        sample: { Graphics_status: 2, Static_track: 'monza', Static_car_model: 'ks_mazda_mx5_cup' },
    });
    try {
        render(<LiveTrajectoryMap name="live-map" />);
        expect(screen.getByRole('status')).toHaveTextContent('Live maps are unavailable for Assetto Corsa');
        expect(lookup).not.toHaveBeenCalled();
        expect(loadTopLapReferenceModel).not.toHaveBeenCalled();
    } finally {
        window.ResizeObserver = originalObserver;
    }
});
