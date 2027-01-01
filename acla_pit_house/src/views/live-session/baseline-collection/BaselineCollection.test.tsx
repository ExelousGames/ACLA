import React, { useContext, useRef } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
    OPERATION_COMPONENT_NAMES,
    OperationComponentRefProvider,
    useRegisterOperationComponentRef,
} from 'contexts/OperationComponentRefContext';
import apiService from 'services/api.service';
import { LiveSessionContext, LiveSessionProvider } from '../LiveSessionContext';
import { liveTelemetryStore } from '../live-telemetry-store';
import BaselineCollection from './BaselineCollection';

jest.mock('services/api.service', () => ({ post: jest.fn() }));
jest.mock('contexts/AiLabelsContext', () => ({
    useAiLabels: () => ({ getLabelName: (id: string) => id === 'early' ? 'Early braking' : undefined }),
}));

function AnalysisResults() {
    useRegisterOperationComponentRef(useRef({
        getComponentName: () => OPERATION_COMPONENT_NAMES.LIVE_VISUALIZATION_MANAGER,
        getCurrentVisualizations: () => [],
    }));
    useRegisterOperationComponentRef(useRef({
        getComponentName: () => 'visualization:analysis-results',
        waitForAnalysisResultPage: async () => undefined,
    }));
    const { analysisResultPages } = useContext(LiveSessionContext);
    return <div>{analysisResultPages[0]?.elements[0]?.labels.map(label => label.label_name).join(', ')}</div>;
}

it('resolves baseline analysis labels without a mounted assistant', async () => {
    liveTelemetryStore.resetSession();
    (apiService.post as jest.Mock).mockResolvedValue({ data: { segments: [{
        start_index: 0, end_index: 1,
        labels: ['early', 'unknown'].map(label_name => ({ label_name, start_index: 0, end_index: 1 })),
    }] } });
    render(
        <OperationComponentRefProvider>
            <LiveSessionProvider>
                <BaselineCollection name="baseline-collection" />
                <AnalysisResults />
            </LiveSessionProvider>
        </OperationComponentRefProvider>,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    act(() => {
        [0, 1].forEach((position, index) => liveTelemetryStore.publishFrame({
            type: 'frame', game: 'ac', sequence: index + 1, committedSequence: 0, committedCount: 0,
            sample: { Graphics_normalized_car_position: position },
        }));
    });
    fireEvent.click(screen.getByRole('button', { name: 'Request Analysis' }));
    expect(await screen.findByRole('button', { name: 'Analysis Complete' })).toBeDisabled();
    expect(screen.getByText('Early braking, unknown')).toBeInTheDocument();
});
