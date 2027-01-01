import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import AcSessionTraining from './AcSessionTraining';
import type { AcTrainingProgress } from './ac-training';
import { initialTrainingState, type TrainingState } from './driving-training-loop';
import type { TrainingAnnotation } from './RecordedTrainingRanges';

const folder = 'D:/AC recordings';
const button = (name: string) => screen.getByRole('button', { name });

function setup() {
    let reject!: (reason: Error) => void;
    let progress!: (data: AcTrainingProgress) => void;
    const unsubscribe = jest.fn();
    const api = window.acSessionTraining = {
        chooseFolder: jest.fn(), install: jest.fn(async () => 'D:/assettocorsa'),
        start: jest.fn(() => new Promise<TrainingAnnotation>((_, fail) => { reject = fail; })),
        finish: jest.fn(), acknowledge: jest.fn(),
        cancel: jest.fn(async () => reject(new Error('Cancelled'))),
        onProgress: jest.fn((listener: typeof progress) => { progress = listener; return unsubscribe; }),
    };
    const state: TrainingState = { ...initialTrainingState, mode: 'evaluation', source: 'ai' };
    const driver = { state, drivingAC: true, stop: jest.fn(), suspendForPlacement: jest.fn(async () => true), resumeAfterPlacement: jest.fn() };
    const props = { workingFolder: folder, driver, liveVision: { reset: jest.fn() }, onBusyChange: jest.fn(), onExport: jest.fn() };
    const view = render(<AcSessionTraining {...props} />);
    return { api, props, view, unsubscribe, progress, fail: (text: string) => reject(new Error(text)) };
}

afterEach(() => { delete window.acSessionTraining; });

it('validates whole seconds and counts down captured time across a reset', async () => {
    const { api, props, view, progress } = setup();
    const controller = new AbortController();
    const automatic = {
        cycle: 0, status: '', blocker: null, stopping: false,
        start: jest.fn(async (_folder: string, capture: (signal: AbortSignal) => Promise<unknown>) => {
            await capture(controller.signal);
        }),
        stop: () => controller.abort(),
    };
    view.rerender(<AcSessionTraining {...props} automatic={automatic} />);
    const duration = screen.getByRole('spinbutton', { name: 'Exploration duration (seconds)' });
    expect(duration).toHaveValue(60);
    for (const value of ['', '5', '6.5']) {
        fireEvent.change(duration, { target: { value } });
        expect(button('Start automatic training')).toBeDisabled();
    }
    fireEvent.change(duration, { target: { value: '15' } });
    fireEvent.click(button('Start automatic training'));
    view.rerender(<AcSessionTraining {...props} automatic={{ ...automatic, cycle: 1 }} />);
    expect(api.start).toHaveBeenCalledWith(folder, 15);
    expect(duration).toBeDisabled();
    act(() => progress({ phase: 'reset', episode: 2, frames: 210, elapsedSeconds: 7.5, message: 'Reset' }));
    expect(screen.getByText(/Cycle 1 · 8 s remaining/)).toBeVisible();
    await act(async () => controller.abort());
    expect(api.cancel).toHaveBeenCalledTimes(1);
    expect(props.onExport).not.toHaveBeenCalled();
});

it('cancels a stop during startup before CSP has acknowledged the drive', async () => {
    const { api, props, view } = setup();
    fireEvent.click(button('Record Kestrel drive'));
    props.driver.state.source = null;
    props.driver.drivingAC = false;
    view.rerender(<AcSessionTraining {...props} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Kestrel stopped before capture began.');
    expect(api.cancel).toHaveBeenCalledTimes(1);
    expect(api.finish).not.toHaveBeenCalled();
    expect(props.onExport).not.toHaveBeenCalled();
});

it('requires Kestrel driving in AC and keeps the human owner on takeover', async () => {
    const { api, props, view } = setup();
    props.driver.drivingAC = false;
    view.rerender(<AcSessionTraining {...props} />);
    expect(button('Record Kestrel drive')).toBeDisabled();
    props.driver.drivingAC = true;
    view.rerender(<AcSessionTraining {...props} />);
    fireEvent.click(button('Record Kestrel drive'));
    props.driver.state.source = 'manual';
    props.driver.drivingAC = false;
    view.rerender(<AcSessionTraining {...props} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Human takeover');
    expect(api.cancel).toHaveBeenCalledTimes(1);
    expect(props.driver.stop).not.toHaveBeenCalled();
    expect(props.onExport).not.toHaveBeenCalled();
});

it('reports errors, stops Kestrel, and cancels capture on request or unmount', async () => {
    const { api, fail, props, view, unsubscribe } = setup();
    fireEvent.click(button('Install CSP companion'));
    expect(await screen.findByText(/Companion installed/)).toBeVisible();
    expect(api.install).toHaveBeenCalled();
    fireEvent.click(button('Record Kestrel drive'));
    expect(api.start).toHaveBeenCalledWith(folder);
    await act(async () => fail('Offline session required.'));
    expect(screen.getByRole('alert')).toHaveTextContent('Offline session required.');
    expect(props.driver.stop).toHaveBeenCalledTimes(1);
    expect(props.onBusyChange).toHaveBeenLastCalledWith(false);
    fireEvent.click(button('Record Kestrel drive'));
    fireEvent.click(button('Cancel session'));
    expect(await screen.findByRole('button', { name: 'Record Kestrel drive' })).toBeEnabled();
    expect(api.cancel).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    fireEvent.click(button('Record Kestrel drive'));
    view.unmount();
    expect(api.cancel).toHaveBeenCalledTimes(2);
    expect(unsubscribe).toHaveBeenCalledTimes(1);
    expect(props.onExport).not.toHaveBeenCalled();
});
