import React, { useRef, useState } from 'react';
import { fireEvent, render, screen, within } from '@testing-library/react';
import RecordedTimerAlignment, { type RecordedTimerAlignmentDraft } from './RecordedTimerAlignment';

const fields = [
    { field: 'Graphics_current_time', label: 'Current lap time' },
    { field: 'Graphics_game_time', label: 'Game time' },
] as const;

function Harness({ change, testFrame }: { change: (value: RecordedTimerAlignmentDraft) => void; testFrame?: () => void }) {
    const video = useRef<HTMLVideoElement>(null);
    const [value, setValue] = useState<RecordedTimerAlignmentDraft>(null);
    return <RecordedTimerAlignment videoRef={video} ready disabled={false} value={value} fields={fields} onChange={(next) => {
        setValue(next);
        change(next);
    }} onPreview={testFrame}>
        <video ref={video} aria-label="Original recorded video" />
    </RecordedTimerAlignment>;
}

const bounds = (left: number, top: number, width: number, height: number): DOMRect => ({
    x: left, y: top, left, top, width, height, right: left + width, bottom: top + height, toJSON: () => ({}),
});

function pointer(element: HTMLElement, type: string, clientX: number, clientY: number) {
    const event = new MouseEvent(type, { bubbles: true, cancelable: true, clientX, clientY });
    Object.defineProperty(event, 'pointerId', { value: 1 });
    fireEvent(element, event);
}

afterEach(() => jest.restoreAllMocks());

test('draws independently named timer crops on the video pixels inside the letterbox', () => {
    const change = jest.fn();
    render(<Harness change={change} />);
    const video = screen.getByLabelText('Original recorded video') as HTMLVideoElement;
    Object.defineProperties(video, { videoWidth: { value: 400 }, videoHeight: { value: 200 } });
    jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(bounds(50, 100, 400, 400));
    fireEvent.loadedMetadata(video);
    fireEvent.click(screen.getByRole('checkbox', { name: /read the timer/i }));
    fireEvent.click(screen.getByRole('button', { name: 'Select minutes area' }));

    const overlay = screen.getByRole('group', { name: 'Minutes area selection' });
    expect(overlay).toHaveStyle({ left: '0px', top: '100px', width: '400px', height: '200px' });
    jest.spyOn(overlay, 'getBoundingClientRect').mockReturnValue(bounds(50, 200, 400, 200));
    pointer(overlay, 'pointerdown', 250, 350);
    pointer(overlay, 'pointermove', 150, 250);
    pointer(overlay, 'pointerup', 150, 250);

    const minutes = { x: 0.25, y: 0.25, width: 0.25, height: 0.5 };
    expect(change).toHaveBeenLastCalledWith({ field: 'Graphics_current_time', regions: { minutes } });
    expect(screen.getByRole('button', { name: 'Redraw minutes area' })).toHaveFocus();

    fireEvent.click(screen.getByRole('button', { name: 'Select seconds area' }));
    expect(screen.getByRole('group', { name: 'Seconds area selection' })).toBe(overlay);
    pointer(overlay, 'pointerdown', 250, 250);
    pointer(overlay, 'pointerup', 350, 350);
    const seconds = { x: 0.5, y: 0.25, width: 0.25, height: 0.5 };
    expect(change).toHaveBeenLastCalledWith({ field: 'Graphics_current_time', regions: { minutes, seconds } });

    fireEvent.click(screen.getByRole('button', { name: 'Select milliseconds area' }));
    expect(screen.getByRole('group', { name: 'Milliseconds area selection' })).toBe(overlay);
    pointer(overlay, 'pointerdown', 350, 250);
    pointer(overlay, 'pointerup', 450, 350);
    const milliseconds = { x: 0.75, y: 0.25, width: 0.25, height: 0.5 };
    expect(change).toHaveBeenLastCalledWith({ field: 'Graphics_current_time', regions: { minutes, seconds, milliseconds } });
    expect(within(overlay).getByText('Minutes')).toBeInTheDocument();
    expect(within(overlay).getByText('Seconds')).toBeInTheDocument();
    expect(within(overlay).getByText('Milliseconds')).toBeInTheDocument();
});

test('selects a telemetry clock and requires keyboard-entered coordinates for all three areas before testing', () => {
    const change = jest.fn();
    const testFrame = jest.fn();
    render(<Harness change={change} testFrame={testFrame} />);
    fireEvent.click(screen.getByRole('checkbox', { name: /read the timer/i }));
    fireEvent.change(screen.getByLabelText('Telemetry variable'), { target: { value: 'Graphics_game_time' } });
    const testButton = screen.getByRole('button', { name: 'Test current frame' });
    expect(testButton).toBeDisabled();
    const minutes = within(screen.getByRole('group', { name: 'Minutes' }));
    fireEvent.click(minutes.getByText('Enter minutes area coordinates'));
    fireEvent.change(minutes.getByLabelText('Left (%)'), { target: { value: '25' } });
    fireEvent.change(minutes.getByLabelText('Right (%)'), { target: { value: '20' } });
    expect(minutes.getByRole('button', { name: 'Apply minutes area' })).toBeDisabled();
    fireEvent.change(minutes.getByLabelText('Right (%)'), { target: { value: '50' } });
    fireEvent.click(minutes.getByRole('button', { name: 'Apply minutes area' }));
    expect(testButton).toBeDisabled();

    const seconds = within(screen.getByRole('group', { name: 'Seconds' }));
    fireEvent.click(seconds.getByText('Enter seconds area coordinates'));
    fireEvent.change(seconds.getByLabelText('Left (%)'), { target: { value: '50' } });
    fireEvent.change(seconds.getByLabelText('Right (%)'), { target: { value: '75' } });
    fireEvent.click(seconds.getByRole('button', { name: 'Apply seconds area' }));
    expect(testButton).toBeDisabled();

    const milliseconds = within(screen.getByRole('group', { name: 'Milliseconds' }));
    fireEvent.click(milliseconds.getByText('Enter milliseconds area coordinates'));
    fireEvent.change(milliseconds.getByLabelText('Left (%)'), { target: { value: '75' } });
    fireEvent.click(milliseconds.getByRole('button', { name: 'Apply milliseconds area' }));

    expect(change).toHaveBeenLastCalledWith({ field: 'Graphics_game_time', regions: {
        minutes: { x: 0.25, y: 0, width: 0.25, height: 1 },
        seconds: { x: 0.5, y: 0, width: 0.25, height: 1 },
        milliseconds: { x: 0.75, y: 0, width: 0.25, height: 1 },
    } });
    fireEvent.click(testButton);
    expect(testFrame).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('checkbox', { name: /read the timer/i }));
    expect(change).toHaveBeenLastCalledWith(null);
});
