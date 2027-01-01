import React from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { useDesktopGame } from 'contexts/DesktopGameContext';
import SegmentationCapture from './SegmentationCapture';

jest.mock('contexts/DesktopGameContext', () => ({ useDesktopGame: jest.fn() }));

const game = jest.mocked(useDesktopGame);
const api = { chooseFolder: jest.fn(), install: jest.fn(), frame: jest.fn(), stop: jest.fn() };
const sample = {
    stem: 'ac_123', width: 1280, height: 720, preview: 'abc',
    shapes: ['car', 'asphalt road', 'car'].map(label => ({ label, rings: [[[1, 0], [256, 635], [400, 20]]] })),
};
const button = (name: string) => screen.getByRole('button', { name });
const advance = async (ms: number) => act(async () => { jest.advanceTimersByTime(ms); });
async function click(name: string) {
    fireEvent.click(button(name));
    await advance(0);
}

beforeEach(() => {
    jest.useFakeTimers();
    game.mockReturnValue({ detectedGame: 'ac', detectionStatus: 'detected', error: null });
    window.segmentationCapture = api;
    api.chooseFolder.mockResolvedValue('D:/frames');
    api.install.mockResolvedValue('D:/AC/apps/lua/KestrelSegmentation');
    api.stop.mockResolvedValue(undefined);
    api.frame.mockResolvedValue(sample);
});

afterEach(() => {
    delete window.segmentationCapture;
    jest.useRealTimers();
});

it('requires the selected folder and original Assetto Corsa, with one-time installation available', async () => {
    game.mockReturnValue({ detectedGame: 'acc', detectionStatus: 'detected', error: null });
    render(<SegmentationCapture />);
    expect(screen.getByText(/JPG \+ Labelme JSON/)).toBeVisible();
    await click('Install companion');
    expect(api.install).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/Restart your driving session/)).toBeVisible();
    await click('Choose folder');
    api.chooseFolder.mockResolvedValueOnce(null);
    await click('Change folder');
    expect(screen.getByText('D:/frames')).toBeVisible();
    expect(button('Start capture')).toBeDisabled();
});

it('captures at most once per second, skips paused frames and lets the user inspect individual labels', async () => {
    api.frame.mockResolvedValueOnce(null);
    render(<SegmentationCapture />);
    expect(button('Start capture')).toBeDisabled();
    await click('Choose folder');
    await click('Start capture');
    expect(api.install).not.toHaveBeenCalled();
    expect(button('Change folder')).toBeDisabled();
    expect(screen.getByText('Waiting for driving view')).toBeVisible();
    await advance(999);
    expect(api.frame).toHaveBeenCalledTimes(1);
    await advance(1);
    expect(screen.getByText('1 pair saved')).toBeVisible();
    const image = screen.getByRole('img');
    expect(image).toHaveAttribute('viewBox', '0 0 1280 720');
    expect(image.innerHTML).toContain('href="data:image/jpeg;base64,abc"');
    expect(image.innerHTML).toContain('d="M1,0 256,635 400,20Z"');
    expect(within(image).getByText('asphalt road')).toBeInTheDocument();
    await click('car');
    expect(within(image).getAllByText('car')).toHaveLength(2);
    expect(within(image).queryByText('asphalt road')).not.toBeInTheDocument();
    await click('Hide outlines');
    expect(within(image).queryByText('car')).not.toBeInTheDocument();
    await click('Stop capture');
    await advance(3000);
    expect(api.frame).toHaveBeenCalledTimes(2);
    expect(api.stop).toHaveBeenCalledTimes(1);
});

it('outlines the alternative road and its openings without drawing lines between them', async () => {
    api.frame.mockResolvedValueOnce({ ...sample, shapes: [...sample.shapes, {
        label: 'alternative road',
        rings: [
            [[0, 0], [120, 0], [120, 16], [0, 16]],
            [[72, 2], [73, 2], [73, 1], [72, 1]],
            [[76, 4], [77, 4], [77, 3], [76, 3]],
        ],
    }] });
    render(<SegmentationCapture />);
    await click('Choose folder');
    await click('Start capture');
    await click('alternative road');
    const lane = within(screen.getByRole('img')).getByText('alternative road').parentElement;
    expect(lane).toHaveAttribute('d', 'M0,0 120,0 120,16 0,16Z M72,2 73,2 73,1 72,1Z M76,4 77,4 77,3 76,3Z');
});

it('waits for canceled requests before restarting and ignores late completions', async () => {
    let complete!: (sample: object) => void;
    api.frame.mockReturnValueOnce(new Promise(resolve => { complete = resolve; }));
    const view = render(<SegmentationCapture />);
    await click('Choose folder');
    await click('Start capture');
    await advance(2000);
    await click('Stop capture');
    await click('Start capture');
    expect(api.frame).toHaveBeenCalledTimes(1);
    complete({ ...sample, stem: 'late' });
    await advance(0);
    expect(api.frame).toHaveBeenCalledTimes(2);
    expect(screen.getByText('1 pair saved')).toBeVisible();
    view.unmount();
    await advance(3000);
    expect(api.stop).toHaveBeenCalledTimes(2);
    expect(api.frame).toHaveBeenCalledTimes(2);
});

it('stops on capture failure and game loss, with a manual retry', async () => {
    api.frame.mockRejectedValueOnce(new Error('No camera response.'));
    const view = render(<SegmentationCapture />);
    await click('Choose folder');
    await click('Start capture');
    expect(screen.getByRole('alert')).toHaveTextContent('No camera response.');
    await advance(3000);
    expect(api.frame).toHaveBeenCalledTimes(1);
    await click('Start capture');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    game.mockReturnValue({ detectedGame: null, detectionStatus: 'not-detected', error: null });
    view.rerender(<SegmentationCapture />);
    await advance(3000);
    expect(api.stop).toHaveBeenCalledTimes(2);
    expect(api.frame).toHaveBeenCalledTimes(2);
    expect(button('Start capture')).toBeDisabled();
});
