import { render, screen } from '@testing-library/react';
import type { RecordedClipPlanStep } from './driving-recorded-evaluation';
import RecordedClipEvaluationPanel from './RecordedClipEvaluationPanel';

test('plots the whole forecast and leaves gaps where the recorded trajectory is missing', () => {
    const steps: RecordedClipPlanStep[] = [0, 1, 2].map(timeSeconds => ({
        timeSeconds,
        predicted: { pedal: 0.1, steering: 0.2, gear: 1, speedKmh: 36, localVelocityMps: [0, 10 + timeSeconds, 0] },
        recorded: { pedal: 0.1, steering: 0.2, speedKmh: 36, localVelocityMps: timeSeconds === 1 ? null : [0, 9, 0] },
    }));
    render(<RecordedClipEvaluationPanel evaluation={{ clips: [{
        id: 'braking', title: 'Braking clip', plans: [{ issuedAtSeconds: 3, steps }],
    }] }} />);

    const graph = screen.getByRole('img', { name: 'Forward velocity (m/s)' });
    // eslint-disable-next-line testing-library/no-node-access -- The SVG path commands show whether the recorded line bridges the gap.
    const commands = (series: string) => graph.querySelector(`[data-series="${series}"] path`)
        ?.getAttribute('d')?.match(/[ML]/g);
    expect(commands('predicted')).toEqual(['M', 'L', 'L']);
    expect(commands('recorded')).toEqual(['M', 'M']);
    expect(graph).toHaveTextContent('Kestrel 12 m/s at 2 s');

    const speed = screen.getByRole('img', { name: 'Speed (km/h)' });
    expect(speed).toHaveTextContent('Recorded 36 km/h at 1 s');
});
