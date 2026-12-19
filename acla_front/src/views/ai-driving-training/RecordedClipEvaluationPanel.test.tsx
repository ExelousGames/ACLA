import { render, screen, within } from '@testing-library/react';
import type { EvaluationLocalVelocity, RecordedClipPlanStep } from './driving-recorded-evaluation';
import RecordedClipEvaluationPanel from './RecordedClipEvaluationPanel';

test('extends a single XY trajectory from the origin using the velocity and duration of every forecast step', () => {
    const velocities: EvaluationLocalVelocity[] = [[99, 99, 0], [2, 10, 800], [-4, 6, -800], [1, -2, 0], [0, 2, 50]];
    const steps: RecordedClipPlanStep[] = [0, 0.1, 0.25, 0.5, 0.75].map((timeSeconds, index) => ({
        timeSeconds,
        predicted: { pedal: 0.1, steering: 0.2, gear: 1, speedKmh: 36, localVelocityMps: velocities[index] },
        recorded: { pedal: 0.1, steering: 0.2, speedKmh: 36, localVelocityMps: [0, 0.25].includes(timeSeconds) ? null : [0, 9, 0] },
    }));
    render(<RecordedClipEvaluationPanel evaluation={{ clips: [{
        id: 'braking', title: 'Braking clip', plans: [{ issuedAtSeconds: 3, steps }],
    }] }} />);

    const graph = screen.getByRole('img', { name: 'Local XY trajectory (m)' });
    expect(screen.getAllByRole('img')).toHaveLength(4);
    // eslint-disable-next-line testing-library/no-node-access -- Inspect the geometry of the single predicted line.
    const paths = graph.querySelectorAll('path');
    expect(paths).toHaveLength(1);
    const path = paths[0].getAttribute('d') ?? '';
    expect(path.match(/[ML]/g)).toEqual(['M', 'L', 'L', 'L', 'L']);
    const [start, first, second, third, last] = path.trim().split(' ')
        .map(vertex => vertex.slice(1).split(',').map(Number));
    expect(first[0]).toBeGreaterThan(start[0]);
    expect((start[1] - first[1]) / (first[0] - start[0])).toBeCloseTo(5);
    expect(second[0]).toBeLessThan(first[0]);
    expect(second[1]).toBeLessThan(first[1]);
    expect(third[1]).toBeGreaterThan(second[1]);
    expect(last[0]).toBe(third[0]);
    expect(within(graph).getByText('Start X 0 · Y 0 m at 0 s')).toBeInTheDocument();
    expect(within(graph).getByText('Kestrel X -0.4 · Y 1.9 m at 0.25 s')).toBeInTheDocument();
    expect(within(graph).getByText('Kestrel X -0.15 · Y 1.9 m at 0.75 s')).toBeInTheDocument();
    expect(within(graph).getByText('Recorded X 0 · Y 0.9 m at 0.1 s')).toBeInTheDocument();
    expect(within(graph).queryByText(/^Recorded .* at 0\.5 s$/)).not.toBeInTheDocument();

    const speed = screen.getByRole('img', { name: 'Speed (km/h)' });
    expect(speed).toHaveTextContent('Recorded 36 km/h at 0.25 s');
});
