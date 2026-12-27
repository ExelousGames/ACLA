import { act, fireEvent, render, screen, within } from '@testing-library/react';
import type { EvaluationLocalVelocity, RecordedClipPlan, RecordedClipPlanStep } from './driving-recorded-evaluation';
import type { SavedPlanReference, SavedRecordedEvaluation } from './driving-validation-file';
import RecordedClipEvaluationPanel from './RecordedClipEvaluationPanel';

function savedEvaluation(plans: RecordedClipPlan[]) {
    const references = plans.map(({ issuedAtSeconds }, index) => ({ issuedAtSeconds, offset: index * 500, length: 500 }));
    return {
        filePath: 'C:/models/test.validation.json',
        clips: [{ id: 'one', title: 'Recorded lap', plans: references }],
        readPlan: jest.fn(async (reference: SavedPlanReference) => plans[references.indexOf(reference)]),
    } satisfies SavedRecordedEvaluation;
}

const singleStep: RecordedClipPlanStep = { timeSeconds: 0.1, recorded: null,
    predicted: { pedal: 0.2, steering: 0, gear: 1, speedKmh: 40, localVelocityMps: null } };

test('loads a saved forecast without a reverse request cost and clears its score for an unscored plan', async () => {
    const legacyScore = JSON.parse(`{
        "costs": { "steeringChange": 0.1, "pedalChange": 0, "total": 0.1, "reversals": 0, "reversalHz": 0 },
        "learned": 0.4, "expectedReturn": 0.3
    }`);
    const evaluation = savedEvaluation([
        { issuedAtSeconds: 2, steps: [singleStep], score: legacyScore },
        { issuedAtSeconds: 3, steps: [singleStep] },
    ]);
    render(<RecordedClipEvaluationPanel evaluation={evaluation} />);
    expect(screen.getByText(evaluation.filePath)).toBeInTheDocument();
    const score = await screen.findByRole('region', { name: 'Proposed plan score' });
    expect(evaluation.readPlan).toHaveBeenCalledTimes(1);
    expect(evaluation.readPlan).toHaveBeenCalledWith(evaluation.clips[0].plans[0]);
    expect(within(score).getByText('0.3000')).toBeInTheDocument();
    expect(within(score).getByText('Reverse request in second gear or higher')).toBeInTheDocument();
    expect(within(score).getByText('—')).toBeInTheDocument();
    expect(within(score).getByText(/Steering reversals · 0/)).toHaveTextContent('1.00× multiplier');
    fireEvent.click(screen.getByText('Action plan values'));
    fireEvent.change(screen.getByRole('combobox', { name: 'Plan start' }), { target: { value: '3' } });
    expect(score).not.toBeInTheDocument();
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
    expect(await screen.findByRole('img', { name: 'Pedal (%)' })).toBeInTheDocument();
    expect(screen.getByRole('table')).toBeVisible();
    expect(screen.queryByRole('region', { name: 'Proposed plan score' })).not.toBeInTheDocument();
    expect(evaluation.readPlan).toHaveBeenCalledTimes(2);
    expect(evaluation.readPlan).toHaveBeenLastCalledWith(evaluation.clips[0].plans[1]);
});

test('ignores a late read from a previous validation and reports an unavailable plan', async () => {
    const plan = { issuedAtSeconds: 2, steps: [singleStep] };
    const first = savedEvaluation([plan]);
    let finish!: () => void;
    first.readPlan.mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve(plan); }));
    const { rerender } = render(<RecordedClipEvaluationPanel evaluation={first} />);
    expect(screen.getByRole('status')).toHaveTextContent('Loading plan');

    const second = savedEvaluation([plan, { ...plan, issuedAtSeconds: 3 }]);
    second.filePath = 'C:/models/new.validation.json';
    second.readPlan.mockRejectedValueOnce(new Error('File unavailable'));
    rerender(<RecordedClipEvaluationPanel evaluation={second} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('File unavailable');
    await act(async () => { finish(); });
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('File unavailable');
    fireEvent.change(screen.getByRole('combobox', { name: 'Plan start' }), { target: { value: '3' } });
    expect(await screen.findByRole('img', { name: 'Speed (km/h)' })).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
});

test('extends a single XY trajectory from the origin using the velocity and duration of every forecast step', async () => {
    const velocities: EvaluationLocalVelocity[] = [[99, 99, 0], [2, 10, 800], [-4, 6, -800], [1, -2, 0], [0, 2, 50]];
    const steps: RecordedClipPlanStep[] = [0, 0.1, 0.25, 0.5, 0.75].map((timeSeconds, index) => ({
        timeSeconds,
        predicted: { pedal: 0.1, steering: 0.2, gear: 1, speedKmh: 36, localVelocityMps: velocities[index] },
        recorded: { pedal: 0.1, steering: 0.2, speedKmh: 36, localVelocityMps: [0, 0.25].includes(timeSeconds) ? null : [0, 9, 0] },
    }));
    render(<RecordedClipEvaluationPanel evaluation={savedEvaluation([{ issuedAtSeconds: 3, steps }])} />);

    const graph = await screen.findByRole('img', { name: 'Local XY trajectory (m)' });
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
