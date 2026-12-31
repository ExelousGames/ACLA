import { drivingFeatureSizes, type DrivingModelConfig } from './driving-model-config';
import type { DrivingObservation } from './driving-observation';

const WIDTH = 300;
const HEIGHT = 144;
const PADDING = 12;
const AXES = ['X', 'Y', 'Z'];

function readSamples(observation: DrivingObservation, config: DrivingModelConfig) {
    const sizes = drivingFeatureSizes(config);
    let start = 0;
    for (const feature of config.observation.features) {
        if (feature === 'centerline') break;
        start += sizes[feature];
    }
    const values = observation.features.slice(start, start + sizes.centerline);
    if (values.length !== sizes.centerline) return [];
    return Array.from({ length: values.length / 3 }, (_, index) => values.slice(index * 3, index * 3 + 3));
}

export default function CenterlineObservation({ observation, config }: {
    observation?: DrivingObservation;
    config: DrivingModelConfig;
}) {
    const { centerlineStepsPerSide: steps, centerlineStepMeters: stepMeters, centerlineScale } = config.observation;
    if (!observation) return null;
    const samples = readSamples(observation, config);
    if (!samples.length) return null;
    if (!observation.centerlineAvailable) {
        return <p className="driving-note">The model receives zero centerline offsets while the map centerline is unavailable.</p>;
    }

    // Use Live Map's default projection.
    const mapAxis = observation.context.game === 'acc' ? 1 : 2;
    const mapDirection = observation.context.game === 'iracing' ? -1 : 1;
    const x = samples.map((sample) => sample[0]);
    const y = samples.map((sample) => sample[mapAxis]);
    const minX = Math.min(0, ...x), maxX = Math.max(0, ...x);
    const minY = Math.min(0, ...y), maxY = Math.max(0, ...y);
    const minSpan = stepMeters / centerlineScale;
    const scale = Math.min((WIDTH - PADDING * 2) / Math.max(maxX - minX, minSpan),
        (HEIGHT - PADDING * 2) / Math.max(maxY - minY, minSpan));
    const project = (px: number, py: number) => [
        WIDTH / 2 + (px - (minX + maxX) / 2) * scale,
        HEIGHT / 2 + (py - (minY + maxY) / 2) * scale * mapDirection,
    ];
    const points = samples.map((sample) => project(sample[0], sample[mapAxis]));
    const [originX, originY] = project(0, 0);
    return <figure className="driving-centerline">
        <figcaption>Centerline model input · {steps * stepMeters} m each way · {stepMeters} m sampling step</figcaption>
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={`Centerline input map (X/${AXES[mapAxis]})`}>
            <polyline className="driving-centerline-behind" points={points.slice(0, steps).join(' ')} />
            <polyline className="driving-centerline-ahead" points={points.slice(steps).join(' ')} />
            <circle className="driving-centerline-origin" cx={originX} cy={originY} r="3" />
        </svg>
        <ul className="driving-centerline-key" aria-label="Map legend">
            <li className="driving-centerline-behind-key">Behind</li>
            <li className="driving-centerline-ahead-key">Ahead</li>
            <li className="driving-centerline-origin-key">Current lap progress</li>
        </ul>
    </figure>;
}
