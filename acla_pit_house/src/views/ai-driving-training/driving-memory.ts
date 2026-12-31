import type { DrivingObservation } from './driving-observation';
import { DEFAULT_DRIVING_CONFIG, DRIVING_HISTORY_FRAMES } from './driving-model-config';
import type { DrivingVisionFrame } from './driving-vision-frame';

export const DRIVING_SEQUENCE_STEPS = DRIVING_HISTORY_FRAMES + 1;

interface DrivingHistoryFrame {
    readonly capturedAt: number;
    readonly features: readonly number[];
    readonly vision: DrivingVisionFrame;
}

type DrivingCaptureBoundary = Pick<DrivingObservation, 'capturedAt' | 'measuredAt' | 'session' | 'centerlineKey' | 'context'>;
export type DrivingHistoryCapture = DrivingCaptureBoundary & Pick<DrivingObservation, 'features' | 'vision'>;

export interface DrivingPolicyInput {
    features: number[];
    vision: DrivingVisionFrame;
    /** Consecutive vision and telemetry pairs before the current capture, oldest first. */
    history: readonly DrivingHistoryFrame[];
    /** Current capture time and episode identity for diagnostics. */
    recurrent?: {
        readonly episode: object | string;
        readonly capturedAt: number;
    };
}

/** Keep consecutive observations for live inference and training. */
export class DrivingMemory {
    private frames: DrivingHistoryFrame[] = [];
    private visionCopies = new WeakMap<DrivingVisionFrame, DrivingVisionFrame>();
    private last?: DrivingCaptureBoundary;
    private episode = {};

    constructor(private readonly config = DEFAULT_DRIVING_CONFIG) {}

    reset() {
        this.frames = [];
        this.last = undefined;
        this.visionCopies = new WeakMap();
        this.episode = {};
    }

    /** Explicit predecessors are supplied oldest first, with gaps represented by null. */
    encode(observation: DrivingObservation, preceding?: readonly (DrivingHistoryCapture | null)[],
        { historyByFrame = false } = {}): DrivingPolicyInput {
        const previous = this.last;
        if (previous && this.crossesBoundary(previous, observation, historyByFrame)) this.reset();

        const { capturedAt, measuredAt, session, centerlineKey, context } = observation;
        // The caller can supply exact predecessors when the source has them.
        const history = preceding
            ? this.captureHistory(observation, preceding, historyByFrame)
            : this.frames.filter((frame) => frame.capturedAt < capturedAt).slice(-DRIVING_HISTORY_FRAMES);
        const vision = this.copyVision(observation.vision);
        if (preceding || this.last?.capturedAt !== capturedAt) {
            this.frames = [...history, { capturedAt, features: observation.features.slice(), vision }];
            this.last = { capturedAt, measuredAt, session, centerlineKey, context };
        }
        return { features: observation.features.slice(), vision, history,
            recurrent: { episode: this.episode, capturedAt } };
    }

    private crossesBoundary(previous: DrivingCaptureBoundary, next: DrivingCaptureBoundary, historyByFrame: boolean) {
        const captureGap = next.capturedAt - previous.capturedAt;
        const telemetryGap = next.measuredAt - previous.measuredAt;
        const maxGap = this.config.runtime.maxTransitionSeconds * 1000;
        return captureGap < 0 || (captureGap > 0 && telemetryGap < 0)
            || (!historyByFrame && (captureGap > maxGap || (captureGap > 0 && telemetryGap > maxGap)))
            || next.session !== previous.session || next.centerlineKey !== previous.centerlineKey
            || next.context.game !== previous.context.game || next.context.car !== previous.context.car
            || next.context.map !== previous.context.map;
    }

    private captureHistory(observation: DrivingHistoryCapture, preceding: readonly (DrivingHistoryCapture | null)[], historyByFrame: boolean) {
        const history: DrivingHistoryFrame[] = [];
        let next = observation;
        for (let i = preceding.length - 1; i >= 0 && history.length < DRIVING_HISTORY_FRAMES; i--) {
            const frame = preceding[i];
            if (!frame || frame.capturedAt >= next.capturedAt || this.crossesBoundary(frame, next, historyByFrame)) break;
            history.push({ capturedAt: frame.capturedAt, features: frame.features.slice(), vision: this.copyVision(frame.vision) });
            next = frame;
        }
        return history.reverse();
    }

    private copyVision(frame: DrivingVisionFrame) {
        // Share one snapshot of the vision buffers across every policy input using the capture.
        let vision = this.visionCopies.get(frame);
        if (!vision) {
            vision = { classNames: frame.classNames.slice(), features: frame.features.slice() };
            this.visionCopies.set(frame, vision);
        }
        return vision;
    }
}
