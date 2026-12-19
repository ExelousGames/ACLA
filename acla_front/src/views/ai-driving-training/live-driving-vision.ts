import type { TopLapReferenceEntry } from 'services/topLapReferenceService';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import type { TrackVisionHandle } from 'views/live-session/track-vision/LiveTrackVision';
import type { TrackVisionFrame } from 'views/live-session/track-vision/track-vision-types';
import { DRIVING_HISTORY_FRAMES, type DrivingModelConfig } from './driving-model-config';
import { readDrivingObservation, type DrivingVisionObservationFrame, type LiveDrivingHistoryCapture } from './driving-observation';
import { encodeDrivingVisionFrame } from './driving-vision';

type LiveDrivingFrame = DrivingVisionObservationFrame & Pick<TrackVisionFrame, 'timing'>;

/** Read only same-frame segmentation layers and depth, never Track Vision's position model. */
export class LiveDrivingVisionReader {
    private readonly encoded = new WeakMap<TrackVisionFrame['detections'], Pick<DrivingVisionObservationFrame, 'vision' | 'visionError'>>();
    private readonly pending = new WeakSet<TrackVisionHandle>();
    private source: TrackVisionHandle | null = null;
    private unsubscribe?: () => void;
    private frame: LiveDrivingFrame | null = null;
    private history: readonly LiveDrivingFrame[] = [];
    private historyCache?: {
        referenceLap: TopLapReferenceEntry | null;
        circuitMap: CircuitMapDto | null;
        aggression: number;
        config: DrivingModelConfig;
        labels: readonly string[];
        captures: WeakMap<LiveDrivingFrame, LiveDrivingHistoryCapture | null>;
    };

    reset() { this.setSource(null); }

    getHistory() { return this.history; }

    readHistory(referenceLap: TopLapReferenceEntry | null, aggression: number,
        config: DrivingModelConfig, circuitMap: CircuitMapDto | null) {
        let cache = this.historyCache;
        if (!cache || cache.referenceLap !== referenceLap || cache.circuitMap !== circuitMap
            || cache.aggression !== aggression || cache.config !== config || cache.labels !== config.segmentationLabels) {
            cache = this.historyCache = { referenceLap, circuitMap, aggression, config,
                labels: config.segmentationLabels, captures: new WeakMap() };
        }
        const { captures } = cache;
        return this.getHistory().map((frame) => {
            if (!frame.vision || !frame.telemetry) return null;
            const cached = captures.get(frame);
            if (cached !== undefined) return cached;
            // Encode the telemetry paired with this capture, even if newer readings have arrived.
            const { observation } = readDrivingObservation(frame.telemetry, frame,
                referenceLap, aggression, frame.capturedAt, config, circuitMap);
            let capture: LiveDrivingHistoryCapture | null = null;
            if (observation) {
                const { capturedAt, features, vision, measuredAt, session, reference, context, normalizedPosition } = observation;
                capture = { capturedAt, features, vision, measuredAt, session, reference, context, normalizedPosition };
            }
            captures.set(frame, capture);
            return capture;
        });
    }

    read(source: TrackVisionHandle | null) {
        this.setSource(source);
        // Renew CPU depth demand while Kestrel is on the live input source. Track Vision
        // will read depth before publishing future frames; the first one may still be pending.
        if (source && !this.pending.has(source)) {
            this.pending.add(source);
            const request = source.requestDepthValues();
            const done = () => { this.pending.delete(source); };
            void request.then(done, done);
        }
        this.captureLatest();
        return this.frame;
    }

    private setSource(source: TrackVisionHandle | null) {
        if (source === this.source) return;
        this.unsubscribe?.();
        this.source = source;
        this.frame = null;
        this.history = [];
        this.historyCache = undefined;
        // Listen for each publication so controller work between polls cannot skip captures.
        this.unsubscribe = source?.subscribeDetection?.(() => this.captureLatest());
    }

    private captureLatest() {
        const capture = this.source?.getLatestDetection();
        if (!capture) {
            if (this.frame) this.history = [];
            this.frame = null;
            return;
        }
        const { capturedAt, telemetry, timing, detections, width, height } = capture;
        const { segment, depth } = detections;
        let input = this.encoded.get(detections);
        if (!input && segment?.task === 'segment' && depth?.task === 'depth' && depth.values) {
            try {
                input = { vision: encodeDrivingVisionFrame({ width, height, detections: { segment, depth } }) };
            } catch (reason) {
                input = { visionError: reason instanceof Error ? reason.message : 'Could not encode Track Vision inputs.' };
            }
            this.encoded.set(detections, input);
        }
        if (this.frame && capturedAt > this.frame.capturedAt) {
            this.history = [...this.history, this.frame].slice(-DRIVING_HISTORY_FRAMES);
        } else if (this.frame && capturedAt < this.frame.capturedAt) {
            this.history = [];
        }
        // Depth readback and preview changes can republish this capture.
        this.frame = { capturedAt, telemetry, timing, ...input };
    }
}
