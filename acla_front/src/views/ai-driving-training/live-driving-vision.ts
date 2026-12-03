import type { TrackVisionHandle } from 'views/live-session/track-vision/LiveTrackVision';
import type { TrackVisionFrame } from 'views/live-session/track-vision/track-vision-types';
import type { DrivingVisionObservationFrame } from './driving-observation';
import { encodeDrivingVisionFrame } from './driving-vision';

/** Read only the same-frame segmentation and depth products, never Track Vision's position model. */
export class LiveDrivingVisionReader {
    private readonly encoded = new WeakMap<TrackVisionFrame['detections'], Pick<DrivingVisionObservationFrame, 'vision' | 'visionError'>>();
    private readonly pending = new WeakSet<TrackVisionHandle>();

    read(source: TrackVisionHandle | null): (DrivingVisionObservationFrame & Pick<TrackVisionFrame, 'timing'>) | null {
        if (!source) return null;
        // Renew CPU depth demand while Kestrel is on the live input source. Track Vision
        // will read depth before publishing future frames; the first one may still be pending.
        if (!this.pending.has(source)) {
            this.pending.add(source);
            const request = source.requestDepthValues();
            const done = () => { this.pending.delete(source); };
            void request.then(done, done);
        }
        const capture = source.getLatestDetection();
        if (!capture) return null;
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
        return { capturedAt, telemetry, timing, ...input };
    }
}
