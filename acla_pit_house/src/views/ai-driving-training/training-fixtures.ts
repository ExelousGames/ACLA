import type { TrackVisionDetection } from 'views/live-session/track-vision/track-vision-types';
import { reconstructScene } from 'views/live-session/track-vision/reconstructed-scene';
import { createLiveTelemetryStore } from 'views/live-session/live-telemetry-store';
import { readDrivingObservation, type DrivingVisionObservationFrame } from './driving-observation';
import { encodeDrivingVisionFrame } from './driving-vision';
import type { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { cloneConfig, type DrivingModelConfig } from './driving-model-config';

const fixtureSegmentationLayers = [
    { name: 'road-surface', classNames: ['road', 'car'] },
    { name: 'driving-use', classNames: ['alternative road', 'directly drivable'] },
];
const fixtureClassNames = fixtureSegmentationLayers.flatMap((layer) => layer.classNames);

export function withFixtureVision(config: DrivingModelConfig = cloneConfig()): DrivingModelConfig {
    return { ...config, segmentationLabels: [...fixtureClassNames] };
}

export function circuitMapFixture(): CircuitMapDto {
    return { id: 'training-map', game: 'acc', circuit_name: 'monza', source_track_key: 'monza', resolution: 1000,
        samples: { middle_line: Array.from({ length: 1000 }, (_, bin) => {
            const p = bin / 1000;
            return { bin, normalized_position: p, sample_count: 1, updated_at: '',
                x: p <= 0.25 ? p * 400 : p <= 0.5 ? 100 : p <= 0.75 ? (0.75 - p) * 400 : 0,
                y: p <= 0.25 ? 0 : p <= 0.5 ? (p - 0.25) * 400 : p <= 0.75 ? 100 : (1 - p) * 400,
                z: 0 };
        }) } };
}

export function trainingFixture(now = 1000, aggression = 50, circuitMap = circuitMapFixture()) {
    const store = createLiveTelemetryStore();
    store.publishFrame({ type: 'frame', game: 'acc', sequence: 1, committedSequence: 1, committedCount: 1, sample: {
        Graphics_status: 2, Static_car_model: 'GT3', Static_track: 'monza',
        Physics_local_velocity_x: 1, Physics_local_velocity_y: 30, Physics_local_velocity_z: 0, Physics_speed_kmh: 108,
        Physics_g_force_x: 0.5, Physics_g_force_y: -1, Physics_g_force_z: 1,
        Physics_heading: 0, Physics_pitch: 0, Physics_roll: 0, Physics_steer_angle: 0,
        Physics_local_angular_vel_x: 0.1, Physics_local_angular_vel_y: 0.3, Physics_local_angular_vel_z: -0.2,
        Physics_gas: 0.3, Physics_brake: 0, Graphics_normalized_car_position: 0.25,
        Physics_gear: 4, Physics_rpm: 6000,
    } });
    const live = { ...store.getSnapshot(), receivedAt: now, currentTelemetry: { ...store.getSnapshot().currentTelemetry } };
    const vision: TrackVisionDetection & DrivingVisionObservationFrame = { capturedAt: now, width: 4, height: 4, telemetry: { ...live },
        position: { coordinateFrame: 'car_local', referenceDelta: [2, 0, 0], normalizedPosition: 0.25, references: { reference: { x: 3, y: 0, z: 0 } }, inferenceMs: 1 },
        detections: { segment: { task: 'segment', width: 4, height: 4, classNames: fixtureClassNames,
            segmentationLayers: fixtureSegmentationLayers, inferenceMs: 1,
            instances: [0, 3].map((classId) => ({ classId, confidence: 1, box: [0, 0, 1, 1],
                mask: Uint8Array.from({ length: 16 }, (_, i) => Number(i % 4 === 1 || i % 4 === 2)) })) },
            depth: { task: 'depth', width: 8, height: 8, scale: 'relative', classNames: [], inferenceMs: 1,
                values: Float32Array.from({ length: 64 }, (_, i) => (i + 1) / 64) } },
        reconstruction: null, geometry: null };
    vision.reconstructedScene = reconstructScene(vision);
    vision.vision = encodeDrivingVisionFrame(vision);
    return { live, vision, circuitMap,
        observation: readDrivingObservation(live, vision, circuitMap, aggression, now).observation! };
}
