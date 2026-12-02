import type { PolicyCameraImage } from 'views/live-session/live-session-recording/policy-camera';
import type { DrivingPolicyInput } from './driving-memory';

type ArchivedCamera = { width: number; height: number; pixels: Blob };
export type RecordedInputReads = Map<ArchivedCamera, Promise<PolicyCameraImage>>;
export type ArchivedRecordedInput = (reads: RecordedInputReads) => Promise<DrivingPolicyInput>;

function readTrainingBytes(blob: Blob): Promise<ArrayBuffer> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as ArrayBuffer);
        reader.onerror = () => reject(reader.error ?? new Error('Could not read recorded training data.'));
        reader.readAsArrayBuffer(blob);
    });
}

function restoreCamera(camera: ArchivedCamera, reads: RecordedInputReads): Promise<PolicyCameraImage> {
    const cached = reads.get(camera);
    if (cached) return cached;
    const read = readTrainingBytes(camera.pixels).then(bytes =>
        ({ width: camera.width, height: camera.height, rgb: new Uint8Array(bytes) }));
    reads.set(camera, read);
    return read;
}

/** Share archived history images and let the browser page stored pixels to disk. */
export class RecordedInputArchive {
    private cameras = new WeakMap<PolicyCameraImage, ArchivedCamera>();

    private archiveCamera(image: PolicyCameraImage): ArchivedCamera {
        let camera = this.cameras.get(image);
        if (!camera) {
            camera = { width: image.width, height: image.height, pixels: new Blob([image.rgb]) };
            this.cameras.set(image, camera);
        }
        return camera;
    }

    archive({ features, cameras, recordedHistory, recurrent }: DrivingPolicyInput): ArchivedRecordedInput {
        const archivedFeatures = new Blob([Float64Array.from(features)]);
        const archivedCameras = cameras.map(image => image && this.archiveCamera(image));
        const archivedHistory = recordedHistory?.map(({ camera, ...frame }) => ({ ...frame, camera: this.archiveCamera(camera) }));
        return async (reads) => {
            const [featureBytes, cameras, recordedHistory] = await Promise.all([
                readTrainingBytes(archivedFeatures),
                Promise.all(archivedCameras.map(camera => camera && restoreCamera(camera, reads))),
                archivedHistory && Promise.all(archivedHistory.map(async ({ camera, ...frame }) =>
                    ({ ...frame, camera: await restoreCamera(camera, reads) }))),
            ]);
            return { features: Array.from(new Float64Array(featureBytes)), cameras, recurrent,
                ...(recordedHistory && { recordedHistory }) };
        };
    }
}
