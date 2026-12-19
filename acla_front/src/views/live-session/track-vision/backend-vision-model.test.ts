import apiService from 'services/api.service';
import { loadBackendPositionModel } from './backend-vision-model';
import { BackendVisionModel, loadBackendSegmentationModel } from 'common/vision/model-catalogue';

jest.mock('services/api.service', () => ({ __esModule: true, default: { get: jest.fn(), getBinary: jest.fn() } }));
const metadata: BackendVisionModel = {
    id: 'a'.repeat(24), name: 'track-segments', task: 'segment', filename: 'best.onnx', classNames: ['curb', 'track'],
    sha256: 'b'.repeat(64), sizeBytes: 4, downloadPath: `/ai-model/ultralytics/${'a'.repeat(24)}/file`,
};
const catalogueModel = { ...metadata, _id: metadata.id, createdAt: '2026-10-15T12:00:00Z', metadata: { imgsz: 768 } };
const layerNames = ['road-surface', 'driving-use'];
const companionId = 'b'.repeat(24);
const primaryLayer = { ...catalogueModel, classNames: ['asphalt road', 'curb'], metadata: {
    imgsz: 768, segmentationLayer: 'road-surface', segmentationLayers: layerNames, segmentationPrimary: true,
    segmentationLayerModelIds: { 'driving-use': companionId },
} };
const companionLayer = { ...catalogueModel, _id: companionId, name: 'track-driving-use', classNames: ['alternative road', 'directly drivable'], metadata: {
    imgsz: 512, segmentationLayer: 'driving-use', segmentationLayers: layerNames, segmentationPrimary: false,
} };
const positionMetadata: BackendVisionModel = { ...metadata, name: 'track-position', task: 'position',
    classNames: ['reference_delta_x', 'reference_delta_y', 'reference_delta_z'] };
const localCoordinates = { coordinateFrame: 'car_local', coordinateAxes: ['right', 'forward', 'up'] };
const positionCatalogueModel = { ...catalogueModel, ...positionMetadata,
    metadata: { format: 'acla-position-cnn-v3', artifactFormat: 'onnx', imgsz: 512, ...localCoordinates } };
const prepare = jest.fn();

beforeEach(() => {
    window.visionModelCache = { prepare };
    (apiService.get as jest.Mock).mockResolvedValue({ data: [positionCatalogueModel] });
    (apiService.getBinary as jest.Mock).mockResolvedValue(new ArrayBuffer(4));
});
afterEach(() => { delete window.visionModelCache; });

it('checks the backend version and reuses local weights without downloading', async () => {
    prepare.mockResolvedValue(new Uint8Array([1, 2]));
    const result = await loadBackendPositionModel();
    expect(apiService.get).toHaveBeenCalledWith('/ai-model/ultralytics', { name: 'track-position' });
    expect(prepare).toHaveBeenCalledWith(positionMetadata);
    expect(apiService.getBinary).not.toHaveBeenCalled();
    expect(result!.metadata.classNames).toEqual(positionMetadata.classNames);
    expect(new Uint8Array(result!.bytes)).toEqual(new Uint8Array([1, 2]));
});

it('downloads missing weights from the backend and saves them before inference', async () => {
    prepare.mockResolvedValueOnce(null).mockResolvedValueOnce(new Uint8Array([7]));
    await loadBackendPositionModel();
    expect(apiService.getBinary).toHaveBeenCalledWith(metadata.downloadPath, { timeoutMs: 300000 });
    expect(prepare).toHaveBeenLastCalledWith(positionMetadata, new ArrayBuffer(4));
});

it('coalesces simultaneous panel loads into one ONNX download', async () => {
    prepare.mockResolvedValueOnce(null).mockResolvedValueOnce(new Uint8Array([7]));
    const [first, second] = await Promise.all([loadBackendPositionModel(), loadBackendPositionModel()]);
    expect(first).toBe(second);
    expect(apiService.getBinary).toHaveBeenCalledTimes(1);
    expect(prepare).toHaveBeenCalledTimes(2);
});

it('rejects invalid model IDs without fetching any weights', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel, _id: '../model' }] });
    await expect(loadBackendPositionModel()).rejects.toThrow('invalid vision model metadata');
    expect(prepare).not.toHaveBeenCalled();
    expect(apiService.getBinary).not.toHaveBeenCalled();
});

it('preserves cache errors and never downloads another model as a fallback', async () => {
    prepare.mockRejectedValue(new Error('Unable to read cached model'));
    await expect(loadBackendPositionModel()).rejects.toThrow('Unable to read cached model');
    expect(apiService.getBinary).not.toHaveBeenCalled();
});

it('loads the newest position ONNX at its training resolution using the existing cache', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [
        { ...positionCatalogueModel, _id: 'd'.repeat(24), createdAt: '2026-10-14T12:00:00Z', metadata: { format: 'acla-yolo-position-v1', imgsz: 768 } },
        { ...catalogueModel, _id: 'c'.repeat(24) },
        positionCatalogueModel,
    ] });
    prepare.mockResolvedValue(new Uint8Array([9]));
    const [first, second] = await Promise.all([loadBackendPositionModel(), loadBackendPositionModel()]);
    expect(first).toBe(second);
    expect(first).toMatchObject({ inputSize: 512, metadata: { id: metadata.id, task: 'position' } });
    expect(apiService.get).toHaveBeenCalledWith('/ai-model/ultralytics', { name: 'track-position' });
    expect(prepare).toHaveBeenCalledWith(positionMetadata);
    expect(apiService.getBinary).not.toHaveBeenCalled();
});

it('returns no position ONNX when only a segmentation model exists', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [catalogueModel] });
    await expect(loadBackendPositionModel()).resolves.toBeNull();
    expect(prepare).not.toHaveBeenCalled();
});

it('selects the latest ONNX upload even when a newer legacy checkpoint exists', async () => {
    const legacy = { ...positionCatalogueModel, _id: 'f'.repeat(24), filename: 'best.pt', createdAt: '2026-10-17T12:00:00Z' };
    const newer = { ...positionCatalogueModel, _id: 'e'.repeat(24), filename: 'BEST.ONNX', createdAt: '2026-10-16T12:00:00Z' };
    prepare.mockResolvedValueOnce(null).mockResolvedValueOnce(new Uint8Array([7]));
    (apiService.get as jest.Mock).mockResolvedValue({ data: [legacy, positionCatalogueModel, newer] });
    await expect(loadBackendPositionModel()).resolves.toMatchObject({ metadata: { id: newer._id, filename: 'BEST.ONNX' } });
    expect(apiService.getBinary).toHaveBeenCalledWith(`/ai-model/ultralytics/${newer._id}/file`, { timeoutMs: 300000 });
});

it.each(['best.pt', 'best.PT', 'best.onnx.pt', undefined])(
    'never loads a non-ONNX artifact (%s), even if metadata claims ONNX', async (filename) => {
        (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel, filename }] });
        await expect(loadBackendPositionModel()).resolves.toBeNull();
        expect(prepare).not.toHaveBeenCalled();
        expect(apiService.getBinary).not.toHaveBeenCalled();
    });

it('retries downloading ONNX after a failed checksum verification', async () => {
    prepare.mockResolvedValueOnce(null).mockRejectedValueOnce(new Error('Track Vision model checksum mismatch. Retry the download.'))
        .mockResolvedValueOnce(null).mockResolvedValueOnce(new Uint8Array([7]));
    await expect(loadBackendPositionModel()).rejects.toThrow('checksum mismatch');
    await expect(loadBackendPositionModel()).resolves.toMatchObject({ metadata: positionMetadata });
    expect(apiService.getBinary).toHaveBeenCalledTimes(2);
});

it.each(['acla-yolo-position-v1', 'acla-yolo-position-v2', 'future-position-v999', undefined])(
    'loads the newest position model regardless of its format label (%s)', async (format) => {
        const newer = { ...positionCatalogueModel, _id: 'e'.repeat(24), createdAt: '2026-10-16T19:22:34Z',
            metadata: { format, imgsz: 768, ...localCoordinates } };
        (apiService.get as jest.Mock).mockResolvedValue({ data: [positionCatalogueModel, newer] });
        prepare.mockResolvedValue(new Uint8Array([9]));
        await expect(loadBackendPositionModel()).resolves.toMatchObject({ inputSize: 768, metadata: { id: newer._id } });
        expect(prepare).toHaveBeenCalledWith(expect.objectContaining({ id: newer._id }));
    });

it.each([undefined, '768', 0, 518, 4096])('identifies an unusable position input size (%s)', async (imgsz) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel, metadata: { imgsz } }] });
    await expect(loadBackendPositionModel()).rejects.toThrow('metadata.imgsz');
    expect(prepare).not.toHaveBeenCalled();
});

it('preserves the published category vocabulary and order for position inference', async () => {
    const categories = { game: ['iracing', 'acc'], map_name: ['nurburgring_24h', 'Autodromo Nazionale Monza'] };
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel,
        metadata: { format: 'arbitrary-future-version', imgsz: 768, categories, ...localCoordinates } }] });
    prepare.mockResolvedValue(new Uint8Array([9]));
    await expect(loadBackendPositionModel()).resolves.toMatchObject({ categories });
});

const temporal = { type: 'gru', sequenceLength: 4, order: 'oldest-to-newest', targetFrame: 'last',
    padding: 'repeat-first', state: 'reset-per-window' };

const orientation = { order: ['heading', 'pitch', 'roll'], units: 'radians', frame: 'world' };

const positionV2 = { ...positionCatalogueModel, _id: 'c'.repeat(24), name: 'position_model_v2',
    metadata: { ...positionCatalogueModel.metadata, format: 'acla-position-resnet18-convlstm-v1',
        inference: { schemaVersion: 7, orientation, temporal: { ...temporal, type: 'convlstm' } } } };

it('loads and coalesces v1 and v2 independently using the latest ONNX for each exact name', async () => {
    const newerV2 = { ...positionV2, _id: 'd'.repeat(24), createdAt: '2026-10-16T12:00:00Z' };
    (apiService.get as jest.Mock).mockResolvedValue({ data: [positionV2, positionCatalogueModel, newerV2,
        { ...newerV2, _id: 'e'.repeat(24), filename: 'best.pt', createdAt: '2026-10-17T12:00:00Z' }] });
    prepare.mockImplementation(async (_model, bytes) => bytes ? new Uint8Array(bytes) : null);
    const [v1, v2, sameV1, sameV2] = await Promise.all([
        loadBackendPositionModel('v1'), loadBackendPositionModel('v2'),
        loadBackendPositionModel('v1'), loadBackendPositionModel('v2'),
    ]);
    expect(v1).toBe(sameV1);
    expect(v2).toBe(sameV2);
    expect(v1).toMatchObject({ metadata: { name: 'track-position', id: positionCatalogueModel._id } });
    expect(v2).toMatchObject({ metadata: { name: 'position_model_v2', id: newerV2._id }, sequenceLength: 4 });
    expect(apiService.get).toHaveBeenCalledTimes(2);
    expect(apiService.get).toHaveBeenCalledWith('/ai-model/ultralytics', { name: 'track-position' });
    expect(apiService.get).toHaveBeenCalledWith('/ai-model/ultralytics', { name: 'position_model_v2' });
    expect(apiService.getBinary).toHaveBeenCalledTimes(2);
    expect(apiService.getBinary).toHaveBeenCalledWith(`/ai-model/ultralytics/${newerV2._id}/file`, { timeoutMs: 300000 });
});

it.each(['v1', 'v2'] as const)('does not fall back to the other version when %s is unavailable', async (version) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [version === 'v1' ? positionV2 : positionCatalogueModel] });
    await expect(loadBackendPositionModel(version)).resolves.toBeNull();
    expect(prepare).not.toHaveBeenCalled();
});

it('clears a failed v2 load so it can be retried', async () => {
    (apiService.get as jest.Mock).mockRejectedValueOnce(new Error('Offline')).mockResolvedValue({ data: [positionV2] });
    prepare.mockResolvedValue(new Uint8Array([9]));
    await expect(loadBackendPositionModel('v2')).rejects.toThrow('Offline');
    await expect(loadBackendPositionModel('v2')).resolves.toMatchObject({ metadata: { name: 'position_model_v2' } });
    expect(apiService.get).toHaveBeenCalledTimes(2);
});

it('supports single-frame v2 exports without temporal metadata', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionV2,
        metadata: { ...positionV2.metadata, inference: { schemaVersion: 6, orientation } } }] });
    prepare.mockResolvedValue(new Uint8Array([9]));
    await expect(loadBackendPositionModel('v2')).resolves.toMatchObject({ sequenceLength: 1 });
});

it.each([
    { ...temporal, type: 'lstm' }, { ...temporal, type: 'convlstm', state: 'persistent' },
    { ...temporal, type: 'convlstm', padding: 'zeros' }, { ...temporal, type: 'convlstm', sequenceLength: 1 },
])('rejects incompatible v2 temporal windows (%j)', async (configuration) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionV2,
        metadata: { ...positionV2.metadata, inference: { schemaVersion: 7, orientation, temporal: configuration } } }] });
    await expect(loadBackendPositionModel('v2')).rejects.toThrow('metadata.inference.temporal');
    expect(prepare).not.toHaveBeenCalled();
});

it.each([6, 7])('loads orientation-aware position schema %s', async (schemaVersion) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel,
        metadata: { ...positionCatalogueModel.metadata, inference: { schemaVersion, orientation,
            ...(schemaVersion === 7 ? { temporal } : {}) } } }] });
    prepare.mockResolvedValue(new Uint8Array([9]));
    await expect(loadBackendPositionModel()).resolves.toMatchObject({ sequenceLength: schemaVersion === 7 ? 4 : 1 });
});

it.each([undefined, { ...orientation, units: 'degrees' }, { ...orientation, frame: 'local' },
    { ...orientation, order: 'heading,pitch,roll' },
    { ...orientation, order: ['roll', 'pitch', 'heading'] }])('rejects incompatible orientation metadata (%j)', async (configuration) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel,
        metadata: { ...positionCatalogueModel.metadata, inference: { schemaVersion: 7, temporal, orientation: configuration } } }] });
    await expect(loadBackendPositionModel()).rejects.toThrow('world heading, pitch, roll');
    expect(prepare).not.toHaveBeenCalled();
});

it('passes the published GRU window length to position inference', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel,
        metadata: { ...positionCatalogueModel.metadata, format: 'acla-position-cnn-gru-v1',
            inference: { schemaVersion: 5, temporal } } }] });
    prepare.mockResolvedValue(new Uint8Array([9]));
    await expect(loadBackendPositionModel()).resolves.toMatchObject({ sequenceLength: 4 });
    expect(prepare).toHaveBeenCalledWith(positionMetadata);
});

it('keeps single-frame inference when no temporal metadata is published', async () => {
    prepare.mockResolvedValue(new Uint8Array([9]));
    await expect(loadBackendPositionModel()).resolves.toMatchObject({ sequenceLength: 1 });
});

it.each([
    undefined, null, { ...temporal, sequenceLength: 0 }, { ...temporal, sequenceLength: 1 },
    { ...temporal, sequenceLength: 2.5 }, { ...temporal, sequenceLength: '4' },
    { ...temporal, type: 'lstm' }, { ...temporal, order: 'newest-to-oldest' },
    { ...temporal, targetFrame: 'first' }, { ...temporal, padding: 'zeros' },
    { ...temporal, state: 'persistent' },
])('rejects unsupported temporal metadata before preparing weights (%j)', async (configuration) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel,
        metadata: { ...positionCatalogueModel.metadata, inference: { schemaVersion: 5, temporal: configuration } } }] });
    await expect(loadBackendPositionModel()).rejects.toThrow('metadata.inference.temporal');
    expect(prepare).not.toHaveBeenCalled();
});

it.each([
    {},
    { ...localCoordinates, coordinateFrame: 'world' },
    { ...localCoordinates, coordinateAxes: ['right', 'up', 'forward'] },
    { ...localCoordinates, coordinateAxes: ['right', 'forward'] },
    { ...localCoordinates, coordinateAxes: 'right,forward,up' },
])('rejects missing or incompatible position coordinates before loading weights (%j)', async (coordinates) => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel,
        metadata: { imgsz: 512, ...coordinates } }] });
    await expect(loadBackendPositionModel()).rejects.toThrow('car-local right/forward/up offsets');
    expect(prepare).not.toHaveBeenCalled();
    expect(apiService.getBinary).not.toHaveBeenCalled();
});

describe.each([
    { task: 'position', model: positionCatalogueModel, load: () => loadBackendPositionModel() },
])('$task model selection', ({ model, load }) => {
    it('selects the latest upload date for the exact model name and task, regardless of catalogue order', async () => {
        const older = { ...model, _id: 'f'.repeat(24), createdAt: '2026-10-15T12:30:00Z', updatedAt: '2026-10-16T12:00:00Z' };
        const newer = { ...model, _id: 'b'.repeat(24), createdAt: '2026-10-15T09:00:00-04:00' };
        const otherName = { ...model, _id: 'c'.repeat(24), name: `${model.name}-v99`, createdAt: '2026-10-16T12:00:00Z' };
        const otherTask = { ...model, _id: 'd'.repeat(24), task: 'detect', createdAt: '2026-10-16T12:00:00Z' };
        prepare.mockResolvedValue(new Uint8Array([9]));
        for (const data of [[older, otherName, newer, otherTask], [otherTask, newer, otherName, older]]) {
            (apiService.get as jest.Mock).mockResolvedValue({ data });
            await expect(load()).resolves.toMatchObject({ metadata: { id: newer._id, name: model.name, task: model.task } });
            expect(prepare).toHaveBeenLastCalledWith(expect.objectContaining({
                id: newer._id, downloadPath: `/ai-model/ultralytics/${newer._id}/file`,
            }));
        }
    });

    it('breaks equal upload-date ties by model ID consistently', async () => {
        const tied = { ...model, _id: 'e'.repeat(24) };
        prepare.mockResolvedValue(new Uint8Array([9]));
        for (const data of [[model, tied], [tied, model]]) {
            (apiService.get as jest.Mock).mockResolvedValue({ data });
            await expect(load()).resolves.toMatchObject({ metadata: { id: tied._id } });
        }
    });

    it('checks for a newer upload with the same name on the next load', async () => {
        const newer = { ...model, _id: 'b'.repeat(24), createdAt: '2026-10-16T12:00:00Z' };
        (apiService.get as jest.Mock).mockResolvedValueOnce({ data: [model] }).mockResolvedValueOnce({ data: [model, newer] });
        prepare.mockResolvedValue(new Uint8Array([9]));
        await expect(load()).resolves.toMatchObject({ metadata: { id: model._id } });
        await expect(load()).resolves.toMatchObject({ metadata: { id: newer._id } });
        expect(apiService.get).toHaveBeenCalledTimes(2);
    });

    it.each([undefined, 'invalid-date'])('rejects an unverifiable upload date (%s)', async (createdAt) => {
        (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...model, createdAt }] });
        await expect(load()).rejects.toThrow('Invalid vision model upload date');
        expect(prepare).not.toHaveBeenCalled();
    });
});

it('loads the latest layered segmentation and its exact linked companion at their published resolutions', async () => {
    const position = { ...positionCatalogueModel, _id: 'c'.repeat(24) };
    (apiService.get as jest.Mock).mockImplementation(async (path: string) => ({ data: path.endsWith(companionId) ? companionLayer : [
        { ...catalogueModel, createdAt: '2026-10-18T12:00:00Z' },
        { ...primaryLayer, _id: 'd'.repeat(24), createdAt: '2026-10-14T12:00:00Z' },
        position, primaryLayer,
    ] }));
    prepare.mockImplementation(async (_model, bytes) => bytes ? new Uint8Array(bytes) : null);
    const [segment, sameSegment, regression, sameRegression] = await Promise.all([
        loadBackendSegmentationModel(), loadBackendSegmentationModel(), loadBackendPositionModel(), loadBackendPositionModel(),
    ]);
    expect(segment).toBe(sameSegment);
    expect(regression).toBe(sameRegression);
    expect(segment).toMatchObject([
        { name: 'road-surface', inputSize: 768, metadata: { id: primaryLayer._id, classNames: primaryLayer.classNames } },
        { name: 'driving-use', inputSize: 512, metadata: { id: companionId, classNames: companionLayer.classNames } },
    ]);
    expect(regression).toMatchObject({ inputSize: 512, metadata: { id: position._id, task: 'position' } });
    expect(apiService.get).toHaveBeenCalledTimes(3);
    expect(apiService.get).toHaveBeenCalledWith('/ai-model/ultralytics', { name: 'track-segments' });
    expect(apiService.get).toHaveBeenCalledWith(`/ai-model/ultralytics/${companionId}`);
    expect(apiService.getBinary).toHaveBeenCalledTimes(3);
    expect(apiService.getBinary).toHaveBeenCalledWith(metadata.downloadPath, { timeoutMs: 300000 });
    expect(apiService.getBinary).toHaveBeenCalledWith(`/ai-model/ultralytics/${companionId}/file`, { timeoutMs: 300000 });
    expect(apiService.getBinary).toHaveBeenCalledWith(`/ai-model/ultralytics/${position._id}/file`, { timeoutMs: 300000 });
});

it.each([undefined, '768', 0, 518, 4096])('rejects an unusable segmentation input size (%s)', async (imgsz) => {
    (apiService.get as jest.Mock).mockResolvedValueOnce({ data: [primaryLayer] })
        .mockResolvedValueOnce({ data: { ...companionLayer, metadata: { ...companionLayer.metadata, imgsz } } });
    await expect(loadBackendSegmentationModel()).rejects.toThrow('metadata.imgsz');
    expect(prepare).not.toHaveBeenCalled();
});

it('skips segmentation releases without named layers', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [catalogueModel] });
    await expect(loadBackendSegmentationModel()).resolves.toBeNull();
    expect(prepare).not.toHaveBeenCalled();
});

it('rejects incomplete segmentation manifests before any weight is downloaded', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...primaryLayer,
        metadata: { ...primaryLayer.metadata, segmentationLayerModelIds: {} } }] });
    await expect(loadBackendSegmentationModel()).rejects.toThrow('invalid layer manifest');
    expect(prepare).not.toHaveBeenCalled();
});

it.each([
    { ...companionLayer, _id: 'e'.repeat(24) },
    { ...companionLayer, metadata: { ...companionLayer.metadata, segmentationLayers: [...layerNames].reverse() } },
])('rejects a mismatched linked companion before preparing any weights', async (companion) => {
    (apiService.get as jest.Mock).mockResolvedValueOnce({ data: [primaryLayer] }).mockResolvedValueOnce({ data: companion });
    await expect(loadBackendSegmentationModel()).rejects.toThrow('does not match the published layers');
    expect(prepare).not.toHaveBeenCalled();
});

it('rejects ambiguous labels across segmentation layers before preparing any weights', async () => {
    (apiService.get as jest.Mock).mockResolvedValueOnce({ data: [primaryLayer] })
        .mockResolvedValueOnce({ data: { ...companionLayer, classNames: [...companionLayer.classNames, ' Asphalt  Road '] } });
    await expect(loadBackendSegmentationModel()).rejects.toThrow('must have distinct labels');
    expect(prepare).not.toHaveBeenCalled();
});

it('does not load unrelated model names', async () => {
    (apiService.get as jest.Mock).mockResolvedValue({ data: [{ ...positionCatalogueModel, name: 'other-position' }] });
    await expect(loadBackendPositionModel()).resolves.toBeNull();
    expect(prepare).not.toHaveBeenCalled();
});
