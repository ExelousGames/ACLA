import apiService from 'services/api.service';
import { POSITION_MODEL_NAMES, PositionModelVersion } from './vision-config';
import { normalizeVisionLabel } from './vision-labels';

const CATALOGUE_PATH = '/ai-model/ultralytics';
const MODEL_ID = /^[a-f\d]{24}$/i;

export interface BackendVisionModel {
    id: string;
    name: string;
    task: 'segment' | 'position';
    filename: string;
    classNames: string[];
    sizeBytes: number;
    sha256: string;
    downloadPath: string;
}

interface CatalogueVisionModel extends Omit<BackendVisionModel, 'id' | 'downloadPath'> {
    _id: string;
    createdAt: string;
    metadata: { imgsz: number; categories?: Record<string, string[]>;
        segmentationLayer?: string; segmentationLayers?: string[]; segmentationPrimary?: boolean;
        segmentationLayerModelIds?: Record<string, string>;
        coordinateFrame?: string; coordinateAxes?: string[];
        inference?: { schemaVersion?: number; orientation?: { order: string[]; units: string; frame: string }; temporal?: {
            type: string; sequenceLength: number; order: string; targetFrame: string; padding: string; state: string;
        } } };
}

declare global {
    interface Window {
        trackVisionModels?: {
            prepare(model: BackendVisionModel, bytes?: ArrayBuffer): Promise<Uint8Array | null>;
        };
    }
}

function isOnnx(model: CatalogueVisionModel) {
    return typeof model.filename === 'string' && /\.onnx$/i.test(model.filename);
}

async function findLatestModel(name: string, task: BackendVisionModel['task']) {
    const { data } = await apiService.get<CatalogueVisionModel[]>(CATALOGUE_PATH, { name });
    if (!Array.isArray(data)) throw new Error('Invalid Track Vision model catalogue.');
    const candidates = data.filter((model) => model.name === name && model.task === task && isOnnx(model)
        && (task !== 'segment' || model.metadata?.segmentationPrimary === true))
        .map((model) => ({ model, uploadedAt: Date.parse(model.createdAt) }));
    if (candidates.some(({ uploadedAt }) => !Number.isFinite(uploadedAt))) {
        throw new Error('Invalid Track Vision model upload date.');
    }
    // Compare upload timestamps, independent of catalogue order or model-name versions.
    candidates.sort((a, b) => b.uploadedAt - a.uploadedAt || b.model._id.localeCompare(a.model._id));
    return candidates[0]?.model;
}

function toMetadata(model: CatalogueVisionModel): BackendVisionModel {
    return { id: model._id, name: model.name, task: model.task, filename: model.filename,
        classNames: model.classNames, sha256: model.sha256, sizeBytes: model.sizeBytes,
        downloadPath: `${CATALOGUE_PATH}/${model._id}/file` };
}

function validClassNames(value: unknown): value is string[] {
    return Array.isArray(value) && value.length > 0 && value.every((label) => typeof label === 'string' && label.trim());
}

async function prepare(metadata: BackendVisionModel) {
    const cache = window.trackVisionModels;
    if (!cache) throw new Error('Restart the Electron desktop app to enable local Track Vision models.');
    if (!MODEL_ID.test(metadata.id) || !validClassNames(metadata.classNames)
        || metadata.downloadPath !== `${CATALOGUE_PATH}/${metadata.id}/file`) {
        throw new Error('The backend returned invalid Track Vision model metadata.');
    }
    let bytes = await cache.prepare(metadata);
    if (!bytes) {
        const weights = await apiService.getBinary(metadata.downloadPath, { timeoutMs: 300000 });
        bytes = await cache.prepare(metadata, weights);
    }
    if (!bytes?.byteLength) throw new Error('Track Vision model preparation produced no weights.');
    return { bytes: new Uint8Array(bytes).buffer, metadata };
}

function modelInputSize(model: CatalogueVisionModel) {
    const inputSize = model.metadata?.imgsz;
    // Format labels are descriptive, not a compatibility allowlist. The inference
    // runtime checks the downloaded ONNX graph's tensor interface.
    if (!Number.isInteger(inputSize) || inputSize < 32 || inputSize > 2048 || inputSize % 32 !== 0) {
        throw new Error(`${model.name} metadata.imgsz must be an integer from 32 to 2048, divisible by 32.`);
    }
    return inputSize;
}

async function loadPositionModel(name: string) {
    const model = await findLatestModel(name, 'position');
    if (!model) return null;
    const inputSize = modelInputSize(model);
    // World-space exports have the same tensor shape, so a warm-up cannot distinguish them.
    if (model.metadata.coordinateFrame !== 'car_local'
        || !Array.isArray(model.metadata.coordinateAxes)
        || model.metadata.coordinateAxes.length !== 3
        || model.metadata.coordinateAxes.join(',') !== 'right,forward,up') {
        throw new Error('Track-position model must declare car-local right/forward/up offsets. Upload a newly trained car-local ONNX model.');
    }
    const inference = model.metadata.inference;
    const temporal = inference?.temporal;
    if (([5, 7].includes(inference?.schemaVersion ?? 0) && !temporal) || (temporal && (
        !['gru', 'convlstm'].includes(temporal.type) || !Number.isSafeInteger(temporal.sequenceLength) || temporal.sequenceLength < 2
        || temporal.order !== 'oldest-to-newest' || temporal.targetFrame !== 'last'
        || temporal.padding !== 'repeat-first' || temporal.state !== 'reset-per-window'
    ))) {
        throw new Error('Track-position model has unsupported metadata.inference.temporal.');
    }
    if (inference && [6, 7].includes(inference.schemaVersion ?? 0)
        && (!inference.orientation || !Array.isArray(inference.orientation.order)
            || inference.orientation.order.join(',') !== 'heading,pitch,roll'
            || inference.orientation?.units !== 'radians' || inference.orientation?.frame !== 'world')) {
        throw new Error('Track-position model must declare world heading, pitch, roll orientation in radians.');
    }
    return { ...await prepare(toMetadata(model)), inputSize, categories: model.metadata?.categories,
        sequenceLength: temporal?.sequenceLength ?? 1 };
}

const positionPending: Partial<Record<PositionModelVersion, ReturnType<typeof loadPositionModel>>> = {};
export function loadBackendPositionModel(version: PositionModelVersion = 'v1') {
    if (!positionPending[version]) positionPending[version] = loadPositionModel(POSITION_MODEL_NAMES[version])
        .finally(() => { delete positionPending[version]; });
    return positionPending[version]!;
}

async function loadSegmentationModels() {
    const primary = await findLatestModel('track-segments', 'segment');
    if (!primary) return null;
    const { segmentationLayer: primaryLayer, segmentationLayers: names, segmentationLayerModelIds: linked } = primary.metadata;
    if (!MODEL_ID.test(primary._id) || !Array.isArray(names) || names[0] !== primaryLayer
        || !names.includes('road-surface') || !names.includes('driving-use') || new Set(names).size !== names.length
        || names.some((name) => typeof name !== 'string' || !/^[a-z0-9]+(?:[-_][a-z0-9]+)*$/.test(name))
        || !linked || typeof linked !== 'object' || Array.isArray(linked) || Object.keys(linked).length !== names.length - 1) {
        throw new Error('Track Vision segmentation has an invalid layer manifest. Upload the complete layered model.');
    }
    const ids = names.slice(1).map((name) => linked[name]);
    if (ids.some((id) => typeof id !== 'string' || !MODEL_ID.test(id)) || new Set([primary._id, ...ids]).size !== names.length) {
        throw new Error('Track Vision segmentation has invalid links to its companion layers.');
    }
    const companions = await Promise.all(ids.map(async (id, index) => {
        const { data: model } = await apiService.get<CatalogueVisionModel>(`${CATALOGUE_PATH}/${id}`);
        const layer = names[index + 1];
        const details = model?.metadata;
        if (!model || model._id !== id || model.task !== 'segment' || !isOnnx(model) || details?.segmentationPrimary !== false
            || details.segmentationLayer !== layer || !Array.isArray(details.segmentationLayers)
            || details.segmentationLayers.length !== names.length || !names.every((name, i) => name === details.segmentationLayers?.[i])) {
            throw new Error(`Track Vision companion model for ${layer} does not match the published layers.`);
        }
        return model;
    }));
    const models = [primary, ...companions];
    const inputs = models.map(modelInputSize);
    const labels = models.map((model) => {
        if (!validClassNames(model.classNames)) throw new Error(`Track Vision segmentation has invalid labels for ${model.name}.`);
        return model.classNames.map(normalizeVisionLabel);
    });
    const unique = labels.flat();
    if (new Set(unique).size !== unique.length || !labels[names.indexOf('road-surface')].includes('asphalt road')
        || !['directly drivable', 'alternative road'].every((label) => labels[names.indexOf('driving-use')].includes(label))) {
        throw new Error('Track Vision segmentation layers must have distinct labels and include the road-surface and driving-use classes.');
    }
    return Promise.all(models.map(async (model, i) => ({ ...await prepare(toMetadata(model)), name: names[i], inputSize: inputs[i] })));
}

let segmentationPending: ReturnType<typeof loadSegmentationModels> | undefined;
export function loadBackendSegmentationModel() {
    if (!segmentationPending) segmentationPending = loadSegmentationModels().finally(() => { segmentationPending = undefined; });
    return segmentationPending;
}
