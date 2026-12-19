import { findLatestModel, modelInputSize, prepareModel } from 'common/vision/model-catalogue';
import { POSITION_MODEL_NAMES, PositionModelVersion } from './vision-config';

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
    return { ...await prepareModel(model), inputSize, categories: model.metadata?.categories,
        sequenceLength: temporal?.sequenceLength ?? 1 };
}

const positionPending: Partial<Record<PositionModelVersion, ReturnType<typeof loadPositionModel>>> = {};
export function loadBackendPositionModel(version: PositionModelVersion = 'v1') {
    if (!positionPending[version]) positionPending[version] = loadPositionModel(POSITION_MODEL_NAMES[version])
        .finally(() => { delete positionPending[version]; });
    return positionPending[version]!;
}
