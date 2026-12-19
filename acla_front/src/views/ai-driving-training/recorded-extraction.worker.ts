import type { ExtractionCommand, ExtractionEvent } from './recorded-extraction';

// The packaged app uses a relative public path. Resolve lazy chunks (including ONNX)
// from the app root instead of the worker script's static/js directory.
declare let __webpack_public_path__: string;
if (__webpack_public_path__ === './') __webpack_public_path__ = new URL('../../', globalThis.location.href).href;

function send(event: ExtractionEvent) {
    const transfer: ArrayBuffer[] = [];
    if (event.type === 'batch') {
        for (const entry of event.batch as { bytes?: ArrayBuffer; vision?: ArrayBuffer }[]) {
            if (entry.bytes) transfer.push(entry.bytes);
            if (entry.vision) transfer.push(entry.vision);
        }
    }
    globalThis.postMessage(event, { transfer });
}

// Load dependencies only after setting the chunk root, including vendor chunks in packaged builds.
const handler = import('./recorded-extraction').then(({ createExtractionHandler }) => createExtractionHandler(send));
globalThis.onmessageerror = () => send({ type: 'error', message: 'Could not read the extraction command.' });
globalThis.onmessage = async ({ data }: MessageEvent<ExtractionCommand>) => {
    try { await (await handler)(data); }
    catch (error) { send({ type: 'error', message: error instanceof Error ? error.message : String(error) }); }
};
