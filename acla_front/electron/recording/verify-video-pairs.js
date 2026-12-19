// The recorder truncates MP4 presentation times to whole microseconds for JSONL.
const TIMESTAMP_TOLERANCE_SECONDS = 1e-6 + 1e-9;

async function verifyVideoPairs(filePath, committedTimes) {
  const { Input, MP4, FilePathSource, EncodedPacketSink } = require('mediabunny');
  const input = new Input({ formats: [MP4], source: new FilePathSource(filePath) });
  try {
    const tracks = await input.getVideoTracks();
    if (tracks.length !== 1) throw new Error('A video recording must contain one video track paired with telemetry.');

    // Inspect the muxed samples, since the encoder can drop or reorder submitted frames.
    const times = [];
    const sink = new EncodedPacketSink(tracks[0]);
    for await (const packet of sink.packets(undefined, undefined, { metadataOnly: true })) {
      if (!packet.byteLength || times.length >= committedTimes.length) {
        throw new Error('The video and telemetry frame counts do not match.');
      }
      times.push(packet.timestamp);
    }
    if (times.length !== committedTimes.length) throw new Error('The video and telemetry frame counts do not match.');

    // Encoded packets arrive in decode order. Compare in presentation order.
    times.sort((a, b) => a - b);
    for (let index = 0; index < times.length; index++) {
      const difference = Math.abs(times[index] - committedTimes[index]);
      if (!Number.isFinite(difference) || difference > TIMESTAMP_TOLERANCE_SECONDS || times[index] === times[index - 1]) {
        throw new Error(`Video frame ${index + 1} does not match its telemetry timestamp.`);
      }
    }
  } finally {
    input.dispose();
  }
}

module.exports = { verifyVideoPairs };
