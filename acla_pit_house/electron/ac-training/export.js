'use strict';

const { spawn } = require('node:child_process');
const { existsSync } = require('node:fs');
const fs = require('node:fs/promises');
const path = require('node:path');
const frameSize = require('../../src/data/live-session-frame-size.json');
const { verifyVideoPairs } = require('../recording/verify-video-pairs');

function startFfmpeg(args, { signal, cwd, pipeInput = false } = {}) {
  signal?.throwIfAborted();
  const child = spawn('ffmpeg', ['-nostdin', '-hide_banner', '-v', 'error', '-xerror', '-n', ...args],
    { cwd, signal, windowsHide: true, stdio: [pipeInput ? 'pipe' : 'ignore', 'ignore', 'pipe'] });
  const done = new Promise((resolve, reject) => {
    let failure, details = '';
    child.stderr.on('data', data => { details = (details + data).slice(-1024); });
    child.once('error', error => { failure = error; });
    child.stdin?.on('error', error => { failure = error; });
    // Wait for FFmpeg to release the file, including on cancellation.
    child.once('close', code => {
      if (signal?.aborted) reject(signal.reason);
      else if (failure?.code === 'ENOENT') reject(new Error('Install FFmpeg with libx264 on PATH and restart Pit House.'));
      else if (failure || code !== 0) reject(new Error(`AC video export failed: ${failure?.message || details.trim() || code}`));
      else resolve();
    });
  });
  return { stdin: child.stdin, done };
}

function checkFfmpeg() {
  return startFfmpeg(['-f', 'lavfi', '-i', 'color=s=16x16', '-frames:v', '1', '-c:v', 'libx264', '-f', 'null', '-']).done;
}

function startFrameWriter(folder, controller) {
  // Keep the camera aspect ratio and one numbered JPEG per CSP sample. The
  // original capture clock is applied only when assembling the MP4.
  const size = frameSize.width + ':' + frameSize.height;
  const { stdin, done } = startFfmpeg(['-f', 'mjpeg', '-probesize', '32', '-i', 'pipe:0',
    '-vf', `scale=${size}:force_original_aspect_ratio=decrease,pad=${size}:(ow-iw)/2:(oh-ih)/2,setsar=1`,
    '-pix_fmt', 'yuvj420p', '-fps_mode', 'passthrough', '-q:v', '2', '-start_number', '1', 'frames/%d.jpg'],
    { cwd: folder, pipeInput: true });
  done.catch(error => controller.abort(error));
  return {
    write(jpeg) {
      return new Promise((resolve, reject) => stdin.write(jpeg, error => error ? reject(error) : resolve()));
    },
    close() {
      stdin.end();
      return done;
    },
  };
}

function trainingRanges(frames) {
  const ranges = [];
  let first = 0;
  for (let i = 1; i <= frames.length; i++) {
    if (i < frames.length && frames[i].sample.Static_number_of_session === frames[first].sample.Static_number_of_session
        && frames[i].timeUs - frames[i - 1].timeUs <= 1500000) continue;
    // History and all 51 targets must fit on the same side of a CSP reset.
    const start = frames[first].timeUs;
    if (i - first >= 4) {
      const origin = start + Math.ceil((frames[first + 3].timeUs - start) / 100000) * 100000;
      if (origin + 5100000 <= frames[i - 1].timeUs) appendEpisodeRanges(ranges, frames, first, i - 1);
    }
    first = i;
  }
  return ranges;
}

// Integrate yaw in each direction on the actual capture clock. Prefer cuts on
// straights and leave room for history, control lead and the five-second plan.
function appendEpisodeRanges(ranges, frames, first, last) {
  const end = frames[last].timeUs;
  let start = frames[first].timeUs, left = 0, right = 0, moving = false, action;
  for (let i = first + 1; i <= last; i++) {
    const { sample, timeUs } = frames[i];
    const previous = frames[i - 1].sample;
    const yaw = sample.Physics_local_angular_vel_z;
    const turn = (yaw + previous.Physics_local_angular_vel_z) / 2 * (timeUs - frames[i - 1].timeUs) / 1e6;
    left += Math.max(0, turn);
    right += Math.max(0, -turn);
    moving ||= sample.Physics_speed_kmh >= 5;
    if (sample.Graphics_is_in_pit_lane !== previous.Graphics_is_in_pit_lane) {
      action = sample.Graphics_is_in_pit_lane ? 'Pit entry' : 'Pit exit';
    } else if (sample.Physics_gear === 0 && sample.Physics_speed_kmh > 1) action = 'Reverse back';
    else if (previous.Physics_number_of_tyres_out >= 3 && sample.Physics_number_of_tyres_out < 3) action = 'Recover off track';

    if (timeUs < end && (timeUs - start < 8e6 || end - timeUs < 6e6 || Math.abs(yaw) > 0.05)) continue;
    // Small steering corrections in opposite directions can add up on a straight.
    const angle = Math.max(left, right) * 180 / Math.PI;
    const cornerType = angle < 8 ? 'Straight' : Math.min(left, right) > 0.35 ? 'Chicane'
      : angle < 30 ? 'Kink' : angle >= 140 ? 'Hairpin' : 'Sweeper';
    if (moving || action) ranges.push({ start: start / 1e6, end: timeUs / 1e6, labels: action ? { action } : { cornerType } });
    start = timeUs;
    left = right = 0;
    moving = false;
    action = undefined;
  }
}

function* telemetryRows(frames) {
  let batch = '';
  for (const { timeUs, sample } of frames) {
    batch += JSON.stringify({ ...sample, Graphics_analyst_session_time: timeUs / 1e6 }) + '\n';
    if (batch.length >= 256 * 1024) { yield batch; batch = ''; }
  }
  if (batch) yield batch;
}

async function exportDrive(folder, frames, signal) {
  signal?.throwIfAborted();
  if (frames.length < 2) throw new Error('AC training needs at least two paired frames.');
  const stem = path.resolve(folder, path.basename(folder));
  const videoPath = stem + '.mp4';
  const telemetryPath = stem + '.jsonl';
  const draftPath = videoPath + '.partial';
  const listPath = path.join(folder, 'frames.ffconcat');
  // Only numbered, locally captured JPEGs are referenced by this manifest.
  // framerate sets the demuxer time base. The durations determine the real PTS.
  let manifest = 'ffconcat version 1.0\n';
  frames.forEach(({ timeUs }, index) => {
    if (!Number.isSafeInteger(timeUs) || (index ? timeUs <= frames[index - 1].timeUs : timeUs !== 0)) {
      throw new Error('AC frame timestamps must start at zero and strictly increase in microseconds.');
    }
    manifest += `file 'frames/${index + 1}.jpg'\noption framerate 1000000\n`;
    if (frames[index + 1]) manifest += `duration ${((frames[index + 1].timeUs - timeUs) / 1e6).toFixed(6)}\n`;
  });
  const ranges = trainingRanges(frames);
  if (!ranges.length) throw new Error('No uninterrupted drive covered a full driving plan. Drive for at least six seconds between resets.');
  if (existsSync(videoPath) || existsSync(draftPath)) throw new Error('This AC drive already has a video.');

  await fs.writeFile(listPath, manifest, { flag: 'wx' });
  try {
    await startFfmpeg(['-f', 'concat', '-safe', '0', '-i', path.basename(listPath), '-c:v', 'libx264', '-preset', 'veryfast',
      '-crf', '18', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-bf', '0',
      '-fps_mode', 'passthrough', '-enc_time_base', '1:1000000', '-video_track_timescale', '1000000',
      '-bsf:v', 'setts=duration=33333', '-movflags', '+faststart', '-f', 'mp4', draftPath], { signal, cwd: folder }).done;
    await verifyVideoPairs(draftPath, frames.map(frame => frame.timeUs / 1e6));
    signal?.throwIfAborted();
    const telemetry = await fs.open(telemetryPath, 'wx');
    try {
      try { await telemetry.writeFile(telemetryRows(frames), { signal }); }
      finally { await telemetry.close(); }
      signal?.throwIfAborted();
      await fs.rename(draftPath, videoPath);
    } catch (error) {
      await fs.unlink(telemetryPath);
      throw error;
    }
    return { videoPath, telemetryPath, ranges };
  } finally {
    await Promise.all([fs.unlink(listPath), fs.rm(draftPath, { force: true })]);
  }
}

module.exports = { checkFfmpeg, exportDrive, startFrameWriter, trainingRanges };
