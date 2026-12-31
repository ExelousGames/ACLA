/** @jest-environment node */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { EventEmitter } = require('events');
const { PassThrough } = require('stream');
const { AcAdapter } = require('../../../electron/recording/readers/ac/ac-adapter');
const { AcPythonReader } = require('../../../electron/recording/readers/ac/ac-python-reader');
const { getReaderLaunchConfig } = require('../../../electron/recording/readers/ac/ac-reader-config');
const { runAcReaderWorker } = require('../../../electron/recording/readers/ac/ac-reader-worker');
const { RecordingView } = require('../../../electron/recording/workers/view-worker');
const { RecordingWriter } = require('../../../electron/recording/workers/writer-worker');

function livePacket() {
  return {
    type: 'sample', capturedAtUs: 1234567,
    sharedMemory: {
      Physics: {
        packetId: 27, gas: 0.8, brake: 0, gear: 4, rpms: 6200, speedKmh: 132.5, steerAngle: -0.1,
        velocity: [1, 2, 3], heading: 0.3, localAngularVel: [4, 5, 6], accG: [0.2, 1, -0.4],
        numberOfTyresOut: 4, pitLimiterOn: 0, isAIControlled: 0, wheelsPressure: [23, 24, 25, 26], brakeBias: 0.55,
        tyreContactPoint: Array.from({ length: 12 }, (_, index) => index), tyreTempM: [85, 84, 83, 82],
      },
      Graphics: {
        packetId: 19, status: 2, session: 0, flag: 2, completedLaps: 3, iCurrentTime: 12050,
        iLastTime: 90123, iBestTime: 89876, sessionTimeLeft: 120500, currentSectorIndex: 1,
        normalizedCarPosition: 0.25, carCoordinates: [150, 12, -75], isInPit: 0, isInPitLane: 1,
      },
      Static: {
        acVersion: '1.16.4', smVersion: '1.7', track: 'ks_nurburgring', trackConfiguration: 'layout_gp',
        carModel: 'ks_mazda_mx5_cup', playerName: 'Zoë', numCars: 8, isOnline: 1,
      },
    },
  };
}

describe('Assetto Corsa recording', () => {
  it('normalizes physics, lap timing, layout and the single player position', () => {
    const sample = new AcAdapter().adapt(livePacket(), 1200);
    expect(sample).toMatchObject({
      Physics_packed_id: 27, Physics_gas: 0.8, Physics_brake: 0, Physics_gear: 4, Physics_rpm: 6200,
      Physics_speed_kmh: 132.5, Physics_steer_angle: -0.1, Physics_heading: -0.3,
      Physics_velocity_x: 1, Physics_velocity_y: 3, Physics_velocity_z: 2,
      Physics_local_angular_vel_x: -4, Physics_local_angular_vel_y: -6, Physics_local_angular_vel_z: -5,
      Physics_g_force_y: -0.4, Physics_g_force_z: 1, Physics_pit_limiter_on: false, Physics_is_ai_controlled: false,
      Physics_wheel_pressure_rear_left: 25, Physics_brake_bias: 0.55,
      Physics_tyre_contact_point_rear_right_y: 11, Physics_tyre_surface_temp_front_right_middle: 84,
      Graphics_status: 2, Graphics_session_type: 0, Graphics_flag: 2, Graphics_completed_lap: 3,
      Graphics_current_time: 12050, Graphics_last_time: 90123, Graphics_best_time: 89876,
      Graphics_session_time_left: 120.5, Graphics_current_sector_index: 1, Graphics_analyst_session_time: 1.2,
      Graphics_is_in_pit: false, Graphics_is_in_pit_lane: true, Graphics_player_car_id: 0,
      Graphics_normalized_car_position: 0.25, Graphics_normalized_positions: { 0: 0.25 },
      Static_track: 'ks_nurburgring - layout_gp', Static_car_model: 'ks_mazda_mx5_cup',
      Static_player_name: 'Zoë', Static_num_cars: 8, Static_is_online: true,
    });
    expect(sample.Graphics_car_id).toEqual([0, ...Array(59).fill(-1)]);
    expect(sample.Graphics_car_coordinates).toEqual([{ x: 150, y: -75, z: 12 }, ...Array(59).fill({ x: 0, y: 0, z: 0 })]);
    expect(sample).not.toHaveProperty('Graphics_active_cars');
    expect(sample).not.toHaveProperty('Graphics_game_time');
  });

  it.each([0, 1, 2, 3, 4])('preserves a count of %i tyres out', count => {
    const packet = livePacket();
    packet.sharedMemory.Physics.numberOfTyresOut = count;
    expect(new AcAdapter().adapt(packet).Physics_number_of_tyres_out).toBe(count);
  });

  it.each([undefined, null, -1, 5, 1.5, '4'])('omits an unavailable or invalid tyre count (%p)', count => {
    const packet = livePacket();
    packet.sharedMemory.Physics.numberOfTyresOut = count;
    expect(new AcAdapter().adapt(packet)).not.toHaveProperty('Physics_number_of_tyres_out');
  });

  it('omits invalid positions, an untimed countdown and unavailable fields', () => {
    const packet = livePacket();
    packet.sharedMemory.Graphics = { status: 2, sessionTimeLeft: -498209, normalizedCarPosition: -1 };
    packet.sharedMemory.Static = { track: 'monza' };
    const sample = new AcAdapter().adapt(packet);
    expect(sample.Static_track).toBe('monza');
    for (const key of ['car_coordinates', 'car_id', 'normalized_positions', 'normalized_car_position', 'session_time_left']) {
      expect(sample).not.toHaveProperty(`Graphics_${key}`);
    }
  });

  it.each([0, 1, 3])('does not reuse driver inputs for non-live status %s', (status) => {
    const packet = livePacket();
    packet.sharedMemory.Graphics.status = status;
    expect(new AcAdapter().adapt(packet, 100)).toEqual({ Graphics_status: status, Graphics_analyst_session_time: 0.1 });
  });

  it('rejects missing or malformed live pages', () => {
    const adapter = new AcAdapter();
    const packet = livePacket();
    packet.sharedMemory.Physics.velocity = [1, 2];
    expect(() => adapter.adapt(packet)).toThrow(TypeError);
    delete packet.sharedMemory.Physics;
    expect(() => adapter.adapt(packet)).toThrow(TypeError);
    expect(() => adapter.adapt({ available: false })).toThrow(TypeError);
  });

  it('resolves only the installed AC reader and extractor in development and packaged Windows apps', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-ac-config-'));
    const readerEntryPath = require.resolve('../../../electron/recording/readers/ac/ac-reader-worker');
    const options = { platform: 'win32', env: {}, resourcesPath: root, readerEntryPath };
    try {
      for (const isPackaged of [false, true]) {
        const app = { isPackaged, getAppPath: () => root };
        const scriptDirectory = path.join(root, isPackaged ? 'py-scripts' : 'src/py-scripts');
        const pythonExecutable = path.join(root, isPackaged ? 'python-env' : '.venv/py-scripts', 'Scripts/python.exe');
        fs.mkdirSync(path.dirname(pythonExecutable), { recursive: true });
        fs.writeFileSync(pythonExecutable, '');
        expect(getReaderLaunchConfig({ ...options, app }).ok).toBe(false);
        fs.mkdirSync(scriptDirectory, { recursive: true });
        fs.writeFileSync(path.join(scriptDirectory, 'ac_shared_memory.py'), '');
        expect(getReaderLaunchConfig({ ...options, app })).toEqual({
          ok: true, config: { game: 'ac', readerEntryPath,
            readerOptions: { runtime: 'python', pythonExecutable, scriptDirectory, scriptName: 'ac_shared_memory.py' } },
        });
        expect(getReaderLaunchConfig({ ...options, app, platform: 'linux' }).error.message).toMatch(/Windows/);
      }
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('fails a mismatched worker initialization before launching Python', () => {
    const parent = Object.assign(new EventEmitter(), { postMessage: jest.fn() });
    runAcReaderWorker(parent);
    parent.emit('message', { data: { type: 'initialize', game: 'acc' } });
    expect(parent.postMessage).toHaveBeenCalledWith(expect.objectContaining({ type: 'fatal', service: 'reader' }));
  });

  it('delivers the same AC rows to live telemetry and disk, keeping video timestamps out of JSONL', async () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'acla-ac-record-'));
    const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough() });
    child.kill = jest.fn(() => child.emit('close', 0, null));
    let now = 100;
    const reader = new AcPythonReader({
      runtime: 'python', pythonExecutable: 'python', scriptDirectory: directory, scriptName: 'ac_shared_memory.py',
    }, { spawn: () => child, now: () => now });
    const updates = [];
    const view = new RecordingView({ game: 'ac', updatesPort: { postMessage: update => updates.push(update) }, parentSend: jest.fn() });
    const writer = new RecordingWriter({ game: 'ac', recordingDirectory: directory,
      progressPort: { postMessage: jest.fn() }, parentSend: jest.fn() });
    try {
      const file = await writer.open();
      const started = reader.start(({ frame }) => {
        view.acceptFrame(frame);
        writer.acceptFrame(frame);
      });
      child.stdout.write('{"available":false}\n');
      expect(updates).toHaveLength(0);
      now = 350;
      child.stdout.write(JSON.stringify(livePacket()) + '\n');
      await started;
      now = 500;
      child.stdout.write('{"type":"sample","sharedMemory":{"Graphics":{"status":3}}}\n');
      await reader.stop();
      await writer.end();
      expect(updates).toHaveLength(2);
      expect(updates[0]).toMatchObject({ game: 'ac', capturedAtUs: 1234567,
        sample: { Physics_packed_id: 27, Physics_number_of_tyres_out: 4, Graphics_analyst_session_time: 0.25 } });
      expect(updates[1]).not.toHaveProperty('capturedAtUs');
      const rows = fs.readFileSync(file, 'utf8').trim().split('\n').map(JSON.parse);
      expect(rows).toEqual(updates.map(update => update.sample));
      expect(rows[1]).toEqual({ Graphics_status: 3, Graphics_analyst_session_time: 0.4 });
      expect(child.kill).toHaveBeenCalledTimes(1);
    } finally {
      await reader.stop();
      await writer.end();
      fs.rmSync(directory, { recursive: true, force: true });
    }
  });
});
