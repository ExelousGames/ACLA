'use strict';

const { assertLiveTelemetryRow, isPlainObject } = require('../../../../src/data/live-telemetry-dataset');
const { normalizeCoordinates } = require('../assetto-coordinates');

const wheels = ['front_left', 'front_right', 'rear_left', 'rear_right'];
const axis = ['x', 'y', 'z'];

// AC's native packet names and types differ from the Competizione Python SDK.
// Keep conversion here, before the writer and the live view receive the row.
const physicsFields = {
  packetId: 'packed_id', gas: 'gas', brake: 'brake', clutch: 'clutch', fuel: 'fuel',
  gear: 'gear', rpms: 'rpm', steerAngle: 'steer_angle', speedKmh: 'speed_kmh',
  tc: 'tc', abs: 'abs', heading: 'heading', pitch: 'pitch', roll: 'roll',
  turboBoost: 'turbo_boost', airTemp: 'air_temp', roadTemp: 'road_temp',
  finalFF: 'final_ff', brakeBias: 'brake_bias',
};
const graphicsFields = {
  packetId: 'packed_id', currentTime: 'current_time_str', lastTime: 'last_time_str',
  bestTime: 'best_time_str', completedLaps: 'completed_lap', position: 'position',
  iCurrentTime: 'current_time', iLastTime: 'last_time', iBestTime: 'best_time',
  distanceTraveled: 'distance_traveled', currentSectorIndex: 'current_sector_index',
  lastSectorTime: 'last_sector_time', numberOfLaps: 'number_of_laps', tyreCompound: 'tyre_compound',
  penaltyTime: 'penalty_time', windSpeed: 'wind_speed', windDirection: 'wind_direction',
};
const staticFields = {
  smVersion: 'sm_version', acVersion: 'ac_version', numberOfSessions: 'number_of_session',
  numCars: 'num_cars', carModel: 'car_model', playerName: 'player_name',
  playerSurname: 'player_surname', playerNick: 'player_nick', sectorCount: 'sector_count',
  maxRpm: 'max_rpm', maxFuel: 'max_fuel', aidFuelRate: 'aid_fuel_rate',
  aidTireRate: 'aid_tyre_rate', aidMechanicalDamage: 'aid_mechanical_damage',
  aidStability: 'aid_stability', pitWindowStart: 'pit_window_start', pitWindowEnd: 'pit_window_end',
};

function copyFields(sample, prefix, page, fields, flags) {
  for (const [source, target] of Object.entries(fields)) {
    if (page[source] != null) sample[`${prefix}_${target}`] = page[source];
  }
  for (const [source, target] of Object.entries(flags)) {
    const value = page[source];
    if (value === 0 || value === 1) sample[`${prefix}_${target}`] = value === 1;
  }
}

function copyPhysics(sample, physics) {
  copyFields(sample, 'Physics', physics, physicsFields, {
    pitLimiterOn: 'pit_limiter_on', autoShifterOn: 'autoshifter_on', isAIControlled: 'is_ai_controlled',
  });
  const tyresOut = physics.numberOfTyresOut;
  if (Number.isInteger(tyresOut) && tyresOut >= 0 && tyresOut <= 4) {
    sample.Physics_number_of_tyres_out = tyresOut;
  }
  const components = (values, fields) => {
    if (values == null) return;
    if (!Array.isArray(values) || values.length !== fields.length) {
      throw new TypeError('Invalid Assetto Corsa physics vector.');
    }
    fields.forEach((field, i) => { sample[`Physics_${field}`] = values[i]; });
  };
  components(physics.carDamage, ['front', 'rear', 'left', 'right'].map(side => `car_damage_${side}`));
  for (const [source, target] of Object.entries({
    velocity: 'velocity', accG: 'g_force', localAngularVel: 'local_angular_vel', localVelocity: 'local_velocity',
  })) {
    components(physics[source], axis.map(a => `${target}_${a}`));
  }
  for (const [source, target] of Object.entries({
    wheelSlip: 'wheel_slip', wheelsPressure: 'wheel_pressure', wheelAngularSpeed: 'wheel_angular_s',
    tyreCoreTemperature: 'tyre_core_temp', suspensionTravel: 'suspension_travel', brakeTemp: 'brake_temp',
  })) {
    components(physics[source], wheels.map(wheel => `${target}_${wheel}`));
  }
  for (const [source, surface] of [['tyreTempI', 'inner'], ['tyreTempM', 'middle'], ['tyreTempO', 'outer']]) {
    components(physics[source], wheels.map(wheel => `tyre_surface_temp_${wheel}_${surface}`));
  }
  for (const [source, target] of Object.entries({
    tyreContactPoint: 'tyre_contact_point', tyreContactNormal: 'tyre_contact_normal',
    tyreContactHeading: 'tyre_contact_heading',
  })) {
    components(physics[source], wheels.flatMap(wheel => axis.map(a => `${target}_${wheel}_${a}`)));
  }
}

function copyGraphics(sample, graphics) {
  copyFields(sample, 'Graphics', graphics, graphicsFields, {
    isInPit: 'is_in_pit', isInPitLane: 'is_in_pit_lane', idealLineOn: 'ideal_line_on',
    mandatoryPitDone: 'mandatory_pit_done',
  });
  if (Number.isInteger(graphics.session) && graphics.session >= -1 && graphics.session <= 6) {
    sample.Graphics_session_type = graphics.session;
  }
  if (Number.isInteger(graphics.flag) && graphics.flag >= 0 && graphics.flag <= 6) {
    sample.Graphics_flag = graphics.flag;
  }
  // Untimed practice has a negative countdown. AC has no elapsed session clock.
  if (Number.isFinite(graphics.sessionTimeLeft) && graphics.sessionTimeLeft >= 0) {
    sample.Graphics_session_time_left = graphics.sessionTimeLeft / 1000;
  }

  // AC exposes just the player's car (index 0). Unavailable slots use -1,
  // matching the single-player convention of the recorded file reader.
  sample.Graphics_player_car_id = 0;
  const position = graphics.normalizedCarPosition;
  if (Number.isFinite(position) && position >= 0 && position <= 1) {
    sample.Graphics_normalized_car_position = position;
    sample.Graphics_normalized_positions = { 0: position };
  }
  if (Array.isArray(graphics.carCoordinates) && graphics.carCoordinates.length === 3) {
    const [x, y, z] = graphics.carCoordinates;
    sample.Graphics_car_coordinates = Array.from({ length: 60 }, (_, i) =>
      i === 0 ? { x, y, z } : { x: 0, y: 0, z: 0 });
    sample.Graphics_car_id = [0, ...Array(59).fill(-1)];
  }
}

class AcAdapter {
  adapt(packet, elapsedMilliseconds) {
    const { Physics: physics, Graphics: graphics, Static: statics } = packet?.sharedMemory ?? {};
    if (packet?.type !== 'sample' || !isPlainObject(graphics) || ![0, 1, 2, 3].includes(graphics.status)) {
      throw new TypeError('Invalid Assetto Corsa shared-memory capture.');
    }
    const sample = { Graphics_status: graphics.status };
    if (graphics.status === 2) {
      if (!isPlainObject(physics) || !Number.isInteger(physics.packetId) || !isPlainObject(statics)) {
        throw new TypeError('Live Assetto Corsa capture requires physics and static pages.');
      }
      copyPhysics(sample, physics);
      copyGraphics(sample, graphics);
      copyFields(sample, 'Static', statics, staticFields, {
        penaltiesEnabled: 'penalty_enabled', aidAutoClutch: 'aid_auto_clutch', isOnline: 'is_online',
      });
      if (statics.track) {
        sample.Static_track = statics.trackConfiguration ? `${statics.track} - ${statics.trackConfiguration}` : statics.track;
      }
    }
    if (elapsedMilliseconds !== undefined) sample.Graphics_analyst_session_time = elapsedMilliseconds / 1000;
    return normalizeCoordinates(assertLiveTelemetryRow(sample));
  }
}

module.exports = { AcAdapter };
