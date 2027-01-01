-- Run from the Pit House directory with LuaJIT. CSP and its file exchange are mocked.
local root = 'state/KestrelSegmentation/'
local sim = { frame = 0, focusedCar = 0, isLive = true, carsCount = 1, raceSessionType = 1, trackLengthM = 5000 }
local car = {
  timestamp = 1000, gear = 2, rpm = 5000, gas = 0.8, brake = 0, steer = -90, steerLock = 360,
  speedKmh = 110, lapTimeMs = 500, lapCount = 1, splinePosition = 0.2, wheelsOutside = 0,
  physicsAvailable = true, isAIControlled = false, up = { y = 1 }, resetCounter = 0,
  acceleration = { x = 1, y = 2, z = 3 }, localVelocity = { x = 4, y = 5, z = 6 },
  localAngularVelocity = { x = 7, y = 8, z = 9 }
}
local clock, request, status, release, reset = 0
local files, headers, shots, starts, speeds = {}, {}, {}, {}, {}
os.preciseClock = function() return clock end
os.time = function() return 100 end
math.clamp = function(x, low, high) return math.max(low, math.min(x, high)) end
JSON = {}
function JSON.stringify(value)
  if value.phase then return value end
  table.insert(headers, value)
  return tostring(#headers)
end
function io.load(path)
  assert(path == root .. 'kestrel.txt')
  return request
end
function io.save(path, data, atomic)
  assert(atomic)
  if path:match('/status$') then status = data else files[path] = data end
  return true
end
ac = { FolderID = { ExtCfgState = 'state' }, ScreenshotFormat = { JPG = 2 }, SessionType = { Practice = 1 } }
local bindings = { HEADER = { INPUT_METHOD = 'WHEEL' }, CONTROLLERS = { CON1 = 'vJoy Device' },
  STEER = { JOY = 1, AXLE = 0 }, THROTTLE = { JOY = 1, AXLE = 1 }, BRAKES = { JOY = 1, AXLE = 2 } }
function bindings:get(section, key, default) return self[section][key] or default end
ac.INIConfig = { controlsConfig = function() return bindings end }
function ac.getFolder(id) return id end
function ac.getSim() return sim end
function ac.getCar(i) assert(i == 0) return car end
function ac.getCarID() return 'car' end
function ac.getTrackID() return 'monza' end
function ac.getTrackLayout() return 'layout' end
function ac.onRelease(fn) release = fn end
function ac.onSessionStart(fn) reset = fn end
function ac.makeSimpleScreenshot(format, fn)
  assert(format == ac.ScreenshotFormat.JPG)
  table.insert(shots, fn)
end
-- Straight mock track along +Z. No car position, autopilot or pause API.
local vector = {}
vector.__index = vector
function vec3(x, y, z) return setmetatable({ x = x, y = y, z = z }, vector) end
function vector.__sub(a, b) return vec3(0, 0, a.z - b.z) end
function vector.__unm(v) return vec3(0, 0, -v.z) end
function vector.__mul(v, n) return vec3(0, 0, v.z * n) end
function vector:lengthSquared() return self.z ^ 2 end
function vector:normalize() return vec3(0, 0, self.z / math.abs(self.z)) end
function vector:dot(v) return self.z * v.z end
function ac.hasTrackSpline() return true end
function ac.trackCoordinateToWorld(v)
  assert(v.x == 0 and v.y == 0 and v.z > 0 and v.z < 1)
  return vec3(0, 0, v.z * sim.trackLengthM)
end
local allowed = true
physics = { allowed = function() return allowed end }
function physics.setCarPosition(index, pos, dir)
  assert(index == 0 and dir.z == -1)
  table.insert(starts, pos.z / sim.trackLengthM)
end
function physics.setCarVelocity(index, velocity)
  assert(index == 0 and (velocity.z == 0 or (velocity.z >= 10 / 3.6 and velocity.z <= 250 / 3.6)))
  table.insert(speeds, velocity.z)
end

local update = dofile('electron/segmentation/KestrelSegmentation/training.lua')
local function tick(id, command, seconds)
  local token = string.rep(id, 32)
  request = token .. ' 110 ' .. (command or 'drive 1')
  clock, sim.frame = clock + (seconds or 0.25), sim.frame + 1
  update()
  return root .. token .. '/'
end

for _, field in ipairs({ 'isOnlineRace', 'carsCount', 'raceSessionType' }) do
  local old = sim[field]
  sim[field] = 2
  tick(field == 'isOnlineRace' and 'a' or field == 'carsCount' and '0' or '1')
  assert(status.phase == 'error' and status.message:find('offline'))
  sim[field] = old
end
bindings.HEADER.INPUT_METHOD = 'X360'
tick('6')
assert(status.phase == 'error' and status.message:find('vJoy') and #shots == 0)
bindings.HEADER.INPUT_METHOD = 'WHEEL'
bindings.THROTTLE.JOY = 4
tick('7')
assert(status.phase == 'error' and status.message:find('vJoy') and #shots == 0)
bindings.THROTTLE.JOY = 1
car.isAIControlled = true
tick('2')
assert(status.phase == 'error' and status.message:find('AI driver'))
car.isAIControlled, sim.isLive = false, false
local path = tick('b')
assert(status.phase == 'waiting' and status.episode == 1 and #shots == 0)
sim.isLive = true
tick('b')
local frame = sim.frame
car.timestamp, car.gas, car.localVelocity.x = 1040, 0.2, 10
tick('b')
shots[2](nil, 'second')
tick('b')
assert(status.phase == 'driving' and status.frames == 0)
shots[1](nil, 'first')
assert(files[path .. '1'] == '1\nfirst' and files[path .. '2'] == '2\nsecond')
local p = headers[1].Physics
assert(p.packetId == frame and p.gas == 0.8 and p.localVelocity[1] == 4 and p.isAIControlled == 0)
assert(p.steerAngle == -0.25 and p.gear == 3 and headers[1].Graphics.normalizedCarPosition == 0.2)
assert(headers[1].timeUs == 0 and headers[2].timeUs == 40000 and headers[2].Physics.gas == 0.2)
assert(headers[1].episode == 1 and headers[1].Static.numberOfSessions == 1)

-- Wait for the renderer to release the old plan. Ignore stale episode numbers.
car.wheelsOutside = 4
tick('b')
assert(status.phase == 'driving')
car.timestamp = 5100
tick('b')
assert(status.phase == 'reset' and status.episode == 2 and status.frames == 2)
tick('b', 'place 1')
assert(#starts == 0)
tick('b', 'place 2')
assert(#starts == 1 and #speeds == 1)
car.splinePosition, car.look = starts[1], vec3(0, 0, -1)
car.wheelsOutside, car.justJumped, car.resetCounter = 0, true, 1
tick('b', 'place 2')
assert(status.phase == 'reset' and status.tick == sim.frame)
car.justJumped, car.look = false, vec3(0, 0, 1)
tick('b', 'place 2')
assert(status.phase == 'placed' and status.episode == 2 and #starts == 1)
tick('b', 'drive 1')
assert(status.phase == 'placed' and #shots == 2 and status.tick == sim.frame)
car.timestamp = 200
tick('b', 'drive 2')
assert(status.phase == 'driving' and headers[3].timeUs > headers[2].timeUs)
assert(headers[3].episode == 2 and headers[3].Static.numberOfSessions == 2)
shots[3](nil, 'third')
car.speedKmh = 0
tick('b', 'drive 2')
car.timestamp = 4300
tick('b', 'drive 2')
assert(status.phase == 'reset' and status.episode == 3 and status.frames == 3)
tick('b', 'place 3')
assert(#starts == 2 and starts[2] ~= starts[1] and #speeds == 2)
tick('b', 'finish 3')
assert(status.phase == 'done' and status.frames == 3 and #shots == 3)

car.isInPit = true
tick('c')
assert(status.phase == 'reset' and status.episode == 2 and #shots == 3)
allowed = false
tick('c', 'place 2')
assert(status.phase == 'error' and status.message:find('physics') and #starts == 2)
allowed = true
tick('d')
tick('d', 'place 2')
tick('d', 'place 2', 4)
assert(status.phase == 'error' and status.message:find('Timed out') and #starts == 3)
tick('e')
tick('e', 'drive 1', 11)
assert(status.phase == 'error' and status.message:find('Timed out') and #starts == 3)
car.isInPit = false
path = tick('f')
car.resetCounter = 2
tick('f')
shots[4](nil, 'late')
assert(status.phase == 'done' and status.frames == 0 and not files[path .. '1'])
tick('3')
os.time = function() return 111 end
tick('3')
assert(status.phase == 'error' and status.message:find('disconnected'))
os.time = function() return 100 end
tick('4')
reset()
assert(status.phase == 'done')
tick('5')
release()
assert(status.phase == 'done')

-- Force both endpoints of every equally likely start speed band.
car.isInPit = true
local random = math.random
for endpoint, limits in ipairs({ { 0, 10, 50, 100, 160 }, { 0, 50, 100, 160, 250 } }) do
  for band, kmh in ipairs(limits) do
    math.random = function(low, high)
      if not low then return 0.5 end -- Track position
      if not high then
        assert(low == #limits)
        return band
      end
      return endpoint == 1 and low or high
    end
    local id = tostring(band)
    local count = #speeds
    tick(id)
    tick(id, 'place 2')
    assert(#speeds == count + 1 and speeds[#speeds] == kmh / 3.6, 'Expected ' .. kmh .. ' km/h')
    tick(id, 'finish 2')
  end
end
math.random = random
