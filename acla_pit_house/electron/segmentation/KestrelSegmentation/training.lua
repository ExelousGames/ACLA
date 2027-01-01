-- CSP supplies the camera and the controls for the same render frame. Keep
-- the snapshot with the JPEG even if screenshot callbacks arrive out of order.
local sim = ac.getSim()
local root = ac.getFolder(ac.FolderID.ExtCfgState) .. '/KestrelSegmentation/'
local drive, lastToken, nextPoll = nil, nil, 0

local function report(d, phase, message)
  assert(io.save(d.path .. 'status', JSON.stringify({
    phase = phase, episode = d.episode, frames = d.frames, message = message, tick = tonumber(sim.frame)
  }), true), 'Cannot write the CSP session status.')
end

local function stop(errorMessage)
  local d = drive
  if not d then return end
  drive = nil
  -- The desktop may have already removed the exchange folder on cancellation.
  pcall(report, d, errorMessage and 'error' or 'done', errorMessage)
end

ac.onRelease(function() stop() end)
ac.onSessionStart(function() stop() end)

local function poll()
  local token, expires, command, episode = (io.load(root .. 'kestrel.txt') or ''):match('^(%x+) (%d+) (%a+) (%d+)$')
  episode = tonumber(episode)
  if not token or #token ~= 32 or tonumber(expires) <= os.time() then
    stop('Pit House disconnected.')
    return
  end
  if drive and drive.token ~= token then stop('Session replaced.') end
  if command == 'finish' then
    lastToken = token
    stop()
    return
  end
  if not drive and token ~= lastToken and command == 'drive' and episode == 1 then
    lastToken = token
    drive = { token = token, path = root .. token .. '/', frames = 0, submitted = 0, saved = {},
      episode = 1, phase = 'waiting', elapsedMs = 0 }
  end
  if drive and drive.phase == 'driving' and (episode ~= drive.episode or command ~= 'drive') then
    return stop('Stale Kestrel driving command.')
  end
  if drive and drive.episode == episode then return command end
end

local function vector(v)
  return { v.x, v.y, v.z }
end

local function capture(d, car)
  if d.submitted - d.frames >= 3 or (d.last and car.timestamp - d.last < 1000 / 30) then return end
  if d.last then d.elapsedMs = d.elapsedMs + (car.timestamp - d.last) end
  d.last = car.timestamp
  d.submitted = d.submitted + 1
  local index = d.submitted
  local header = JSON.stringify({
    timeUs = math.floor(d.elapsedMs * 1000 + 0.5), episode = d.episode,
    Physics = {
      packetId = tonumber(sim.frame), isAIControlled = car.isAIControlled and 1 or 0,
      gear = car.gear + 1, rpms = math.floor(car.rpm + 0.5),
      gas = car.gas, brake = car.brake, steerAngle = math.clamp(car.steer / car.steerLock, -1, 1),
      speedKmh = car.speedKmh, numberOfTyresOut = car.wheelsOutside,
      accG = vector(car.acceleration), localVelocity = vector(car.localVelocity),
      localAngularVel = vector(car.localAngularVelocity)
    },
    Graphics = {
      status = 2, iCurrentTime = car.lapTimeMs, completedLaps = car.lapCount,
      normalizedCarPosition = car.splinePosition, isInPitLane = car.isInPitlane and 1 or 0
    },
    Static = { carModel = ac.getCarID(0), track = ac.getTrackID(), trackConfiguration = ac.getTrackLayout(),
      numberOfSessions = d.episode }
  })
  ac.makeSimpleScreenshot(ac.ScreenshotFormat.JPG, function(err, data)
    if drive ~= d then return end
    if err or not data or not io.save(d.path .. index, header .. '\n' .. data, true) then
      return stop(err or 'Failed to save a CSP camera frame.')
    end
    d.saved[index] = true
    while d.saved[d.frames + 1] do
      d.frames = d.frames + 1
      d.saved[d.frames] = nil
    end
  end)
end

-- Give standing starts the same probability as each moving speed range.
local startSpeedsKmh = { { 0, 0 }, { 10, 50 }, { 50, 100 }, { 100, 160 }, { 160, 250 } }

-- Only convert track progress to world space inside CSP for placement. The
-- model never receives these coordinates or the vehicle's world position.
local function place(d, now)
  assert(physics.allowed(), 'CSP must allow physics changes to reposition the car.')
  assert(ac.hasTrackSpline() and sim.trackLengthM > 40, 'The track needs a valid spline.')
  local progress = 0.05 + 0.9 * math.random()
  local point = ac.trackCoordinateToWorld(vec3(0, 0, progress))
  local tangent = ac.trackCoordinateToWorld(vec3(0, 0, progress + 2 / sim.trackLengthM)) - point
  assert(tangent:lengthSquared() > 0.01, 'No forward direction at this track position.')
  d.forward, d.target, d.deadline = tangent:normalize(), progress, now + 3
  local range = startSpeedsKmh[math.random(#startSpeedsKmh)]
  local speedKmh = math.random(range[1], range[2])
  -- CSP's position setter takes the backward axis, velocity takes forward.
  physics.setCarPosition(0, point, -d.forward)
  physics.setCarVelocity(0, d.forward * (speedKmh / 3.6))
end

local function usesKestrelWheel()
  local cfg = ac.INIConfig.controlsConfig()
  local id = cfg:get('STEER', 'JOY', -1)
  return cfg:get('HEADER', 'INPUT_METHOD', '') == 'WHEEL'
    and cfg:get('CONTROLLERS', 'CON' .. id, ''):lower():find('^vjoy')
    and cfg:get('STEER', 'AXLE', -1) == 0
    and cfg:get('THROTTLE', 'JOY', -1) == id and cfg:get('THROTTLE', 'AXLE', -1) == 1
    and cfg:get('BRAKES', 'JOY', -1) == id and cfg:get('BRAKES', 'AXLE', -1) == 2
end

local function advance(d, command, now)
  if sim.isOnlineRace or sim.carsCount ~= 1 or sim.raceSessionType ~= ac.SessionType.Practice then
    return stop('Use an offline solo Assetto Corsa practice session.')
  end
  if sim.isReplayActive or sim.isSessionFinished or sim.isLookingAtSessionResults
      or (d.phase ~= 'waiting' and sim.isInMainMenu) then return stop() end
  if d.phase == 'waiting' and command == 'drive' and not usesKestrelWheel() then
    return stop('In AC, select Wheel and bind vJoy X to steering, Y to throttle and Z to brake. Then restart practice.')
  end
  if d.deadline and now > d.deadline then return stop('Timed out waiting for Kestrel or CSP placement.') end
  if not sim.isLive or sim.isInMainMenu then return end
  local car = ac.getCar(0)
  if sim.focusedCar ~= 0 or sim.isFreeCameraOutside then return stop('Use the player driving camera.') end
  if car.isAIControlled then return stop('Disable the Assetto Corsa AI driver before using Kestrel.') end
  if not car.physicsAvailable then return stop('Live car physics are unavailable.') end
  if d.target then
    if math.abs(car.splinePosition - d.target) * sim.trackLengthM < 20 and car.look:dot(d.forward) > 0.5
        and not car.isInPit and not car.isInPitlane and car.wheelsOutside == 0 and car.up.y > 0 then
      d.phase, d.deadline, d.resetCounter = 'placed', now + 10, car.resetCounter
      d.forward, d.target = nil, nil
    end
    return
  end
  if d.phase == 'waiting' and car.justJumped then return end
  if car.justJumped or (d.resetCounter and car.resetCounter ~= d.resetCounter) then return stop() end
  if d.phase == 'reset' then
    -- The renderer only sends place after releasing its previous control plan.
    if command == 'place' then place(d, now) end
    return
  end
  if d.phase ~= 'driving' then
    if command ~= 'drive' then return end
    d.phase, d.deadline, d.resetCounter = 'driving', nil, car.resetCounter
    -- Some resets rewind the physics clock. Keep the recording clock continuous.
    if d.last and car.timestamp < d.last then d.last = car.timestamp - 1000 / 30 end
  end
  if car.speedKmh < 3 or car.wheelsOutside >= 3 or car.up.y < 0 then
    d.stranded = d.stranded or car.timestamp
  else
    d.stranded = nil
  end
  if car.isInPit or (d.stranded and car.timestamp - d.stranded >= 4000) then
    d.phase, d.episode, d.deadline, d.stranded = 'reset', d.episode + 1, now + 10, nil
    return
  end
  if d.last and car.timestamp - d.last > 2000 and d.submitted - d.frames >= 3 then
    return stop('CSP stopped returning camera frames.')
  end
  capture(d, car)
end

local function update()
  local now, command = os.preciseClock()
  local polling = now >= nextPoll
  if polling then
    nextPoll = now + 0.2
    command = poll()
  end
  local d = drive
  if not d then return end
  local previous = d.phase
  advance(d, command, now)
  if drive and (polling or previous ~= d.phase) then report(d, d.phase) end
end

return function()
  local ok, err = pcall(update)
  if not ok then pcall(stop, tostring(err)) end
end
