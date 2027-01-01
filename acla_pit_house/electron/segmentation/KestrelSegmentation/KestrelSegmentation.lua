local labels = require('labels')
local training = require('training')
local folder = ac.getFolder(ac.FolderID.ExtCfgState) .. '/KestrelSegmentation/'
local sim = ac.getSim()
local track, cars, surface, scene, grids
local lastRequest, lastCapture, nextPoll = nil, 0, 0
local status = 'Start capture in Pit House.'

function script.update()
  training()
end

function script.windowMain()
  ui.text(status)
end

-- A single linear UNorm channel stores the exact ID, without antialiasing.
local function colour(id)
  return rgbm(id / 255, 0, 0, 1)
end

local function groupMeshes(groups, root, carIndex)
  local nodes = ac.findNodes(root)
  local meshes = nodes:findMeshes(carIndex and 'lod:A' or '?')
  local interior = carIndex and ac.getCar(carIndex).isCameraOnBoard
  local ref = ac.emptySceneReference()
  if interior then
    -- Inactive branches (such as alternate wheel rims) can still contain
    -- visible meshes with stale transforms. render.mesh draws them directly.
    local parts = nodes:findNodes('?')
    for i = 1, parts:size() do
      if not parts:isActive(i) or parts:name(i) == 'COCKPIT_LR' then
        meshes:subtract(parts:at(i, ref):findMeshes('?'))
      end
    end
  end
  for i = 1, meshes:size() do
    if meshes:isVisible(i) and not meshes:isPhysicsOnlyMesh(i) then
      local name, material, shader = meshes:name(i), meshes:materialName(i), meshes:shaderName(i)
      local transparent, blend = meshes:isTransparent(i), meshes:blendMode(i)
      local cutout = transparent or blend == render.BlendMode.AlphaTest or blend == render.BlendMode.AlphaBlend
        or (shader or ''):lower():find('perpixelat', 1, true)
      local texture = cutout and meshes:getTextureSlotFilename(i, 'txDiffuse') or nil
      -- CSP can prefix KN5 filenames with "content/tracks/<id>::".
      if texture then texture = texture:match('([^:]+)$') end
      local id, grid
      if carIndex then
        id = labels.car(name, material, shader, interior)
        grid = cutout and labels.gridLabel(name, material, texture, id)
        if grid then id = interior and 10 or 4
        elseif transparent and id ~= 16 then id = nil end
        -- Keep touching cars as separate instances in the visible pass.
        if id == 4 then id = 21 + carIndex end
      else
        id = labels.track(name, material, shader)
        grid = cutout and labels.gridLabel(name, material, texture, id)
        if grid then id = grid
        elseif id == 0 and transparent then id = nil end
      end
      if id then
        if grid or (id ~= 11 and id ~= 12 and id ~= 13) then texture = nil end
        local key = id .. ':' .. (grid and 'grid' or texture or '')
        if not groups[key] then
          groups[key] = {
            id = id, grid = grid, mesh = ac.emptySceneReference(), transform = 'original',
            values = { gLabel = colour(id) },
            textures = texture and { txMask = 'track::track::' .. texture } or {},
            shader = texture and [[float4 main(PS_IN pin) {
              clip(txMask.Sample(samAnisotropic, pin.Tex).a - 0.5);
              return gLabel;
            }]] or 'float4 main(PS_IN pin) { return gLabel; }'
          }
        end
        groups[key].mesh:append(meshes:at(i, ref))
      end
    end
  end
end

local function draw(groups, markings, gridPass, includeDashes)
  for _, group in pairs(groups) do
    if (not group.grid or gridPass) and (group.id == 11 or group.id == 12) == markings
        and (group.id ~= 12 or includeDashes) then
      -- Solids write depth in the grid pass so nearer objects still occlude it.
      group.values.gLabel = colour(gridPass and not group.grid and 0 or group.id)
      render.mesh(group)
    end
  end
end

local function mask(size, foreground, gridPass)
  local function project()
    render.setDepthMode(render.DepthMode.Normal)
    render.setBlendMode(render.BlendMode.Opaque)
    draw(track, false, gridPass)
    -- Keep white dividers on the surface even where traffic hides them.
    render.setDepthMode(render.DepthMode.LessEqual)
    draw(track, true, gridPass, foreground)
    if foreground then draw(cars, false, gridPass) end
  end
  return ac.GeometryShot({ opaque = project }, size, 1, true, render.AntialiasingMode.None, render.TextureFormat.R8.UNorm)
    :setClearColor(colour(gridPass and 0 or 9)):setMaxLayer(5):setParticles(false)
end

local function release()
  if surface then surface:dispose() end
  if scene then scene:dispose() end
  if grids then grids:dispose() end
  track, cars, surface, scene, grids = nil, nil, nil, nil, nil
end

local function encodeMask(shot)
  -- Synchronous PNG encoding of two full-size masks stalls the render thread.
  return assert(ac.compress(assert(shot:encode()), ac.CompressionType.Zlib, 1))
end

local function capture(request, prefix)
  assert(not sim.isVRMode and not sim.isTripleMode, 'Use a single-screen camera for segmentation.')
  local size = vec2(sim.windowWidth, sim.windowHeight)
  if not scene or scene:size() ~= size then
    release()
    track = {}
    groupMeshes(track, 'trackRoot:yes')
    assert(next(track), 'No track meshes available.')
    surface, scene, grids = mask(size, false), mask(size, true), mask(size, true, true)
  end
  cars = {}
  for i = 0, sim.carsCount - 1 do
    local car = ac.getCar(i)
    if car and car.isActive then groupMeshes(cars, 'carRoot:' .. i, i) end
  end
  -- Omit grids from both underlying layers, then project their full outlines.
  local pos, look, up, fov = sim.cameraPosition, sim.cameraLook, sim.cameraUp, sim.cameraFOV
  surface:update(pos, look, up, fov)
  scene:update(pos, look, up, fov)
  grids:update(pos, look, up, fov)
  local base, visible, overlay = encodeMask(surface), encodeMask(scene), encodeMask(grids)
  ac.makeSimpleScreenshot(ac.ScreenshotFormat.JPG, function(err, data)
    if io.load(folder .. 'request.txt') ~= request then return end
    if err or not data or not io.save(prefix .. '.jpg', data)
        or not io.save(prefix .. '-surface.z', base) or not io.save(prefix .. '-scene.z', visible)
        or not io.save(prefix .. '-grid.z', overlay) then
      io.save(prefix .. '.txt', err or 'Unable to save the camera and masks.', true)
    else
      io.save(prefix .. '.txt', 'ready-grid-jpg', true)
    end
  end)
end

render.onSceneReady(function()
  local now = os.preciseClock()
  if now < nextPoll then return end
  nextPoll = now + 0.15
  if scene and now - lastCapture > 5 then
    release()
    status = 'Start capture in Pit House.'
  end
  local request = io.load(folder .. 'request.txt')
  if not request or request == lastRequest or #request ~= 32 or not request:match('^%x+$') then return end
  lastRequest = request
  local prefix = folder .. request
  if sim.isPaused or sim.isInMainMenu then
    status = 'Waiting for driving view.'
    io.save(prefix .. '.txt', 'waiting', true)
    return
  end
  lastCapture = now
  local ok, err = pcall(capture, request, prefix)
  status = ok and 'Capturing for Pit House.' or tostring(err)
  if not ok then io.save(prefix .. '.txt', status, true) end
end)
