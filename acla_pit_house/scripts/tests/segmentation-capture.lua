-- Run from the Pit House directory with LuaJIT. Only the CSP APIs are mocked.
local app = 'electron/segmentation/KestrelSegmentation/'
package.path = app .. '?.lua;' .. package.path
local labels = require('labels')
for id, material in pairs({
  [0] = 'unidentified', [1] = 'asphalt_runoff', [2] = 'KERB', [3] = 'grass',
  [4] = 'vehicles', [5] = 'billboard', [6] = 'walls2', [7] = 'car_pack', [8] = 'gravel',
  [9] = 'skydome', [11] = 'Wh_line', [12] = 'dashed_line', [13] = 'tree8',
  [14] = 'box_M', [15] = 'gantry', [17] = 'destroyable', [18] = 'wrong_way',
  [19] = 'asph-pitlane', [20] = 'apsh-shader-norm'
}) do
  assert(labels.track('Object001', material, 'ksPerPixel') == id, material)
end
assert(labels.track('08ROAD007', 'Grass', '') == 3)
assert(labels.track('1ROAD', 'physics', '') == nil)
assert(not labels.gridLabel('Mesh029', 'starting_grid', 'paint.dds', 11))
assert(labels.car('MIRROR_L', 'Specchio', '', true) == 16)
assert(labels.car('MIRROR_L', 'Specchio', '', false) == 4)
assert(labels.car('WINDSCREEN', '', 'ksWindscreen', true) == nil)

local sim = {
  windowWidth = 2560, windowHeight = 1440, carsCount = 3, focusedCar = 0,
  cameraPosition = {}, cameraLook = {}, cameraUp = {}, cameraFOV = 63
}
local roots = {
  ['trackRoot:yes'] = {
    '1ROAD', 'kerb', 'grass', 'whiteLine', 'trees', 'solid', 'collision', 'overlay',
    'fence', 'barrier', 'gantry', 'building', 'Object910', 'Object911', 'wiremesh01', 'net01'
  },
  ['carRoot:0'] = { 'dash', 'mirror', 'glass', 'overlay', 'window_net', 'lowres' },
  ['carRoot:1'] = { 'body', 'grille' },
  ['carRoot:2'] = { 'body2' }
}
local gridIds = { fence = 6, gantry = 15, building = 14, Object910 = 6, Object911 = 6,
  wiremesh01 = 5, net01 = 5, window_net = 10, grille = 22 }
local textures = { building = 'wire_grid', Object910 = 'fence_gate', Object911 = 'chainlink' }
local alphaTest = { fence = true, gantry = true, building = true, Object910 = true, Object911 = true,
  grass = true, trees = true, whiteLine = true }
local clock, request, ready, current, depth = 0
local files, callbacks, shots, disposed = {}, {}, 0, 0
local folder = 'state/KestrelSegmentation/'
os.preciseClock = function() return clock end
math.round = function(n) return math.floor(n + 0.5) end
local vector = { __eq = function(a, b) return a.x == b.x and a.y == b.y end }
function vec2(x, y) return setmetatable({ x = x, y = y }, vector) end
function rgbm(r, g, b, a) return { r, g, b, a } end
function io.load(path)
  assert(path == folder .. 'request.txt')
  return request
end
function io.save(path, response, atomic)
  local prefix = folder .. request
  assert(path:sub(1, #prefix) == prefix and not files[path])
  if path == prefix .. '.txt' then assert(atomic) end
  if response == 'ready-grid' then
    for _, suffix in ipairs({ '.png', '-surface.z', '-scene.z', '-grid.z' }) do
      assert(files[prefix .. suffix], 'Missing output ' .. suffix)
    end
  end
  files[path] = response
  return true
end

script = {}
ac = { FolderID = { ExtCfgState = 'state' }, ScreenshotFormat = { PNG = 3 }, CompressionType = { Zlib = 2 } }
function ac.makeSimpleScreenshot(format, callback)
  assert(format == ac.ScreenshotFormat.PNG and not callbacks[request])
  callbacks[request] = callback
end
function ac.compress(data, method)
  assert(method == ac.CompressionType.Zlib)
  return { zlib = data }
end
function ac.getFolder(id) return id end
function ac.getSim() return sim end
function ac.getCar(i) return { isActive = true, isCameraOnBoard = i == sim.focusedCar } end
function ac.emptySceneReference()
  return { append = function(self, ref) table.insert(self, ref.name) end }
end
function ac.findNodes(root)
  local names = { unpack(roots[root]) }
  local meshes = {}
  function meshes:findMeshes(filter)
    assert(filter == (root == 'trackRoot:yes' and '?' or 'lod:A'))
    return self
  end
  function meshes:findNodes(name)
    assert(name == 'COCKPIT_LR' and root == 'carRoot:' .. sim.focusedCar)
    return { findMeshes = function(_, filter) assert(filter == '?') return 'lowres' end }
  end
  function meshes:subtract(other)
    if names[#names] == other then table.remove(names) end
  end
  function meshes:size() return #names end
  function meshes:name(i) return names[i] end
  function meshes:isPhysicsOnlyMesh(i) return names[i] == 'collision' end
  function meshes:isVisible() return true end
  function meshes:isTransparent(i)
    return names[i] == 'net01' or names[i] == 'overlay' or names[i] == 'mirror' or names[i] == 'window_net'
  end
  function meshes:materialName(i) return names[i] == 'gantry' and 'metal_grid1' or '' end
  function meshes:shaderName(i) return names[i] == 'grille' and 'ksPerPixelAT' or 'ksPerPixel' end
  function meshes:blendMode(i) return names[i] == 'wiremesh01' and 1 or alphaTest[names[i]] and 2 or 0 end
  function meshes:getTextureSlotFilename(i, name)
    assert(name == 'txDiffuse')
    return 'content/tracks/monza::' .. (textures[names[i]] or names[i]) .. '.dds'
  end
  function meshes:at(i, ref) ref.name = names[i] return ref end
  return meshes
end

render = { DepthMode = { Normal = 0, LessEqual = 3 }, BlendMode = { Opaque = 0, AlphaBlend = 1, AlphaTest = 2 } }
render.AntialiasingMode, render.TextureFormat = { None = 0 }, { R8 = { UNorm = 61 } }
function render.onSceneReady(callback) ready = callback end
function render.setDepthMode(mode) depth = mode end
function render.setBlendMode(mode) assert(mode == render.BlendMode.Opaque) end
local function label(colour) return math.round(colour[1] * 255) end
function render.mesh(params)
  assert(params.transform == 'original')
  for _, name in ipairs(params.mesh) do
    assert(not current[name] and depth ~= nil, name)
    if name == 'trees' or name == 'whiteLine' then
      assert(params.textures.txMask == 'track::track::' .. name .. '.dds' and params.shader:find('clip%('))
    else
      assert(not params.textures.txMask)
    end
    local id = label(params.values.gLabel)
    current[name] = current.clear == 0 and id or id .. '/' .. depth
  end
end
function ac.GeometryShot(source, size, mips, withDepth, aa, format)
  assert(aa == render.AntialiasingMode.None and format == render.TextureFormat.R8.UNorm)
  assert(size.x == sim.windowWidth and size.y == sim.windowHeight and mips == 1 and withDepth)
  shots = shots + 1
  local shot = {}
  local function chain(self) return self end
  shot.setMaxLayer, shot.setParticles = chain, chain
  function shot:setClearColor(c) self.clear = label(c) return self end
  function shot:size() return size end
  function shot:update(pos, look, up, fov)
    assert(pos == sim.cameraPosition and look == sim.cameraLook and up == sim.cameraUp and fov == sim.cameraFOV)
    self.draws = { clear = self.clear, token = request }
    current, depth = self.draws, nil
    source.opaque()
  end
  function shot:encode() assert(self.draws.token == request) return self.draws end
  function shot:dispose()
    assert(not self.disposed)
    self.disposed, disposed = true, disposed + 1
  end
  return shot
end

dofile(app .. 'KestrelSegmentation.lua')
local function poll(token, seconds)
  request, clock = token, clock + (seconds or 1)
  ready()
  return folder .. token
end
poll(string.rep('z', 32))
assert(next(files) == nil)
sim.isPaused = true
local waiting = poll(string.rep('a', 32))
assert(files[waiting .. '.txt'] == 'waiting' and shots == 0)
sim.isPaused = false
for _, mode in ipairs({ 'isVRMode', 'isTripleMode' }) do
  sim[mode] = true
  local unsupported = poll(string.rep(mode == 'isVRMode' and '1' or '2', 32))
  assert(files[unsupported .. '.txt']:find('single%-screen') and shots == 0)
  sim[mode] = false
end
local token = string.rep('b', 32)
local prefix = poll(token)
assert(not files[prefix .. '.txt'] and not files[prefix .. '-grid.z'] and shots == 3, files[prefix .. '.txt'])
callbacks[token](nil, 'screenshot')
assert(files[prefix .. '.txt'] == 'ready-grid', files[prefix .. '.txt'])
assert(files[prefix .. '.png'] == 'screenshot')
local base, scene = files[prefix .. '-surface.z'].zlib, files[prefix .. '-scene.z'].zlib
local grid = files[prefix .. '-grid.z'].zlib
assert(base.clear == 9 and scene.clear == 9 and grid.clear == 0)
for name, id in pairs(gridIds) do
  assert(not base[name] and not scene[name] and grid[name] == id, name)
end
for _, name in ipairs({ '1ROAD', 'barrier', 'grass', 'trees', 'whiteLine', 'dash', 'body' }) do
  assert(grid[name] == 0, name)
end
for _, pass in ipairs({ base, scene }) do
  assert(pass['1ROAD'] == '20/0' and pass.kerb == '2/0' and pass.barrier == '6/0')
  assert(pass.grass == '3/0')
  assert(pass.trees == '13/0' and pass.solid == '0/0')
  assert(not pass.collision and not pass.glass and not pass.overlay and not pass.lowres)
end
assert(not base.whiteLine and not base.dash and not base.body)
assert(scene.whiteLine == '11/3' and scene.dash == '10/3' and scene.mirror == '16/3')
assert(scene.body == '22/3' and scene.body2 == '23/3')
poll(token)
assert(shots == 3 and disposed == 0)
local stale = string.rep('d', 32)
local oldPrefix = poll(stale)
sim.cameraFOV, sim.cameraLook, sim.focusedCar = 57, {}, 1
token = string.rep('c', 32)
prefix = poll(token)
callbacks[stale](nil, 'old screenshot')
assert(not files[oldPrefix .. '.txt'] and not files[oldPrefix .. '-grid.z'] and not files[prefix .. '.png'])
callbacks[token](nil, 'new screenshot')
scene = files[prefix .. '-scene.z'].zlib
assert(files[prefix .. '.txt'] == 'ready-grid' and shots == 3 and disposed == 0)
grid = files[prefix .. '-grid.z'].zlib
assert(grid.token == token and grid.window_net == 21 and grid.grille == 10)
assert(scene.body == '10/3' and scene.dash == '21/3')
token = string.rep('e', 32)
prefix = poll(token)
callbacks[token]('Screenshot failed')
assert(files[prefix .. '.txt'] == 'Screenshot failed' and not files[prefix .. '.png'])
poll(token, 6)
assert(disposed == 3)
