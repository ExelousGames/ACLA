-- IDs follow the trainer's road-surface labels (one-based).
-- Unknown solids (0) still occlude the scene. Skip transparent overlays (nil).
local labels = {}

local function key(value)
  return (value or ''):lower():gsub('[^%w]', '')
end

local function contains(text, ...)
  for i = 1, select('#', ...) do
    if text:find(select(i, ...), 1, true) then return true end
  end
  return false
end

-- Only called for meshes with transparency. Generic names like "Mesh029"
-- and "starting_grid" also occur on solid track surfaces.
function labels.gridLabel(name, material, texture, id)
  local n, m, t = key(name), key(material), key(texture)
  local text = n .. ' ' .. m .. ' ' .. t
  if contains(text, 'fence', 'chainlink') then return 6 end
  if contains(text, 'wiremesh', 'wiregrid', 'metalgrid', 'meshgrid', 'gridmesh',
      'grill', 'grating', 'lattice', 'netting', 'netalpha', 'safetynet', 'windownet', 'ringhier')
      or n:find('^net%d*$') or m:find('^net%d*$') or n == 'reti'
      or m:find('^wire%d*$') or t:find('^wire%d*dds$') or t:find('^net%d*dds$') then
    return id and id ~= 0 and id or 5
  end
end

-- Match short names as words so CARPET, carpark and bush don't match.
local vehicleWords = {
  car = true, cars = true, van = true, vans = true, bus = true, buses = true,
  amb = true, heli = true, jeep = true, suv = true, rv = true, taxi = true, sedan = true
}

-- Track vehicles are scenery. Active cars come from carRoot and use labels.car.
local function vehicleProp(name, material, text)
  -- Some tracks spell vehicle "veichle" or name TV vans "TV_Stuff".
  if contains(text, 'vehicle', 'veichle', 'excavator', 'escavatore', 'digger', 'backhoe',
      'bulldozer', 'tractor', 'crane', 'forklift', 'ambulance', 'ambulanza', 'mbsprinter',
      'fireengine', 'rescue', 'truck', 'lorry', 'wrecker', 'carratt', 'trailer', 'transporter',
      'camper', 'caravan', 'motorhome', 'motorcycle', 'motorbike', 'pickup', 'helicopter',
      'minivan', 'minibus', 'servicecar', 'pacecar', 'servicevan',
      'carpack', 'parkedcar', 'staticcar', 'propcar', 'carprop', 'safetycar', 'medicalcar',
      'policecar', 'racecar', 'rustcar', 'skodaoctavia', 'tvstuff', 'subaruimpreza',
      'fordfalcon', 'fordxccobra', 'fordxwgtho') then return true end
  local words = ((name or '') .. ' ' .. (material or '')):lower():gsub('car%W+park%f[%A]', 'carpark')
  for word in words:gmatch('%a+') do
    if vehicleWords[word] then return true end
  end
end

function labels.track(name, material, shader)
  local n, m, s = key(name), key(material), key(shader)
  local text = n .. ' ' .. m
  if m == 'physics' or m == 'phy' or contains(text, 'shadow', 'groove', 'glass', 'vetro') then return nil end
  if contains(text, 'wrongway') then return 18 end
  if contains(text, 'billboard', 'advert', 'banner') then return 5 end
  if contains(text, 'cone', 'destroyable', 'destoryable') then return 17 end
  if contains(text, 'skybox', 'skydome') or m == 'sky' or n == 'sky' then return 9 end
  if contains(text, 'truss', 'gantry', 'bridge') then return 15 end
  if contains(text, 'fence', 'armco', 'guardrail', 'grail', 'barrier') or m:find('^walls?%d*$')
      or (m == 'metals' and (n:find('^boxpar') or n:find('^boxmtlprtc') or n:find('^boxdet'))) then return 6 end
  if vehicleProp(name, material, text)
      or contains(text, 'building', 'house', 'grandstand', 'gstand', 'garage', 'pitbox')
      or m:find('^bld') or m:find('^box%d*$') or m == 'boxm' then return 14 end
  if s == 'kstree' or contains(text, 'tree', 'forest', 'bush', 'hedge', 'pines', 'leaves', 'branch', 'bark') then return 13 end
  if contains(text, 'dashline', 'dashedline', 'linedash', 'dotted') then return 12 end
  if contains(text, 'whiteline', 'whline', 'lineswhite', 'linewhite') or m == 'line' or m == 'lines' then return 11 end
  if contains(text, 'kerb', 'curb', 'rumblestrip') or n:find('^%d*krb') then return 2 end
  if contains(text, 'sand', 'gravel') then return 8 end
  -- Material wins over generic mesh names such as Imola's 08ROAD007 (Grass).
  if s == 'ksgrass' or contains(text, 'grass') or n:find('^%d*grs') then return 3 end

  -- Pit lanes, runoff and the main track are all asphalt. The exporter
  -- assigns driving use from the camera view and projected white lines.
  -- A pit building, crew member or pump can also have "pitlane" in its name.
  if n:find('^%d+pits') or n:find('^%d+pitlane') or n:find('^pitlane%d*$') or m == 'pitlane'
      or contains(text, 'runoff', 'roadext', 'roadsext') then return 1 end
  -- Monza's rendered main surface uses the spelling "apsh", not "asph".
  if n:find('^%d+road') or n:find('^aspgrp') or contains(text, 'mainroad', 'maintrack', 'asph', 'apsh', 'tarmac', 'asfalt')
      or m == 'road' or m == 'roadlt' or m == 'drkrd' then return 1 end
  return 0
end

function labels.car(name, material, shader, interiorView)
  local n, m, s = key(name), key(material), key(shader)
  local text = n .. ' ' .. m
  if contains(text, 'shadow', 'collider') or s == 'kswindscreen' or s == 'ksbrokenglass' then return nil end
  if contains(m, 'mirror', 'specchi') or n:find('^mirror') or n:find('^geomirror') then
    return interiorView and 16 or 4
  end
  if contains(text, 'glass', 'vetro', 'window', 'windscreen', 'windshield')
      and not contains(text, 'light', 'fanali', 'opaco', 'opaque', 'black') then return nil end
  return interiorView and 10 or 4
end

return labels
