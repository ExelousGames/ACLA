// Adapted from ../kestrel-late-return/rollout.cjs. Only neural pedal sequences are evaluated.
const fs=require('fs'),path=require('path'),{deserialize}=require('v8'),{inflateRawSync}=require('zlib');
const folder='F:/self driving model training',archiveDir=path.join(folder,'prepared-driving-samples'),generation=fs.readFileSync(path.join(archiveDir,'samples.current'),'utf8').trim();
const checkpoint=path.join(folder,'kestrel-self-driving-model-v0.4.4.0-IQL.json'),{configuration:config,model,algorithm}=JSON.parse(fs.readFileSync(checkpoint));
const fd=fs.openSync(path.join(archiveDir,'samples.'+generation+'.bin'),'r');


function readAt(length, offset) {
    const data = Buffer.allocUnsafe(length);
    let count = 0;
    while (count < length) {
        const read = fs.readSync(fd, data, count, length - count, offset + count);
        if (!read) throw Error('Short archive read');
        count += read;
    }
    return data;
}
const size = fs.fstatSync(fd).size;
const trailer = readAt(12, size - 12);
if (trailer.toString('utf8', 0, 8) !== 'KDSP0001') throw Error('Unexpected archive format');
const manifestSize = trailer.readUInt32LE(8);
const { batchEnds, metadata } = deserialize(readAt(manifestSize, size - manifestSize - 12));
if (metadata.format !== 'recorded-driving-clips' || metadata.version !== 1
    || JSON.stringify(metadata.labels) !== JSON.stringify(config.segmentationLabels)) throw Error('Archive incompatible with checkpoint');

function batch(index) {
    const start = batchEnds[index - 1] ?? 0;
    const data = readAt(batchEnds[index] - start, start);
    return deserialize(data[0] ? inflateRawSync(data.subarray(1)) : data.subarray(1));
}

const ts=require('typescript');
const sha256=require('crypto').createHash('sha256').update(fs.readFileSync(checkpoint)).digest('hex');
const sourceRoot = path.join(__dirname, '../../src');
const sourceCache = new Map();
const reference = require('../../.tmp/kestrel-0441-reference.json');
const cache = name => JSON.parse(fs.readFileSync(path.join(process.env.APPDATA, 'acla_front/Cache/Cache_Data', name), 'utf8'));
const maps = new Map(['f_002a0d', 'f_002a2f'].map(name => { const map = cache(name); return [map.source_track_key, map]; }));
function projectRequire(id) {
    if (id === 'contexts/DesktopGameContext') return { isDesktopGame: game => ['acc', 'iracing'].includes(game) };
    if (sourceCache.has(id)) return sourceCache.get(id).exports;
    const filename = ['.ts', '.tsx', '.json', '.js'].map(ext => path.join(sourceRoot, id + ext)).find(fs.existsSync);
    if (!filename) return require(id);
    if (filename.endsWith('.json')) return require(filename);
    const module = { exports: {} };
    sourceCache.set(id, module);
    const original = fs.readFileSync(filename, 'utf8');
    const source=original;    const code = ts.transpileModule(source, { compilerOptions: {
        target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS, esModuleInterop: true,
    } }).outputText;
    const localRequire = child => projectRequire((child.startsWith('.') ? path.posix.normalize(path.posix.join(path.posix.dirname(id), child)) : child).replace(/\.json$/, ''));
    new Function('require', 'module', 'exports', code)(localRequire, module, module.exports);
    return module.exports;
}

const training = name => projectRequire('views/ai-driving-training/' + name);
const assert=require('node:assert/strict');
const {prepareDrivingReference,referenceSpeedTargets}=training('driving-reference');
const {selectLiveMapReference}=projectRequire('views/live-session/live-map-reference');
const {drivingReward,drivingControllerAction}=training('driving-observation');
const {DrivingControlChanges}=training('driving-control-changes');
const {DrivingBlockedMotionMonitor}=training('driving-blocked-motion');
// One worker for all independent policy x origin environments.
// Retain control change history across calls. Advance one unscored common lead just once.

function setup({acc,rows,sha,manifest,scale}) {
  assert.equal(sha,sha256);
  assert.equal(manifest.generation,generation);
  assert.deepEqual(manifest.maps,Array.from(maps,([name,map])=>[name,map.id,map.updated_at]));
  assert.equal(config.learning.discount,.99);assert.equal(config.learning.discountIntervalSeconds,.2);
  assert.deepEqual(config.actions.planTimesSeconds,Array.from({length:51},(_,i)=>i/10));
  const needed=new Set(rows.map(r=>r[0])),laps={};
  let start=0;
  for (const [id,item] of metadata.clips.entries()) {
    if(needed.has(id)) {
      assert(item.rowBatches && item.split.prefix===rows.find(r=>r[0]===id)[9]);
      const records=[];
      for(let j=0;j<item.rowBatches;j++)records.push(...batch(start+1+j));
      const t=records[0].sample;
      const byRow=new Map(records.map(({index,sample})=>[index,[sample.Graphics_track_grip_status,sample.Graphics_normalized_car_position]]));
      laps[id]={byRow,car:t.Static_car_model,map:t.Static_track};
    }
    start+=1+item.rowBatches+2*item.frameBatches;
  }
  fs.closeSync(fd);
  const [brake,coast,throttle]=acc;
  const initial=rows.map(([id,cycle,speed,gear,th,br,st,target,row])=>{
    const {byRow,car,map}=laps[id], [grip,pos]=byRow.get(row);
    assert(Math.abs(pos-cycle)<1e-6||Math.abs(pos-cycle)>1-1e-6);
    const lap=prepareDrivingReference(selectLiveMapReference(reference,'acc',map,car,grip),maps.get(map));
    const t=referenceSpeedTargets(lap,pos,config.aggression).target;
    assert(Math.abs(t-target)<.01);
    return {session:String(id),reference:lap,context:{game:'acc',car,map},aggression:config.aggression,
      normalizedPosition:pos,speed,gear,gearAvailable:true,capturedAt:0,measuredAt:0,
      localVelocity:[0,speed/3.6,0],controls:{throttle:th,brake:br,steering:st},offTrack:false,yawRate:0};
  });
  function advance(e,pedal) {
    const pre=e.pre;
    const controls=pedal===null?pre.controls:drivingControllerAction({pedal,steering:pre.controls.steering});
    const a=scale*(coast+controls.throttle*(throttle-coast)+controls.brake*(brake-coast));
    const speed=Math.max(0,pre.speed+3.6*.1*a);
    const normalizedPosition=(pre.normalizedPosition+.1*(pre.speed+speed)/(7.2*pre.reference.length))%1;
    const cur={...pre,measuredAt:pre.measuredAt+100,capturedAt:pre.capturedAt+100,speed,normalizedPosition,
      localVelocity:[0,speed/3.6,0],controls};
    e.blocked.observe(cur);
    const diff=e.changes.record(pre.controls,cur.controls,100,config.reward.pedalReversalWindowMs);
    const penalty=e.blocked.penaltyBetween(pre.measuredAt,cur.measuredAt);
    const s=drivingReward(pre,cur,config,undefined,diff,penalty);
    assert.equal(s.impact,0);
    e.pre=cur;
    e.accel=(cur.speed-pre.speed)/.36;
    e.ref=s.speedComparison.reference;
    e.target=s.speedComparison.target;
    const parts=[s.progress,s.onTrack,s.timing,s.pedalChange,s.steeringChange,s.impact,s.offTrack,s.blockedMotion.vertical,s.blockedMotion.horizontal];
    const positive=parts.reduce((v,x)=>v+Math.max(0,x),0);
    const loss=parts.reduce((v,x)=>v+Math.max(0,-x),0);
    assert(Math.abs(positive-loss-s.total)<1e-8);
    return [s.total,loss,speed,e.target];
  }

  // Each arm has the same initial monitor state and one unscored command latency tick.
  return (i,pedals,result) => {
    const pre=initial[i], blocked=new DrivingBlockedMotionMonitor(),changes=new DrivingControlChanges();
    blocked.observe(pre);
    const e={pre,blocked,changes};
    advance(e,null);
    for(let t=0;t<51;t++){
      assert(Math.abs(pedals[t])<=1);
      result.set(advance(e,pedals[t]),4*t);
    }
  };
}

const buffer=fs.readFileSync(0);
const sizeOfHeader=buffer.readUInt32LE(0);
const packet=JSON.parse(buffer.subarray(4,4+sizeOfHeader).toString('utf8'));
const run=setup(packet);
const bytes=buffer.subarray(4+sizeOfHeader);
const data=new Float32Array(bytes.buffer,bytes.byteOffset,bytes.length/4);
const count=packet.count;
assert(data.length===packet.rows.length*count*51);
const result=new Float32Array(packet.rows.length*count*51*4);
for(let i=0;i<packet.rows.length;i++){
    for(let j=0;j<count;j++){
        const start=(i*count+j)*51;
        run(i,data.subarray(start,start+51),result.subarray(start*4,(start+51)*4));
    }
}
const output=Buffer.from(result.buffer);
for(let off=0;off<output.length;)off+=fs.writeSync(1,output,off,output.length-off);
