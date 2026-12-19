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

const {spawnSync}=require('child_process'),ts=require('typescript');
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
    const source = id.endsWith('/driving-prepare-recorded-training') ? original.replace('movement, penalty).total', 'movement, penalty)') + '\nexport { recordedRewards };' : original;
    const code = ts.transpileModule(source, { compilerOptions: {
        target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS, esModuleInterop: true,
    } }).outputText;
    const localRequire = child => projectRequire((child.startsWith('.') ? path.posix.normalize(path.posix.join(path.posix.dirname(id), child)) : child).replace(/\.json$/, ''));
    new Function('require', 'module', 'exports', code)(localRequire, module, module.exports);
    return module.exports;
}

const training = name => projectRequire('views/ai-driving-training/' + name);

// The private reward helper is exposed only in the transient, in-memory TS module.
// Derive per-interval outcomes from scheduled telemetry, without loading camera arrays.
const { recordedRewards }=training('driving-prepare-recorded-training');
const { isConsecutiveRecordedObservation }=training('recorded-driving-replay');
const { projectRecordedReplayRow, recordedFrameRequests, readRecordedDrivingObservation }=training('recorded-driving-session');
const { selectLiveMapReference }=projectRequire('views/live-session/live-map-reference');
const { encodeDrivingAction }=training('driving-observation');

function clipRows(item, start) {
    const [bounds]=batch(start);
    if (item.split.cut!==undefined || bounds.session.game!=='acc') throw Error('Unexpected clip');
    const rows=[];
    for(let idx=0;idx<item.rowBatches;idx++) {
        for(const row of batch(start+1+idx)) {
            const {trajectory, ...projected}=projectRecordedReplayRow(row,bounds.session.game);
            rows.push(projected);
        }
    }
    if(!rows.length) return [];
    const session={...bounds.session,rows};
    const requests=recordedFrameRequests(session,bounds.startSeconds,bounds.endSeconds);
    const frames=[],next=new Map();
    for(const request of requests) {
        if(request.replayRole!=='origin') continue;
        const current=rows[request.rowIndex-rows[0].index], t=current.sample;
        const ref=selectLiveMapReference(reference,session.game,t.Static_track,t.Static_car_model,t.Graphics_track_grip_status);
        const {observation}=readRecordedDrivingObservation(session,current,undefined,ref,config.aggression,config,maps.get(t.Static_track),{requireVision:false});
        const i=frames.length, prev=frames[i-1];
        if(prev?.observation && observation && current.segment===prev.segment &&
            isConsecutiveRecordedObservation(prev.observation,observation,config)) next.set(i-1,i);
        frames.push({observation,row:current.index,segment:current.segment,grid:request.sampleSeconds});
    }
    const scores=recordedRewards(frames,next,config);
    return frames.map(({row,observation:o},i)=>{
        if(!o) return [row,null];
        const {pedal,steering}=encodeDrivingAction(o.controls,o.gear);
        return [row,o.measuredAt/1000,scores.get(i)??null,o.speed,...o.localVelocity,pedal,steering,o.yawRate,o.gear];
    });
}
let start=0;
const output=1;
for (const [k,item] of metadata.clips.entries()) {
    const rows=clipRows(item,start).map(([i,t,score,...v])=>[i,t,score?.total??null,score?.timing,score?.progress,score?.onTrack,score?.offTrack,score?.impact,score?.steeringChange,score?.pedalChange,...v]);
    fs.writeSync(output,JSON.stringify({clipIndex:k,rows})+'\n');
    start+=1+item.rowBatches+2*item.frameBatches;
}

fs.closeSync(fd);


