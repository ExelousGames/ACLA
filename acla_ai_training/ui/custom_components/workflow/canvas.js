const icons = {
  right: "m9 6 6 6-6 6",
  down: "m6 9 6 6 6-6",
  cloud: "M6 18a5 5 0 0 1-1-9.9A7 7 0 0 1 18.4 9a4.5 4.5 0 0 1 .1 9H18m-10-4 3 3 5-6",
  database: "M3 6a9 3.5 0 1 0 18 0 9 3.5 0 1 0-18 0v12a9 3.5 0 0 0 18 0V6M3 12a9 3.5 0 0 0 18 0",
  copy: "M9 9h12v12H9zM5 15H3V3h12v2",
  pen: "m15 5 4 4m-15 7 13-13q1-1 2 0l2 2q1 1 0 2L8 20l-5 1zm10 5h7",
  process: "M3 7h5m4 0h9M3 17h10m4 0h4M8 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0m5 10a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
  cpu: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  plus: "M12 5v14M5 12h14",
  minus: "M5 12h14",
  cursor: "M4 3l16 9-7 1.5L10 21z",
  hand: "M7 12V6a1.75 1.75 0 0 1 3.5 0v4-6a1.75 1.75 0 0 1 3.5 0v6-5a1.75 1.75 0 0 1 3.5 0v6-3a1.75 1.75 0 0 1 3.5 0v6a8 8 0 0 1-14.3 5l-4-6a1.8 1.8 0 0 1 2.8-2z",
  arrange: "M3 9h6v6H3zM15 3h6v6h-6zM15 15h6v6h-6zM9 12h3m3-6h-3v12h3",
  list: "M9 6h12M9 12h12M9 18h12M3 6h1m-1 6h1m-1 6h1",
  fit: "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4",
  more: "M5 12h.1m6.9 0h.1m6.9 0h.1",
  unlink: "m9 5 1-1a6 6 0 0 1 9 8l-2 2m-2 4-1 1a6 6 0 0 1-9-8l2-2M3 3l18 18",
};

function icon(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="${name === "more" ? 3 : 1.8}" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
}

const WIDTH = 248, HEIGHT = 136, PORT_Y = 114, STEP_X = 352, STEP_Y = 210;
const styles = {
  preparation: ["purple", "process"],
  prepare: ["purple", "process"],
  dataset: ["blue", "database"],
  copy: ["blue", "copy"],
  annotation: ["orange", "pen"],
  training: ["green", "cpu"],
};

// Place a shared dataset after all its writers.
function arrange(nodes) {
  const depths = new Map();
  function depth(node) {
    if (!node.inputLabel || (node.kind === "dataset" && !node.parents.length)) return 0;
    if (depths.has(node)) return depths.get(node);
    depths.set(node, 0);
    const level = 1 + Math.max(0, ...node.parents.map(depth));
    depths.set(node, level);
    return level;
  }
  const columns = [[]];
  const preparation = [];
  const training = [];
  for (const node of nodes.values()) {
    if (node.kind === "preparation") preparation.push(node);
    else if (node.kind === "training") training.push(node);
    else {
      const level = depth(node);
      while (columns.length <= level) columns.push([]);
      columns[level].push(node);
    }
  }
  const connected = new Set([...nodes.values()].flatMap(n => n.parents));
  const priority = node => node.kind === "prepare" ? 2 : Number(connected.has(node));
  columns[0].sort((a, b) => priority(b) - priority(a));
  const steps = columns.slice(1).flatMap(column => [
    column.filter(node => node.kind === "copy"),
    column.filter(node => node.kind === "annotation"),
    column.filter(node => node.kind === "dataset"),
  ]).filter(column => column.length);
  if (!steps.some(column => column[0].kind === "annotation")) steps.push([]);
  return [preparation, columns[0], ...steps, training];
}

export default function ({ parentElement: root, data, setTriggerValue }) {
  const $ = selector => root.querySelector(selector);
  const main = $("main"), world = $("#world"), wires = $("#wires"), map = $("#map");
  const cards = $("#cards"), hint = $("#hint");
  const nodes = new Map(data.nodes.map(node => [node.id, {...node}]));
  for (const node of nodes.values()) {
    node.parents = (node.inputs ?? [node.input]).map(id => nodes.get(id)).filter(Boolean);
  }
  const columns = arrange(nodes);
  const layout = columns.map(column => column.length).join(",");
  const storageKey = `acla.workflow.${data.id}.${data.created}`;
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(storageKey)) || {}; } catch {}
  const positions = saved.positions || {};
  let view = saved.view, drag, pending, selected, minimap;
  const panel = id => setTriggerValue("action", {type:"panel", id});
  const message = () => main.clientWidth < 720 ? "Drag to pan · Tap two ports to connect" :
    "Drag between ports to connect · Click a node to configure";
  const svg = (parent, tag, attrs) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
    parent.append(el);
    return el;
  };
  function saveLayout() {
    try { localStorage.setItem(storageKey, JSON.stringify({positions, view, width:main.clientWidth, height:main.clientHeight, layout})); }
    catch { hint.textContent = "Browser storage unavailable. Layout changes last until reload."; }
  }

  $("#name").textContent = data.id;
  root.querySelectorAll("[data-icon]").forEach(el => { el.innerHTML = icon(el.dataset.icon); });
  cards.replaceChildren();
  wires.replaceChildren();
  hint.textContent = message();
  const vacancies = [];
  const height = Math.max(...columns.map(c => c.length - 1), 0) * STEP_Y + HEIGHT;
  const occupied = data.nodes.map(node => positions[node.id]).filter(Boolean);
  // Keep the existing data source origin so saved layouts have room on the left.
  const columnX = index => (index - 1) * STEP_X;
  function place(node, index, row) {
    node.x = positions[node.id]?.x ?? columnX(index);
    const rows = index < 2 ? columns[0].length - 1 : (height - HEIGHT) / STEP_Y;
    node.y = positions[node.id]?.y ?? (Math.max(0, rows + 1 - columns[index].length) / 2 + row) * STEP_Y;
    if (!positions[node.id]) {
      const initialY = node.y;
      while (occupied.some(p => Math.abs(p.x-node.x) < WIDTH+32 && Math.abs(p.y-node.y) < HEIGHT+16)) {
        node.y += STEP_Y;
      }
      if (node.y !== initialY) positions[node.id] = {x:node.x, y:node.y};
      occupied.push(node);
    }
  }
  columns.forEach((column, index) => {
    if (!column.length) {
      const type = index === columns.length - 1 ? "training" : "annotation";
      const [color] = styles[type];
      const button = document.createElement("button");
      const x = columnX(index);
      const y = (height - 64) / 2;
      button.className = "vacancy " + color;
      button.dataset.panel = type;
      button.innerHTML = `<i>${icon("plus")}</i>Add ${type}`;
      button.style.transform = `translate(${x}px,${y}px)`;
      cards.append(button);
      vacancies.push({x, y});
    }
    column.forEach((node, row) => {
      place(node, index, row);
      const [color, symbol] = styles[node.kind];
      const el = document.createElement("article");
      node.el = el;
      el.className = "node " + color;
      el.dataset.id = node.id;
      el.classList.toggle("active", node.id === data.panel);
      el.innerHTML = `<button class="nodehead"><i>${icon(symbol)}</i><span class="title"></span><i>${icon("more")}</i></button>
        <div class="meta"><span class="detail"></span><span class="status"></span></div>
        <div class="ports"><span></span><span class="spacer"></span><span></span></div>`;
      const head = el.querySelector(".nodehead");
      head.title = node.name + "\n" + node.tooltip;
      head.onclick = () => panel(node.id);
      el.querySelector(".title").textContent = node.name;
      const detail = el.querySelector(".detail");
      detail.textContent = node.detail;
      detail.title = node.detail + "\n" + node.tooltip;
      const status = el.querySelector(".status");
      status.textContent = node.status;
      status.classList.toggle("ok", node.ready);
      const ports = el.querySelector(".ports");
      ports.firstChild.textContent = node.inputLabel;
      ports.lastChild.textContent = node.outputLabel;
      cards.append(el);
      node.color = getComputedStyle(el).getPropertyValue("--color");
    });
  });

  const links = [];
  function addLink(parent, node, fixed) {
    const group = svg(wires, "g", {class:fixed ? "fixed" : "link"});
    group.style.setProperty("--wire", parent.color);
    const edge = svg(group,"path",{class:"edge"});
    const arrow = svg(group,"path",{fill:parent.color, d:"M-4 -5 5 0 -4 5Z"});
    const link = {parent, node, group, edge, arrow};
    if (!fixed) {
      link.hit = svg(group,"path",{class:"hit"});
      link.hit.onclick = () => { clearSelection(); selected = link; group.classList.add("selected"); draw(); };
    }
    links.push(link);
  }
  for (const node of nodes.values()) {
    const parent = node.parents[0];
    for (const side of ["in", "out"]) {
      const label = side === "in" ? node.inputLabel : node.outputLabel;
      if (!label) continue;
      const button = document.createElement("button");
      button.className = "port " + side;
      button.dataset.side = side;
      button.title = `${node.name} · ${label}`;
      button.style.setProperty("--port", side === "in" ? parent?.color || "#aeb6c6" : node.color);
      button.classList.toggle("wired", side === "in" && !!parent);
      button.onclick = () => choosePort(button);
      node.el.querySelector(".ports").append(button);
    }
    for (const writer of node.parents) addLink(writer, node, false);
    if (node.fixedInputs) {
      node.el.querySelector(".ports").classList.add("fixed-in");
      for (const id of node.fixedInputs) {
        const stage = nodes.get(id);
        if (!stage.outputLabel) {
          const ports = stage.el.querySelector(".ports");
          ports.classList.add("fixed-out");
          ports.lastChild.textContent = node.outputLabel;
        }
        addLink(stage, node, true);
      }
    }
  }
  const draft = svg(wires, "path", {class:"draft"});
  const sourcePoint = node => ({x:node.x + WIDTH, y:node.y + PORT_Y});
  const targetPoint = node => ({x:node.x, y:node.y + PORT_Y});
  function curve(a,b) {
    const t = Math.max(65, Math.abs(b.x-a.x)*.5);
    return `M${a.x},${a.y}C${a.x+t},${a.y} ${b.x-t},${b.y} ${b.x},${b.y}`;
  }
  function bounds() {
    const points = [...nodes.values(), ...vacancies];
    const left = Math.min(...points.map(n=>n.x)), top = Math.min(...points.map(n=>n.y));
    const right = Math.max(...points.map(n=>n.x)) + WIDTH;
    const bottom = Math.max(...points.map(n=>n.y)) + HEIGHT;
    return {left, top, right, bottom};
  }
  function drawMap() {
    const {left,top,right,bottom} = bounds();
    const x = Math.min(left,-view.x/view.z), y = Math.min(top,-view.y/view.z);
    const w = Math.max(right,(main.clientWidth-view.x)/view.z)-x;
    const h = Math.max(bottom,(main.clientHeight-view.y)/view.z)-y;
    const z = Math.min(164/w,90/h);
    minimap = {x:90-(x+w/2)*z, y:53-(y+h/2)*z, z};
    map.replaceChildren();
    const group = svg(map, "g", {transform:`translate(${minimap.x} ${minimap.y}) scale(${z})`});
    for (const {parent,node} of links) {
      svg(group,"path",{d:curve(sourcePoint(parent),targetPoint(node)),stroke:"#626976","stroke-width":1/z,fill:"none"});
    }
    for (const {x,y,color} of nodes.values()) {
      svg(group, "rect", {x,y,width:WIDTH,height:HEIGHT,rx:14,fill:color,opacity:.78});
    }
    svg(group, "rect", {x:-view.x/view.z,y:-view.y/view.z,width:main.clientWidth/view.z,
      height:main.clientHeight/view.z,fill:"#ffffff05",stroke:"#676e7d","stroke-width":1/z,rx:3/z});
  }
  function draw() {
    const {x,y,z} = view;
    world.style.transform = `translate(${x}px,${y}px) scale(${z})`;
    main.style.backgroundPosition = `${x}px ${y}px`;
    const size = z < .6 ? 48*z : 24*z;
    main.style.backgroundSize = `${size}px ${size}px`;
    $("#scale").textContent = Math.round(z*100) + "%";
    for (const node of nodes.values()) node.el.style.transform = `translate(${node.x}px,${node.y}px)`;
    $("#disconnect").hidden = !selected;
    for (const link of links) {
      const a = sourcePoint(link.parent), b = targetPoint(link.node);
      const mid = (a.x+b.x)/2;
      let line = (a.y+b.y)/2;
      let angle = Math.atan2(b.y-a.y,b.x-a.x-Math.max(65,Math.abs(b.x-a.x)*.5));
      let d = curve(a,b);
      // Route a connection that skips a stage below the intervening nodes.
      if (b.x-a.x > WIDTH) {
        const between = [...nodes.values()].filter(n => n.x > a.x && n.x+WIDTH < b.x);
        if (between.length) {
          line = Math.max(a.y,b.y,...between.map(n=>n.y+HEIGHT)) + 40;
          angle = 0;
          d = `M${a.x} ${a.y} C${a.x+80} ${a.y} ${a.x+20} ${line} ${a.x+98} ${line}
            H${b.x-98} C${b.x-20} ${line} ${b.x-80} ${b.y} ${b.x} ${b.y}`;
        }
      }
      link.hit?.setAttribute("d", d);
      link.edge.setAttribute("d", d);
      link.arrow.setAttribute("transform", `translate(${mid} ${line}) rotate(${angle*180/Math.PI})`);
      if (selected === link) {
        $("#disconnect").style.left = `${x+mid*z}px`;
        $("#disconnect").style.top = `${y+line*z}px`;
      }
    }
    drawMap();
  }
  function fit(initial = false) {
    const {left,top,right,bottom} = bounds();
    const width = main.clientWidth, height = main.clientHeight;
    const narrow = width < 850;
    const z = Math.min(1.12,(width-(narrow?40:156))/(right-left), Math.max(120,height-220)/(bottom-top));
    view = {z, x:(width-(left+right)*z)/2, y:(height-(top+bottom)*z)/2-26};
    if (initial && z < .67) {
      // Start large workflows at a readable size. Fit still shows the entire graph.
      view.z = .86;
      view.x = (narrow ? 26 : 90) - left*view.z;
      view.y = Math.max(88-top*view.z, (height-(top+bottom)*view.z)/2-26);
    }
    draw();
    saveLayout();
  }
  function zoom(factor, x=main.clientWidth/2, y=main.clientHeight/2) {
    const z = Math.max(.12, Math.min(2.2,view.z*factor));
    view = {x:x-(x-view.x)*z/view.z, y:y-(y-view.y)*z/view.z, z};
    draw();
    saveLayout();
  }

  function portNode(port) { return nodes.get(port.closest(".node").dataset.id); }
  function clearSelection() {
    selected?.group.classList.remove("selected");
    selected = pending = null;
    $("#disconnect").hidden = true;
    draft.removeAttribute("d");
    cards.querySelectorAll(".port").forEach(el => el.classList.remove("pending", "candidate"));
    hint.textContent = message();
  }
  function connect(target, source) {
    const action = {type:"connect", target, source};
    if (source === null && selected.node.inputs) action.writer = selected.parent.id;
    clearSelection();
    setTriggerValue("action", action);
  }
  function choosePort(port) {
    const node = portNode(port), side = port.dataset.side;
    if (pending && pending.dataset.side !== side) {
      const other = portNode(pending);
      if (node === other) {
        clearSelection();
        hint.textContent = "Choose a different node.";
        return;
      }
      const [target, source] = side === "in" ? [node,other] : [other,node];
      if (target.parents.includes(source)) clearSelection();
      else connect(target.id, source.id);
      return;
    }
    const cancel = pending === port;
    clearSelection();
    if (cancel) return;
    pending = port;
    port.classList.add("pending");
    draft.style.setProperty("--wire", side === "in" ? "#aeb6c6" : node.color);
    for (const el of cards.querySelectorAll(".port")) {
      const other = portNode(el);
      if (el.dataset.side !== side && other !== node) el.classList.add("candidate");
    }
    hint.textContent = "Choose an " + (side === "in" ? "output" : "input") + " port · Esc to cancel";
  }
  const pointer = event => {
    const rect = main.getBoundingClientRect();
    return {x:event.clientX-rect.left,y:event.clientY-rect.top};
  };
  const toWorld = p => ({x:(p.x-view.x)/view.z,y:(p.y-view.y)/view.z});
  function endDrag() {
    drag = null;
    main.classList.remove("dragging");
  }
  main.onpointerdown = e => {
    if (e.button > 1 || e.target.closest(".controls, .vacancy, #disconnect, #map, .hit")) return;
    const el = e.target.closest(".node");
    const port = e.target.closest(".port");
    const node = el && nodes.get(el.dataset.id);
    const mode = main.classList.contains("pan") || e.button === 1 ? "pan" :
      port ? "wire" : node ? "move" : "pan";
    drag = {mode, port, node, start:pointer(e), origin: mode === "move" ? {...node} : {...view}};
    if (!port) clearSelection();
    main.focus({preventScroll:true});
  };
  main.onpointermove = e => {
    if (!drag) return;
    const current = pointer(e), {mode, start, origin, node, port} = drag;
    const dx = current.x-start.x, dy = current.y-start.y;
    if (!drag.moving) {
      if (Math.hypot(dx,dy) < 4) return;
      drag.moving = true;
      main.setPointerCapture(e.pointerId);
      if (mode === "wire") { clearSelection(); choosePort(port); }
      else main.classList.add("dragging");
    }
    if (mode === "wire") {
      const point = toWorld(current);
      draft.setAttribute("d",port.dataset.side === "out" ?
        curve(sourcePoint(node),point) : curve(point,targetPoint(node)));
      return;
    }
    if (mode === "move") {
      node.x = origin.x+dx/view.z;
      node.y = origin.y+dy/view.z;
      positions[node.id] = {x:node.x,y:node.y};
    } else {
      view = {...view,x:origin.x+dx,y:origin.y+dy};
    }
    draw();
  };
  main.onpointerup = e => {
    if (!drag) return;
    const {moving,mode,node,port} = drag;
    endDrag();
    if (moving && mode === "wire") {
      const end = root.elementFromPoint(e.clientX,e.clientY)?.closest(".node");
      const match = port.dataset.side === "out" ? ".port.in" : ".port.out";
      const other = end?.querySelector(match);
      if (other) choosePort(other);
      else clearSelection();
    } else if (moving) saveLayout();
    else if (mode === "move" && !e.target.closest("button")) panel(node.id);
    else if (mode === "pan" && data.panel && !node) panel(null);
  };
  main.onpointercancel = () => { endDrag(); clearSelection(); };
  main.onpointerleave = () => { if (drag && !drag.moving) endDrag(); };
  main.onwheel = e => {
    e.preventDefault();
    const {x,y} = pointer(e);
    zoom(Math.exp(-e.deltaY*.0014),x,y);
  };
  main.onkeydown = e => {
    if (e.key === "Escape") { clearSelection(); endDrag(); }
    if (selected && ["Backspace","Delete"].includes(e.key)) connect(selected.node.id,null);
  };
  map.onclick = e => {
    const rect = map.getBoundingClientRect();
    const x = (e.clientX-rect.left)*180/rect.width, y = (e.clientY-rect.top)*106/rect.height;
    view.x = main.clientWidth/2 - (x-minimap.x)*view.z/minimap.z;
    view.y = main.clientHeight/2 - (y-minimap.y)*view.z/minimap.z;
    draw();
    saveLayout();
  };
  $("#minus").onclick = () => zoom(1/1.2);
  $("#plus").onclick = () => zoom(1.2);
  $("#scale").onclick = () => zoom(1/view.z);
  $("#fit").onclick = () => fit();
  $("#disconnect").onclick = () => connect(selected.node.id,null);
  $("#arrange").onclick = () => {
    for (const key of Object.keys(positions)) delete positions[key];
    occupied.length = 0;
    columns.forEach((column,index) => column.forEach((node,row) => place(node, index, row)));
    fit();
  };
  for (const tool of ["hand","select"]) {
    $("#" + tool).onclick = () => {
      clearSelection();
      main.classList.toggle("pan",tool === "hand");
      $("#hand").setAttribute("aria-pressed",tool === "hand");
      $("#select").setAttribute("aria-pressed",tool === "select");
    };
  }
  const menu = $("#addMenu");
  function toggleMenu(open) {
    menu.hidden = !open;
    $("#add").setAttribute("aria-expanded",open);
  }
  $(".editor").onclick = e => {
    const button = e.target.closest("[data-panel]");
    if (button) panel(button.dataset.panel);
    toggleMenu(!!e.target.closest("#add") && menu.hidden);
  };
  $(".editor").onkeydown = e => {
    if (e.key !== "Escape") return;
    if (!menu.hidden) toggleMenu(false);
    else if (data.panel) panel(null);
  };
  const resize = new ResizeObserver(() => {
    if (!main.clientWidth || !main.clientHeight) return;
    if (!pending) hint.textContent = message();
    if (view && saved.layout === layout && saved.width === main.clientWidth && saved.height === main.clientHeight) draw();
    else fit(true);
    saved = {layout, width:main.clientWidth, height:main.clientHeight};
  });
  resize.observe(main);
  return () => resize.disconnect();
}
