"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const archive = window.FLIGHT_REPLAY;
  if (!archive) {
    $("scenarios").textContent = "Replay data unavailable. Keep demo_data.js beside index.html.";
    return;
  }
  const specs = [
    ["Fixed heading & altitude", "8,229.6 m · 000°", "Hold 8,229.6 m and 000° for 30 seconds."],
    ["Waypoint navigation", "10 waypoints · 3D route", "Follow the 10-waypoint route digitized from paper figures 23 and 24."],
    ["Step response", "Step targets · sensor noise", "Table 6 Gaussian sensor noise. At 0, 80 and 160 s, altitude targets are 500, 2,000 and 500 m. Heading targets are 350°, 60° and 350°."],
    ["Prey–chaser", "Dual aircraft · 10 waypoints", "Replay both aircraft together. The prey follows the waypoint route."]
  ];
  const teal = "#75dcd0", amber = "#ffa072", blue = "#78a9eb", violet = "#bb9cec";
  const rad = Math.PI / 180;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const wrap = v => (v % 360 + 360) % 360;
  const delta = (a, b) => wrap(b - a + 180) - 180;
  const mix = (a, b, f) => a + (b - a) * f;
  const pad = n => String(n).padStart(2, "0");
  const hdg = n => String(Math.round(wrap(n)) % 360).padStart(3, "0");
  const numeral = n => Math.round(n).toLocaleString("en-US");
  const signed = (n, digits = 1) => (n >= 0 ? "+" : "") + n.toFixed(digits);
  const stamp = t => pad(Math.floor(t / 60)) + ":" + pad(Math.floor(t % 60)) + "." + Math.floor((t * 10 + 1e-7) % 10);
  const mono = 'ui-monospace, Menlo, Consolas, monospace';
  let scenario, d, selected, t, duration, index, fraction, charts = [];
  let playing = false, frame = 0, previous = null, view = "plan";
  let track, chaserTrack, wps, lowAlt, highAlt, control = "aileron";
  const metricDefs = [["mach", "Mach"], ["load", "Load nᶻ"], ["alpha", "Alpha α"], ["beta", "Beta β"], ["ab", "A/B"], ["lef", "LEF norm"]];

  specs.forEach(([name, detail, description], i) => {
    const btn = document.createElement("button");
    const end = archive.scenarios[i].data.time.at(-1);
    btn.innerHTML = '<span class="scenario-code">Scenario 0' + (i + 1) + '</span><strong>' + name +
      '</strong><span class="scenario-detail">' + end + ' s · ' + detail + '</span>';
    btn.title = description;
    btn.onclick = () => selectScenario(i);
    $("scenarios").append(btn);
  });
  metricDefs.forEach(([key, name]) => {
    const box = document.createElement("div");
    box.className = "metric";
    box.innerHTML = '<span class="small-label">' + name + '</span><strong id="v-' + key + '"></strong>';
    $("metrics").append(box);
  });

  function locate() {
    let a = 0, b = d.time.length - 1;
    while (a < b) {
      const mid = Math.ceil((a + b) / 2);
      if (d.time[mid] <= t) a = mid;
      else b = mid - 1;
    }
    index = a;
    fraction = a === d.time.length - 1 ? 0 : (t - d.time[a]) / (d.time[a + 1] - d.time[a]);
  }
  function sample(key, source = d) {
    const values = source[key], a = values[index], b = values[index + 1] ?? a;
    if (key === "wp" || key.endsWith("Cmd") || key === "altRef" || key.endsWith("Sensor")) return a;
    if (key === "hdgRef" && (selected === 2 || d.wp[index] !== d.wp[index + 1])) return a;
    if (key === "hdg" || key === "hdgRef" || key === "roll") return a + delta(a, b) * fraction;
    return mix(a, b, fraction);
  }
  function selectScenario(i) {
    pause();
    selected = i;
    scenario = archive.scenarios[i];
    d = scenario.data;
    t = d.time[0];
    duration = d.time.at(-1);
    [...$("scenarios").children].forEach((btn, j) => btn.setAttribute("aria-pressed", String(j === i)));
    $("timeline").min = t;
    $("timeline").max = duration;
    $("context").textContent = "SC 0" + (i + 1) + " / " + duration + " s";
    $("brief").textContent = specs[i][2];
    $("sensor-detail").hidden = i !== 2;
    $("hud-source").textContent = i === 3 ? "F-16 / Prey" : "F-16 / 6-DOF";
    setupMap();
    setupCharts();
    render();
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(frame);
    previous = null;
    $("play").querySelector("use").setAttribute("href", "#i-play");
    $("play").querySelector("span").textContent = "Play";
  }
  function tick(now) {
    if (!playing) return;
    if (previous !== null) t = Math.min(duration, t + (now - previous) / 1000 * Number($("speed").value));
    previous = now;
    render();
    if (t >= duration) pause();
    else frame = requestAnimationFrame(tick);
  }
  function seek(time) {
    t = clamp(time, d.time[0], duration);
    previous = null;
    render();
  }
  $("play").onclick = () => {
    if (playing) return pause();
    if (t >= duration) seek(d.time[0]);
    playing = true;
    $("play").querySelector("use").setAttribute("href", "#i-pause");
    $("play").querySelector("span").textContent = "Pause";
    frame = requestAnimationFrame(tick);
  };
  $("reset").onclick = () => { pause(); seek(d.time[0]); };
  $("timeline").oninput = e => seek(Number(e.target.value));
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });

  function surface(id) {
    const canvas = $(id), w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    const bw = Math.round(w * ratio), bh = Math.round(h * ratio);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return {ctx, w, h};
  }
  function line(ctx, points, color, width = 1, dash = []) {
    ctx.beginPath();
    points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function label(ctx, value, x, y, color = "#a7b7bd", size = 10, align = "left") {
    ctx.font = size + "px " + mono;
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(value, x, y);
  }
  function tape(ctx, x, cy, value, step, length, title, target) {
    const side = target === undefined ? 1 : -1;
    ctx.fillStyle = "#09151bd9";
    ctx.fillRect(x - 30, cy - length / 2 - 2, 60, length + 4);
    const px = length / 4.5;
    for (let v = Math.floor((value - 2.25 * step) / step) * step; v <= value + 2.25 * step; v += step) {
      const y = cy - (v - value) / step * px;
      if (y > cy + length / 2 || y < cy - length / 2) continue;
      line(ctx, [[x + side * 19, y],[x + side * 27, y]], "#86a4a7");
      label(ctx, v, x - side * 4, y + 3, "#a3b8ba", 9, "center");
    }
    if (target !== undefined) {
      const y = cy - clamp((target - value) / step * px, -length / 2, length / 2);
      line(ctx, [[x - 34,y-4],[x-29,y],[x-34,y+4]], amber, 2);
    }
    ctx.fillStyle = "#132a30"; ctx.fillRect(x - 29,cy-10,58,20);
    ctx.strokeStyle = teal; ctx.lineWidth = 1; ctx.strokeRect(x-29,cy-10,58,20);
    label(ctx, Math.round(value), x, cy + 5, "#c2fff0", 14, "center");
    label(ctx, title, x, cy - length / 2 - 9, "#d0ddde", 9, "center");
    if (target !== undefined) label(ctx,"REF "+Math.round(target),x,cy+length/2+15,amber,9,"center");
  }
  function drawHUD() {
    const {ctx,w,h} = surface("hud"), cx = w/2, cy = h*.53;
    const roll = sample("roll"), pitch = sample("pitch"), heading = sample("hdg"), target = sample("hdgRef");
    const spacing = h / 72;
    ctx.save(); ctx.translate(cx,cy); ctx.rotate(-roll*rad); ctx.translate(0,pitch*spacing);
    const span = Math.max(w,h)*3;
    const sky = ctx.createLinearGradient(0,-h*.7,0,0);
    sky.addColorStop(0,"#101d2d"); sky.addColorStop(1,"#284452");
    ctx.fillStyle = sky; ctx.fillRect(-span,-span,span*2,span);
    const ground = ctx.createLinearGradient(0,0,0,h*.65);
    ground.addColorStop(0,"#263936"); ground.addColorStop(1,"#101e24");
    ctx.fillStyle = ground; ctx.fillRect(-span,0,span*2,span);
    for (let i=-14;i<=14;i++) line(ctx,[[i*9,0],[i*w*.32,h]],"#46605a70");
    for (let y=2;y<span;y=y*1.55+2) line(ctx,[[-span,y],[span,y]],"#58756866");
    line(ctx,[[-span,0],[span,0]],"#a3c5b8",1.4);
    for (let a=-85;a<=85;a+=5) {
      if (!a || Math.abs(a-pitch)>34) continue;
      const y = -a*spacing, len = a%10 ? 23 : 35, dir = a>0 ? 4 : -4;
      for (const s of [-1,1]) line(ctx,[[s*10,y],[s*len,y],[s*len,y+dir]],"#c0e5d6",1,a<0?[4,3]:[]);
      if (!(a%10)) label(ctx,a,len+6,y+3,"#bfdfd4",9);
    }
    ctx.restore();
    for (const s of [-1,1]) line(ctx,[[cx+s*30,cy],[cx+s*12,cy],[cx+s*8,cy+5],[cx+s*4,cy]],amber,2.4);
    ctx.fillStyle = amber; ctx.fillRect(cx-1.5,cy-1.5,3,3);
    const hw = Math.min(118,w*.26), degpx = hw/37;
    ctx.fillStyle="#0d191ee6"; ctx.fillRect(cx-hw-4,4,2*hw+8,43);
    for (let a=Math.ceil((heading-37)/5)*5;a<=heading+37;a+=5) {
      const x=cx+(a-heading)*degpx;
      line(ctx,[[x,30],[x,a%10 ? 34 : 37]],"#adcccb");
      if (!(a%10)) label(ctx,hdg(a),x,25,"#c2d6d6",10,"center");
    }
    line(ctx,[[cx-4,40],[cx,35],[cx+4,40]],teal,2);
    const tx=cx+clamp(delta(heading,target),-37,37)*degpx;
    line(ctx,[[tx-3,9],[tx,13],[tx+3,9]],amber,2);
    label(ctx,"HDG "+hdg(heading)+"°",12,18,teal,10);
    label(ctx,"REF "+hdg(target)+"°",w-12,18,amber,10,"right");
    tape(ctx,40,cy,sample("cas"),20,h*.40,"CAS KT");
    tape(ctx,w-40,cy,sample("alt"),100,h*.40,"ALT M",sample("altRef"));
    ctx.fillStyle="#0c171ebd"; ctx.fillRect(0,h-24,w,24);
    label(ctx,"BANK "+signed(roll)+"°",14,h-8,"#bfd0d2",10);
    label(ctx,"PITCH "+signed(pitch)+"°",w-14,h-8,"#bfd0d2",10,"right");
  }

  function setupMap() {
    mapCache = null;
    const lat0 = d.lat[0], lon0 = d.lon[0], kmDeg = 6371*rad;
    const point = (lat,lon,alt) => [(lon-lon0)*kmDeg*Math.cos(lat0*rad),(lat-lat0)*kmDeg,alt/1000];
    const convert = series => series.lat.map((lat,i) => point(lat,series.lon[i],series.alt[i]));
    track = convert(d);
    chaserTrack = scenario.chaser ? convert(scenario.chaser) : [];
    wps = scenario.waypoints.map(([lat,lon,alt]) => point(lat,lon,alt));
    const heights = [...d.alt,...(scenario.chaser?.alt || [])];
    lowAlt = Math.min(...heights);
    highAlt = Math.max(...heights);
    $("alt-low").textContent = numeral(lowAlt)+" m";
    $("alt-high").textContent = numeral(highAlt)+" m";
  }
  function altitudeColor(km) {
    const f = clamp((km*1000-lowAlt)/Math.max(1,highAlt-lowAlt),0,1);
    return "rgb("+Math.round(mix(103,118,f))+","+Math.round(mix(158,227,f))+","+Math.round(mix(238,191,f))+")";
  }
  function aircraft(ctx,x,y,angle,color) {
    ctx.save(); ctx.translate(x,y); ctx.rotate(angle);
    line(ctx,[[0,-11],[0,-23]],color,1.5);
    ctx.beginPath();
    [[0,-12],[2,-4],[10,3],[10,5],[2,2],[2,7],[5,10],[5,11],[0,9],[-5,11],[-5,10],[-2,7],[-2,2],[-10,5],[-10,3],[-2,-4]].forEach(([a,b],i) => i ? ctx.lineTo(a,b) : ctx.moveTo(a,b));
    ctx.closePath(); ctx.fillStyle=color; ctx.fill(); ctx.strokeStyle="#101920"; ctx.lineWidth=1; ctx.stroke(); ctx.restore();
  }
  function currentPoint(points) {
    return points[index].map((v,j) => mix(v,(points[index+1] || points[index])[j],fraction));
  }
  // Cache the geographic grid, full recorded trace and waypoint labels between frames.
  let mapCache = null;
  function buildMap(w,h) {
    const orbit = view === "orbit", az = Number($("orbit").value)*rad;
    const project = ([e,n,z]) => orbit ?
      [e*Math.cos(az)-n*Math.sin(az), -(e*Math.sin(az)+n*Math.cos(az))*.52-z*.85] : [e,-n];
    const all = [...track,...chaserTrack,...wps].map(project);
    const xs = all.map(p=>p[0]), ys = all.map(p=>p[1]);
    const left=Math.min(...xs), right=Math.max(...xs), top=Math.min(...ys), bottom=Math.max(...ys);
    const px = Math.min((w-84)/Math.max(right-left,.01),(h-65)/Math.max(bottom-top,.01));
    const screen = p => {
      const [x,y]=project(p);
      return [w/2+(x-(left+right)/2)*px,h/2+(y-(top+bottom)/2)*px];
    };
    const cacheCanvas = document.createElement("canvas"), ratio = $("map").width/w;
    cacheCanvas.width=$("map").width; cacheCanvas.height=$("map").height;
    const g = cacheCanvas.getContext("2d"); g.scale(ratio,ratio);
    g.fillStyle="#10191f"; g.fillRect(0,0,w,h);
    const gridKm = [0.1,.25,.5,1,2,5,10,20,50].find(step => step*px >= 28) || 100;
    const allGeo=[...track,...chaserTrack,...wps];
    const east=allGeo.map(p=>p[0]), north=allGeo.map(p=>p[1]);
    const midE=(Math.max(...east)+Math.min(...east))/2, midN=(Math.max(...north)+Math.min(...north))/2;
    const span=(w+h)/px*1.8+highAlt/1000;
    const halfGrid=gridKm/2;
    for(let k=Math.floor((midE-span)/halfGrid);k*halfGrid<midE+span;k++) {
      const e=k*halfGrid;
      line(g,[screen([e,midN-span,0]),screen([e,midN+span,0])],k%2?"#1a2831":"#293b46");
    }
    for(let k=Math.floor((midN-span)/halfGrid);k*halfGrid<midN+span;k++) {
      const n=k*halfGrid, point=screen([midE-span,n,0]);
      line(g,[point,screen([midE+span,n,0])],k%2?"#1a2831":"#293b46");
      if(!orbit && k%4===0 && point[1]>32 && point[1]<h-45)
        label(g,n+" km N",10,point[1]-4,"#788b94",9);
    }
    if (wps.length) line(g,[screen(track[0]),...wps.map(screen)],"#ac8b69",1,[4,4]);
    const paths = [track,chaserTrack].map(points => points.map(screen));
    const stride=Math.max(1,Math.ceil(track.length/100));
    g.globalAlpha=.7;
    for(let k=0;k<track.length-1;k+=stride) {
      const end=Math.min(k+stride,track.length-1);
      line(g,paths[0].slice(k,end+1),altitudeColor(track[end][2]),1.6);
    }
    if(paths[1].length) line(g,paths[1],violet,1.6);
    g.globalAlpha=1;
    const labels=[];
    wps.forEach((p,i)=>{
      const [x,y]=screen(p);
      const candidates=[[10,-5],[10,13],[-21,-5],[-21,13],[6,-18],[-18,25],[15,28]];
      const offset=candidates.find(([dx,dy])=>labels.every(([lx,ly])=>Math.abs(lx-x-dx)>18||Math.abs(ly-y-dy)>11)) || candidates.at(-1);
      const lx=clamp(x+offset[0],4,w-21), ly=clamp(y+offset[1],14,h-5);
      labels.push([lx,ly]);
      g.fillStyle="#17232a"; g.strokeStyle="#9da9a4"; g.lineWidth=1;
      g.beginPath(); g.arc(x,y,3.5,0,Math.PI*2); g.fill(); g.stroke();
      g.fillStyle="#10191fe8"; g.fillRect(lx-2,ly-9,17,12);
      label(g,pad(i+1),lx,ly,"#b7c6c7",10);
    });
    label(g,orbit?"3D / LOCAL KM":"N ↑",12,18,"#acbdc5",10);
    if(wps.length) {
      line(g,[[w-104,h-15],[w-86,h-15]],"#ac8b69",1.5,[4,3]);
      label(g,"Planned route",w-80,h-12,"#a5b5bd",9);
    }
    if (!orbit) {
      const sx=14, sy=h-14;
      line(g,[[sx,sy-4],[sx,sy],[sx+gridKm*px,sy],[sx+gridKm*px,sy-4]],"#a4b5bc");
      label(g,gridKm+" km",sx,sy-7);
    }
    return {canvas:cacheCanvas,screen,paths,labels,project};
  }
  function drawMap() {
    const {ctx,w,h}=surface("map");
    if(view==="profile") return drawProfile(ctx,w,h);
    if(!mapCache) mapCache=buildMap(w,h);
    const {canvas,screen,paths,labels,project}=mapCache;
    ctx.drawImage(canvas,0,0,w,h);
    const wp=sample("wp");
    if(wp>0) {
      const [x,y]=screen(wps[wp-1]);
      ctx.beginPath(); ctx.arc(x,y,7,0,Math.PI*2); ctx.strokeStyle=amber; ctx.lineWidth=2; ctx.stroke();
      label(ctx,pad(wp),...labels[wp-1],amber,10);
    }
    function drawFlight(points,path,series,color,tag) {
      // Group adjacent samples into short altitude-colored segments.
      const stride=Math.max(1,Math.ceil(points.length/160));
      for(let k=0;k<index;k+=stride) {
        const end=Math.min(index,k+stride);
        line(ctx,path.slice(k,end+1),tag==="C" ? violet : altitudeColor(points[end][2]),2);
      }
      const p=currentPoint(points), xy=screen(p), heading=sample("hdg",series)*rad;
      line(ctx,[path[index],xy],color,2);
      const [x,y]=project(p), [dx,dy]=project([p[0]+Math.sin(heading),p[1]+Math.cos(heading),p[2]]);
      aircraft(ctx,...xy,Math.atan2(dx-x,y-dy),color);
      if(tag) label(ctx,tag,xy[0]+12,xy[1]+12,color,11);
    }
    drawFlight(track,paths[0],d,teal,scenario.chaser?"P":"");
    if(scenario.chaser) drawFlight(chaserTrack,paths[1],scenario.chaser,violet,"C");
    if(wps.length) label(ctx,"WP "+pad(wp)+" / 10",w-12,18,amber,10,"right");
  }
  function drawProfile(ctx,w,h) {
    const ys=[...d.alt,...d.altRef,...(scenario.chaser?.alt||[])];
    const lo=Math.floor(Math.min(...ys)/100)*100, hi=Math.ceil(Math.max(...ys)/100)*100+1;
    const x=time=>46+(time-d.time[0])/(duration-d.time[0])*(w-70);
    const y=v=>h-34-(v-lo)/(hi-lo)*(h-72);
    ctx.fillStyle="#10191f"; ctx.fillRect(0,0,w,h);
    for(let j=0;j<5;j++) {
      const alt=mix(lo,hi,j/4);
      line(ctx,[[46,y(alt)],[w-24,y(alt)]],"#293943"); label(ctx,numeral(alt),40,y(alt)+3,"#a4b4bc",9,"right");
    }
    label(ctx,"ALT M",8,15); label(ctx,"TIME S",w-8,h-8,"#a4b4bc",9,"right");
    for(let j=0;j<=4;j++) {
      const s=mix(d.time[0],duration,j/4);
      label(ctx,Math.round(s),x(s),h-19,"#a4b4bc",9,"center");
    }
    const profile=values=>values.map((v,i)=>[x(d.time[i]),y(v)]);
    line(ctx,profile(d.altRef),amber,1,[4,4]); line(ctx,profile(d.alt),teal,1.8);
    if(scenario.chaser) line(ctx,profile(scenario.chaser.alt),violet,1.4);
    line(ctx,[[x(t),25],[x(t),h-30]],"#d2dadc",1,[3,3]);
    for(const [s,color] of [[d,teal],[scenario.chaser,violet]]) if(s) {
      ctx.fillStyle=color; ctx.beginPath(); ctx.arc(x(t),y(sample("alt",s)),4,0,Math.PI*2); ctx.fill();
    }
    label(ctx,scenario.chaser?"Prey / chaser / target":"Altitude / target",w-12,16,"#a4b4bc",10,"right");
  }
  $("views").onclick=e=>{
    if(!e.target.dataset.view) return;
    view=e.target.dataset.view;
    [...$("views").children].forEach(b=>b.setAttribute("aria-pressed",String(b===e.target)));
    $("orbit-control").hidden=view!=="orbit";
    mapCache=null; drawMap();
  };
  $("orbit").oninput=()=>{mapCache=null; drawMap();};
  $("map").onclick=e=>{
    if(view==="profile") seek(mix(d.time[0],duration,clamp((e.offsetX-46)/($("map").clientWidth-70),0,1)));
  };

  function svgElement(tag, attrs, parent, text) {
    const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [key,value] of Object.entries(attrs)) node.setAttribute(key,String(value));
    if(text!==undefined) node.textContent=text;
    parent.append(node);
    return node;
  }
  function makeLegend(container, traces) {
    for(const tr of traces) {
      const key=document.createElement("span");
      key.style.setProperty("--key",tr.color);
      if(tr.dashed) key.classList.add("dash");
      key.textContent=tr.name;
      container.append(key);
    }
  }
  const shortTick=n=>Math.abs(n)>=1000 ? (n/1000).toFixed(1)+"k" : Number(n.toFixed(2)).toString();
  function makePlot(container,times,traces,{train=false,dual=false}={}) {
    container.replaceChildren();
    const start=times[0], end=times.at(-1);
    const w=Math.max(220,container.clientWidth), h=train?150:126;
    const left=39, right=w-(dual?34:12), top=12, bottom=h-24;
    const x=s=>left+(s-start)/(end-start || 1)*(right-left);
    const axisTrace=dual ? [[traces[0]],[traces[1]]] : [traces];
    const axes=axisTrace.map(group=>{
      const vals=group.flatMap(tr=>tr.values);
      const lo=Math.min(...vals),hi=Math.max(...vals),pad=Math.max(.02,(hi-lo)*.06);
      const min=lo-pad,max=hi+pad;
      return {min,max,y:v=>bottom-(v-min)/(max-min)*(bottom-top)};
    });
    const svg=svgElement("svg",{viewBox:"0 0 "+w+" "+h,class:"chart"+(train?"":" seek"),
      role:"img","aria-label":traces.map(tr=>tr.name).join(" and ")+(train?" by episode":" over simulation time")},container);
    if(train) svg.style.height=h+"px";
    for(let k=0;k<=2;k++) {
      const f=k/2,y=mix(bottom,top,f);
      svgElement("line",{x1:left,y1:y,x2:right,y2:y,stroke:"#29353e","stroke-dasharray":"3 4"},svg);
      axes.forEach((axis,j)=>{
        const a=svgElement("text",{x:j?right+4:left-5,y:y+3,"text-anchor":j?"start":"end"},svg,shortTick(mix(axis.min,axis.max,f)));
        if(dual) a.style.fill=traces[j].color;
      });
    }
    for(let j=0;j<=4;j++) {
      const f=j/4, tick=mix(start,end,f), xx=x(tick);
      svgElement("line",{x1:xx,y1:top,x2:xx,y2:bottom,stroke:"#233039","stroke-dasharray":"2 5"},svg);
      svgElement("text",{x:xx,y:h-6,"text-anchor":j===4?"end":j===0?"start":"middle"},svg,
        train?Math.round(tick):(j===0?Number(tick.toFixed(1)):Math.round(tick))+" s");
    }
    traces.forEach((tr,j)=>{
      const axis=axes[dual?j:0];
      const commands=[];
      tr.values.forEach((value,i)=>{
        const xx=x(times[i]).toFixed(2),yy=axis.y(value).toFixed(2);
        if(i===0 || (tr.circular && Math.abs(value-tr.values[i-1])>180)) commands.push("M"+xx+" "+yy);
        else if(tr.step) commands.push("H"+xx+"V"+yy);
        else commands.push("L"+xx+" "+yy);
      });
      svgElement("path",{d:commands.join(""),stroke:tr.color,"stroke-width":tr.weight || 1.4,
        fill:"none","stroke-opacity":tr.opacity || 1,"stroke-dasharray":tr.dashed?"5 4":"none"},svg);
    });
    if(train) return;
    const cursor=svgElement("line",{x1:left,x2:left,y1:top,y2:bottom,stroke:"#dee8e8","stroke-opacity":.78},svg);
    const dot=svgElement("circle",{r:3.3,fill:traces[0].color,stroke:"#111820","stroke-width":1},svg);
    function seekPointer(e) {
      const box=svg.getBoundingClientRect(),xx=(e.clientX-box.left)/box.width*w;
      seek(mix(start,end,clamp((xx-left)/(right-left),0,1)));
    }
    svg.onpointerdown=e=>{svg.setPointerCapture(e.pointerId);seekPointer(e);};
    svg.onpointermove=e=>{if(svg.hasPointerCapture(e.pointerId)) seekPointer(e);};
    svg.style.touchAction="pan-y";
    return (time,value)=>{
      const xx=x(time);
      cursor.setAttribute("x1",xx);cursor.setAttribute("x2",xx);
      dot.setAttribute("cx",xx);dot.setAttribute("cy",axes[0].y(value));
    };
  }
  function series(key,name,color,extra={}) {
    return {key,name,color,values:d[key],...extra};
  }
  function setupCharts() {
    const host=$("plots"); host.replaceChildren(); charts=[];
    function add(title,traces,display,options={}) {
      const card=document.createElement("article");card.className="panel chart-card";
      const head=document.createElement("div"); head.className="chart-top";
      const heading=document.createElement("h3");heading.textContent=title;
      const readout=document.createElement("output");
      head.append(heading,readout);
      if(options.controls) {
        const channels=document.createElement("select");channels.setAttribute("aria-label","Control channel");
        for(const name of ["aileron","elevator","rudder","throttle"]) {
          const opt=document.createElement("option");
          opt.value=name; opt.textContent=name[0].toUpperCase()+name.slice(1);
          channels.append(opt);
        }
        channels.value=control;
        channels.onchange=()=>{
          control=channels.value; setupCharts(); render();
          host.querySelector("select").focus({preventScroll:true});
        };
        head.append(channels);
      }
      const legend=document.createElement("div");legend.className="legend";makeLegend(legend,traces);
      const plot=document.createElement("div");
      card.append(head,legend,plot);host.append(card);
      const cursor=makePlot(plot,d.time,traces,options);
      charts.push(()=>{
        cursor(t,sample(traces[0].key));
        readout.textContent=display();
      });
    }
    const altitude=[series("alt","True altitude",teal),series("altRef","Target",amber,{step:true,dashed:true})];
    const heading=[series("hdg","True heading",teal,{circular:true}),series("hdgRef","Target",amber,{step:selected===2,circular:true,dashed:true})];
    if(selected===2) {
      altitude.push(series("altSensor","Sensor",violet,{weight:.8,opacity:.65}));
      heading.push(series("hdgSensor","Sensor",violet,{values:d.hdgSensor.map(wrap),weight:.8,opacity:.65,circular:true}));
    }
    add("Altitude",altitude,()=>numeral(sample("alt"))+" m");
    add("Heading",heading,()=>hdg(sample("hdg"))+"°");
    add("Mach & pilot load",[
      series("mach","Mach · left",teal),series("load","Load (g) · right",violet)
    ],()=>sample("mach").toFixed(3)+" M / "+signed(sample("load"))+" g",{dual:true});
    add("Control response",[
      series(control+"Cmd","Pilot command",amber,{dashed:true,step:true}),series(control,"FCS position",blue)
    ],()=>sample(control).toFixed(2)+" norm",{controls:true});
  }
  function drawTraining() {
    if(!$("training").open) return;
    const returns=archive.returns, episodes=returns.map((_,i)=>i+1);
    let sum=0;
    const mean=returns.map((v,i)=>{
      sum+=v;
      if(i>=50) sum-=returns[i-50];
      return sum/Math.min(50,i+1);
    });
    makePlot($("return-plot"),episodes,[
      {name:"Episode return",values:returns,color:"#6588b0",weight:.8,opacity:.8},
      {name:"50-episode trailing mean",values:mean,color:amber,weight:1.8}
    ],{train:true});
  }
  $("episodes").textContent=numeral(archive.returns.length)+" episodes";
  $("training").ontoggle=drawTraining;
  function setMetric(key,value) { $("v-"+key).textContent=value; }
  function render() {
    locate();drawHUD();drawMap();
    $("clock").innerHTML=stamp(t)+' <small>/ '+stamp(duration)+'</small>';
    $("timeline").value=t;
    $("timeline").setAttribute("aria-valuetext",stamp(t)+" of "+stamp(duration));
    $("plot-clock").textContent="T + "+t.toFixed(1)+" s";
    setMetric("mach",sample("mach").toFixed(3));
    setMetric("load",signed(sample("load"))+" g");
    setMetric("alpha",signed(sample("alpha"))+"°");
    setMetric("beta",signed(sample("beta"))+"°");
    const afterburner=sample("throttle")>1;
    setMetric("ab",afterburner?"ON":"OFF");
    $("v-ab").parentNode.classList.toggle("on",afterburner);
    setMetric("lef",sample("lef").toFixed(2));
    const caption=selected===3 ? "Prey P / Chaser C" : selected===1 ? "Active waypoint" : "Position";
    const reading=selected===3 ? "Slant range "+(sample("range")/1000).toFixed(2)+" km" :
      selected===1 ? pad(sample("wp"))+" / 10" :
      sample("lat").toFixed(3)+"° N · "+sample("lon").toFixed(3)+"° E";
    $("track-readout").innerHTML='<span class="small-label">'+caption+'</span>'+reading;
    charts.forEach(update=>update());
    if(selected===2) {
      const altNoise=d.altSensor[index]-d.alt[index];
      const hdgNoise=delta(d.hdg[index],d.hdgSensor[index]);
      $("sensor-error").textContent="Δh "+signed(altNoise,2)+" m  ·  Δψ "+signed(hdgNoise,2)+"°";
    }
  }
  function updateLab() {
    const speed=Number($("velocity").value),gamma=Number($("gamma").value);
    const turn=speed/9.80665, horizon=archive.scenarios[0].dt/(1-gamma);
    $("velocity-val").textContent=speed+" m/s";
    $("turn-time").textContent=turn.toFixed(1)+" s";
    $("horizon-time").textContent=horizon.toFixed(1)+" s";
    $("turn-bar").style.setProperty("--fill",turn/55*100+"%");
    $("horizon-bar").style.setProperty("--fill",horizon/55*100+"%");
    const retained=(100*Math.pow(gamma,turn/archive.scenarios[0].dt)).toFixed(0);
    $("interpretation").textContent=(horizon<turn ?
      "The horizon is shorter than the turn payback. Discounting can favor holding a small heading error over banking to correct it." :
      "The horizon extends beyond the turn payback. Delayed heading improvements carry more weight, which can help close the dead-zone.")+
      " A reward at payback retains "+retained+"% of its value.";
  }
  $("velocity").oninput=updateLab;
  $("gamma").onchange=updateLab;
  const navLinks=[...document.querySelectorAll("nav a")];
  function markSection() {
    const active=["lab","telemetry"].find(id=>$(id).getBoundingClientRect().top<innerHeight*.45) || "replay";
    navLinks.forEach(a=>{
      if(a.hash==="#"+active) a.setAttribute("aria-current","location");
      else a.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll",markSection,{passive:true});
  let resizeFrame;
  new ResizeObserver(()=>{
    cancelAnimationFrame(resizeFrame);
    resizeFrame=requestAnimationFrame(()=>{mapCache=null;setupCharts();render();drawTraining();markSection();});
  }).observe($("hud"));
  selectScenario(1);
  updateLab();
  markSection();
})();
