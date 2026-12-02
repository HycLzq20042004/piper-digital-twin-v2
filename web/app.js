"use strict";
const $ = id => document.getElementById(id);
const cameras = {overview:"工位总览", head:"头部相机", left_wrist:"左腕相机", right_wrist:"右腕相机"};
for (const [key, label] of Object.entries(cameras)) {
  const figure = document.createElement("figure");
  const caption = document.createElement("figcaption");
  caption.textContent = label;
  const name = document.createElement("small");
  name.textContent = key;
  caption.append(name);
  const image = new Image();
  image.alt = label;
  image.src = "/stream/" + key;
  image.onerror = () => setTimeout(() => image.src = "/stream/" + key, 1200);
  figure.append(caption, image);
  $("views").append(figure);
}
const cells = [];
for (let i = 0; i < 7; i++) {
  const row = $("joints").insertRow();
  row.insertCell().textContent = i < 6 ? "J"+(i+1)+" (rad)" : "夹爪 (m)";
  cells.push(Array.from({length:6}, () => row.insertCell()));
}
async function send(path, body) {
  try {
    const response = await fetch("/api/"+path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    if (!response.ok) throw Error((await response.json()).detail);
    $("feedback").textContent = "";
  } catch (err) { $("feedback").textContent = err.message; }
}
const opts = () => ({headless:$("display").value === "headless", accept_replay:$("accept").checked});
for (const id of ["start","restart","stop"]) $(id).onclick = () => send("sim/"+id, id==="stop" ? undefined : opts());
$("speed").oninput = () => $("speedLabel").value = Number($("speed").value).toFixed(2)+"×";
$("play").onclick = () => send("replay/start",{file:$("file").value, mode:$("mapping").value,speed:Number($("speed").value),loop:$("loop").checked});
$("pause").onclick = () => send("replay/pause", {paused:$("pause").textContent==="暂停"});
$("end").onclick = () => send("replay/stop");
$("home").onclick = () => send("action/smooth_home");
$("reset").onclick = () => send("action/reset_props");
for (const btn of $("presets").children) btn.onclick = () => send("camera/overview_preset",{preset:btn.dataset.value});
for (const btn of $("modes").children) btn.onclick = () => send("camera/stream_mode",{mode:btn.dataset.value});
fetch("/api/replays").then(r => r.json()).then(rows => { for(const r of rows) $("file").add(new Option(r.name,r.name)); }).catch(e => $("feedback").textContent=e.message);
const labels = {ready:"就绪",starting:"启动中",offline:"已停止",stopping:"停止中",exited:"已退出",unavailable:"连接中断"};
let lastLog = 0;
function update(data) {
  const s=data.simulation, p=data.replay, ready=data.state==="ready";
  $("state").textContent=labels[data.state] || data.state;
  $("state").dataset.state=data.state;
  const listening = data.options.accept_replay ? "反馈 / 回放监听" : "真机监听";
  const activeMode = ["playing", "paused"].includes(p.state) ? "离线回放" : listening;
  $("mode").textContent=(data.options.headless?"Headless":"GUI")+" · "+activeMode;
  $("hz").textContent=s.physics_hz ?? "—";
  $("udp").textContent=(s.udp_hz?.left ?? "—")+" / "+(s.udp_hz?.right ?? "—");
  $("start").disabled=!["offline","exited"].includes(data.state);
  $("stop").disabled=!$("start").disabled;
  $("play").disabled=!ready || !data.options.accept_replay || !$("file").value;
  for (const id of ["home","reset"]) $(id).disabled=!ready;
  for (const [group,value] of [["presets",s.preset],["modes",s.mode]]) for(const btn of $(group).children) {
    btn.disabled=!ready; btn.classList.toggle("on",btn.dataset.value===value);
  }
  $("pause").disabled=$("end").disabled=!["playing","paused"].includes(p.state);
  $("pause").textContent=p.state==="paused"?"继续":"暂停";
  $("progress").value=p.progress;
  $("position").textContent=p.elapsed_s.toFixed(1)+" / "+(p.duration_s??0).toFixed(1)+" s";
  cells.forEach((row,i) => ["left","right"].forEach((side,k) => ["actual","target","error"].forEach((key,j) => {
    row[k*3+j].textContent=s.arms?.[side]?.[key][i]?.toFixed(4) ?? "—";
  })));
  if (data.logs.length && data.logs.at(-1).id!==lastLog) {
    const log=$("log"), follow=log.scrollHeight-log.scrollTop-log.clientHeight<10;
    log.textContent=data.logs.map(l=>l.text).join("\n");
    if(follow) log.scrollTop=log.scrollHeight;
    lastLog=data.logs.at(-1).id;
  }
  if(s.home==="returning") $("home").textContent="回零中…";
  else $("home").textContent=s.home==="timeout"?"回零超时 · 重试":"平滑回零";
}
function connect() {
  const socket=new WebSocket("ws://"+location.host+"/ws/telemetry");
  socket.onmessage=e=>update(JSON.parse(e.data));
  socket.onclose=()=>{ $("state").textContent="网关断开"; $("state").dataset.state="offline"; setTimeout(connect,1000); };
}
connect();
