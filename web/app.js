"use strict";
const $ = (id) => document.getElementById(id);
const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const num = (x, n = 2) => (Number.isFinite(x) ? x.toFixed(n) : "—");
const stateNames = {
  offline: "已停止",
  starting: "启动中",
  ready: "已就绪",
  exited: "已退出",
  stopping: "停止中",
  unavailable: "连接中断",
};
const modeNames = {
  idle: "待命",
  manual: "手动",
  replay: "离线回放",
  homing: "平滑回零",
  udp_live: "UDP 反馈",
};
let snapshot = {},
  detail = {},
  activeTab = "arm",
  lastLog = 0,
  bootAt = 0;
let connected = false,
  draft = null,
  standDraft = null,
  holdUntil = 0,
  inflight = false,
  timer = 0;
const pending = new Map();
const side = () => ($("armSelect").value === "left" ? "left" : "right");
const mirror = () => $("armSelect").value === "mirror";
const active = () => connected && snapshot.state === "ready";
const all = (sel) => [...document.querySelectorAll(sel)];
async function post(path, body) {
  try {
    const r = await fetch("/api/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok)
      throw Error(
        typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail),
      );
    $("notice").textContent = "";
    return data;
  } catch (err) {
    $("notice").textContent = err.message;
    return null;
  }
}
function control(path, body) {
  return post("control/" + path, body);
}
// One in-flight slider request; send the newest complete joint/stand set on release.
async function drain() {
  timer = 0;
  if (inflight || !pending.size) return;
  const [key, job] = pending.entries().next().value;
  pending.delete(key);
  inflight = true;
  try {
    await job();
  } finally {
    inflight = false;
    holdUntil = performance.now() + 250;
    if (pending.size && !timer) timer = setTimeout(drain, 65);
  }
}
function schedule(key, job) {
  pending.set(key, job);
  holdUntil = performance.now() + 350;
  if (!timer && !inflight) timer = setTimeout(drain, 60);
}
function armCommand() {
  const body = {
    arm: side(),
    mirror_other: mirror(),
    joints_rad: draft.slice(0, 6),
    gripper_m: draft[6],
  };
  schedule("joints", () => control("joints", body));
}
function commandGrip(mm, slider = false) {
  const body = { arm: mirror() ? "both" : side(), opening_m: mm / 1000 };
  if (draft) draft[6] = body.opening_m;
  $("width").value = num(mm, 0) + " mm";
  $("opening").value = mm;
  if (slider) schedule("gripper", () => control("gripper", body));
  else control("gripper", body);
}
for (const b of all("[data-tab]"))
  b.onclick = () => {
    activeTab = b.dataset.tab;
    for (const tab of all("[data-tab]"))
      tab.setAttribute("aria-selected", tab === b);
    for (const pane of all(".content")) pane.hidden = pane.id !== activeTab;
  };
for (const b of all("#presets button"))
  b.onclick = () => post("camera/overview_preset", { preset: b.dataset.v });
for (const b of all("#colors button"))
  b.onclick = () => post("camera/stream_mode", { mode: b.dataset.v });
const axes = ["X", "Y", "Z", "Roll", "Pitch", "Yaw"];
function jog(i, sign) {
  if (!active()) return;
  const step = Number($("step").value),
    xyz = [0, 0, 0],
    rot = [0, 0, 0];
  if (i < 3) xyz[i] = (sign * step) / 1000;
  else rot[i - 3] = sign * rad({ 5: 2, 20: 5, 50: 10 }[step]);
  return control("cartesian_jog", {
    arm: side(),
    mirror_other: mirror(),
    frame: $("frame").value,
    delta_xyz_m: xyz,
    delta_rpy_rad: rot,
  });
}
for (const sign of [1, -1])
  axes.forEach((axis, i) => {
    const b = document.createElement("button");
    b.textContent = axis + (sign > 0 ? "+" : "−");
    b.dataset.control = "";
    b.onclick = () => jog(i, sign);
    $("jog").append(b);
  });
const poseFields = axes.map((axis, i) => {
  const l = document.createElement("label"),
    input = document.createElement("input");
  l.textContent = axis + (i < 3 ? " (m)" : " (°)");
  input.type = "number";
  input.step = i < 3 ? ".005" : "1";
  l.append(input);
  $("poseInputs").append(l);
  return input;
});
function fillPose() {
  if (document.querySelector("details").open && detail.arms) {
    const a = detail.arms[side()],
      values =
        $("frame").value === "world"
          ? [...a.tcp_xyz_m, ...a.tcp_rpy_deg]
          : axes.map(() => 0);
    poseFields.forEach((f, i) => (f.value = num(values[i], 3)));
  }
}
document.querySelector("details").ontoggle = fillPose;
$("frame").onchange = fillPose;
$("move").onclick = () => {
  if (
    poseFields.some((f) => f.value === "" || !Number.isFinite(f.valueAsNumber))
  ) {
    $("notice").textContent = "请输入完整 TCP 位姿";
    return;
  }
  const v = poseFields.map((f) => f.valueAsNumber);
  control("move_tcp", {
    arm: side(),
    mirror_other: mirror(),
    frame: $("frame").value,
    xyz_m: v.slice(0, 3),
    rpy_rad: v.slice(3).map(rad),
  });
};
let lastKey = 0;
document.addEventListener("keydown", (e) => {
  if (
    !active() ||
    activeTab !== "arm" ||
    !$("keys").checked ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    e.target.matches("input,select,textarea,[contenteditable=true]")
  )
    return;
  const key = e.key.toLowerCase(),
    keys = {
      w: [0, 1],
      s: [0, -1],
      a: [1, 1],
      d: [1, -1],
      q: [2, 1],
      e: [2, -1],
    };
  if (!(key in keys) && key !== " ") return;
  e.preventDefault();
  if (performance.now() - lastKey < 140 || (key === " " && e.repeat)) return;
  lastKey = performance.now();
  if (key === " ") commandGrip(detail.arms[side()].actual[6] > 0.035 ? 0 : 70);
  else jog(...keys[key]);
});
$("keys").onchange = () => $("keys").blur();
const sliders = axes.map((_, i) => {
  const label = document.createElement("label"),
    input = document.createElement("input"),
    output = document.createElement("output");
  label.className = "sl";
  label.append("J" + (i + 1));
  input.type = "range";
  input.step = ".1";
  input.dataset.control = "";
  input.oninput = () => {
    if (draft) {
      draft[i] = rad(input.valueAsNumber);
      armCommand();
    }
  };
  label.append(input, output);
  $("sliders").append(label);
  return [input, output];
});
$("armSelect").onchange = () => {
  pending.clear();
  holdUntil = 0;
  draft = null;
  update(snapshot);
};
$("opening").oninput = () => commandGrip($("opening").valueAsNumber, true);
$("openGrip").onclick = () => commandGrip(70);
$("closeGrip").onclick = () => commandGrip(0);
$("ready").onclick = () =>
  control("pose_preset", { arm: "both", preset: "ready_work" });
$("home").onclick = () =>
  control("pose_preset", { arm: "both", preset: "home" });
$("reset").onclick = () => post("action/reset_props");
for (const id of ["lift", "pitch"])
  $(id).oninput = () => {
    const data = {
      lift_m: $("lift").valueAsNumber,
      pitch_rad: rad($("pitch").valueAsNumber),
    };
    standDraft = data;
    schedule("stand", () => control("camera_stand", data));
  };
async function files(prefer) {
  try {
    const r = await fetch("/api/replays");
    if (!r.ok) throw Error("读取轨迹失败");
    const rows = await r.json(),
      old = prefer || $("files").value;
    $("files").replaceChildren(
      ...rows.map(
        (s) =>
          new Option(
            (s.manual ? "手操 · " : "") + s.name.split("/").pop(),
            s.name,
          ),
      ),
    );
    if (rows.some((s) => s.name === old)) $("files").value = old;
    $("files").onchange();
  } catch (err) {
    $("notice").textContent = err.message;
  }
}
$("files").onchange = () => {
  const paired = $("files").value.startsWith("manual_recordings/");
  $("mapping").querySelector('[value="recorded"]').disabled = !paired;
  $("mapping").value = paired ? "recorded" : "right_only";
};
$("rec").onclick = () => post("record/start");
$("save").onclick = async () => {
  const r = await post("record/stop");
  if (r?.path) {
    $("saved").textContent = r.frames + " 帧 · " + r.path;
    await files("manual_recordings/" + r.path.split(/[\\/]/).pop());
  }
};
$("play").onclick = () =>
  post("replay/start", {
    file: $("files").value,
    mode: $("mapping").value,
    speed: $("speed").valueAsNumber,
    loop: $("loop").checked,
  });
$("pause").onclick = () =>
  post("replay/pause", { paused: snapshot.replay.state !== "paused" });
$("end").onclick = () => post("replay/stop");
$("speed").oninput = () => ($("speedVal").value = $("speed").value + "×");
async function launch(gui, restart = false) {
  bootAt = Date.now();
  $("display").value = gui ? "gui" : "headless";
  await post("sim/" + (restart ? "restart" : "start"), {
    headless: !gui,
    accept_replay: $("accept").checked,
  });
}
$("quick").onclick = () => launch(false);
$("quickGui").onclick = () => launch(true);
$("start").onclick = () => launch($("display").value === "gui");
$("restart").onclick = () => launch($("display").value === "gui", true);
$("stop").onclick = () => post("sim/stop");
const cells = Array.from({ length: 7 }, (_, i) => {
  const row = $("telemetry").insertRow();
  row.insertCell().textContent = i < 6 ? "J" + (i + 1) + " rad" : "夹爪 m";
  return Array.from({ length: 6 }, () => row.insertCell());
});
function update(data) {
  snapshot = data;
  detail = data.simulation || {};
  const s = detail,
    p = data.replay || {},
    ready = active(),
    ar = s.arms?.[side()];
  const starting = data.state === "starting",
    idle = ["offline", "exited"].includes(data.state);
  $("state").textContent = connected
    ? stateNames[data.state] || "连接中"
    : "网关断开";
  $("lamp").classList.toggle("on", ready);
  $("authority").textContent = modeNames[s.control_mode] || "离线";
  $("hz").textContent = s.physics_hz ?? "—";
  $("overlay").hidden = ready;
  $("welcome").textContent = starting ? "正在启动仿真" : "进入仿真工位";
  if (starting && !bootAt) bootAt = Date.now();
  const log = data.logs?.at(-1)?.text || "";
  $("boot").textContent = starting
    ? "已等待 " +
      Math.floor((Date.now() - bootAt) / 1000) +
      " 秒 · " +
      (log.slice(-92) || "正在加载工位")
    : data.state === "exited"
      ? "进程已退出，请查看系统日志。"
      : "选择显示模式以启动本机 Isaac Sim。";
  for (const b of all(
    "[data-control],#presets button,#colors button,#opening,#lift,#pitch",
  ))
    b.disabled = !ready;
  for (const b of all("#presets button,#colors button"))
    b.classList.toggle(
      "on",
      b.dataset.v === s.preset || b.dataset.v === s.mode,
    );
  $("start").disabled =
    $("quick").disabled =
    $("quickGui").disabled =
      !idle || !connected;
  $("stop").disabled = idle;
  $("restart").disabled = !connected || starting;
  if (ar) {
    const free = !pending.size && !inflight && performance.now() > holdUntil;
    if (free || !draft) {
      draft = ar.goal.slice();
      standDraft = s.camera_stand;
    }
    sliders.forEach(([input, o], i) => {
      input.min = Math.ceil(deg(ar.limits_rad[0][i]) * 10) / 10;
      input.max = Math.floor(deg(ar.limits_rad[1][i]) * 10) / 10;
      if (free) input.value = deg(draft[i]);
      o.value =
        num(deg(ar.actual[i]), 1) +
        "° / " +
        num(ar.actual[i]) +
        " rad → " +
        num(deg(draft[i]), 1) +
        "°";
    });
    if (free) {
      $("opening").value = Math.round(draft[6] * 1000);
      $("lift").value = standDraft.target_lift_m ?? standDraft.lift_m;
      $("pitch").value = deg(
        standDraft.target_pitch_rad ?? standDraft.pitch_rad,
      );
    }
    $("width").value = num(ar.actual[6] * 1000, 1) + " mm";
    $("liftVal").value = num(s.camera_stand.lift_m, 3) + " m";
    $("pitchVal").value = num(deg(s.camera_stand.pitch_rad), 1) + "°";
    $("tcp").textContent =
      "TCP  " +
      ar.tcp_xyz_m.map((v, i) => axes[i] + " " + num(v, 3)).join("   ") +
      " m\n     " +
      ar.tcp_rpy_deg
        .map((v, i) => axes[i + 3] + " " + num(v, 1) + "°")
        .join("   ");
  } else {
    draft = null;
    $("tcp").textContent = "TCP　—";
  }
  cells.forEach((row, i) =>
    ["left", "right"].forEach((side, k) =>
      ["actual", "target", "error"].forEach(
        (key, j) =>
          (row[k * 3 + j].textContent = num(s.arms?.[side]?.[key][i], 4)),
      ),
    ),
  );
  $("udp").textContent =
    "UDP 8301 / 8302　" +
    (s.udp_hz?.left ?? 0) +
    " / " +
    (s.udp_hz?.right ?? 0) +
    " Hz";
  $("rec").disabled = !ready || s.recording?.active;
  $("save").disabled = !s.recording?.active;
  $("frames").value = (s.recording?.frames || 0) + " 帧";
  $("play").disabled =
    !ready || !data.options?.accept_replay || !$("files").value;
  $("pause").disabled = $("end").disabled = !["playing", "paused"].includes(
    p.state,
  );
  $("pause").textContent = p.state === "paused" ? "继续" : "暂停";
  $("progress").value = p.progress || 0;
  $("elapsed").value =
    num(p.elapsed_s || 0, 1) + " / " + num(p.duration_s || 0, 1) + " s";
  if (data.logs?.length && data.logs.at(-1).id !== lastLog) {
    const l = $("log"),
      follow = l.scrollHeight - l.scrollTop - l.clientHeight < 12;
    l.textContent = data.logs.map((x) => x.text).join("\n");
    if (follow) l.scrollTop = l.scrollHeight;
    lastLog = data.logs.at(-1).id;
  }
}
for (const img of all("img"))
  img.onerror = () =>
    setTimeout(() => (img.src = img.getAttribute("src")), 1200);
function connect() {
  const ws = new WebSocket("ws://" + location.host + "/ws/telemetry");
  ws.onmessage = (e) => {
    connected = true;
    update(JSON.parse(e.data));
  };
  ws.onclose = () => {
    connected = false;
    update(snapshot);
    setTimeout(connect, 1000);
  };
}
files();
connect();
