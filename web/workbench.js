"use strict";
let gesture = "hover";
let episodeId,
  onlinePid,
  points = [],
  activeCamera,
  driving = false,
  busyJog = false,
  driveArm,
  velocityRequest = Promise.resolve(),
  gameGrip = false;
const pressed = new Set();
async function refreshEpisodes() {
  const r = await fetch("/api/datasets");
  if (!r.ok) return;
  const data = await r.json();
  $("total").textContent = data.total;
  $("cards").replaceChildren();
  if (!data.total) $("cards").textContent = "尚无成功 Episode";
  for (const row of data.episodes) {
    const card = document.createElement("article"),
      img = new Image(),
      label = document.createElement("p"),
      remove = document.createElement("button");
    const url = "/api/datasets/" + encodeURIComponent(row.id);
    img.loading = "lazy";
    img.src = url + "/thumb";
    img.alt = "开始与完成帧";
    const ratio = row.final_metrics.area_ratio;
    label.textContent =
      row.id +
      " · " +
      row.frames +
      " 帧 · " +
      num(row.duration_s, 1) +
      " s" +
      (ratio != null ? " · 面积比 " + num(ratio) : "") +
      " · " +
      new Date(row.created_s * 1000).toLocaleString();
    remove.textContent = "删除";
    remove.onclick = async () => {
      if (confirm("删除 " + row.id + " 的数据和缩略图？")) {
        const result = await fetch(url, { method: "DELETE" });
        if (result.ok) await refreshEpisodes();
        else $("notice").textContent = "删除失败";
      }
    };
    card.append(img, label, remove);
    $("cards").append(card);
  }
}
refreshEpisodes().catch(console.error);
document
  .querySelector('[data-tab="dataset"]')
  .addEventListener("click", () => refreshEpisodes().catch(console.error));
window.updateWorkbench = (data) => {
  const s = data.simulation || {};
  if (s.ready && onlinePid !== s.pid) {
    onlinePid = s.pid;
    for (const img of all('.visual img[src^="/stream/"]')) {
      const url = new URL(img.src);
      url.searchParams.set("session", String(s.pid));
      img.src = url.href;
    }
    $("task").value = s.task_preset;
    $("lighting").value = s.visual_preset;
    $("garment").value = s.cloth_asset;
  }
  if (s.ready) $("collect").checked = s.auto_collect;
  $("garment").disabled = $("task").value !== "cloth_folding";
  $("taskProgress").value = s.task_progress || 0;
  $("taskResult").textContent =
    s.motion_error ||
    s.dataset_error ||
    (s.task_success ? "已达标 · " : "") +
      (s.cloth
        ? "面积比 " + num(s.cloth.area_ratio)
        : s.result || (s.ready ? "待抓放" : "待命")) +
      (s.phase ? " · " + s.phase : "");
  if (s.last_episode && s.last_episode !== episodeId) {
    episodeId = s.last_episode;
    const toast = document.createElement("output");
    toast.className = "toast";
    toast.textContent = "成功采集 · " + episodeId;
    document.body.append(toast);
    setTimeout(() => toast.remove(), 4500);
    refreshEpisodes();
  }
  for (const b of all("[data-macro]"))
    b.disabled =
      !s.ready || b.dataset.macro.startsWith("auto_fold") !== !!s.cloth;
};
for (const id of ["task", "garment"])
  $(id).onchange = () => {
    $("garment").disabled = $("task").value !== "cloth_folding";
    if (active()) launch(!snapshot.options.headless, true);
  };
$("lighting").onchange = () =>
  active() && post("scene/visual_preset", { preset: $("lighting").value });
$("collect").onchange = () =>
  active() &&
  post("datasets/toggle_auto_collect", { enabled: $("collect").checked });
for (const b of all("[data-macro]"))
  b.onclick = () => control("macro", { name: b.dataset.macro });
$("cancelMotion").onclick = () => control("stop_macro", {});
function paint(canvas, pts, label = "") {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, 640, 480);
  ctx.strokeStyle = "#5df8bb";
  ctx.fillStyle = "#5df8bb";
  ctx.lineWidth = 2;
  for (const [u, v] of pts) {
    ctx.beginPath();
    ctx.moveTo(u - 9, v);
    ctx.lineTo(u + 9, v);
    ctx.moveTo(u, v - 9);
    ctx.lineTo(u, v + 9);
    ctx.stroke();
  }
  const dual = gesture === "dual",
    n = dual ? 2 : 1;
  for (let i = 0; i < n && pts[i + n]; i++) {
    const [a, b] = pts[i],
      [x, y] = pts[i + n],
      t = Math.atan2(y - b, x - a);
    ctx.beginPath();
    ctx.moveTo(a, b);
    ctx.lineTo(x, y);
    ctx.lineTo(x - 11 * Math.cos(t - 0.4), y - 11 * Math.sin(t - 0.4));
    ctx.moveTo(x, y);
    ctx.lineTo(x - 11 * Math.cos(t + 0.4), y - 11 * Math.sin(t + 0.4));
    ctx.stroke();
  }
  if (label && pts.length) {
    const [u, v] = pts.at(-1),
      x = Math.min(u + 8, 430),
      y = Math.max(26, v - 12);
    ctx.fillStyle = "#101923";
    ctx.fillRect(x - 3, y - 17, 205, 23);
    ctx.fillStyle = "#fff";
    ctx.font = "15px monospace";
    ctx.fillText(label, x, y);
  }
}
function clearPoints() {
  points = [];
  activeCamera = null;
  for (const canvas of all(".sight")) paint(canvas, []);
}
for (const button of all("[data-click]"))
  button.onclick = () => {
    gesture = button.dataset.click;
    for (const b of all("[data-click]"))
      b.setAttribute("aria-pressed", String(b === button));
    clearPoints();
    $("gestureHint").textContent =
      gesture === "dual"
        ? "依次点击左起点、右起点、左终点、右终点"
        : gesture === "fold"
          ? "从衣角拖到落点"
          : "";
  };
for (const canvas of all(".sight")) {
  const cam = canvas.dataset.camera,
    host = canvas.parentElement;
  new ResizeObserver(() => {
    const w = Math.min(host.clientWidth, (host.clientHeight * 4) / 3);
    canvas.style.width = w + "px";
    canvas.style.height = w * 0.75 + "px";
  }).observe(host);
  function uv(e) {
    const r = canvas.getBoundingClientRect();
    return [
      Math.max(
        0,
        Math.min(639, Math.floor(((e.clientX - r.left) * 640) / r.width)),
      ),
      Math.max(
        0,
        Math.min(479, Math.floor(((e.clientY - r.top) * 480) / r.height)),
      ),
    ];
  }
  let drag;
  canvas.onpointerdown = (e) => {
    if (!active()) return;
    if (activeCamera !== cam) clearPoints();
    activeCamera = cam;
    if (gesture === "fold") {
      drag = uv(e);
      canvas.setPointerCapture(e.pointerId);
      paint(canvas, [drag]);
    }
  };
  canvas.onpointermove = (e) => {
    if (drag) paint(canvas, [drag, uv(e)]);
  };
  canvas.onpointercancel = () => {
    drag = null;
    clearPoints();
  };
  canvas.onpointerup = async (e) => {
    if (!active()) return;
    const p = uv(e),
      mode = gesture;
    if (mode === "dual" || mode === "fold") {
      if (mode === "dual") points.push(p);
      else if (drag) points = [drag, p];
      else return;
      drag = null;
      paint(canvas, points);
      const n = mode === "dual" ? 2 : 1;
      if (points.length !== n * 2) return;
      const strokes = points.slice(0, n).map((v, i) => ({
        arm: n === 1 ? "auto" : i === 0 ? "left" : "right",
        camera: cam,
        start_uv: v,
        end_uv: points[i + n],
      }));
      const used = points;
      points = [];
      const res = await control("fold_stroke", strokes);
      if (res)
        paint(
          canvas,
          used,
          res.strokes
            .at(-1)[2]
            .map((v) => v.toFixed(3))
            .join(" ") + " m",
        );
    } else {
      paint(canvas, [p]);
      const res = await control("pixel_target", {
        arm: "auto",
        camera: cam,
        u: p[0],
        v: p[1],
        action: mode,
      });
      if (res)
        paint(canvas, [p], res.xyz_m.map((v) => v.toFixed(3)).join(" ") + " m");
    }
  };
}
function enabledDrive() {
  return (
    active() && activeTab === "arm" && $("keys").checked && document.hasFocus()
  );
}
function gripToggle() {
  if (detail.arms) commandGrip(detail.arms[side()].actual[6] > 0.035 ? 0 : 70);
}
const stepBindings = {
  w: [0, 1], s: [0, -1], a: [1, 1], d: [1, -1],
  q: [2, 1], e: [2, -1], j: [5, 1], l: [5, -1],
};
function stopDriving() {
  pressed.clear();
  if (driving) {
    const arm = driveArm;
    driving = false;
    velocityRequest = velocityRequest.then(() =>
      control("velocity_jog", { arm, xyz_m_s: [0, 0, 0], yaw_rad_s: 0 }),
    );
  }
  return velocityRequest;
}
let lastStepAt = -Infinity;
document.addEventListener("keydown", async (e) => {
  if (
    !enabledDrive() ||
    (e.target.matches("input,select,textarea") || e.target.isContentEditable) ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey
  )
    return;
  const k = e.key.toLowerCase();
  if (!Object.hasOwn(stepBindings, k) && k !== " ") return;
  e.preventDefault();
  if (k === " ") {
    if (!e.repeat) gripToggle();
  } else if ($("keyMode").value === "step") {
    const now = performance.now();
    if (e.repeat && now - lastStepAt < 140) return;
    lastStepAt = now;
    await stopDriving();
    if (enabledDrive() && $("keyMode").value === "step") jog(...stepBindings[k]);
  } else pressed.add(k);
});
document.addEventListener("keyup", (e) => pressed.delete(e.key.toLowerCase()));
window.addEventListener("blur", stopDriving);
for (const input of [$("keys"), $("keyMode")])
  input.onchange = () => {
    stopDriving();
    input.blur();
  };
setInterval(async () => {
  const pad = Array.from(navigator.getGamepads?.() || []).find(Boolean);
  $("pad").textContent = pad ? pad.id : "手柄未连接";
  const axis = (i) => (Math.abs(pad?.axes[i] || 0) > 0.14 ? pad.axes[i] : 0);
  const delta = (a, b) => Number(pressed.has(a)) - Number(pressed.has(b));
  const continuous = enabledDrive() && $("keyMode").value === "continuous";
  const vals = continuous
    ? [
        delta("w", "s") - axis(1),
        delta("a", "d") - axis(0),
        delta("q", "e") - axis(3),
        delta("j", "l") - axis(2),
      ]
    : [0, 0, 0, 0];
  const button = continuous && !!pad?.buttons[0]?.pressed;
  if (button && !gameGrip) gripToggle();
  gameGrip = button;
  const moving = vals.some(Boolean);
  if ((moving || driving) && active() && !busyJog) {
    driving = moving;
    busyJog = true;
    try {
      if (moving) driveArm = side();
      const body = {
        arm: driveArm,
        xyz_m_s: vals
          .slice(0, 3)
          .map((v) => 0.11 * Math.max(-1, Math.min(1, v))),
        yaw_rad_s: 0.45 * Math.max(-1, Math.min(1, vals[3])),
      };
      velocityRequest = velocityRequest.then(() => control("velocity_jog", body));
      await velocityRequest;
    } finally {
      busyJog = false;
    }
  }
}, 80);
