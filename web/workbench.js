"use strict";
let gesture = "hover";
let episodeId,
  episodeSeen = false,
  optionsSynced = false,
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
// Keep the inspection readings beside the live view in a narrow browser pane.
const narrowConsole = matchMedia("(max-width: 700px)");
function positionFinishPanel() {
  if (narrowConsole.matches) document.querySelector(".visual").append($("finish"));
  else document.querySelector(".progress-card").after($("finish"));
}
positionFinishPanel();
narrowConsole.addEventListener("change", positionFinishPanel);

const toggleInteract = $("toggleInteract");
if (toggleInteract) {
  toggleInteract.onclick = () => {
    const open = $("interactBar").hidden;
    $("interactBar").hidden = !open;
    toggleInteract.setAttribute("aria-pressed", String(open));
    document.querySelector(".visual").classList.toggle("interactive", open);
    if (!open) clearPoints();
  };
}

const stageLabel = {
  gather: "揉团", unfold: "展开", verify_flat: "验收铺平", sleeves: "双臂收袖",
  hem: "双臂翻摆", smooth: "抚平", repair: "自动修正", inspect: "验收整叠",
};
const phaseLabel = {
  ready: "准备位", approach: "接近", lower: "下探", pinch: "夹持", pinch_soft: "柔夹",
  gather: "双臂揉团", settle: "等待落稳", verify_flat: "验收铺平",
  fling: "动态抖展", flatten: "压平局部褶皱", place: "精准摊角",
  shake: "提拉抖散", stretch: "拎肩展平", lay: "拖放铺平", unfurl: "理袖展平", align: "微调放正",
  sleeves: "同步内折", tuck: "理平袖口", hem: "同步翻折", smooth: "抚平衣身",
  cuff_draw: "补抓袖口", panel_draw: "落边前展平折层", guide_fold: "悬空展平",
  repair_hover: "定位边角", repair_press: "分段下压", repair_sweep: "短程理边",
  repair_lift: "抬起双腕", repair_check: "撤手复测",
  corners: "分区压角", check_edges: "复查边角", seat: "缓放定形", inspect: "静置检查", release: "松爪", retreat: "抬起", fold: "翻折",
};
const repairNames = {
  unroll: "摊开卷边", align: "对齐下摆", press: "短程压平", cuff: "收拢袖口", ridge: "横向抚平褶皱",
};
let renderedTrials = "";

function foldResult(row) {
  if (row.post_check === "pending") return "撤手复查中";
  if (row.post_check === "drift") return "复查未通过";
  if (row.post_check === "interrupted") return "复查中断";
  return row.passed ? (row.repair_count ? "修正通过" : "直接通过") : "未通过";
}

function showRepair(s, history) {
  const tension = $("tensionStatus");
  const feedback = s.fold_control;
  const sample = feedback?.samples?.at(-1);
  const cuffs = feedback?.cuffs;
  const current = cuffs?.before_hem || cuffs?.recovered || cuffs?.released;
  tension.hidden = (!sample && !current) || !!s.motion_error;
  if (!tension.hidden && !sample) {
    const [left, right] = current.reach_mm;
    const mode = cuffs.before_hem ? "翻摆前" : cuffs.recovered ? "补抓后" : "松袖后";
    const text = `${mode} · 袖口距中线 左 ${num(left, 1)} / 右 ${num(right, 1)} mm`;
    if (tension.textContent !== text) tension.textContent = text;
  } else if (!tension.hidden) {
    const labels = {
      pickup: "提摆", apex: "翻过中线", descent: "缓降", seat: "落边",
      unload: "卸力", unclamp: "同步松爪", free: "松手后", clear: "撤手后",
    };
    const [l, r] = sample.strain_pct;
    const recoil = Number.isFinite(feedback.recoil_mm) ? ` · 回弹 ${num(feedback.recoil_mm, 1)} mm` : "";
    const guide = s.shirt_stage === "hem" && Number.isFinite(feedback.arc_height_mm)
      ? ` · 弧高 ${num(feedback.arc_height_mm, 1)} mm` : "";
    const text = `${labels[sample.phase] || "翻折"} · 纵向应变 左 ${num(l, 1)}% / 右 ${num(r, 1)}%${guide}${recoil}`;
    if (tension.textContent !== text) tension.textContent = text;
  }
  const box = $("repairStatus");
  const repair = s.fold_repair;
  const strokes = repair?.passes || [];
  const latest = strokes.at(-1);
  const active = s.shirt_stage === "repair";
  box.hidden = !latest || !!s.motion_error;
  if (!box.hidden) {
    const side = latest.arm_index === 0 ? "左" : "右";
    const step = repairNames[latest.kind] || "压角";
    const verdict = s.macro ? "静置复检" : history.at(-1)?.post_check ? foldResult(history.at(-1)) :
      history.at(-1)?.passed ? "修正后通过" : "修正后未通过";
    const change = (label, key) =>
      `${label} ${num(repair.initial?.[key], 1)} → ${num(repair.final?.[key], 1)} mm`;
    const changes = [change("最高", "peak_mm")];
    if (strokes.some(row => row.kind === "align")) changes.push(change("下摆差", "skew_mm"));
    if (strokes.some(row => row.kind === "cuff")) changes.push(change("袖口偏移", "cuff_mm"));
    if (repair.final?.p95_mm > 12 || strokes.some(row => row.kind === "ridge")) changes.push(change("P95", "p95_mm"));
    const text = active
      ? `自动修正 ${strokes.length}/${repair.limit} · ${side}侧${step} · ${phaseLabel[s.phase] || "测量中"}`
      : `${verdict} · ${strokes.length} 次 · ${changes.join(" · ")}`;
    if (box.textContent !== text) box.textContent = text;
    box.dataset.state = s.macro || history.at(-1)?.passed ? "normal" : "miss";
  }
  // Keep manual flat folds and generated L1/L2 drops out of the end-to-end rate.
  const trials = history.filter(row => row.macro === "auto_gather_and_fold" && row.level === "ARM");
  $("foldTrials").hidden = !trials.length;
  const key = JSON.stringify(trials);
  if (key === renderedTrials) return;
  renderedTrials = key;
  if (!trials.length) return;
  const passed = trials.filter(row => row.passed);
  const fixed = passed.filter(row => row.repair_count > 0);
  const times = trials.map(row => row.elapsed_s).filter(Number.isFinite).sort((a, b) => a - b);
  const mid = Math.floor(times.length / 2);
  const median = times.length % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2;
  const duration = times.length ? ` · 用时中位数 ${num(median, 1)} 秒` : "";
  $("foldStats").textContent = `揉团到整叠 ${passed.length}/${trials.length} · 直接通过 ${passed.length - fixed.length} · 修正通过 ${fixed.length}${duration}`;
  $("foldStats").title = "本次服务最近 20 条整叠记录中的双臂揉团任务。计时含自动修正和静置验收。再观察 180 个物理步后确认通过，期间重置或移动手臂会中断复查。";
  $("foldRows").replaceChildren(...trials.slice().reverse().map(row => {
    const item = document.createElement("div");
    const label = document.createElement("b");
    label.className = row.passed ? "" : "miss";
    const result = foldResult(row);
    const names = { outline: "轮廓", sleeves: "袖口", hem: "下摆差", flat: "平整度" };
    const faults = Object.keys(names).filter(k => row.checks?.[k] === false).map(k => names[k]);
    const reason = !row.passed && !row.error && faults.length ? `（${faults.join("、")}）` : "";
    label.textContent = `种子 ${row.seed} · ${result}${reason} · ${num(row.elapsed_s, 1)} 秒 · ${row.physics_steps} 步`;
    const detail = document.createElement("span");
    const kinds = (row.repair_kinds || []).map(k => repairNames[k]).join(" → ");
    const [left, right] = row.seat_spread_mm || [];
    const spread = left || right ? `落边校正 左 ${num(left, 1)} / 右 ${num(right, 1)} mm` : "";
    const recoil = Number.isFinite(row.recoil_mm) ? `撤手回弹 ${num(row.recoil_mm, 1)} mm` : "";
    const cuff = row.cuff_regrasp?.length ? `${row.cuff_regrasp.map(i => i === 0 ? "左" : "右").join("")}袖补抓` : "";
    const draw = row.draw_mm ? `折层展平 ${num(row.draw_mm, 1)} mm` : "";
    const heights = [
      row.post_check === "drift" && `结束 P95 ${num(row.finish_p95_mm, 2)} mm`,
      Number.isFinite(row.cuff_mm) && `袖口 ${num(row.cuff_mm, 1)} mm`,
      row.cuff_inward_mm?.some(mm => mm > 0) &&
        `收袖微调 左 ${num(row.cuff_inward_mm[0], 1)} / 右 ${num(row.cuff_inward_mm[1], 1)} mm`,
      row.corner_draw?.rolled?.some(Boolean) &&
        `展开卷边 ${num(row.corner_draw.before_mm, 1)} → ${num(row.corner_draw.after_mm, 1)} mm`,
      Number.isFinite(row.p95_mm) && `P95 ${num(row.p95_mm, 2)} mm`,
      `最高 ${num(row.peak_mm, 1)} mm`, `下摆差 ${num(row.skew_mm, 1)} mm`,
    ];
    const path = [
      Number.isFinite(row.arc_height_mm) && `弧高 ${num(row.arc_height_mm, 1)} mm`,
      row.spread_mm > 0 && `单侧展宽 ${num(row.spread_mm, 1)} mm`,
      row.air_draw_mm > 0 && `悬空展平 ${num(row.air_draw_mm, 1)} mm`,
      Number.isFinite(row.hinge_mm) && `落边前折线高 ${num(row.hinge_mm, 1)} mm`,
    ];
    detail.textContent = [cuff, draw, row.error || [...path, spread, kinds, recoil, ...heights].filter(Boolean).join(" · ")]
      .filter(Boolean).join(" · ");
    item.append(label, detail);
    return item;
  }));
}

window.updateWorkbench = (data) => {
  const s = data.simulation || {};
  if (!optionsSynced && data.options?.task_preset) {
    optionsSynced = true;
    $("task").value = data.options.task_preset;
    if (data.options.cloth_asset) $("garment").value = data.options.cloth_asset;
    if (data.options.visual_preset) $("lighting").value = data.options.visual_preset;
    if (typeof data.options.auto_collect === "boolean") $("collect").checked = data.options.auto_collect;
  }
  if (s.ready && onlinePid !== s.pid) {
    onlinePid = s.pid;
    episodeId = s.last_episode ?? null;
    episodeSeen = true;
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
  const currentStage = stageLabel[s.shirt_stage];
  const currentAction = phaseLabel[s.phase] || s.phase;
  const operation = currentStage && currentStage !== currentAction ?
    [currentStage, currentAction].filter(Boolean).join(" · ") : currentAction;
  const timer = Number.isFinite(s.shirt_elapsed_s) ? ` · ${Math.floor(s.shirt_elapsed_s)} 秒` : "";
  $("taskResult").textContent =
    s.motion_error ||
    s.dataset_error ||
    (s.fold_history?.at(-1)?.post_check === "pending" ? "撤手复查中 · " : s.task_success ? "已达标 · " : "") +
      (s.cloth
        ? "面积比 " + num(s.cloth.area_ratio)
        : s.result || (s.ready ? "待抓放" : "待命")) +
      (operation ? " · " + operation : "") + timer;
  if (episodeSeen && s.last_episode && s.last_episode !== episodeId) {
    episodeId = s.last_episode;
    const toast = document.createElement("output");
    toast.className = "toast";
    toast.textContent = "成功采集 · " + episodeId;
    document.body.append(toast);
    setTimeout(() => toast.remove(), 4500);
    refreshEpisodes();
  }
  const shirt = s.ready
    ? !!s.cloth && s.cloth_asset === "tshirt_flat"
    : $("task").value === "cloth_folding" && $("garment").value === "tshirt_flat";
  const cloth = s.ready ? !!s.cloth : $("task").value === "cloth_folding";
  const qc = $("foldQuality");
  $("finish").hidden = !shirt;
  $("scrambleL1").hidden = !shirt;
  $("scrambleL2").hidden = !shirt;
  $("dropOptions").hidden = !shirt;
  const prep = s.preparation;
  const settling = !!s.settling;
  $("reuseSeed").disabled = prep?.seed == null;
  $("dropStatus").hidden = !shirt;
  const lastFold = s.fold_history?.at(-1);
  const origin = s.macro || (lastFold?.seed === prep?.seed ? lastFold?.macro : null);
  const resumed = origin === "auto_unfold_and_fold" || origin === "auto_unfold_flatten";
  const drop = prep?.level === "ARM" ? (resumed ? "从当前状态继续" : "双臂揉团") : prep?.level;
  const stage = settling ? "等待落稳" : prep?.flat ?
    (prep.flat.passed ? "铺平通过" : "铺平未通过") : prep?.initial ? "已落桌" : "";
  const coverage = prep?.initial ? " · 面积比 " + num(prep.initial.area) +
    (prep.flat ? " → " + num(prep.flat.area) : "") : "";
  const source = drop ? drop + " · 种子 " + prep.seed : "当前衣物";
  const retry = prep?.regrasp ? "二次抓袖" : "";
  const info = prep ? [source, retry, stage].filter(Boolean).join(" · ") + coverage :
    "平铺后点「双臂揉团并整叠」。翻折时自动调节张力，撤手后复检。";
  if ($("dropStatus").textContent !== info) $("dropStatus").textContent = info;
  $("reset").textContent = shirt ? "重置 T 恤" : cloth ? "重置衣物" : "重置道具";
  if (shirt) {
    const history = s.fold_history || [];
    showRepair(s, history);
    const passes = history.filter((r) => r.passed).length;
    const prepHistory = history.filter((r) => r.flat != null);
    const spreads = prepHistory.filter((r) => r.flat).length;
    const flatStat = prepHistory.length ? `铺平 ${spreads}/${prepHistory.length} · ` : "";
    const lastTime = history.at(-1)?.elapsed_s;
    const last = Number.isFinite(lastTime) ? `上次 ${Math.round(lastTime)} 秒` : "最近";
    $("foldHistory").textContent = history.length ?
      `${last} · 全部记录 · ${flatStat}整叠 ${passes}/${history.length}` : "等待首次整叠";
    $("foldHistory").title = history.map((row, i) => {
      const source = row.macro === "auto_unfold_and_fold" ? "从当前状态继续" : row.level;
      const trial = row.seed == null ? `第 ${i + 1} 次` : `${source} · 种子 ${row.seed}`;
      const result = row.error || foldResult(row);
      const duration = Number.isFinite(row.elapsed_s) ? ` · ${num(row.elapsed_s, 1)} 秒 · ${row.physics_steps} 步` : "";
      return `${trial} · ${result}${duration} · 最高角 ${num(row.corner_mm, 1)} mm · 下摆差 ${num(row.skew_mm, 1)} mm`;
    }).join("\n");
    const corners = s.shirt_checks && s.cloth?.corner_heights_mm;
    for (const cell of all("#cornerReadings b")) {
      const h = corners?.[cell.id];
      cell.textContent = num(h, 1);
      cell.classList.toggle("high", h > 16);
    }
    if (s.unfold_checks) {
      const ulabels = { spread: "展开", aligned: "放正", centered: "居中", sleeves_open: "展袖" };
      const misses = Object.keys(ulabels).filter((k) => !s.unfold_checks[k]);
      const yaw = s.garment_obs ? num(s.garment_obs.yaw_deg, 1) + "°" : "—";
      const summary = s.motion_error ? "已中止" : s.macro ? (phaseLabel[s.phase] || "展开中") : s.task_success ? "已平铺放正" :
        misses.length ? "待调整 " + misses.map((k) => ulabels[k]).join("、") : "静置中";
      qc.textContent = `面积比 ${num(s.area_ratio)} · 偏航 ${yaw} · ${summary}`;
    } else if (!s.shirt_checks) {
      const obs = s.garment_obs;
      qc.textContent = obs
        ? `偏航 ${num(obs.yaw_deg, 1)}° · ${obs.canonical ? "已平铺就绪，可点「T 恤整叠」" : "未平铺，可点「从当前状态展开并整叠」"}`
        : "就绪后可选择 L1、L2 或双臂揉团。";
    }
  }
  if (shirt && s.shirt_checks) {
    const labels = { outline: "轮廓", sleeves: "收袖", hem: "下摆", flat: "平整度" };
    const misses = Object.keys(labels).filter((k) => !s.shirt_checks[k]);
    const summary = s.motion_error ? "已中止" : s.macro ? (phaseLabel[s.phase] || "测量中") : !s.retracted ? "等待撤臂" :
      lastFold?.post_check === "pending" ? "撤手复查中，请稍候再重置" : s.task_success ? "已通过" :
      misses.length ? "需调整 " + misses.map((k) => labels[k]).join("、") : "静置中";
    const readings = "最高 " + num(s.peak_height_mm, 1) + " mm · P95 " +
      num(s.height_p95_mm, 1) + " mm · 下摆差 " + num(s.hem_skew_mm, 1) +
      " mm · 袖口距中心 " + num(s.cloth?.cuff_offset_mm, 1) + " mm";
    qc.textContent = readings + " · " + summary;
    qc.title = "橙色提示角区高于 16 mm。最高点 ≤ 20 mm，95% 的布料顶点距桌面 ≤ 12 mm，下摆两角前后差 ≤ 14 mm，袖口距中心 ≤ 90 mm，面积比 0.37–0.49。";
  }
  for (const id of ["scrambleL1", "scrambleL2"]) {
    $(id).disabled = !s.ready || !!s.macro || !shirt || settling;
  }
  $("cancelMotion").disabled = !s.ready || !s.macro;
  for (const b of all("[data-macro]")) {
    const name = b.dataset.macro;
    const isUnfold = name.startsWith("auto_unfold") || name === "auto_gather_and_fold";
    b.hidden =
      (name === "auto_pick_cube_to_bucket" && cloth) ||
      (name === "auto_fold_half" && !cloth) ||
      (name === "auto_fold_quarter" && (!cloth || shirt)) ||
      (isUnfold && !shirt);
    if (name === "auto_fold_half") {
      const title = shirt ? "T 恤整叠" : "双臂对折";
      if (b.textContent !== title) {
        b.title = shirt
          ? "从平铺位置同步收双袖、双臂翻下摆，再复检并按需修正边角。请先展开或重置未平铺的衣物。"
          : "";
        b.textContent = title;
      }
    }
    b.disabled =
      !s.ready ||
      !!s.macro ||
      settling ||
      (shirt && (name === "auto_fold_half" || name === "auto_gather_and_fold") && !s.garment_obs?.canonical) ||
      (name === "auto_fold_quarter" && shirt) ||
      (isUnfold && !shirt) ||
      ((name.startsWith("auto_fold") || isUnfold) !== !!s.cloth);
  }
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
function seededAction(path, data) {
  const input = $("dropSeed");
  if (!input.reportValidity()) return;
  if (input.value !== "") data.seed = input.valueAsNumber;
  return post(path, data);
}
$("reuseSeed").onclick = () => {
  $("dropSeed").value = snapshot.simulation?.preparation?.seed ?? "";
};
for (const b of all("[data-macro]"))
  b.onclick = () => {
    const name = b.dataset.macro;
    if (name === "auto_gather_and_fold") return seededAction("control/macro", { name });
    return control("macro", { name });
  };
for (const level of ["L1", "L2"])
  $("scramble" + level).onclick = () => seededAction("action/scramble_cloth", { level });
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
