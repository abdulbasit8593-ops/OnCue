// OnCue app. Plain JavaScript over the local API (/api/...). Components and colours come from FlowPilot's app.css.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name, cls = "sm") => `<span class="ic ${cls}">${name}</span>`;

const S = {
  jobs: [], rev: -1, busy: false, current: [], sel: null, detail: null, filter: "all",
  capSel: -1, showGuide: true, viewOutput: false, settings: null, fonts: [], pics: new Map(), splitOpen: false,
};

async function api(method, url, body, extraHeaders) {
  const opt = { method, headers: { ...(extraHeaders || {}) } };
  if (body instanceof Blob || body instanceof ArrayBuffer) opt.body = body;
  else if (body !== undefined) { opt.body = JSON.stringify(body); opt.headers["Content-Type"] = "application/json"; }
  const r = await fetch(url, opt);
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.blob();
  if (!r.ok) { const e = new Error((data && data.detail) || `${r.status} ${r.statusText}`); e.status = r.status; throw e; }
  return data;
}

let toastTimer = null;
function toast(msg, kind = "") {
  const t = $("#toast");
  t.className = `toast ${kind}`;
  t.textContent = msg;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), kind === "error" ? 9000 : 4000);
}
const fail = (e) => toast(e.message || String(e), "error");

function clock(sec, digits = 2) {
  if (sec == null || isNaN(sec)) return "–";
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  return `${m}:${(s - 60 * m).toFixed(digits).padStart(digits ? 3 + digits : 2, "0")}`;
}

// ------------------------------------------------------------------ status words
function status(j) {
  const pct = Math.round((j.pct || 0) * 100);
  switch (j.status) {
    case "working": {
      const step = { words: "Timing words", captions: "Making captions", burn: "Burning" }[j.step] || "Working";
      return { cls: "accent", dot: "", label: `${j.message && j.step !== "burn" ? j.message : step} ${pct}%`, live: true };
    }
    case "queued": return { cls: "accent", dot: "", label: "Waiting" };
    case "ready": return { cls: "accent", dot: "", label: "Captions ready" };
    case "done": return { cls: "ok", dot: "ok", label: "Burned" };
    case "needs_fix": return { cls: "bad", dot: "bad", label: "Needs a fix" };
    case "error": return { cls: "bad", dot: "bad", label: "Failed" };
    case "cancelled": return { cls: "off", dot: "", label: "Stopped" };
    default: return { cls: "off", dot: "", label: "Not started" };
  }
}
const modeLabel = (m) => ({ song: "Song", speech: "Speech" }[m] || "Auto");

// ------------------------------------------------------------------ polling
async function poll() {
  try {
    const s = await api("GET", "/api/state");
    const changed = s.rev !== S.rev;
    S.busy = s.busy; S.current = s.current;
    const prevSel = S.jobs.find((j) => j.id === S.sel);
    S.jobs = s.jobs; S.rev = s.rev;
    renderTop(s);
    if (changed) {
      renderList();
      renderLog(s.log || []);
      const now = S.jobs.find((j) => j.id === S.sel);
      if (now && prevSel && now.status !== prevSel.status && ["working", "queued"].includes(now.status)) S.viewOutput = false;
      const outside = now && now.stamp !== prevSel?.stamp && now.stamp !== S.detail?.job?.stamp;   // not our own save
      if (now && prevSel && (now.status !== prevSel.status || now.captions !== prevSel.captions || outside)) loadDetail();
      else if (now) renderInspectorHead();
    }
  } catch (e) {
    $("#live").className = "badge bad"; $("#live").textContent = "OnCue is not running";
  } finally {
    setTimeout(poll, S.busy ? 700 : 2500);
  }
}

function renderTop(s) {
  const live = $("#live");
  const working = S.jobs.filter((j) => j.status === "working").length;
  const queued = S.jobs.filter((j) => j.status === "queued").length;
  if (s.busy) { live.className = "badge accent"; live.innerHTML = `${icon("progress_activity", "sm spin")} Working${working ? ` on ${working}` : ""}${queued ? `, ${queued} waiting` : ""}`; }
  else { live.className = "badge ok"; live.innerHTML = `${icon("check_circle")} Ready`; }
  $("#engine").innerHTML = Object.entries(s.engine || {}).map(([k, v]) =>
    `<span class="badge off" title="${esc(k)}">${esc(v)}</span>`).join("");
  $("#btn-cancel").classList.toggle("hidden", !s.busy);
}

function renderLog(lines) {
  $("#log").innerHTML = lines.length ? lines.map((l) => `<div class="log-line">${esc(l)}</div>`).join("")
    : `<div class="log-line faint">Nothing yet.</div>`;
}

// ------------------------------------------------------------------ the list
function visible(j) {
  if (S.filter === "todo") return ["waiting", "queued", "working", "ready", "cancelled"].includes(j.status);
  if (S.filter === "look") return ["needs_fix", "error"].includes(j.status) || j.flags > 0;
  if (S.filter === "done") return j.status === "done";
  return true;
}

function renderList() {
  $("#count").textContent = S.jobs.length;
  const rows = S.jobs.filter(visible);
  if (!S.jobs.length) { $("#list").innerHTML = `<div class="empty">No videos yet. Drop some here, or use Add videos.</div>`; return; }
  if (!rows.length) { $("#list").innerHTML = `<div class="empty">Nothing here.</div>`; return; }
  $("#list").innerHTML = rows.map((j) => {
    const st = status(j);
    const bits = [j.duration ? clock(j.duration, 0) : "", j.captions ? `${j.captions} captions` : "",
      `${modeLabel(j.mode)}${j.has_script ? " · lyrics" : ""}`].filter(Boolean).join(" · ");
    const issues = [
      j.errors ? `<span class="badge bad">${icon("error")}${j.errors} to fix</span>` : "",
      j.flags ? `<span class="badge warn">${icon("visibility")}${j.flags} to look at</span>` : "",
      j.edited ? `<span class="badge off">edited</span>` : "",
    ].join("");
    const prog = st.live ? `<div class="progress"><span style="width:${Math.round((j.pct || 0) * 100)}%"></span></div>` : "";
    return `<div class="list-row ${j.id === S.sel ? "sel" : ""}" data-id="${j.id}">
      <span class="dot ${st.dot}"></span>
      <div class="main-col"><span class="strong truncate" title="${esc(j.video)}">${esc(j.name)}</span>
        <span class="tiny faint truncate">${esc(bits)}${j.error ? ` · <span class="bad-text">${esc(j.error)}</span>` : ""}</span></div>
      ${issues}<span class="badge ${st.cls}">${esc(st.label)}</span>${prog}
      <button class="btn xs icon quiet" data-act="run" title="Caption this video" ${["working", "queued"].includes(j.status) ? "disabled" : ""}>${icon("play_arrow")}</button>
      <button class="btn xs icon quiet" data-act="remove" title="Take it off the list (the file stays)" ${["working", "queued"].includes(j.status) ? "disabled" : ""}>${icon("close")}</button>
    </div>`;
  }).join("");
}

$("#list").addEventListener("click", async (ev) => {
  const row = ev.target.closest(".list-row");
  if (!row) return;
  const id = row.dataset.id;
  const act = ev.target.closest("[data-act]")?.dataset.act;
  try {
    if (act === "run") { await api("POST", "/api/run", { ids: [id], burn: true }); select(id); }
    else if (act === "remove") { await api("DELETE", `/api/jobs/${id}`); if (S.sel === id) { S.sel = null; S.detail = null; renderInspector(); } }
    else select(id);
  } catch (e) { fail(e); }
});

$("#filter").addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-f]");
  if (!b) return;
  S.filter = b.dataset.f;
  $$("#filter .btn").forEach((x) => x.classList.toggle("on", x === b));
  renderList();
});

async function addPaths(paths) {
  try {
    const r = await api("POST", "/api/add", { paths });
    toast(r.added.length ? `Added ${r.added.length} video${r.added.length > 1 ? "s" : ""}` : "Nothing new to add");
    if (r.added.length && !S.sel) select(r.added[0]);
  } catch (e) { fail(e); }
}
$("#btn-path").addEventListener("click", () => { const v = $("#path").value.trim(); if (v) { addPaths([v]); $("#path").value = ""; } });
$("#path").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#btn-path").click(); });
for (const [btn, folder] of [["#btn-add", false], ["#btn-folder", true]]) {
  $(btn).addEventListener("click", async () => {
    try {
      const r = await api("POST", "/api/pick", { folder });
      if (r.added.length) { toast(`Added ${r.added.length} video${r.added.length > 1 ? "s" : ""}`); if (!S.sel) select(r.added[0]); }
    } catch (e) { fail(e); }
  });
}
$("#btn-all").addEventListener("click", async () => {
  const ids = S.jobs.filter((j) => !["working", "queued", "done"].includes(j.status)).map((j) => j.id);
  if (!ids.length) { toast("Everything in the list is already burned"); return; }
  try { await api("POST", "/api/run", { ids, burn: true }); toast(`Captioning ${ids.length} video${ids.length > 1 ? "s" : ""}`); } catch (e) { fail(e); }
});
$("#btn-cancel").addEventListener("click", () => api("POST", "/api/cancel").catch(fail));

// drag and drop: the files are copied into OnCue (the browser does not tell where they are)
document.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dropping"); });
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dropping"); });
document.addEventListener("drop", async (e) => {
  e.preventDefault();
  document.body.classList.remove("dropping");
  const files = [...(e.dataTransfer?.files || [])];
  let added = 0;
  for (const f of files) {
    try {
      toast(`Copying ${f.name}…`);
      const r = await api("PUT", "/api/upload", f, { "X-Filename": encodeURIComponent(f.name).replace(/%20/g, " ") });
      added += r.added.length;
      if (r.added.length && !S.sel) select(r.added[0]);
    } catch (err) { fail(err); }
  }
  if (files.length) toast(added ? `Added ${added} video${added > 1 ? "s" : ""} (copied into OnCue's uploads folder)` : "Already in the list");
});

// ------------------------------------------------------------------ the selected video
async function select(id) {
  S.sel = id; S.capSel = -1; S.viewOutput = false; S.splitOpen = false;
  renderList();
  await loadDetail();
}

async function loadDetail() {
  if (!S.sel) return;
  try {
    S.detail = await api("GET", `/api/jobs/${S.sel}`);
    preload();
    renderInspector();
  } catch (e) { fail(e); }
}

function capUrl(k) {
  const c = S.detail.captions[k];
  return `/api/jobs/${S.sel}/cap/${k}?v=${encodeURIComponent(`${c.text}|${c.scale}|${S.rev}`)}`;
}
function preload() {
  S.pics = new Map();
  (S.detail?.captions || []).forEach((c, k) => { const im = new Image(); im.src = capUrl(k); S.pics.set(k, im); });
}

function renderInspectorHead() {
  const j = S.jobs.find((x) => x.id === S.sel);
  if (!j) return;
  const st = status(j);
  $("#insp-title").textContent = j.name;
  $("#insp-badges").innerHTML = `<span class="badge">${modeLabel(S.detail?.mode_used || j.mode)}</span><span class="badge ${st.cls}">${esc(st.label)}</span>`;
}

function renderInspector() {
  const body = $("#insp-body");
  const d = S.detail;
  if (!S.sel || !d) {
    $("#insp-title").textContent = "Pick a video"; $("#insp-badges").innerHTML = "";
    body.innerHTML = `<div class="empty">Click a video in the list to see its captions here, exactly as they will be burned.</div>`;
    return;
  }
  renderInspectorHead();
  const j = d.job;
  const busy = ["working", "queued"].includes(j.status);
  const f = d.frame;
  const caps = d.captions || [];
  const hasOut = !!j.output;
  const W = f.width, H = f.height;
  const pct = (v, total) => `${(100 * v / total).toFixed(3)}%`;
  const [bl, br, bt, bb, line] = f.box_px;
  const guide = `
    <div class="guide" style="left:${pct(bl, W)};top:${pct(bt, H)};width:${pct(br - bl, W)};height:${pct(bb - bt, H)};border:2px solid rgba(255,0,0,.75)"></div>
    <div class="guide" style="left:${pct(bl, W)};top:${pct(line, H)};width:${pct(br - bl, W)};height:2px;background:rgba(238,118,0,.9)"></div>
    <div class="guide" style="left:${pct(f.x_min, W)};top:${pct(f.band_top, H)};height:${pct(f.band_height, H)};border-left:1px dashed rgba(255,230,0,.7)"></div>
    <div class="guide" style="left:${pct(f.x_max, W)};top:${pct(f.band_top, H)};height:${pct(f.band_height, H)};border-left:1px dashed rgba(255,230,0,.7)"></div>`;
  const src = S.viewOutput && hasOut ? `/api/jobs/${S.sel}/output?v=${encodeURIComponent(`${d.burn?.captions_hash}-${d.burn?.size}`)}`
    : `/api/jobs/${S.sel}/video`;
  const chk = d.check || {};
  const notices = [];
  if (j.error) notices.push(`<div class="error-box"><span class="ic">error</span><div class="body"><span class="msg">${esc(j.error)}</span></div></div>`);
  if ((chk.errors || []).length) notices.push(`<div class="notice bad">${icon("error", "")}<div class="body"><b>${chk.errors.length} caption${chk.errors.length > 1 ? "s break" : " breaks"} a rule</b><span class="small">Burning waits until they are fixed. Click one below to fix it.</span></div></div>`);
  if ((chk.flags || []).length) notices.push(`<div class="notice warn">${icon("visibility", "")}<div class="body"><b>${chk.flags.length} to look at</b><span class="small">${esc(chk.flags.slice(0, 3).map((x) => `#${x.caption + 1} ${x.flags.join(", ")}`).join(" · "))}</span></div></div>`);
  for (const n of chk.notes || []) {
    if (n.kind === "rewritten") notices.push(`<div class="notice info">${icon("info", "")}<div class="body"><span class="small">At ${clock(n.t)} "${esc(n.from)}" is shown as "${esc(n.to)}" (no . or , allowed)</span></div></div>`);
  }
  const ws = d.word_stats || {};
  if (ws.script && (ws.script.not_said || []).length) notices.push(`<div class="notice info">${icon("description", "")}<div class="body"><span class="small">Script words not heard: ${esc(ws.script.not_said.slice(0, 12).join(" "))}</span></div></div>`);
  if ((ws.stretched_lines || []).length) notices.push(`<div class="notice warn">${icon("format_line_spacing", "")}<div class="body"><b>The lyrics may not match the song here</b><span class="small">${esc(ws.stretched_lines.slice(0, 4).map((x) => `line ${x.line} "${x.text}" (${clock(x.start, 0)}–${clock(x.end, 0)})`).join(" · "))} had to be spread out to fit the singing. Usually a line is missing, extra or repeated near it: fix the lyrics, then Time words again.</span></div></div>`);
  if ((ws.singing_without_lyrics || []).length) notices.push(`<div class="notice warn">${icon("lyrics", "")}<div class="body"><span class="small">Singing with no lyrics placed at ${esc(ws.singing_without_lyrics.map(([a, b]) => `${clock(a, 0)}–${clock(b, 0)}`).join(", "))}. If those are sung lines (a repeated chorus?), add them to the lyrics and time the words again.</span></div></div>`);
  if (ws.unsure) notices.push(`<div class="notice warn">${icon("music_note", "")}<div class="body"><span class="small">${ws.unsure} lyric word${ws.unsure > 1 ? "s were" : " was"} hard to hear; their captions are marked "timing unsure". Check them, or the lyrics may differ from the song there.</span></div></div>`);
  if (hasOut && !d.output_current) notices.push(`<div class="notice warn">${icon("update", "")}<div class="body"><span class="small">The captions changed after the last burn: burn again to update the video.</span></div></div>`);
  if (d.verify && d.output_current) notices.push(`<div class="notice ${d.verify.ok ? "ok" : "bad"}">${icon(d.verify.ok ? "verified" : "error", "")}<div class="body"><span class="small">Frame check: ${d.verify.ok ? "every one of" : `${d.verify.wrong_frames} wrong of`} ${d.verify.frames} frames ${d.verify.ok ? "shows the right caption" : ""}</span></div></div>`);

  const mode = j.mode;
  const scriptBox = `
    <div class="side-sec">
      <div class="row"><span class="card-title">${icon("tune", "")} What is in it</span><span class="spacer"></span>
        <div class="segmented" id="mode">${["auto", "speech", "song"].map((m) => `<button class="btn sm ${mode === m ? "on" : ""}" data-m="${m}" ${busy ? "disabled" : ""}>${modeLabel(m)}</button>`).join("")}</div></div>
      <span class="field-help">Speech: words are heard by the recogniser. Song: the lyrics below are placed on the singing. Auto: a song if lyrics are given.</span>
      <details ${d.script || mode === "song" ? "open" : ""}><summary class="small muted">Lyrics or script ${d.script_file ? `(from ${esc(d.script_file.split(/[\\/]/).pop())})` : ""}</summary>
        <div class="stack s" style="margin-top:8px">
          <textarea class="textarea" id="script" rows="7" placeholder="Paste the lyrics, one sung line per line. [Verse] / [Chorus] labels are ignored." ${busy ? "disabled" : ""}>${esc(d.script)}</textarea>
          <div class="row"><button class="btn sm" id="save-script" ${busy ? "disabled" : ""}>${icon("save")}Save lyrics</button><span class="faint tiny">Saving makes the next run place the words again.</span></div>
        </div></details>
    </div>`;

  const actions = `
    <div class="row">
      <button class="btn primary" id="go-run" ${busy ? "disabled" : ""}>${icon("play_arrow")}${caps.length ? "Burn" : "Caption and burn"}</button>
      <button class="btn" id="go-caps" ${busy ? "disabled" : ""} title="Make the captions without burning">${icon("subtitles")}${caps.length ? "Remake captions" : "Captions only"}</button>
      <button class="btn quiet" id="go-redo" ${busy || !d.words ? "disabled" : ""} title="Listen again (after changing the lyrics or the engine). Your caption edits are replaced.">${icon("hearing")}Time words again</button>
      <span class="spacer"></span>
      ${hasOut ? `<button class="btn sm" id="open-out">${icon("folder_open")}Show file</button>` : ""}
      <button class="btn sm quiet" id="open-sheet" ${caps.length ? "" : "disabled"} title="Every caption over its frame">${icon("grid_view")}Sheet</button>
    </div>`;

  const player = `
    <div class="stack s">
      <div class="stage"><div class="frame-box" id="fbox">
        <video id="vid" src="${src}" controls preload="metadata" playsinline></video>
        <img class="cap hidden" id="capimg" alt="" style="top:${pct(f.band_top, H)};height:${pct(f.band_height, H)}">
        <div id="guide" class="${S.showGuide ? "" : "hidden"}">${guide}</div>
      </div></div>
      <div class="row">
        <label class="check"><input type="checkbox" id="show-guide" ${S.showGuide ? "checked" : ""}>Safe box</label>
        ${hasOut ? `<div class="segmented" id="which"><button class="btn sm ${S.viewOutput ? "" : "on"}" data-v="0">Preview</button><button class="btn sm ${S.viewOutput ? "on" : ""}" data-v="1">Burned video</button></div>` : ""}
        <span class="spacer"></span>
        <span class="tiny faint">${W}×${H} · ${d.info.fps} fps · ${clock(d.info.duration, 1)}${d.browser_plays ? "" : " · this format may not play in the browser"}</span>
      </div>
    </div>`;

  const list = caps.length ? `
    <div class="side-sec">
      <div class="row"><span class="card-title">${icon("closed_caption", "")} Captions <span class="badge">${caps.length}</span></span><span class="spacer"></span>
        <span class="tiny faint">widest ${chk.widest_px || 0}px of ${Math.round(f.x_max - f.x_min)}px</span>
        ${j.edited ? `<button class="btn xs quiet" id="rebuild" ${busy ? "disabled" : ""} title="Throw away your edits and make the captions again">${icon("restart_alt")}Undo edits</button>` : ""}</div>
      <div class="caps" id="caps">${caps.map((c, k) => capRow(c, k)).join("")}</div>
    </div>` : `<div class="empty left muted small">${busy ? "Working on it…" : "No captions yet: press Caption and burn (or Captions only to check them first)."}</div>`;

  const old = $("#vid");                                    // the same video stays loaded (and keeps playing)
  const keep = old && old.getAttribute("src") === src ? old : null;
  if (keep) keep.remove();
  body.innerHTML = caps.length ? player + actions + notices.join("") + list + scriptBox
    : player + scriptBox + actions + notices.join("") + list;          // new video: say what it is first
  if (keep) $("#vid").replaceWith(keep);
  wireInspector();
}

function confirmBox(title, text, ok = "Continue") {
  return new Promise((resolve) => {
    showModal(`<div class="modal-head">${icon("help", "")} ${esc(title)}<span class="spacer"></span><button class="btn sm icon quiet" data-close>${icon("close")}</button></div>
      <div class="modal-body"><p>${esc(text)}</p></div>
      <div class="card-footer"><span class="spacer"></span><button class="btn" data-close>Cancel</button><button class="btn primary" id="confirm-ok">${esc(ok)}</button></div>`);
    $("#modal").style.width = "min(520px, 100%)";
    let done = false;
    const obs = new MutationObserver(() => { if ($("#modal-wrap").classList.contains("hidden")) finish(false); });
    const finish = (v) => { if (done) return; done = true; obs.disconnect(); $("#modal").style.width = ""; closeModal(); resolve(v); };
    obs.observe($("#modal-wrap"), { attributes: true, attributeFilter: ["class"] });
    $("#confirm-ok").addEventListener("click", () => finish(true));
  });
}

function capRow(c, k) {
  const badges = [
    ...(c.errors || []).map((e) => `<span class="badge bad" title="${esc(e)}">${icon("error")}fix</span>`),
    ...(c.flags || []).map((x) => `<span class="badge warn" title="${esc(x)}">${esc(x.startsWith("shrunk") ? x.replace(" to fit", "") : x)}</span>`),
  ].join("");
  const row = `<div class="cap-row ${k === S.capSel ? "on" : ""}" data-k="${k}">
    <span class="n tiny faint">${k + 1}</span><span class="t mono tiny muted">${clock(c.start)}–${clock(c.end)}</span>
    <span class="truncate">${esc(c.text)}</span><span class="row nowrap">${badges}</span></div>`;
  if (k !== S.capSel) return row;
  const words = c.text.split(/\s+/);
  const tools = `<div class="cap-tools">
    ${(c.errors || []).length ? `<div class="notice bad">${icon("error", "")}<div class="body small">${esc(c.errors.join("; "))}</div></div>` : ""}
    <div class="row nowrap"><input class="input" id="cap-text" value="${esc(c.text)}" spellcheck="true"><button class="btn sm primary" id="cap-save">Save</button></div>
    <div class="row">
      <span class="tiny faint">Start</span>
      <button class="btn xs" data-t="start:-1" title="one frame earlier">−1f</button><button class="btn xs" data-t="start:1" title="one frame later">+1f</button>
      <button class="btn xs" data-t="start:now" title="start at the player's position">${icon("vertical_align_top")}here</button>
      <span class="tiny faint" style="margin-left:8px">End</span>
      <button class="btn xs" data-t="end:-1">−1f</button><button class="btn xs" data-t="end:1">+1f</button>
      <button class="btn xs" data-t="end:now" title="end at the player's position">${icon("vertical_align_bottom")}here</button>
    </div>
    <div class="row">
      <button class="btn xs" id="cap-play">${icon("play_arrow")}Play it</button>
      ${words.length > 1 ? `<button class="btn xs" id="cap-split">${icon("call_split")}Split</button>` : ""}
      <button class="btn xs" id="cap-merge">${icon("merge")}Join with next</button>
      <span class="spacer"></span><button class="btn xs danger" id="cap-del">${icon("delete")}Delete</button>
    </div>
    ${S.splitOpen && words.length > 1 ? `<div class="stack xs"><span class="tiny faint">Split after:</span><div class="word-pick">${words.slice(0, -1).map((w, i) => `<button class="btn xs" data-split="${i + 1}">${esc(w)}</button>`).join("")}</div></div>` : ""}
  </div>`;
  return row + tools;
}

function wireInspector() {
  const d = S.detail;
  const vid = $("#vid");
  S.wire?.abort();                                          // listeners of the previous render go away
  S.wire = new AbortController();
  const sig = { signal: S.wire.signal };
  const img = $("#capimg");
  const fps = d.info.fps || 30;
  const caps = d.captions || [];
  let last = -2;
  const idxAt = (t) => {
    const x = t + 0.5 / fps;                       // the burn shows the frame nearest each caption time
    let lo = 0, hi = caps.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (caps[mid].end <= x) lo = mid + 1; else if (caps[mid].start > x) hi = mid - 1; else return mid;
    }
    return -1;
  };
  const draw = () => {
    if (!vid || S.viewOutput) { img?.classList.add("hidden"); return; }
    const k = idxAt(vid.currentTime);
    if (k === last) return;
    last = k;
    if (k < 0) img.classList.add("hidden");
    else { img.src = S.pics.get(k)?.src || capUrl(k); img.classList.remove("hidden"); }
    $$(".cap-row.live").forEach((r) => r.classList.remove("live"));
    if (k >= 0) $(`.cap-row[data-k="${k}"]`)?.classList.add("live");
  };
  if (vid) {
    let raf = 0;
    const loop = () => { if (sig.signal.aborted) return; draw(); if (!vid.paused) raf = requestAnimationFrame(loop); };
    vid.addEventListener("play", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(loop); }, sig);
    ["seeked", "timeupdate", "loadeddata"].forEach((ev) => vid.addEventListener(ev, draw, sig));
    vid.addEventListener("error", () => toast("This browser can't play this video file, so the preview is blank (burning is not affected).", "warn"), sig);
    if (!vid.paused) raf = requestAnimationFrame(loop);
  }
  $("#show-guide")?.addEventListener("change", (e) => { S.showGuide = e.target.checked; $("#guide").classList.toggle("hidden", !S.showGuide); });
  $("#which")?.addEventListener("click", (e) => {
    const b = e.target.closest("[data-v]"); if (!b) return;
    S.viewOutput = b.dataset.v === "1"; renderInspector();
  });
  $("#mode")?.addEventListener("click", async (e) => {
    const b = e.target.closest("[data-m]"); if (!b) return;
    try { await api("POST", `/api/jobs/${S.sel}/setup`, { mode: b.dataset.m }); await loadDetail(); } catch (err) { fail(err); }
  });
  $("#save-script")?.addEventListener("click", async () => {
    try { await api("POST", `/api/jobs/${S.sel}/setup`, { script: $("#script").value }); toast("Lyrics saved"); await loadDetail(); } catch (err) { fail(err); }
  });
  const run = (opts) => api("POST", "/api/run", { ids: [S.sel], ...opts }).then(() => toast("Started")).catch(fail);
  const edited = !!d.job.edited;
  $("#go-run")?.addEventListener("click", () => run({ burn: true, reburn: true }));
  $("#go-caps")?.addEventListener("click", async () => {
    if (edited && !await confirmBox("Remake the captions?", "Your changes to this video's captions will be replaced by new captions.", "Remake")) return;
    run({ burn: false, rebuild: true });
  });
  $("#go-redo")?.addEventListener("click", async () => {
    if (edited && !await confirmBox("Time the words again?", "Your caption changes will be replaced (a copy of them is saved next to the captioned video).", "Time again")) return;
    run({ burn: false, redo_words: true });
  });
  $("#open-out")?.addEventListener("click", () => api("POST", "/api/open", { path: d.job.output }).catch(fail));
  $("#open-sheet")?.addEventListener("click", () => window.open(`/api/jobs/${S.sel}/sheet?r=${Date.now()}`, "_blank"));
  $("#rebuild")?.addEventListener("click", async () => {
    if (await confirmBox("Undo all edits?", "The captions go back to how OnCue made them; your changes are lost.", "Undo edits")) doEdit({ op: "rebuild" });
  });
  $("#caps")?.addEventListener("click", (e) => {
    const row = e.target.closest(".cap-row");
    if (row) {
      const k = +row.dataset.k;
      S.capSel = S.capSel === k ? -1 : k; S.splitOpen = false;
      if (vid && caps[k]) vid.currentTime = caps[k].start + 0.001;
      $("#caps").innerHTML = caps.map((c, i) => capRow(c, i)).join("");
      last = -2; draw();
      return;
    }
    const t = e.target.closest("[data-t]");
    if (t) { nudge(t.dataset.t); return; }
    const sp = e.target.closest("[data-split]");
    if (sp) { doEdit({ op: "split", index: S.capSel, at: +sp.dataset.split }); return; }
    const id = e.target.closest("button")?.id;
    if (id === "cap-save") doEdit({ op: "text", index: S.capSel, text: $("#cap-text").value });
    else if (id === "cap-del") doEdit({ op: "delete", index: S.capSel }, -1);
    else if (id === "cap-merge") doEdit({ op: "merge", index: S.capSel });
    else if (id === "cap-split") { S.splitOpen = !S.splitOpen; $("#caps").innerHTML = caps.map((c, i) => capRow(c, i)).join(""); }
    else if (id === "cap-play" && vid) {
      const c = caps[S.capSel]; vid.currentTime = Math.max(0, c.start - 0.4); vid.play();
      const stop = () => { if (vid.currentTime >= c.end + 0.4) { vid.pause(); vid.removeEventListener("timeupdate", stop); } };
      vid.addEventListener("timeupdate", stop);
    }
  });
  $("#caps")?.addEventListener("keydown", (e) => { if (e.target.id === "cap-text" && e.key === "Enter") $("#cap-save").click(); });
  function nudge(spec) {
    const [which, how] = spec.split(":");
    const c = caps[S.capSel];
    const step = 1 / fps;
    let v = c[which];
    v = how === "now" ? (vid ? vid.currentTime : v) : v + step * +how;
    doEdit({ op: "time", index: S.capSel, start: which === "start" ? v : c.start, end: which === "end" ? v : c.end });
  }
  const sel = $(".cap-row.on");
  if (sel) sel.scrollIntoView({ block: "nearest" });
}

async function doEdit(body, keepSel) {
  try {
    const t = $("#vid")?.currentTime;
    S.detail = await api("POST", `/api/jobs/${S.sel}/edit`, { ...body, stamp: S.detail?.job?.stamp });
    if (keepSel === -1) S.capSel = -1;
    S.splitOpen = false;
    preload();
    renderInspector();
    if (t != null && $("#vid")) $("#vid").currentTime = t;
  } catch (e) {
    fail(e);
    if (e.status === 409) { S.capSel = -1; await loadDetail(); }   // changed outside the app: show the new list
  }
}

// ------------------------------------------------------------------ settings
const FIELDS = [
  ["Look", [
    ["font", "Font", "font"], ["font_size", "Size (px at 1080 wide)", "num", 1], ["stroke", "Outline", "num", 1],
    ["shadow", "Shadow strength (0-1)", "num", 0.05], ["shadow_blur", "Shadow softness", "num", 1],
    ["text_color", "Text colour", "color"], ["stroke_color", "Outline colour", "color"], ["case", "Letters", "select", ["as_is", "upper", "lower"]],
  ]],
  ["Words", [
    ["max_words", "Most words per caption", "num", 1], ["banned", "Never show these characters", "text"],
    ["replace", "Fixed spellings (wrong = right, one per line)", "map"], ["keep_together", "Keep these phrases together (one per line)", "lines"],
  ]],
  ["Timing", [
    ["min_gap", "Shortest pause that blanks the screen (s)", "num", 0.01], ["pause_split", "A caption never runs across a pause of (s)", "num", 0.05],
    ["tail", "Extra time after the last word (s)", "num", 0.01],
  ]],
  ["Placement", [["side_margin", "Space kept from the box's sides (px)", "num", 1], ["line_gap", "Space above the orange line (px)", "num", 1],
    ["min_scale", "A single long word may shrink to (0.4-1)", "num", 0.05]]],
  ["Output", [
    ["out_dir", "Output folder (a name next to each video, or a full path)", "text"], ["encoder", "Video encoder", "select", ["auto", "nvenc", "qsv", "amf", "x264"]],
    ["quality", "Quality", "select", ["high", "normal", "small"]], ["write_srt", "Also write an SRT file", "bool"],
  ]],
  ["Speech engine", [
    ["language", "Language", "select", ["en", "multi"]], ["device", "Run on", "select", ["auto", "cuda", "cpu"]],
    ["aligner", "Word aligner", "select", ["mms", "w2v"]], ["song_vocals", "Songs: separate the voice from the music first", "bool"],
  ]],
];

function fieldHtml([key, label, kind, extra], v) {
  const id = `set-${key}`;
  if (kind === "bool") return `<label class="check"><input type="checkbox" id="${id}" ${v ? "checked" : ""}>${esc(label)}</label>`;
  let input;
  if (kind === "select") input = `<select class="select" id="${id}">${extra.map((o) => `<option ${o === v ? "selected" : ""}>${o}</option>`).join("")}</select>`;
  else if (kind === "font") input = `<input class="input" id="${id}" list="font-list" value="${esc(v)}"><datalist id="font-list">${S.fonts.map((f) => `<option value="${esc(f)}">`).join("")}</datalist>`;
  else if (kind === "num") input = `<input class="input" id="${id}" type="number" step="${extra}" value="${esc(v)}">`;
  else if (kind === "color") input = `<input class="input" id="${id}" value="${esc(v)}">`;
  else if (kind === "map") input = `<textarea class="textarea mono" id="${id}" rows="3">${esc(Object.entries(v || {}).map(([a, b]) => `${a} = ${b}`).join("\n"))}</textarea>`;
  else if (kind === "lines") input = `<textarea class="textarea mono" id="${id}" rows="3">${esc((v || []).join("\n"))}</textarea>`;
  else input = `<input class="input" id="${id}" value="${esc(v)}">`;
  return `<div class="field"><span class="field-label">${esc(label)}</span>${input}</div>`;
}

function readFields() {
  const out = {};
  for (const [, fields] of FIELDS) for (const [key, , kind] of fields) {
    const el = $(`#set-${key}`);
    if (!el) continue;
    if (kind === "bool") out[key] = el.checked;
    else if (kind === "num") out[key] = Number(el.value);
    else if (kind === "map") out[key] = Object.fromEntries(el.value.split("\n").map((l) => l.split("=")).filter((p) => p.length === 2 && p[0].trim()).map(([a, b]) => [a.trim(), b.trim()]));
    else if (kind === "lines") out[key] = el.value.split("\n").map((l) => l.trim()).filter(Boolean);
    else out[key] = el.value;
  }
  return out;
}

async function openSettings() {
  try {
    const r = await api("GET", "/api/settings");
    S.settings = r.settings; S.fonts = r.fonts;
  } catch (e) { fail(e); return; }
  const s = S.settings;
  const sections = FIELDS.map(([title, fields]) => `
    <div class="card"><div class="card-header"><span class="card-title">${esc(title)}</span></div>
      <div class="card-body tight"><div class="form-grid">${fields.map((f) => fieldHtml(f, s[f[0]])).join("")}</div>
      ${title === "Look" ? `<img class="preview-img" id="preview" alt="Preview"><span class="tiny faint" id="preview-note"></span>` : ""}
      ${title === "Placement" ? `<div class="row"><img src="/api/guide.png?r=${Date.now()}" alt="Guide" style="height:120px;border-radius:6px;border:1px solid var(--border);background:#fff">
        <div class="stack s"><span class="small muted">The red box is the safe area; captions sit just above the orange line. Load a new guide picture to change both.</span>
        <label class="btn sm">${icon("upload")}Load a new guide<input type="file" id="guide-file" accept="image/*" class="hidden"></label></div></div>` : ""}
      </div></div>`).join("");
  showModal(`<div class="modal-head">${icon("tune", "")} Settings<span class="spacer"></span><button class="btn sm icon quiet" data-close>${icon("close")}</button></div>
    <div class="modal-body">${sections}</div>
    <div class="card-footer"><button class="btn quiet" id="set-reset">Back to defaults</button><span class="spacer"></span>
      <button class="btn" data-close>Cancel</button><button class="btn primary" id="set-save">${icon("save")}Save</button></div>`);
  let timer = null;
  const refresh = () => { clearTimeout(timer); timer = setTimeout(updatePreview, 250); };
  $("#modal").addEventListener("input", refresh);
  updatePreview();
  $("#set-save").addEventListener("click", async () => {
    try { await api("PUT", "/api/settings", { settings: readFields() }); closeModal(); toast("Saved. Open videos are re-checked with the new settings.", "success"); loadDetail(); }
    catch (e) { fail(e); }
  });
  $("#set-reset").addEventListener("click", async () => {
    if (!confirm("Put every setting back to its default?")) return;
    try { await api("POST", "/api/settings/reset", { keys: [] }); closeModal(); openSettings(); } catch (e) { fail(e); }
  });
  $("#guide-file")?.addEventListener("change", async (e) => {
    const file = e.target.files[0]; if (!file) return;
    try { const r = await api("PUT", "/api/guide", file, { "X-Filename": file.name }); toast(`Guide read: box ${r.guide.found.box_px.join(", ")}`, "success"); closeModal(); openSettings(); }
    catch (err) { fail(err); }
  });
}

async function updatePreview() {
  const img = $("#preview");
  if (!img) return;
  try {
    const r = await fetch("/api/preview", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ settings: readFields(), job: S.sel, text: S.detail?.captions?.[0]?.text }) });
    if (!r.ok) { const e = await r.json(); $("#preview-note").textContent = e.detail || "Preview failed"; return; }
    const info = JSON.parse(r.headers.get("x-caption-check") || "{}");
    img.src = URL.createObjectURL(await r.blob());
    $("#preview-note").textContent = info.errors?.length ? `Problem: ${info.errors.join("; ")}` :
      `Fits: pixels ${info.ink?.[0]}–${info.ink?.[2]} inside ${info.limit?.[0]}–${info.limit?.[1]}${info.flags?.length ? ` (${info.flags.join(", ")})` : ""}`;
  } catch (e) { $("#preview-note").textContent = String(e.message || e); }
}

function showModal(html) { $("#modal").innerHTML = html; $("#modal-wrap").classList.remove("hidden"); }
function closeModal() { $("#modal-wrap").classList.add("hidden"); $("#modal").innerHTML = ""; }
$("#modal-wrap").addEventListener("click", (e) => { if (e.target.id === "modal-wrap" || e.target.closest("[data-close]")) closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
$("#btn-settings").addEventListener("click", openSettings);

$("#btn-doctor").addEventListener("click", async () => {
  showModal(`<div class="modal-head">${icon("health_and_safety", "")} Setup check<span class="spacer"></span><button class="btn sm icon quiet" data-close>${icon("close")}</button></div><div class="modal-body"><p class="muted">Checking…</p></div>`);
  try {
    const r = await api("GET", "/api/doctor");
    $(".modal-body").innerHTML = `<div class="notice ${r.ok ? "ok" : "bad"}">${icon(r.ok ? "check_circle" : "error", "")}<div class="body">${r.ok ? "Everything OnCue needs is in place." : "Something OnCue needs is missing."}</div></div>
      <div class="list">${r.items.map((i) => `<div class="list-row"><span class="badge ${i.ok ? "ok" : i.critical ? "bad" : "warn"}">${i.ok ? "OK" : i.critical ? "Missing" : "Note"}</span>
        <div class="main-col"><span class="strong">${esc(i.name)}</span><span class="small muted">${esc(i.detail)}</span>${i.fix ? `<span class="small">Fix: ${esc(i.fix)}</span>` : ""}</div></div>`).join("")}</div>`;
  } catch (e) { $(".modal-body").innerHTML = `<div class="error-box"><div class="body"><span class="msg">${esc(e.message)}</span></div></div>`; }
});

poll();
